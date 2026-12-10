"""texzel-sr: a language-routing speech API in front of llama-swap (or any server with the same routes). Its llama-swap model id is `auto` (SPEECH_MODEL).

Every chunk goes to OTHER_MODEL (omniasr, 1600+ languages, no hint
needed). Latin-script output is checked with fastText text language ID; only English is redone
on EN_MODEL (cohere, better English), so French, Malay, Tagalog... keep omniasr's text. Arabic
(nearly all Arabic script, fastText sure it is Arabic) is redone on EN_MODEL as well (AR_ROUTE). Music and
noise are judged from the audio: output is dropped only when the caller's sound tags (`sound_tags`)
say so, never because it mixes scripts, so a chunk of Tamil with Arabic words is kept. omniasr text
is repaired: spurious digits inside Indic words are removed, and a chunk written in a script
confusable with one of the caller's `prefer_scripts` (Malayalam/Telugu/Kannada for Tamil, from the
owner's language profile) is mapped onto it unless the last 90 s show that script is really being
spoken. Replies with word times also carry a language per word and per line (script, plus fastText on
scripts that several languages share). The router needs no language hint and no GPU library: its only
optional dependency is fastText (set TEXT_LID to the path of lid.176.ftz; without it the text language ID is off).

Endpoints: POST /v1/audio/transcriptions (OpenAI), POST /inference (whisper.cpp,
used by the OpenWhispr meeting wrapper), GET /health.
"""
import base64, io, json, math, os, struct, sys, time, traceback, urllib.error, urllib.request, uuid
import numpy as np
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SWAP = os.environ.get("SWAP_URL", "http://127.0.0.1:8090")
OTHER_MODEL = os.environ.get("OTHER_MODEL", "omniasr")
# Every chunk is transcribed with OTHER_MODEL (omniasr, any language, no hint needed), then
# redone on EN_MODEL only when the text came out in Latin script.
LATIN_MIN = float(os.environ.get("LATIN_MIN", "0.6"))
# Garbled English (omniasr mishearing English that follows other speech) reads as an unsure
# guess at some other language ("Ini osomantestalsinaselo ne nide SAR." -> id 0.25), while real
# French, Indonesian or Tagalog score 0.79 and up. Below UNSURE_MAX, ask EN_MODEL too and take its
# text when that reads as English at EN_ACCEPT or better with at least 3 words.
UNSURE_MAX = float(os.environ.get("UNSURE_MAX", "0.6"))
EN_ACCEPT = float(os.environ.get("EN_ACCEPT", "0.8"))
# EN_MODEL's own mean token confidence below which its English is a guess: not taken as the second opinion, and not kept
# when OTHER_MODEL heard nothing ("Thank you." over the tail of a Tamil sentence).
EN_CONF = float(os.environ.get("EN_CONF", "0.8"))
# Arabic is redone on EN_MODEL too: Cohere Transcribe 2 reads Arabic far better than omniasr (public refs, CER/WER 2.9/10.1 against
# 5.5/21.4, 2026-12-09). A chunk goes when omniasr's text is at least AR_MIN Arabic script letters (a chunk that mixes Arabic with Tamil
# or Sinhala stays on omniasr, which reads mixed speech far better: 19% CER on the mixes against Cohere's 67%) and fastText calls it
# Arabic at AR_LID or better (Urdu, Persian, Pashto and the rest written in the same script stay on omniasr). AR_ROUTE=0 turns it off.
AR_ROUTE = os.environ.get("AR_ROUTE", "1") != "0"
AR_MIN = float(os.environ.get("AR_MIN", "0.9"))
AR_LID = float(os.environ.get("AR_LID", "0.8"))
AR_CODES = {"ar", "arz"}   # fastText's Arabic and Egyptian Arabic; Cohere reads both as `ar`
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8099
HOST = os.environ.get("ROUTER_HOST", "127.0.0.1")
import texzel_trl as transliterate  # Malayalam, Telugu and Kannada letters to Tamil letters (the texzel-trl package)
from . import longform, plugins  # the long recording API: /v1/transcribe, /v1/speakers, /v1/jobs/<id>/cancel, /health; the plugin hooks
longform.SELF = f"http://127.0.0.1:{PORT}"
from . import device  # PARAKEET_DEVICE and the per-request device field: parakeet (CPU) or parakeet-gpu
from . import ladder  # out of memory: an upstream reply with no room on the card is a 503 "no room", not a 500
from . import gpuchunks  # Parakeet on the GPU gets at most 30 s per request (its VRAM grows with the length)
from . import align  # WP-O7 word timing: forced alignment of the final text on omniasr CTC frames (ctc_self), optional MMS aligner
EN_MODEL = align.EN_MODEL   # cohere; with PROFILE=cpu-english (optional, processor only) parakeet, the CPU English model

import unicodedata


def latin_share(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(unicodedata.name(c, "").startswith("LATIN") for c in letters) / len(letters)


INDIC = {"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU",
         "KANNADA", "MALAYALAM", "SINHALA"}


# Japanese mixes kana and kanji in every sentence, Korean can carry hanja: one group each way.
EAST_ASIAN = {"CJK", "HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA", "HALFWIDTH", "HANGUL"}


def script_of(c):
    if not (c.isalpha() or unicodedata.category(c).startswith("M")):
        return None
    n = unicodedata.name(c, "?").split()[0]
    return "EAST_ASIAN" if n in EAST_ASIAN else n


# Text language ID on Latin-script output: only English goes to EN_MODEL; French, Malay,
# Tagalog, Swahili... keep omniasr's text (cohere would force them into English-ish words).
TEXT_LID = os.environ.get("TEXT_LID", "")   # path of fastText's lid.176.ftz; empty means the text language ID is off
ftlid = None
if TEXT_LID and os.path.exists(TEXT_LID):
    import fasttext
    fasttext.FastText.eprint = lambda *a: None
    ftlid = fasttext.load_model(TEXT_LID)


def lid_guess(text):
    """(language code, p) from fastText, or ("", 0.0) when it has no guess at all. predict answers [] for text made of
    letters it has never seen in a word ("a b", "ab cd"), and indexing that took the whole request down (a 500 on
    /v1/transcribe: the handler thread died and the connection closed without a reply)."""
    guess = ftlid.f.predict(text.replace("\n", " "), 1, 0.0, "strict")
    if not guess:
        return "", 0.0
    p, label = guess[0]
    return label.replace("__label__", ""), p


def text_lang(text):
    """('en', p) style guess for Latin text; very short text, or text fastText cannot judge, counts as English."""
    if ftlid is None or len(text.split()) < 3:
        return "en", 1.0
    code, p = lid_guess(text)
    return (code, p) if code else ("en", 1.0)


def is_arabic(text):
    """True when omniasr's text of a chunk is Arabic that EN_MODEL should read again (see AR_ROUTE): at least 3 words, at least AR_MIN
    of its letters in Arabic script, and fastText sure it is Arabic. Without fastText nothing goes (the script alone is not enough)."""
    if ftlid is None or len(text.split()) < 3:
        return False
    scripts = [s for s in map(script_of, text) if s]
    if not scripts or sum(s == "ARABIC" for s in scripts) / len(scripts) < AR_MIN:
        return False
    code, p = lid_guess(text)
    return code in AR_CODES and p >= AR_LID


# Sound classes that are not speech, as Texzel's analysis endpoint names them (services/preprocess GROUPS). "tv" is left out on
# purpose: speech from a loudspeaker is speech, and Texzel keeps it and marks it as background.
NON_SPEECH = ("music", "horn", "traffic")
NOISE_P = float(os.environ.get("NOISE_P", "0.6"))


def noise(text, tags=None):
    """True when the audio was judged music or noise, not speech. The judge is the sound tagger (docs/research-audio-pipeline.md,
    WP-14b), whose group scores the caller sends as `sound_tags`: {"speech": p, "music": p, ...}. Which scripts the text mixes says
    nothing about the audio, so a chunk of Tamil with Arabic words, or English with Arabic words, is kept. Without tags (an
    older server, a laptop client) nothing is dropped here."""
    if not tags or not text.strip():
        return False
    loud = max((tags.get(k, 0.0) for k in NON_SPEECH), default=0.0)
    return loud >= NOISE_P and tags.get("speech", 0.0) < 0.5


# ---- omniasr text repairs -------------------------------------------------------------
def _indic(c):
    return script_of(c) in INDIC


def fix_digits(text):
    """omniasr 3B sometimes emits a digit in place of an Indic consonant ("மூப்பன6ர்",
    "4ான்ு"). A digit run is spurious when a vowel sign/virama follows it (no real number
    takes one) or when Indic letters sit directly on both sides. "24ක්", "1,977" survive."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i].isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            before = text[i - 1] if i else ""
            after = text[j] if j < n else ""
            mark_after = bool(after) and unicodedata.category(after) in ("Mn", "Mc")
            sandwiched = bool(before) and bool(after) and _indic(before) and _indic(after)
            if not (mark_after or sandwiched):
                out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# Whole chunks sometimes come out in a neighbouring South Indian script (Tamil speech written
# in Malayalam/Telugu/Kannada letters). The user's scripts come from their language profile (the scripts
# seen in their own past speech): Texzel sends them with each request as `prefer_scripts` ("TAMIL,SINHALA").
# A chunk in a confusable script is mapped onto a preferred one unless the recent chunks show that script is
# really being spoken. The environment variable is only the default for a caller that sends no profile; it
# is empty, so nothing is mapped onto Tamil (or any script) until a profile says so.
PREFER_SCRIPTS = [x for x in os.environ.get("PREFER_SCRIPTS", "").split(",") if x]


def prefer_from(fields):
    """The profile scripts a request carries ("TAMIL,SINHALA"), else the environment default."""
    raw = dict(fields).get("prefer_scripts")
    if raw is None:
        return PREFER_SCRIPTS
    return [x.strip().upper() for x in raw.split(",") if x.strip()]


def tags_from(fields):
    """The sound tags a request carries, {"speech": 0.9, "music": 0.1}, or None."""
    try:
        t = json.loads(dict(fields).get("sound_tags") or "null")
    except ValueError:
        return None
    return {str(k): float(v) for k, v in t.items() if isinstance(v, (int, float))} if isinstance(t, dict) else None


def allowed_from(fields):
    """The scripts of the whole recording a request carries ("SINHALA,TAMIL,ARABIC,LATIN"), or None. Only /v1/transcribe sends
    it, on a second look at the chunks whose text does not fit the recording (see rescue_sets); the chunk route of Texzel never does."""
    raw = dict(fields).get("allowed_scripts")
    return {x.strip().upper() for x in raw.split(",") if x.strip()} if raw else None


# Fields Texzel adds for the router; the models behind it never see them.
OWN_FIELDS = ("word_timestamps", "word_confidence", "prefer_scripts", "sound_tags", "allowed_scripts", "word_timing", "device")
BRAHMIC_BASE = {"TAMIL": 0x0B80, "TELUGU": 0x0C00, "KANNADA": 0x0C80, "MALAYALAM": 0x0D00}
CONFUSABLE = {"TAMIL": {"MALAYALAM", "TELUGU", "KANNADA"}}
CHILLU_TO_TAMIL = {"\u0D7A": "ண்", "\u0D7B": "ன்", "\u0D7C": "ர்", "\u0D7D": "ல்", "\u0D7E": "ள்", "\u0D7F": "க்",
                   "\u0D02": "ம்", "\u0D54": "ம்", "\u0D55": "ய்", "\u0D56": "ழ்"}
_recent = []   # (time, dominant script) of recent omniasr chunks


def dominant(text):
    count = {}
    for c in text:
        sc = script_of(c)
        if sc and sc != "LATIN":
            count[sc] = count.get(sc, 0) + 1
    return max(count, key=count.get) if count else None


def fix_script(text, prefer=None):
    now = time.time()
    _recent[:] = [(t, sc) for t, sc in _recent if now - t < 90][-8:]
    dom = dominant(text)
    present = {script_of(c) for c in text} - {None}
    for pref in (PREFER_SCRIPTS if prefer is None else prefer):
        for src in CONFUSABLE.get(pref, ()):
            if src not in present or sum(sc == src for _, sc in _recent) >= 3:
                continue
            if pref == "TAMIL":   # letter by letter, with the chillus, signs and collapsed stops (texzel_trl)
                text = transliterate.to_tamil(text)
                if dom == src:
                    dom = pref
                continue
            base_from, base_to = BRAHMIC_BASE[src], BRAHMIC_BASE[pref]
            out = []
            for c in text:
                if src == "MALAYALAM" and pref == "TAMIL" and c in CHILLU_TO_TAMIL:
                    out.append(CHILLU_TO_TAMIL[c]); continue
                if script_of(c) == src:
                    m = chr(ord(c) - base_from + base_to)
                    out.append(m if unicodedata.name(m, None) else c)
                else:
                    out.append(c)
            text = "".join(out)
            if dom == src:
                dom = pref
    if dom:
        _recent.append((now, dom))
    return text


def repair(text, prefer=None):
    return fix_digits(fix_script(text, prefer))


# ---- language labels for any language -------------------------------------------------------------
# Per word and per line, from the script and, where a script is shared by several languages, from fastText text
# language ID (176 languages) on the run of words in that script. A label the text model could not settle is
# marked `lang_unsure`. A script with one language (Tamil, Sinhala, Thai ...) needs no model.
SCRIPT_LANG = {
    "TAMIL": "ta", "SINHALA": "si", "TELUGU": "te", "KANNADA": "kn", "MALAYALAM": "ml", "GUJARATI": "gu", "GURMUKHI": "pa",
    "ORIYA": "or", "THAI": "th", "LAO": "lo", "KHMER": "km", "MYANMAR": "my", "TIBETAN": "bo", "GEORGIAN": "ka", "ARMENIAN": "hy",
    "HEBREW": "he", "GREEK": "el", "HANGUL": "ko", "HIRAGANA": "ja", "KATAKANA": "ja", "ETHIOPIC": "am", "THAANA": "dv",
    "DEVANAGARI": "hi", "BENGALI": "bn", "ARABIC": "ar", "CYRILLIC": "ru", "CJK": "zh", "LATIN": "en",
}
# Scripts that several languages share, and the labels the text model may choose between for each.
SHARED = {
    "ARABIC": {"ar", "fa", "ur", "ps", "ckb", "sd", "ug", "azb", "pnb", "arz", "mzn"},
    "CYRILLIC": {"ru", "uk", "bg", "sr", "mk", "be", "kk", "ky", "mn", "tg", "tt", "ba", "cv", "ce", "os", "sah", "lez", "ru"},
    "DEVANAGARI": {"hi", "mr", "ne", "sa", "mai", "bh", "new"},
    "BENGALI": {"bn", "as", "bpy"},
    "LATIN": None,   # any of the 176
    "CJK": {"zh", "ja", "yue", "wuu"},
}
LABEL_MIN_P = float(os.environ.get("LABEL_MIN_P", "0.55"))


def raw_script(c):
    """Script of one character by its Unicode name ("TAMIL", "HANGUL", "CJK"), None for digits, marks and punctuation."""
    if not c.isalpha():
        return None
    return unicodedata.name(c, "?").split()[0]


def word_script(word):
    count = {}
    for c in word:
        sc = raw_script(c)
        if sc:
            count[sc] = count.get(sc, 0) + 1
    return max(count, key=count.get) if count else None


def _run_label(text, script):
    """(language, unsure) for one run of words in `script`."""
    default = SCRIPT_LANG.get(script)
    if default is None:
        return "", True
    if script not in SHARED:
        return default, False
    if script == "CJK":
        return default, True
    if ftlid is None or len(text.split()) < 2:
        return default, True
    code, p = lid_guess(text)
    if not code:
        return default, True
    allowed = SHARED[script]
    if (allowed is None or code in allowed) and p >= LABEL_MIN_P:
        return code, False
    if allowed is None:
        return code, True    # a Latin run the model is not sure of: its best guess, marked
    return default, True


def label_words(words, text=""):
    """Put `lang` and `lang_unsure` on each word of `words` ([{"word", ...}], changed in place) and return (line language,
    line unsure). A word with no letters (a number, a mark) takes the language of the word before it. The line's language
    is the one that spells most of its letters."""
    runs, cur = [], None
    for w in words:
        sc = word_script(w.get("word", ""))
        if sc is None:
            continue
        if cur is not None and cur["script"] == sc:
            cur["items"].append(w)
        else:
            cur = {"script": sc, "items": [w]}
            runs.append(cur)
    if any(r["script"] in ("HIRAGANA", "KATAKANA") for r in runs):   # kana shows the kanji beside it are Japanese
        for r in runs:
            if r["script"] == "CJK":
                r["script"] = "HIRAGANA"
    tally = {}
    unsure_of = {}
    for r in runs:
        lang, unsure = _run_label(" ".join(w["word"] for w in r["items"]), r["script"])
        for w in r["items"]:
            w["lang"], w["lang_unsure"] = lang, unsure
            tally[lang] = tally.get(lang, 0) + len(w["word"])
            unsure_of[lang] = unsure_of.get(lang, False) or unsure
    prev = ""
    prev_unsure = False
    for w in words:
        if "lang" in w:
            prev, prev_unsure = w["lang"], w["lang_unsure"]
        else:
            w["lang"], w["lang_unsure"] = prev, prev_unsure
    if not tally:
        return "", False
    line = max(tally, key=tally.get)
    return line, unsure_of.get(line, False)


def labelled(reply):
    """A JSON reply with language labels on its words, and `language` and `language_unsure` for the line."""
    words = reply.get("words")
    if not words:   # no word records to mark: the line still gets its language
        line, unsure = label_words([{"word": t} for t in (reply.get("text") or "").split()])
    else:
        line, unsure = label_words(words, reply.get("text", ""))
    return {**reply, "language": line, "language_unsure": unsure} if line else reply


def srt_time(ms):
    ms = int(ms); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def to_srt(segments):
    """segments: [{t0, t1 (ms), text}] -> SRT body (empty string when nothing was said)."""
    out, n = [], 0
    for sg in segments:
        t = (sg.get("text") or "").strip()
        if not t:
            continue
        n += 1
        # leading space like whisper.cpp: OpenWhispr joins segment texts with ""
        out.append(f"{n}\n{srt_time(sg.get('t0', 0))} --> {srt_time(sg.get('t1', 0))}\n {t}\n")
    return "\n".join(out)


SENT_END = set(".?!।॥。？！")


def sentence_segments(j):
    """Timed sentence segments from a CrispASR JSON reply. Uses token times when the backend
    gives them (cohere); otherwise splits each segment's text at sentence ends and shares its
    time span out by length (omniasr returns one span per request)."""
    out = []
    for sg in j.get("segments") or []:
        t0, t1 = sg.get("t0", 0), sg.get("t1", 0)
        toks = sg.get("tokens") or []
        if toks:
            cur, start = "", None
            for tk in toks:
                tt = tk.get("text", "")
                if start is None and tt.strip():
                    start = tk.get("t0", t0)
                cur += tt
                if tt.strip() and tt.strip()[-1] in SENT_END:
                    out.append({"t0": start or t0, "t1": tk.get("t1", t1), "text": cur.strip()}); cur, start = "", None
            if cur.strip():
                out.append({"t0": start or t0, "t1": t1, "text": cur.strip()})
            continue
        text = (sg.get("text") or "").strip()
        parts, cur = [], ""
        for c in text:
            cur += c
            if c in SENT_END:
                parts.append(cur.strip()); cur = ""
        if cur.strip():
            parts.append(cur.strip())
        total = sum(len(x) for x in parts) or 1
        pos = t0
        for x in parts:
            end = pos + (t1 - t0) * len(x) / total
            out.append({"t0": int(pos), "t1": int(end), "text": x}); pos = end
    return out


def _estimate(words, t0, t1):
    """[(text, start_ms, end_ms)] for `words` spread over t0..t1 in proportion to their length."""
    total = sum(len(w) for w in words) or 1
    out, pos = [], float(t0)
    for w in words:
        end = pos + (t1 - t0) * len(w) / total
        out.append((w, int(round(pos)), int(round(end))))
        pos = end
    return out


def _token_words(segments):
    """Words from CrispASR tokens: [{"text", "t0", "t1", "p", "timed"}] (ms). A token that starts with a space (or the
    SentencePiece mark) begins a new word. p is the lowest token probability in the word, or None. CrispASR names the
    token probability `confidence` (and only writes it, and `t0` and `t1`, when it has them); `p` is read as a fallback.
    `timed` is false when a token of the word has no times of its own (the omniasr LLM variant), so its times are not real."""
    out, cur = [], None
    for sg in segments:
        cur = None
        for tk in sg.get("tokens") or []:
            tt = tk.get("text", "").replace("▁", " ")
            piece = tt.strip()
            if not piece:
                cur = None   # a bare space ends the word
                continue
            timed = "t0" in tk and "t1" in tk
            t0, t1 = tk.get("t0", sg.get("t0", 0)), tk.get("t1", sg.get("t1", 0))
            p = tk.get("confidence", tk.get("p"))
            if cur is None or tt[0].isspace():
                cur = {"text": "", "t0": t0, "t1": t1, "p": None, "timed": True}
                out.append(cur)
            cur["text"] += piece
            cur["t1"] = t1
            cur["timed"] = cur["timed"] and timed
            if p is not None and p >= 0:
                cur["p"] = p if cur["p"] is None else min(cur["p"], p)
    return out


# ---- CTC words: real times and confidences for omniasr CTC, from the frame logits ---------------------------
# `return_logits=true` on CrispASR's /inference adds `ctc_logits` {n_frames, n_vocab, layout "frame_major", normalization
# "logits" or "log_probs", vocab, data}. The router walks the greedy path the decoder walks (argmax per frame, repeats
# collapsed, blank id 0 dropped): each emitted piece owns the frames of its run, so a word starts at the first frame of
# its first piece and ends after the last frame of its last piece. wav2vec2 frames are 20 ms (320 samples at 16 kHz).
# An engine with patches/crispasr/0001 also answers `logits_format=topk`: the best CTC_TOPK pieces per frame, packed (expand_topk).
CTC_FRAME_MS = int(os.environ.get("CTC_FRAME_MS", "20"))
CTC_SPECIAL = {"<s>", "</s>", "<pad>", "<unk>"}
READ_BLOCK = 1 << 20
DATA_KEY = b'"data":['


def _floats(text):
    """A comma separated run of JSON numbers as float32 (nlohmann writes a non finite value as null)."""
    if b"null" in text:
        text = text.replace(b"null", b"-1e30")
    return np.fromstring(text, dtype=np.float32, sep=",") if text.strip() else np.empty(0, np.float32)


def read_logits(fp, block=READ_BLOCK):
    """The `ctc_logits` object of a CrispASR /inference reply read from the file like `fp` without holding the reply:
    {"n_frames", "n_vocab", "normalization", "vocab", "data": float32 array}, or None when the reply has none (an LLM variant).

    The reply is about 60 MB of JSON for a 12 s chunk (a float per frame and vocabulary entry). The numbers are parsed a block at a
    time into a float32 array (25 MB), never into Python objects (about 1 GB as a list of floats). CrispASR re-serialises the reply
    with sorted keys, so `data` comes first and `n_vocab` after it: everything outside the array is small and is read as ordinary
    JSON, with `data` emptied."""
    buf = b""
    while DATA_KEY not in buf:
        more = fp.read(block)
        if not more:
            try:
                ctc = json.loads(buf).get("ctc_logits")   # no dense logits in this reply: none, or the compact form
            except (ValueError, AttributeError):
                return None
            return expand_topk(ctc) if isinstance(ctc, dict) and ctc.get("format") == "topk" else ctc
        buf += more
    head, tail = buf.split(DATA_KEY, 1)
    parts = []
    while (end := tail.find(b"]")) < 0:
        cut = tail.rfind(b",")
        if cut >= 0:
            parts.append(_floats(tail[:cut]))
            tail = tail[cut + 1:]
        more = fp.read(block)
        if not more:
            raise ValueError("the logits reply ended inside the data array")
        tail += more
    parts.append(_floats(tail[:end]))
    rest = b"".join(iter(lambda: fp.read(block), b""))   # what follows the array: the keys sorted after `data`, the vocabulary
    meta = json.loads(head + b'"data":[]' + tail[end + 1:] + rest)
    ctc = meta.get("ctc_logits") if isinstance(meta, dict) else None
    if isinstance(ctc, dict):
        ctc["data"] = np.concatenate(parts)
    return ctc


def expand_topk(ctc):
    """A compact `ctc_logits` (CrispASR with patches/crispasr/0001, logits_format=topk) as the dense kind the walker reads.

    `data_b64` is base64 of: "CTK1", u32 n_frames, n_vocab, k, stride (bytes per frame), flags, then per frame k int32 piece ids and
    k float32 log probabilities, best first. The grid is log probabilities; a piece that is not listed gets one below the frame's
    k-th, so it can never win, and the blank (id 0) wins a frame in which no allowed piece is listed. ValueError on a bad header."""
    raw = base64.b64decode(ctc["data_b64"])
    magic, T, V, k, stride, _ = struct.unpack_from("<4s5I", raw)
    if magic != b"CTK1" or k < 1 or stride != 8 * k or len(raw) < 24 + T * stride:
        raise ValueError("not a compact logits reply")
    body = np.frombuffer(raw, dtype=np.uint8, count=T * stride, offset=24).reshape(T, stride)
    ids = np.ascontiguousarray(body[:, :4 * k]).view("<i4")
    lps = np.ascontiguousarray(body[:, 4 * k:]).view("<f4")
    grid = np.empty((T, V), dtype=np.float32)
    grid[:] = (lps[:, -1] - 1.0)[:, None]
    np.put_along_axis(grid, ids, lps, axis=1)
    return {"n_frames": T, "n_vocab": V, "normalization": "log_probs", "vocab": ctc.get("vocab") or [], "data": grid.reshape(-1)}


_vocab_scripts = {}


def piece_scripts(vocab):
    """The script of each vocabulary piece (None for blank, specials, digits and punctuation, which every script may use).
    A piece takes the script most of its letters have. Cached: the vocabulary is the model's, the same for every chunk."""
    key = (len(vocab), vocab[1] if len(vocab) > 1 else "", vocab[-1] if vocab else "")
    got = _vocab_scripts.get(key)
    if got is None:
        got = []
        for piece in vocab:
            count = {}
            for c in piece:
                sc = script_of(c)   # letters and the vowel signs and viramas that ride on them: a piece of marks is in the script too
                if sc:
                    count[sc] = count.get(sc, 0) + 1
            got.append(max(count, key=count.get) if count and piece not in CTC_SPECIAL else None)
        _vocab_scripts[key] = got
    return got


def banned_pieces(vocab, allowed):
    """Boolean per piece: True where the piece is written in a script that is not in `allowed`."""
    return np.array([sc is not None and sc not in allowed for sc in piece_scripts(vocab)], dtype=bool)


def mark_map(c, pref):
    """The sign of script `pref` that sits where the combining mark `c` of a confusable script sits in the Brahmic block
    (virama, vowel signs), or None. Only signs: a letter of another script is never turned into one of `pref`, and signs the
    target does not have (the Malayalam anusvara and vocalic r) stay unmapped."""
    src = script_of(c)
    if unicodedata.category(c)[0] != "M" or src not in CONFUSABLE.get(pref, ()):
        return None
    off = ord(c) - BRAHMIC_BASE[src]
    if not (0x3E <= off <= 0x4D or off == 0x57):
        return None
    m = chr(BRAHMIC_BASE[pref] + off)
    return m if unicodedata.name(m, None) and unicodedata.category(m)[0] == "M" else None


def mark_pieces(vocab, allowed):
    """{piece index: the allowed script's sign} for the pieces that are only combining marks of a script that resembles an
    allowed one and is not allowed itself. Constrained to the allowed script, omniasr's frames for the pulli and the vowel
    signs have their mass on these pieces (the Malayalam ones for Tamil speech); the allowed script's own sign pieces are a
    far second, lose to blank and the signs are lost (found 2026-11-30, mix_c000). The pieces are let through and written as
    the allowed script's sign."""
    prefs = [p for p in allowed if p in CONFUSABLE]
    out = {}
    if not prefs:
        return out
    for i, (piece, sc) in enumerate(zip(vocab, piece_scripts(vocab))):
        if sc is None or sc in allowed or not piece:
            continue
        for pref in prefs:
            mapped = [mark_map(c, pref) for c in piece]
            if sc in CONFUSABLE[pref] and all(mapped):
                out[i] = "".join(mapped)
                break
    return out


def allowed_mask(vocab, allowed):
    """(banned, remap): banned is banned_pieces(vocab, allowed) with the mark pieces of mark_pieces let through, remap their text."""
    banned, remap = banned_pieces(vocab, allowed), mark_pieces(vocab, allowed)
    for i in remap:
        banned[i] = False
    return banned, remap


def ctc_words(ctc, offset_ms=0, allowed=None):
    """Words of a greedy CTC path as [{"text", "t0", "t1", "p", "timed": True}] (ms), or [] when `ctc` is unusable.
    A piece with the SentencePiece mark starts a word. A word's p is the lowest of its pieces' peaks, where a piece's
    peak is the highest softmax probability of its winning symbol over the frames it holds.
    With `allowed` (a set of script names, "LATIN" among them when Latin letters are fine) the path may only use pieces
    written in those scripts, so speech that the model wrote in the wrong script is read again in the right one."""
    try:
        V, T, data, vocab = int(ctc["n_vocab"]), int(ctc["n_frames"]), ctc["data"], ctc.get("vocab") or []
    except (TypeError, KeyError, ValueError):
        return []
    if V <= 0 or T <= 0 or len(data) < V * T or len(vocab) < V:
        return []
    grid = np.asarray(data, dtype=np.float32)[:V * T].reshape(T, V)
    remap = {}
    if allowed is not None:
        grid = grid.copy()
        banned, remap = allowed_mask(vocab[:V], allowed)
        grid[:, banned] = -1e30
    log_probs = ctc.get("normalization") == "log_probs"
    best_of = grid.argmax(axis=1)   # the first maximum, as the decoder takes it
    runs = []   # [symbol, first frame, last frame, peak p] for each run of the same winning symbol that is not blank
    prev = -1
    for t in range(T):
        best = int(best_of[t])
        if best != 0:
            top = float(grid[t, best])
            p = math.exp(top) if log_probs else 1.0 / float(np.exp(grid[t].astype(np.float64) - top).sum())
            if best == prev:
                runs[-1][2] = t
                runs[-1][3] = max(runs[-1][3], p)
            else:
                runs.append([best, t, t, p])
        prev = best
    out, cur, boundary = [], None, True
    for sym, first, last, p in runs:
        piece = remap.get(sym, vocab[sym])
        if piece in CTC_SPECIAL:
            continue
        if piece[:1] in ("▁", " "):   # the SentencePiece mark, or the plain space piece the omniasr vocabulary has (found WP-A2c)
            boundary, piece = True, piece.lstrip("▁ ")
        if not piece:
            continue   # a bare mark: the next piece starts a word
        t0, t1 = offset_ms + first * CTC_FRAME_MS, offset_ms + (last + 1) * CTC_FRAME_MS
        if boundary or cur is None:
            cur = {"text": "", "t0": t0, "t1": t1, "p": p, "timed": True}
            out.append(cur)
            boundary = False
        cur["text"] += piece
        cur["t1"] = t1
        cur["p"] = min(cur["p"], p)
    return out


def script_score(ctc, allowed):
    """How well the model's frames fit a path that may only use pieces in `allowed` scripts: the sum over frames of the best
    log probability among the allowed pieces (blank always allowed). Comparable between sets of scripts for the same audio."""
    V, T, vocab = int(ctc["n_vocab"]), int(ctc["n_frames"]), ctc.get("vocab") or []
    grid = np.asarray(ctc["data"], dtype=np.float32)[:V * T].reshape(T, V).astype(np.float64)
    if ctc.get("normalization") != "log_probs":
        top = grid.max(axis=1, keepdims=True)
        grid = grid - (top + np.log(np.exp(grid - top).sum(axis=1, keepdims=True)))
    grid[:, allowed_mask(vocab[:V], allowed)[0]] = -np.inf
    return float(grid.max(axis=1).sum())


def script_counts(text):
    """Letters of `text` per script ({"TAMIL": 12, "LATIN": 5}); digits, marks of no letter and punctuation do not count."""
    count = {}
    for c in text:
        if c.isalpha():
            sc = script_of(c)
            if sc:
                count[sc] = count.get(sc, 0) + 1
    return count


MINORITY_MAX = float(os.environ.get("MINORITY_MAX", "0.45"))
SHORT_GARBAGE = int(os.environ.get("SHORT_GARBAGE", "3"))   # words: a text this short that reads as nothing in the recording's scripts is dropped
LATIN_KEEP = float(os.environ.get("LATIN_KEEP", "0.3"))   # share of Latin letters from which a chunk read again may still write Latin


def rescue_sets(text, allowed):
    """The script sets to read a chunk's audio again with, or [] when its text needs no second look.

    `allowed` is the scripts the whole recording is written in (the caller counted them over every chunk). A chunk needs a
    second look when it has letters in a non Latin script that is not one of them (omniasr wrote Sinhala as Devanagari), or when
    two non Latin scripts share it and one is a small part (Tamil with a run of Arabic and Sinhala letters in the middle:
    noise or a mumbled word the model wrote in a random script). Latin letters always stay allowed. A chunk in one of the
    recording's scripts, or one with a real second language (more than MINORITY_MAX of its letters), is left alone."""
    main = {s for s in allowed if s != "LATIN"}
    count = {s: n for s, n in script_counts(text).items() if s != "LATIN"}
    if not count or not main:
        return []
    outside = sum(n for s, n in count.items() if s not in main)
    inside = {s: n for s, n in count.items() if s in main}
    if outside:
        if inside:   # the chunk's own script when it is one of the recording's
            return [{max(inside, key=inside.get), "LATIN"}]
        # else the recording's scripts, and the audio picks. A model that writes speech in Devanagari heard something that
        # sounds like Indic speech, so Sinhala and Tamil are the candidates and Arabic is not (and the other way round)
        # Latin letters stay allowed only when the text has a real share of them: speech that came out in Devanagari is not
        # English, and a path that may write Latin writes it as "nuba gali vare mey" instead of in the script of the language.
        wrong = max(count, key=count.get)
        kin = {s for s in main if (s in INDIC) == (wrong in INDIC)}
        latin = {"LATIN"} if script_counts(text).get("LATIN", 0) >= LATIN_KEEP * sum(script_counts(text).values()) else set()
        return [{s} | latin for s in sorted(kin or main)]
    if len(count) >= 2:
        dom = max(count, key=count.get)
        if sum(n for s, n in count.items() if s != dom) <= MINORITY_MAX * sum(count.values()):
            return [{dom, "LATIN"}]
    return []


def rescued_words(ctc, sets, offset_ms=0):
    """(best set, words): the words of the best of the script sets `sets` for these frames (see script_score), or (None, [])
    when there are none."""
    if not sets or not ctc:
        return None, []
    try:
        best = sets[0] if len(sets) == 1 else max(sets, key=lambda s: script_score(ctc, s))
    except (TypeError, KeyError, ValueError):
        return None, []
    # a word of only invisible characters (a joiner, a mark with nothing to ride on) is nothing heard
    return best, [w for w in ctc_words(ctc, offset_ms, best) if any(unicodedata.category(c)[0] in "LMNPS" for c in w["text"])]


def words_for(segments, text, ctc=None, allowed=None):
    """Timed words for one chunk's repaired text: [{"word", "start", "end" (s), "p", "est"}]. `allowed` limits the CTC path to
    those scripts, for text that was read again that way (see rescued_words).

    Real times come from, in order: the CTC frame path (`ctc`, omniasr CTC asked with return_logits), then the tokens
    CrispASR returns (cohere: a probability per token and times from its cross attention alignment; the omniasr LLM
    variant: probabilities but no times, so those words keep p and are estimated). When the repair changed how many words
    there are, or nothing was heard, the words of `text` are spread over the segments' span by length and flagged est.
    Nothing to time (no segments) gives [] and the caller leaves the words out, so the server estimates from the chunk's length."""
    words = text.split()
    if not words:
        return []
    segments = [sg for sg in segments or [] if isinstance(sg, dict)]
    offset = min((sg.get("t0", 0) for sg in segments), default=0)

    def real(heard):
        return [{"word": w, "start": round(h["t0"] / 1000, 3), "end": round(h["t1"] / 1000, 3),
                 "p": None if h["p"] is None else round(float(h["p"]), 3), "est": False}
                for w, h in zip(words, heard)]

    heard = ctc_words(ctc, offset, allowed) if ctc else []
    if heard and len(heard) == len(words):
        return real(heard)
    heard = _token_words(segments)
    spans = [(sg.get("t0", 0), sg.get("t1", 0)) for sg in segments if sg.get("t1", 0) > sg.get("t0", 0)]
    if heard and len(heard) == len(words) and all(h["timed"] for h in heard):
        return real(heard)
    if not spans:
        return []
    t0, t1 = min(s[0] for s in spans), max(s[1] for s in spans)
    ps = [h["p"] for h in heard] if heard and len(heard) == len(words) else [None] * len(words)
    return [{"word": w, "start": round(a / 1000, 3), "end": round(b / 1000, 3),
             "p": None if p is None else round(float(p), 3), "est": True}
            for (w, a, b), p in zip(_estimate(words, t0, t1), ps)]


def segments_offset(raw):
    """Where the first CTC frame is in the chunk: the earliest segment start (ms) of a CrispASR /inference reply, 0 when unknown."""
    try:
        return min((sg.get("t0", 0) for sg in json.loads(raw).get("segments") or [] if isinstance(sg, dict)), default=0)
    except (ValueError, AttributeError, TypeError):
        return 0


def timed_words(words, text, mode, ctc, raw, file, lang=""):
    """WP-O7: `words` (words_for) with the times of `mode` and a `timing_source` on each (see align.retime). `ctc` are omniasr's
    CTC frames for this audio and `raw` the omniasr reply they belong to (for the frame offset). A chunk whose words_for gave
    none (no segments) is still timed when the frames can be aligned. Raises align.Unavailable for mms with no aligner."""
    if mode == "off" or not text.strip():
        return align.retime(words, "off")
    if not words:
        words = [{"word": w, "start": 0.0, "end": 0.0, "p": None, "est": True} for w in text.split()]
        timed = align.retime(words, mode, ctc, segments_offset(raw) if raw else 0, file[3] if file else b"", lang)
        return timed if any(w["timing_source"] != "own" for w in timed) else []
    return align.retime(words, mode, ctc, segments_offset(raw) if raw else 0, file[3] if file else b"", lang)


def add_words(data):
    """An upstream JSON reply with words added from its segments (the EN_MODEL path, whose text is not repaired).
    Anything that is not a JSON object, or has words already, comes back unchanged."""
    try:
        j = json.loads(data)
    except ValueError:
        return data
    if not isinstance(j, dict) or j.get("words"):
        return data
    words = words_for(j.get("segments"), (j.get("text") or "").strip())
    if not words:
        return data
    return json.dumps(labelled({**j, "words": words}), ensure_ascii=False).encode()


def engine_language(model, lang="en"):
    """Request fields that spare the engine its own language guess. CrispASR runs a Whisper tiny LID per request when no language
    is set (it logs "language-ID model ggml-tiny.bin is not cached" and defaults to en). The router already knows: only English
    goes to EN_MODEL (cohere), so it is told `language=en`; omniasr CTC reads any language and ignores the field (v0.8.54: only the
    LLM variant reads params.language, and the pcs punctuation model takes the text alone), so its LID is switched off. Any
    other model (Parakeet on the CPU, a smaller omniASR) is left as it was. An Arabic chunk (is_arabic) goes to EN_MODEL with `ar`."""
    if model == OTHER_MODEL:
        return [("lid_backend", "off")]
    if model == EN_MODEL and not align.CPU_ENGLISH:
        return [("language", "ar" if lang in AR_CODES else "en")]
    return []


def open_inference(fields, file, model, extra=(), lang="en"):
    """POST the chunk to `model`'s native /inference (segments, tokens with `confidence`, optional `ctc_logits`); the open reply."""
    f = [(k, v) for k, v in fields if k not in ("model", "language", "response_format")]
    f.append(("response_format", "json"))
    f.extend(engine_language(model, lang))
    f.extend(extra)
    ct, body = build_multipart(f, file)
    req = urllib.request.Request(f"{SWAP}/upstream/{model}/inference", data=body, method="POST",
                                 headers={"Content-Type": ct})
    try:
        return urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        ladder.check(e.code, e.read(), model, device.nvidia_free_mb)   # no room on the card: NoRoom, answered as a 503
        raise


def inference(fields, file, model, extra=(), lang="en"):
    """open_inference, read whole (the reply has no logits, so it is small); raw bytes. A long request for the GPU Parakeet goes in
    pieces of PARAKEET_GPU_CHUNK_S (gpuchunks.py): its VRAM grows with the length of one request."""
    pieces = gpuchunks.split(file, model == device.GPU_MODEL)
    if len(pieces) == 1:
        with open_inference(fields, file, model, extra, lang) as r:
            return r.read()
    replies = []
    for piece, _ in pieces:
        with open_inference(fields, piece, model, extra, lang) as r:
            replies.append(json.loads(r.read()))
    total = gpuchunks.duration(pieces)
    log(f"{model}: {len(pieces)} pieces of at most {gpuchunks.GPU_CHUNK_S:g} s for {total:.0f} s of audio")
    return json.dumps(gpuchunks.merge_inference(replies, [o for _, o in pieces], total), ensure_ascii=False).encode()


def en_pick(asked=None):
    """(model, reason) of the English model for one request. Only PROFILE=cpu-english reaches Parakeet, and only then does the
    device choice apply (device.py): `parakeet` on the CPU or `parakeet-gpu`. Any other English model is taken as it is."""
    if align.CPU_ENGLISH and EN_MODEL == device.CPU_MODEL:
        return device.pick(asked)
    return EN_MODEL, ""


def is_en(model):
    return model == EN_MODEL or (align.CPU_ENGLISH and model == device.GPU_MODEL)


def en_call(model, call):
    """call(model), and when the GPU Parakeet fails (out of memory, no CUDA provider, model missing, no answer) the same call on the
    CPU Parakeet, with a log line, so the job is not lost. Returns (result, model that answered)."""
    try:
        return call(model), model
    except Exception as e:
        if not (align.CPU_ENGLISH and model == device.GPU_MODEL):
            raise
        device.note_failure()
        log(f"{model} failed ({type(e).__name__}: {e}), falling back to {device.CPU_MODEL} on the CPU")
        return call(device.CPU_MODEL), device.CPU_MODEL


def routed(lang, target):
    """Reply headers: the language, the model that answered and, for Parakeet, `X-Device` (gpu or cpu), the device that
    really ran it. After a fallback `target` is already the CPU model (en_call returns the model that answered)."""
    h = {"X-Detected-Language": lang, "X-Routed-Model": target}
    if align.CPU_ENGLISH and is_en(target):
        h["X-Device"] = "gpu" if target == device.GPU_MODEL else "cpu"
    return h


def no_room(exc):
    """(status, body) of a request that found no room on the card: 503, the caller climbs its ladder or keeps the recording."""
    status, out = ladder.no_room_reply(exc)
    return status, json.dumps(out).encode()


def probe(fields, file, model=OTHER_MODEL, lang="en"):
    """Transcribe with `model` (OTHER_MODEL by default) as JSON; returns (text, raw_json_bytes)."""
    raw = inference(fields, file, model, lang=lang)
    return (json.loads(raw).get("text") or "").strip(), raw


PROBE_RETRY_WAIT_S = float(os.environ.get("PROBE_RETRY_WAIT_S", "2"))


def probe_again(fields, file, sleep=time.sleep):
    """probe, and one more try after a short wait when it failed for a reason that is not a full card (a dropped connection, a model
    that was being replaced). A full card (NoRoom) is not retried here: the caller's ladder owns that, with its own waits."""
    try:
        return probe(fields, file)
    except ladder.NoRoom:
        raise
    except Exception as e:
        log(f"probe {OTHER_MODEL} failed ({type(e).__name__}: {str(e)[:100]}), once more in {PROBE_RETRY_WAIT_S:g} s")
        sleep(PROBE_RETRY_WAIT_S)
        return probe(fields, file)


CTC_TOPK = int(os.environ.get("CTC_TOPK", "64"))   # pieces per frame asked of an engine that has the compact form; 0 never asks
TOPK_RECHECK = 60.0   # seconds an answer of the engine probe is kept (an engine swap or a rollback changes it)
_topk_probe = [0.0, False]   # [when the engine was last asked, whether it lists logits_topk]


def engine_has_topk():
    """Whether OTHER_MODEL's CrispASR is the patched build (patches/crispasr/0001): its /health lists "features": ["logits_topk"].
    The stock engine's /health has no features, so it, an unreachable engine and CTC_TOPK=0 all give False (an unreachable one is
    not remembered). Asked at most once a minute: the model is loaded, the call that needs this has just decoded with it."""
    if CTC_TOPK <= 0:
        return False
    if time.time() - _topk_probe[0] > TOPK_RECHECK:
        try:
            with urllib.request.urlopen(f"{SWAP}/upstream/{OTHER_MODEL}/health", timeout=10) as r:
                feats = json.loads(r.read()).get("features") or []
            _topk_probe[:] = [time.time(), "logits_topk" in feats]
        except Exception:
            return False
    return _topk_probe[1]


def ctc_logits(fields, file):
    """The CTC frame logits of OTHER_MODEL for this chunk, or None (an LLM variant has none, a failed call is only logged).
    A second request, so chunks that go to EN_MODEL never pay for the logits (about 50 frames a second times the vocabulary:
    60 MB of JSON for 12 s), and one the caller asks for only with word_confidence=1. The reply is parsed as it arrives (read_logits).
    An engine with the compact form (engine_has_topk) is asked for the CTC_TOPK best pieces per frame, about 0.4 MB; the stock engine
    sends every logit. The reply says which it is, so a reply in the other form than asked for is read all the same."""
    extra = [("return_logits", "true")]
    if engine_has_topk():
        extra += [("logits_format", "topk"), ("logits_k", str(CTC_TOPK))]
    try:
        with open_inference(fields, file, OTHER_MODEL, extra) as r:
            return read_logits(r)
    except Exception as e:
        log(f"ctc logits of {OTHER_MODEL} failed: {e}")
        return None


def mean_confidence(raw):
    """The mean token confidence of a CrispASR /inference reply (cohere writes one per token), or None when it has none."""
    try:
        toks = [tk.get("confidence", tk.get("p")) for sg in json.loads(raw).get("segments") or [] for tk in sg.get("tokens") or []]
    except (ValueError, AttributeError, TypeError):
        return None
    toks = [t for t in toks if isinstance(t, (int, float)) and t >= 0]
    return sum(toks) / len(toks) if toks else None


def confident_english(raw):
    """False when EN_MODEL's own tokens say it is guessing (mean confidence under EN_CONF). Cohere is sure of real English
    (0.91 to 1.0 on FLEURS) and unsure when it is made to read Sinhala or Tamil as English (0.56 for "I'm going to tell you,
    I'm going to go to the woman." said over a Sinhala sentence). A reply with no confidences is trusted, as before."""
    conf = mean_confidence(raw)
    return conf is None or conf >= EN_CONF


def second_opinion_is_english(fields, file, tl, tp):
    """True when EN_MODEL's transcript of an unsure non-English chunk reads as English and EN_MODEL is sure of it."""
    try:
        etext, eraw = probe(fields, file, EN_MODEL)
    except Exception as e:
        log(f"second opinion {EN_MODEL} failed: {e}")
        return False
    el, ep = text_lang(etext) if etext else ("", 0.0)
    ok = el == "en" and ep >= EN_ACCEPT and len(etext.split()) >= 3 and confident_english(eraw)
    log(f"unsure {tl}:{tp:.2f}, {EN_MODEL} says {el}:{ep:.2f} conf={mean_confidence(eraw)} -> {'take ' + EN_MODEL if ok else 'keep ' + OTHER_MODEL}")
    return ok


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def route_line(headers, path, lang, text, model, latin, lid):
    """One log line per routing decision: which language the router saw and which model it chose. `lang` is the router's own
    word for it (en, other, or a fastText code for Latin text); "other" is named from the script of `text`. `latin` is the
    Latin share of omniasr's first text and `lid` the fastText score when fastText judged it (- when it did not). A long job
    (longform.hear) adds its job id and the place of the chunk in X-Router-Job and X-Router-Chunk ("3 12.0-24.5")."""
    job, place = (headers.get("X-Router-Job") or "").strip(), (headers.get("X-Router-Chunk") or "").strip()
    named = "-" if model == "dropped" else longform.chunk_language(lang, text)
    where = (f" job={job}" if job else "") + (f" chunk={place}s" if place else "")
    log(f"route{where} {path} lang={named} latin={latin:.2f} lid={'-' if lid is None else format(lid, '.2f')} model={model}")


def parse_multipart(ctype, body):
    msg = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    fields, file = [], None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        fname = part.get_filename()
        data = part.get_payload(decode=True) or b""
        if fname is not None:
            file = (name, fname, part.get_content_type(), data)
        else:
            fields.append((name, data.decode("utf-8", "replace")))
    return fields, file


def build_multipart(fields, file):
    b = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields:
        out.write(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    name, fname, ctype, data = file
    out.write(f"--{b}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\nContent-Type: {ctype}\r\n\r\n".encode())
    out.write(data + f"\r\n--{b}--\r\n".encode())
    return f"multipart/form-data; boundary={b}", out.getvalue()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    replied = False

    def send(self, code, body, ctype="application/json", extra=None):
        self.replied = True
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not longform.serve(self, "GET", self.path.split("?")[0].rstrip("/")):
            self.send(200, b'{"status":"ok"}')

    def do_DELETE(self):   # DELETE /v1/lease/<id>: end a GPU lease
        if not longform.serve(self, "DELETE", self.path.split("?")[0].rstrip("/")):
            self.send(404, b'{"error":"not found"}')

    def do_POST(self):
        """Whatever goes wrong inside a request is answered with a 500 and logged. An exception that leaves this method
        kills the handler thread and closes the socket with no reply, which the caller sees as RemoteDisconnected."""
        try:
            if self.path.split("?")[0].rstrip("/") in ("/v1/audio/transcriptions", "/inference"):
                with longform.chunk_in_flight():   # counted for GET /idle
                    self.handle_post()
            else:
                self.handle_post()
        except Exception as e:
            log(f"{self.path} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            if not self.replied:
                self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())

    def handle_post(self):
        path = self.path.split("?")[0].rstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        ctype = self.headers.get("Content-Type", "")
        if longform.serve(self, "POST", path, ctype, body):   # /v1/transcribe, /v1/speakers, /v1/jobs/<id>/cancel
            return
        if path not in ("/v1/audio/transcriptions", "/inference"):
            return self.send(404, b'{"error":"not found"}')
        blocked = plugins.job_guard(path)   # a plugin may refuse the job (the box stack refuses while a voice lease is open)
        if blocked:
            return self.send(blocked[0], json.dumps(blocked[1]).encode())
        t0 = time.time()
        heard = self.headers   # X-Router-Job and X-Router-Chunk: only for the route log line
        try:
            fields, file = parse_multipart(ctype, body)
            # Texzel asks for word times with word_timestamps=1 and sends the owner's scripts (prefer_scripts) and the
            # sound tags of the audio (sound_tags); the upstream models never see these fields
            want_words = dict(fields).get("word_timestamps") == "1" and path == "/v1/audio/transcriptions"
            # word_confidence=1 also pays for the CTC logits (a second call, 60 MB of JSON per 12 s): Texzel sends it only
            # while its unsure word suggestions are on. Without it omniasr words are estimated, as before WP-A2.
            want_conf = want_words and dict(fields).get("word_confidence") == "1"
            # word_timing (WP-O7): ctc_self (default), mms (optional, off unless MMS_ALIGN=1 and the model is there) or off
            mode = align.mode_from(fields) if want_words else "off"
            prefer, tags, allowed = prefer_from(fields), tags_from(fields), allowed_from(fields)
            asked_device = device.requested(fields)   # device=auto|cpu|gpu: where Parakeet runs (wins over PARAKEET_DEVICE)
            fields = [(k, v) for k, v in fields if k not in OWN_FIELDS]
            if not file:
                return self.send(400, b'{"error":"missing file"}')
        except (align.BadMode, device.BadDevice) as e:
            return self.send(400, json.dumps({"error": str(e)}).encode())
        except align.Unavailable as e:
            return self.send(503, json.dumps({"error": str(e)}).encode())
        except Exception as e:
            log(f"bad request: {e}")
            return self.send(400, json.dumps({"error": f"cannot read audio: {e}"}).encode())
        try:
            text, raw = probe_again(fields, file)
        except ladder.NoRoom as e:   # the card is full: say so (503), so the caller climbs its ladder; never a silent empty text
            log(f"probe {OTHER_MODEL}: {e}")
            return self.send(*no_room(e))
        except Exception as e:
            # Found on the box 2026-11-28 (W5, one clip in 100): the first read failed with HTTP 500, this handler took it for "the
            # probe heard nothing", sent the Tamil chunk to the English model, which wrote nothing, and the job answered 200 with an
            # empty text. A read that FAILED is not a read that heard nothing: answer an error the caller can act on.
            log(f"probe {OTHER_MODEL} failed: {type(e).__name__}: {e}")
            return self.send(502, json.dumps({"error": f"{OTHER_MODEL} could not read this audio ({type(e).__name__}: {str(e)[:120]})",
                                              "code": "asr_failed", "retry_after_s": 30}).encode())
        if noise(text, tags):  # the sound tagger says music or noise, not speech (mixed languages are kept)
            log(f"{path} dropped output of audio tagged {tags} {text[:40]!r}")
            route_line(heard, path, "other", text, "dropped", latin_share(text), None)
            if dict(fields).get("response_format") == "srt":
                return self.send(200, b"", "application/x-subrip", {"X-Routed-Model": "dropped"})
            return self.send(200, b'{"text": ""}', "application/json", {"X-Routed-Model": "dropped"})
        prob = latin_share(text)
        # empty probe -> let EN_MODEL try (quiet English); Latin text -> EN_MODEL; else keep
        lang = "en" if (not text or prob >= LATIN_MIN) else "other"
        tl, tp = "", None   # fastText's guess and score, when it judged the text
        romanized = False   # Latin letters for speech in another language (omniasr writes Sinhala as "Boruwatulin mulu lowoma.")
        if lang == "en" and text:
            tl, tp = text_lang(text)
            if tl != "en":
                lang = tl
                if tp < UNSURE_MAX:
                    if second_opinion_is_english(fields, file, tl, tp):
                        lang = "en"
                    else:
                        romanized = True
        target = OTHER_MODEL
        if lang == "en":
            target, why = en_pick(asked_device)
            if target != EN_MODEL or why:
                log(f"{path} English on {target} ({why})")
        elif AR_ROUTE and not align.CPU_ENGLISH and text and (not allowed or "ARABIC" in allowed) and is_arabic(text):
            # a recording whose languages leave Arabic out (`languages=en,ta,si`): the chunk is read again in its scripts below
            lang, target = "ar", EN_MODEL
        want =dict(fields).get("response_format", "json")
        if target == OTHER_MODEL and raw is not None and want == "srt":
            j = json.loads(raw)
            j["segments"] = [{**sg, "text": repair(sg.get("text", ""), prefer)} for sg in (j.get("segments") or [])]
            segs = sentence_segments(j)
            log(f"{path} script latin={prob:.2f} -> {target} (probe reused, srt) total={time.time()-t0:.2f}s")
            route_line(heard, path, lang, text, target, prob, tp)
            return self.send(200, to_srt(segs).encode(), "application/x-subrip",
                             routed(lang, target))
        if target == OTHER_MODEL and raw is not None and want == "json":
            fixed = repair(text, prefer)
            rctc, rscripts = None, None
            if allowed and fixed.strip():
                # the caller knows which scripts the whole recording is in: a chunk that does not fit is read again by the
                # frames, with a path that may only use those scripts (second look, see rescue_sets)
                # romanized speech (Latin letters for Sinhala or Tamil) is read in the recording's Indic scripts when it has any:
                # the Arabic and Latin chunks of a recording come out right on the first pass
                main = allowed - {"LATIN"}
                sets = rescue_sets(fixed, allowed) or ([{s} for s in sorted((main & INDIC) or main)] if romanized else [])
                if sets:
                    offset = min((sg.get("t0", 0) for sg in json.loads(raw).get("segments") or [] if isinstance(sg, dict)), default=0)
                    rctc = ctc_logits(fields, file)
                    rscripts, again = rescued_words(rctc, sets, offset)
                    if again:
                        log(f"{path} read again as {sorted(rscripts)}: {fixed[:40]!r} -> {' '.join(w['text'] for w in again)[:40]!r}")
                        fixed = " ".join(w["text"] for w in again)
                    elif rctc is not None and len(fixed.split()) <= SHORT_GARBAGE:
                        # nothing is heard in the recording's scripts and the text is a word or two: a breath or a tail that
                        # the model wrote in a random script. A longer text is kept, it may be speech
                        log(f"{path} nothing heard in {sorted(set().union(*sets))}: dropped {fixed[:40]!r}")
                        fixed, rctc, rscripts = "", None, None
                    else:
                        rctc, rscripts = None, None
            if fixed != text or path != "/inference":
                j = json.loads(raw)
                j["text"] = fixed
                heard_segments = j.get("segments") or []   # with tokens, before they are dropped below
                # omniasr CTC gives one span and no tokens: its words get real times from the frame logits
                # the frames also time the words (WP-O7 ctc_self), so word_timestamps=1 asks for them too, not only word_confidence
                ctc = rctc or (ctc_logits(fields, file) if (want_conf or mode == "ctc_self") and fixed.strip()
                               and not any(sg.get("tokens") for sg in heard_segments) else None)
                if j.get("segments"):
                    j["segments"] = [{**j["segments"][0], "text": fixed}] if len(j["segments"]) == 1 else \
                        [{**sg, "text": repair(sg.get("text", ""), prefer)} for sg in j["segments"]]
                    for sg in j["segments"]:
                        sg.pop("tokens", None)
                reply = {"text": fixed}
                if want_words:
                    try:
                        words = timed_words(words_for(heard_segments, fixed, ctc, rscripts), fixed, mode, ctc, raw, file,
                                            "en" if lang == "en" else "")
                    except align.Unavailable as e:
                        return self.send(503, json.dumps({"error": str(e)}).encode())
                    reply = labelled({**reply, "words": words})
                raw = json.dumps(j, ensure_ascii=False).encode() if path == "/inference" else \
                    json.dumps(reply, ensure_ascii=False).encode()
            log(f"{path} script latin={prob:.2f} -> {target} (probe reused) total={time.time()-t0:.2f}s")
            route_line(heard, path, lang, fixed, target, prob, tp)
            return self.send(200, raw, "application/json", routed(lang, target))
        if want_words and is_en(target) and lang in ("en", "ar") and want == "json":
            # The OpenAI route answers {"text"} only, with no segments or tokens. EN_MODEL's own /inference gives its tokens
            # with a probability each and times from its cross attention alignment (CrispASR v0.8.54), so the words come
            # from there, with no second model and no alignment pass.
            try:
                (etext, eraw), target = en_call(target, lambda m: probe(fields, file, m, lang))
                if not text and etext and not confident_english(eraw):
                    # OTHER_MODEL heard nothing and EN_MODEL is guessing: the "Thank you." it writes over a breath or a tail
                    log(f"{path} {EN_MODEL} guessed {etext[:40]!r} over silence (conf={mean_confidence(eraw):.2f}), dropped")
                    route_line(heard, path, lang, "", "dropped", prob, tp)
                    return self.send(200, b'{"text": ""}', "application/json", {"X-Detected-Language": lang, "X-Routed-Model": "dropped"})
                words = words_for(json.loads(eraw).get("segments"), etext)
                if mode == "ctc_self" and etext.strip() and not align.CPU_ENGLISH:
                    # WP-O7: cohere's own times are late (190 ms median). omniasr is in the ASR stage with cohere, so its CTC frames
                    # for the same audio cost one more call to a loaded model, and the final text is aligned on them
                    ectc = ctc_logits(fields, file)
                else:
                    ectc = None
                try:
                    words = timed_words(words, etext, mode, ectc, raw, file, lang)
                except align.Unavailable as e:
                    return self.send(503, json.dumps({"error": str(e)}).encode())
                if align.CPU_ENGLISH and mode == "ctc_self":
                    # PROFILE=cpu-english: Parakeet's own word times are the default (no frames), tagged "parakeet"
                    align.tag_own(words, "parakeet")
                reply = labelled({"text": etext, "words": words})
                log(f"{path} lang={lang} p={prob:.2f} -> {target} (words from tokens, timing {mode}) total={time.time()-t0:.2f}s")
                route_line(heard, path, lang, etext, target, prob, tp)
                return self.send(200, json.dumps(reply, ensure_ascii=False).encode(), "application/json",
                                 routed(lang, target))
            except Exception as e:
                log(f"{EN_MODEL} words from tokens failed, using the OpenAI route: {e}")
        t_lid = time.time() - t0
        # model field -> target; drop a language hint that disagrees with detection
        fields = [(k, v) for k, v in fields if k not in ("model", "language")]
        if want_words and align.CPU_ENGLISH and is_en(target):
            fields.append(("word_timestamps", "1"))   # the OpenAI route of Parakeet answers its own words
        want_srt = path == "/inference" and dict(fields).get("response_format") == "srt"
        if want_srt:
            fields = [(k, v) for k, v in fields if k != "response_format"] + [("response_format", "json")]

        def forward(model):
            """One request to `model`: (data, code, content type). A refused or failed call raises, so en_call can fall back."""
            pieces = gpuchunks.split(file, model == device.GPU_MODEL)   # the GPU Parakeet never gets more than 30 s at once
            if len(pieces) > 1:
                log(f"{model}: {len(pieces)} pieces of at most {gpuchunks.GPU_CHUNK_S:g} s")
                got = []
                for piece, _ in pieces:
                    data, code, rct = one_request(model, piece)
                    if code != 200:
                        return data, code, rct
                    got.append(json.loads(data))
                merged = gpuchunks.merge_transcriptions(got, [o for _, o in pieces]) if path == "/v1/audio/transcriptions" else \
                    gpuchunks.merge_inference(got, [o for _, o in pieces], gpuchunks.duration(pieces))
                return json.dumps(merged, ensure_ascii=False).encode(), 200, "application/json"
            return one_request(model, file)

        def one_request(model, file):
            f = fields + ([("model", model)] if path == "/v1/audio/transcriptions" else []) + engine_language(model, lang)
            url = f"{SWAP}/v1/audio/transcriptions" if path == "/v1/audio/transcriptions" else f"{SWAP}/upstream/{model}/inference"
            nctype, nbody = build_multipart(f, file)
            req = urllib.request.Request(url, data=nbody, method="POST", headers={"Content-Type": nctype})
            try:
                with longform.proxied(url), urllib.request.urlopen(req, timeout=600) as r:
                    return r.read(), r.status, r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                body = e.read()
                if model == device.GPU_MODEL and e.code >= 500:
                    raise
                ladder.check(e.code, body, model, device.nvidia_free_mb)
                return body, e.code, "application/json"

        try:
            (data, code, rct), target = en_call(target, forward)
        except ladder.NoRoom as e:
            log(f"upstream {target}: {e}")
            return self.send(*no_room(e))
        except Exception as e:
            log(f"upstream {target} failed: {e}")
            return self.send(502, json.dumps({"error": f"upstream {target} failed"}).encode())
        if want_words and code == 200:
            data = add_words(data)
            try:
                j = json.loads(data)
                if isinstance(j, dict) and j.get("words"):   # the OpenAI route fallback of EN_MODEL: timed like its token path
                    ectc = ctc_logits(fields, file) if mode == "ctc_self" and not (align.CPU_ENGLISH and is_en(target)) else None
                    j["words"] = timed_words(j["words"], j.get("text") or "", mode, ectc, raw, file, "en" if lang == "en" else "")
                    if align.CPU_ENGLISH and is_en(target) and mode == "ctc_self":
                        align.tag_own(j["words"], "parakeet")
                    data = json.dumps(j, ensure_ascii=False).encode()
            except align.Unavailable as e:
                return self.send(503, json.dumps({"error": str(e)}).encode())
            except ValueError:
                pass
        if want_srt and code == 200:
            try:
                data, rct = to_srt(sentence_segments(json.loads(data))).encode(), "application/x-subrip"
            except Exception as e:
                log(f"srt conversion failed: {e}")
        log(f"{path} lang={lang} p={prob:.2f} -> {target} {code} lid={t_lid*1000:.0f}ms total={time.time()-t0:.2f}s")
        route_line(heard, path, lang, text, target, prob, tp)
        self.send(code, data, rct, routed(lang, target))

    def log_message(self, *a):
        pass


def main():
    plugins.load_from_env()
    if not ftlid:
        log("TEXT_LID is not set or the file is missing: the text language ID is off")
    log(f"texzel-sr {HOST}:{PORT} en->{EN_MODEL} other->{OTHER_MODEL}")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()

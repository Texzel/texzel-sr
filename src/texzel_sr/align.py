"""WP-O7 word timing: word times for the final text of a chunk, from the frames of omniASR CTC (numpy only, no torch).

Why: the times a model gives with its words are poor for Cohere (190 ms median start error, 8% of words within 50 ms) and for the
router's greedy omniASR words in Tamil (191 ms). A forced alignment of the FINAL text on omniASR's CTC frames brings that to 30 to 45 ms. The router already asks omniASR for the frames, so nothing new is loaded: omniASR is in the
ASR stage with Cohere, and the call goes through llama-swap like every other chunk call.

Modes (env WORD_TIMING, form field `word_timing` of a request):
  ctc_self  default. Forced alignment on omniASR CTC frames. Every language, Cohere English text included.
  mms       optional. A forced aligner service (Meta MMS_FA). Licence CC BY-NC 4.0 (non commercial): never bundled, never the
            default, only when the owner turned it on (env MMS_ALIGN=1) AND downloaded the model (MMS_ALIGN_FILE). Fails
            plainly when either is missing. Nothing falls back to ctc_self by itself.
  off       the model's own word times, as before WP-O7.

Each word then carries `timing_source`: "ctc_self", "mms", or "own" (the model's own times, or an estimate when `est` is true).
Cuts use `cut_start` and `cut_end`: the word padded 40 ms before and 80 ms after, shortened so two cuts never overlap (pad_cuts).
"""
import json
import os
import unicodedata
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

SWAP = os.environ.get("SWAP_URL", "http://127.0.0.1:8090")
CTC_FRAME_MS = int(os.environ.get("CTC_FRAME_MS", "20"))
PAD_BEFORE_MS = int(os.environ.get("WORD_PAD_BEFORE_MS", "40"))
PAD_AFTER_MS = int(os.environ.get("WORD_PAD_AFTER_MS", "80"))
MODES = ("ctc_self", "mms", "off")

# PROFILE (env): `auto` (default, nothing changes) or `cpu-english` (optional, processor only): English recordings go to Parakeet
# (llama-swap model `parakeet`, CPU) instead of Cohere. Parakeet has its own word times, so the default word timing for its
# words is `parakeet` (no CTC frames, no second call) and the cuts are padded by the same rule (pad_cuts). omniASR still reads
# every other language, and word_timing=mms or off still mean what they meant.
PROFILES = ("auto", "cpu-english")
PROFILE = os.environ.get("PROFILE", "auto").strip().lower()
if PROFILE not in PROFILES:
    raise SystemExit(f"PROFILE must be one of {', '.join(PROFILES)}, not {PROFILE!r}")
CPU_ENGLISH = PROFILE == "cpu-english"
PARAKEET_MODEL = os.environ.get("PARAKEET_MODEL", "parakeet")
EN_MODEL = os.environ.get("EN_MODEL") or (PARAKEET_MODEL if CPU_ENGLISH else "cohere")   # the English model of the chunk route
BLANK = 0   # the router reads the blank as id 0 (ctc_words)
FIRST_PIECE = 4   # ids 0 to 3 are <s>, <pad>, </s>, <unk>

# The optional MMS aligner. The licence line is in every error.
MMS_LICENCE = "CC BY-NC 4.0 (non-commercial use only)"
MMS_SWITCH = os.environ.get("MMS_ALIGN", "") == "1"
MMS_MODEL = os.environ.get("MMS_ALIGN_MODEL", "mms-align")   # llama-swap model id of the aligner service
MMS_FILE = os.environ.get("MMS_ALIGN_FILE", "")   # path of the aligner model file; the router only checks that it exists
MMS_TIMEOUT = 300


class BadMode(ValueError):
    """The word_timing value is not usable (400)."""


class Unavailable(RuntimeError):
    """The optional aligner is not installed or does not answer (503)."""


def default_mode():
    mode = os.environ.get("WORD_TIMING", "ctc_self").strip().lower()
    return mode if mode in MODES else "ctc_self"


def mode_from(fields):
    """The word timing mode of a request: its `word_timing` field, else the server default. BadMode when the name is unknown,
    when mms is asked while the switch is off, and Unavailable when mms is on but the model file is missing."""
    asked = dict(fields).get("word_timing")
    mode = asked.strip().lower() if asked and asked.strip() else default_mode()
    if mode not in MODES:
        raise BadMode(f"word_timing must be one of {', '.join(MODES)}, not {mode!r}")
    if mode == "mms":
        mms_check()
    return mode


def mms_check():
    """Raise plainly unless the MMS aligner is switched on and its model file is on this machine."""
    if not MMS_SWITCH:
        raise BadMode(f"word_timing=mms is off. The MMS aligner is an optional download under {MMS_LICENCE}. "
                      "Set MMS_ALIGN=1 after you downloaded the model and set MMS_ALIGN_FILE to it, or use word_timing=ctc_self.")
    if not MMS_FILE or not Path(MMS_FILE).is_file():
        raise Unavailable(f"word_timing=mms needs the MMS aligner model ({MMS_LICENCE}), and MMS_ALIGN_FILE ({MMS_FILE or 'not set'}) is not a file. "
                          "Download it, accept its licence and set MMS_ALIGN_FILE, or use word_timing=ctc_self.")


# ---- CTC forced alignment ---------------------------------------------------------------------------------------------
_index_cache = {}


def vocab_index(vocab):
    """{piece: id} for the single character pieces (ids from FIRST_PIECE on, the first id of a piece wins) and the id of the
    space piece, or None. omniASR's CTC vocabulary has one piece per character, plus a space piece. Cached per vocabulary."""
    key = (len(vocab), vocab[FIRST_PIECE] if len(vocab) > FIRST_PIECE else "", vocab[-1] if vocab else "")
    got = _index_cache.get(key)
    if got is None:
        index = {}
        for i in range(FIRST_PIECE, len(vocab)):
            index.setdefault(vocab[i], i)
        got = (index, index.get(" "))
        _index_cache[key] = got
    return got


def letters(word):
    """The characters of a word the model can write: letters, marks, digits and the apostrophe (NFC, joiners dropped)."""
    word = unicodedata.normalize("NFC", word).replace("‍", "").replace("‌", "")
    return [c for c in word if unicodedata.category(c)[0] in "LMN" or c in "'’"]


def viterbi(em, targets):
    """CTC forced alignment. `em` is [T, C] log probabilities (column 0 is the blank), `targets` the column of each label.
    Returns [(first frame, last frame)] for every label, or None when the path is impossible (fewer frames than labels)."""
    T = em.shape[0]
    L = len(targets)
    if L == 0 or T < L:
        return None
    S = 2 * L + 1
    ext = np.zeros(S, dtype=np.int64)
    ext[1::2] = targets
    skip = np.zeros(S, dtype=bool)   # state s may come from s-2: a label that differs from the label before it
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    neg = -1e30
    alpha = np.full(S, neg)
    alpha[0], alpha[1] = em[0, 0], em[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    rows = np.arange(S)
    for t in range(1, T):
        stay, one, two = alpha, np.full(S, neg), np.full(S, neg)
        one[1:] = alpha[:-1]
        two[2:] = np.where(skip[2:], alpha[:-2], neg)
        pick = np.stack([stay, one, two]).argmax(axis=0)
        best = np.stack([stay, one, two])[pick, rows]
        back[t] = pick
        alpha = best + em[t, ext]
    end = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    if alpha[end] < neg / 2:
        return None
    first, last = [-1] * L, [-1] * L
    s = end
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            k = s // 2
            first[k] = t
            if last[k] < 0:
                last[k] = t
        s -= int(back[t, s])
    if min(first) < 0:
        return None
    return list(zip(first, last))


def interpolate(start, end, sizes, lo, hi):
    """Fill the words that have no time (no letter the model can write: a number, a symbol) between the timed ones, by length."""
    n = len(start)
    i = 0
    while i < n:
        if start[i] is None:
            k = i
            while k < n and start[k] is None:
                k += 1
            a = end[i - 1] if i > 0 else lo
            b = start[k] if k < n else hi
            b = max(b, a + 0.04 * (k - i))
            total = sum(max(sizes[x], 1) for x in range(i, k))
            t = a
            for x in range(i, k):
                d = (b - a) * max(sizes[x], 1) / total
                start[x], end[x] = t, t + d
                t += d
            i = k
        else:
            i += 1


def ctc_self(ctc, words, offset_ms=0):
    """[(start_ms, end_ms)] for each of `words` (their final text), forced onto the CTC frames `ctc` (the dict read_logits gives),
    or None when it cannot be done (no usable frames, no word with a letter the model writes, an impossible path).
    Frames are CTC_FRAME_MS long; `offset_ms` is where the first frame is in the chunk."""
    try:
        V, T, data, vocab = int(ctc["n_vocab"]), int(ctc["n_frames"]), ctc["data"], ctc.get("vocab") or []
    except (TypeError, KeyError, ValueError):
        return None
    if not words or V <= FIRST_PIECE or T <= 0 or len(data) < V * T or len(vocab) < V:
        return None
    grid = np.asarray(data, dtype=np.float32)[:V * T].reshape(T, V)
    if ctc.get("normalization") != "log_probs":
        g = grid.astype(np.float64)
        top = g.max(axis=1, keepdims=True)
        grid = (g - (top + np.log(np.exp(g - top).sum(axis=1, keepdims=True)))).astype(np.float32)
    index, space = vocab_index(vocab[:V])
    peaks = {}

    def peak(i):
        if i not in peaks:
            peaks[i] = float(grid[:, i].max())
        return peaks[i]

    labels, ranges = [], []   # the label ids, and the slice of them that belongs to each word
    for n, word in enumerate(words):
        if n > 0 and space is not None:
            labels.append(space)
        first = len(labels)
        for ch in letters(word):
            found = {index[c] for c in (ch, ch.lower(), ch.upper()) if c in index}   # the model's case is the one it is sure of
            if found:
                labels.append(max(found, key=peak))
        ranges.append((first, len(labels)))
    if all(a == b for a, b in ranges):
        return None
    columns = [BLANK] + sorted(set(labels))
    where = {c: j for j, c in enumerate(columns)}
    spans = viterbi(grid[:, columns].astype(np.float64), [where[x] for x in labels])
    if spans is None:
        return None
    start, end = [None] * len(words), [None] * len(words)
    for n, (a, b) in enumerate(ranges):
        if b > a:
            start[n] = offset_ms + spans[a][0] * CTC_FRAME_MS
            end[n] = offset_ms + (spans[b - 1][1] + 1) * CTC_FRAME_MS
    interpolate(start, end, [len(letters(w)) for w in words], float(offset_ms), float(offset_ms + T * CTC_FRAME_MS))
    return [(int(round(a)), int(round(b))) for a, b in zip(start, end)]


# ---- the optional MMS aligner ----------------------------------------------------------------------------------------
def mms_spans(wav, words, language=""):
    """[(start_ms, end_ms)] for each of `words` from the MMS aligner service (llama-swap model MMS_MODEL, POST /v1/align with the
    chunk's audio, `words` as a JSON list and `language`; it answers {"words": [{"start", "end"}]} in seconds, one per word).
    Unavailable when the service is not there or says no. No fallback: the caller asked for mms."""
    mms_check()
    b = uuid.uuid4().hex
    parts = [("words", json.dumps(words, ensure_ascii=False)), ("language", language)]
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in parts)
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="chunk.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
    body += wav + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(f"{SWAP}/upstream/{MMS_MODEL}/v1/align", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with urllib.request.urlopen(req, timeout=MMS_TIMEOUT) as r:
            got = json.loads(r.read()).get("words")
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise Unavailable(f"the MMS aligner ({MMS_MODEL}, {MMS_LICENCE}) did not answer: {e}") from e
    if not isinstance(got, list) or len(got) != len(words):
        raise Unavailable(f"the MMS aligner ({MMS_MODEL}) answered {len(got) if isinstance(got, list) else 'no'} words for {len(words)}")
    return [(int(round(float(w["start"]) * 1000)), int(round(float(w["end"]) * 1000))) for w in got]


# ---- words and cuts ---------------------------------------------------------------------------------------------------
def retime(words, mode, ctc=None, offset_ms=0, wav=None, language=""):
    """`words` ([{"word", "start", "end" (s), "p", "est"}]) with the times of `mode`, every word tagged `timing_source`.
    A word list that is not timed by `mode` (off, no frames, an alignment that cannot be made) keeps the model's own times and
    is tagged "own". The word texts are never changed. mms raises Unavailable (see mms_spans)."""
    out = [{**w, "timing_source": w.get("timing_source", "own")} for w in words]
    if not out or mode == "off":
        return out
    texts = [w["word"] for w in out]
    if mode == "mms":
        spans, source = mms_spans(wav or b"", texts, language), "mms"
    else:
        spans, source = (ctc_self(ctc, texts, offset_ms) if ctc else None), "ctc_self"
    if spans is None:
        return out
    for w, (a, b) in zip(out, spans):
        w["start"], w["end"], w["est"], w["timing_source"] = round(a / 1000, 3), round(max(b, a + CTC_FRAME_MS) / 1000, 3), False, source
    return out


def tag_own(words, source):
    """`words` with the model's own times tagged `source` ("parakeet"). An estimated word (`est`) or one an alignment already timed
    keeps its tag. Words are changed in place and returned."""
    for w in words:
        if w.get("timing_source", "own") == "own" and not w.get("est"):
            w["timing_source"] = source
    return words


def pad_cuts(words,before_ms=None, after_ms=None, floor=0.0, ceil=None):
    """Add `cut_start` and `cut_end` (s) to each word of `words` ([{"start", "end", ...}] in time order, changed in place): the
    word with `before_ms` (40) in front and `after_ms` (80) behind. Where the pause between two words is shorter than the two pads
    together, it is shared in the same proportion, so a cut never takes in the next word. `floor` and `ceil` bound the first start
    and the last end. Returns `words`."""
    before = (PAD_BEFORE_MS if before_ms is None else before_ms) / 1000
    after = (PAD_AFTER_MS if after_ms is None else after_ms) / 1000
    room = before + after
    for i, w in enumerate(words):
        start, end = w["start"] - before, w["end"] + after
        if i > 0:   # the pause before this word is shared with the word before it, in the proportion of the two pads
            gap = max(w["start"] - words[i - 1]["end"], 0.0)
            start = w["start"] - (before if gap >= room else gap * before / room)
        else:
            start = max(floor, start)
        if i + 1 < len(words):
            gap = max(words[i + 1]["start"] - w["end"], 0.0)
            end = w["end"] + (after if gap >= room else gap * after / room)
        elif ceil is not None:
            end = min(ceil, end)
        w["cut_start"], w["cut_end"] = round(start, 3), round(end, 3)
    return words



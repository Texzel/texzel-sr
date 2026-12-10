"""The router's long recording API: one file in, a transcript out (laptop clients, scripts).

A client sends the router short chunks through POST /v1/audio/transcriptions. This module serves everything
else a client wants from the speech stack, behind the same router and port (for llama-swap, path prefix
/upstream/auto):

  GET  /health                      status of the router
  POST /v1/transcribe               multipart: file + form(formats, vad, translate, speakers, speaker_model, job_id, languages)
                                    -> {duration, language, text, segments, rendered, translation, speakers}
                                    `languages` ("ur", "ta,en", "ARABIC") says which languages the file is in: the chunks are
                                    then held to their scripts from the first pass (Urdu is written in Arabic letters, and
                                    without the hint omniasr writes it in Devanagari, as Hindi). Without it the scripts are
                                    worked out from the whole file and the chunks that do not fit are read again.
  POST /v1/enrich                   multipart: segments (JSON from an earlier reply) + form(speakers, translate, speaker_model, formats,
                                    job_id) + file (the same audio, for speakers) -> the shape of /v1/transcribe. The deferred half
                                    of a memo: /v1/transcribe with speakers and translate false first, this later, no ASR again.
  POST /v1/jobs/{job_id}/cancel     stop a running /v1/transcribe or /v1/enrich
  POST /v1/speakers                 multipart: file + form(speaker_model) -> {turns, count, duration, seconds}
                                    (forwarded to the `speakers` service, pyannote on the GPU)

Nothing here transcribes or translates by itself. It cuts the audio at speech regions (Silero VAD through the
`preprocess` model, an energy gate when that is down), sends each chunk to this router's own
/v1/audio/transcriptions (omniASR plus cohere, with script repair and word times), groups the words into
segments, asks the `speakers` model for turns when wanted, and asks gemma4-e4b to translate the segments that
are not English when `translate=true`. Shapes are pinned by tests/test_longform.py and written down in the
README and in contract/.
"""
import contextlib
import io
import json
import os
import re
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
try:
    from python_multipart.multipart import MultipartParser, parse_options_header   # python-multipart 0.0.13 and later
except ImportError:
    from multipart.multipart import MultipartParser, parse_options_header   # 0.0.12 and earlier

import texzel_trl as transliterate  # Malayalam, Telugu and Kannada letters to Tamil letters (the texzel-trl package)
from . import align  # WP-O7 word timing (timing_source, the cut pad)
from . import ladder  # the out of memory ladder: retry, smaller model, processor, wait
from . import plugins  # extra routes, idle reasons and job guards from the site
from . import device as devices  # the device field and the devices each model supports

VERSION = 2   # the API version in /health; it is not the package version
SAMPLE_RATE = 16000
SWAP = os.environ.get("SWAP_URL", "http://127.0.0.1:8090")        # llama-swap, the model manager
SELF = "http://127.0.0.1:8099"                                      # this router; router.py sets it from its port
SPEECH_MODEL = os.environ.get("SPEECH_MODEL", "auto")               # the llama-swap model id of this router
SPEAKERS_MODEL = os.environ.get("SPEAKERS_MODEL", "speakers")       # the llama-swap model id of the speaker turns service
PREPROCESS_MODEL = os.environ.get("PREPROCESS_MODEL", "preprocess")  # the llama-swap model id of the speech region service
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "gemma4-e4b")
SPEECH_MODELS = (os.environ.get("OTHER_MODEL", "omniasr"), align.EN_MODEL)   # what the chunk route calls
CHUNK_SECONDS = float(os.environ.get("CHUNK_SECONDS", "12"))
SPLIT_GAP = float(os.environ.get("CHUNK_SPLIT_GAP", "0.45"))
VAD_WINDOW = float(os.environ.get("VAD_WINDOW", "120"))              # seconds of audio per speech map request
# The out of memory ladder (ladder.py): the model of each rung, "" = that rung is skipped. Speakers use the embedding batch sizes.
ASR_SMALLER_MODEL = os.environ.get("ASR_SMALLER_MODEL", "")          # llama-swap id, e.g. a 1B omniASR
ASR_CPU_MODEL = os.environ.get("ASR_CPU_MODEL", "")                  # llama-swap id of a CPU speech model
TRANSLATE_SMALLER_MODEL = os.environ.get("TRANSLATE_SMALLER_MODEL", "")   # e.g. gemma4-e2b
TRANSLATE_CPU_MODEL = os.environ.get("TRANSLATE_CPU_MODEL", "")
SPEAKER_BATCHES = tuple(int(x) for x in os.environ.get("SPEAKER_LADDER_BATCHES", "8,4,1").split(",") if x.strip())
ASR_TIMEOUT = 600
TRANSLATE_TIMEOUT = 300
ASR_WORKERS = int(os.environ.get("ASR_WORKERS", "3"))                # chunks in flight at once
TRANSLATE_WORKERS = int(os.environ.get("TRANSLATE_WORKERS", "3"))    # translation batches in flight at once
RETRIES = int(os.environ.get("UPSTREAM_RETRIES", "2"))               # safety net for a dropped connection, see post()
FORMATS = ("txt", "srt", "vtt")
# ROUTER_STAGED=1 pairs with the staged llama-swap template (only one stage on the card at a time: ASR, then speakers,
# then translation). The default keeps every model of the job warm together.
STAGED = os.environ.get("ROUTER_STAGED", "") == "1"
SINHALA_MODEL = os.environ.get("SINHALA_MODEL", "")   # llama-swap model id of the larger omniASR for Sinhala recordings; "" = off

_jobs = {}
_jobs_lock = threading.Lock()
_active = 0
_active_lock = threading.Lock()
_ctx = threading.local()   # the chunk a worker thread is asking about: asr_once sends its job id and place to the router for its log line


LAPS_FILE = os.environ.get("ROUTER_LAPS_FILE", "")   # one line per finished job is appended here; empty means no file


def note(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LAPS_FILE and msg.startswith("transcribe ") and Path(LAPS_FILE).parent.is_dir():  # llama-swap does not show a model's stdout
        try:
            with open(LAPS_FILE, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d')} {line}\n")
        except OSError:
            pass


class Cancelled(Exception):
    pass


class BadRequest(Exception):
    pass


class Upstream(Exception):
    """llama-swap or one of its models failed or could not be reached."""


# ---- audio ----------------------------------------------------------------------------------------------------
def decode(path):
    """Any audio or video file to 16 kHz mono float32 (PyAV)."""
    import av
    parts = []
    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError("no audio stream")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(container.streams.audio[0]):
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None) or []:
            parts.append(out.to_ndarray().reshape(-1))
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


def wav_bytes(audio):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---- HTTP to the models ---------------------------------------------------------------------------------------------
def multipart(fields, file):
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields:
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    name, fname, ctype, data = file
    out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{fname}"\r\n'
              f'Content-Type: {ctype}\r\n\r\n'.encode())
    out.write(data + f"\r\n--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", out.getvalue()


def post(url, body, ctype, timeout, retries=0, headers=None):
    """POST and read the answer: (status, headers, bytes). A connection that closes or is refused before any answer is
    tried again `retries` times (a safety net for a model that was just restarted, never a cure for a bug: the first
    failure is logged). A timeout is not retried, and neither is an HTTP error status."""
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype, **(headers or {})})
    for attempt in range(retries + 1):
        try:
            with proxied(url), urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()
        except Exception as e:
            reason = getattr(e, "reason", e)
            dropped = isinstance(e, ConnectionError) or isinstance(reason, ConnectionError)   # RemoteDisconnected is one
            if dropped and attempt < retries:
                note(f"retry {attempt + 1} of {retries}: {url} {type(reason).__name__}: {reason}")
                time.sleep(0.5 * (attempt + 1))
                continue
            raise Upstream(f"unreachable {url}: {type(e).__name__}: {e}") from e


def parse_form(ctype, body):
    """([(name, text)], (name, filename, content type, bytes) or None) from a multipart body."""
    fields, file = [], None
    boundary = parse_options_header(ctype.encode("latin-1", "replace"))[1].get(b"boundary")
    if not boundary:
        return fields, file
    parts, cur = [], {}

    def begin():
        cur.clear()
        cur.update(headers={}, data=bytearray(), field=b"")

    def header_field(data, start, end):
        cur["field"] += data[start:end]

    def header_value(data, start, end):
        name = cur["field"].lower()
        cur["headers"][name] = cur["headers"].get(name, b"") + data[start:end]

    def header_end():
        cur["field"] = b""

    def part_data(data, start, end):
        cur["data"] += data[start:end]

    parser = MultipartParser(boundary, {"on_part_begin": begin, "on_header_field": header_field, "on_header_value": header_value,
                                        "on_header_end": header_end, "on_part_data": part_data,
                                        "on_part_end": lambda: parts.append((dict(cur["headers"]), bytes(cur["data"])))})
    try:
        parser.write(body)
        parser.finalize()
    except Exception:   # a body that is not multipart has no fields and no file, as before
        return [], None
    for headers, data in parts:
        params = parse_options_header(headers.get(b"content-disposition", b""))[1]
        name, fname = params.get(b"name", b"").decode("utf-8", "replace"), params.get(b"filename")
        if fname is not None:
            kind = headers.get(b"content-type", b"text/plain").split(b";")[0].strip().lower().decode("latin-1")
            file = (name, fname.decode("utf-8", "replace"), kind, data)
        else:
            fields.append((name, data.decode("utf-8", "replace")))
    return fields, file


def opts(timing, device):
    """The optional keyword arguments of asr_chunk that a request set."""
    return {k: v for k, v in (("timing", timing), ("device", device)) if v}


def asr_chunk(wav, allowed=None, model=None, timing=None, device=None, journal=None):
    """One chunk through this router: (text, words, X-Detected-Language). Words are [{word, start, end, p, est, timing_source}]
    in seconds from the chunk start. Always `json`: `verbose_json` skips the script repair. `allowed` (a set of script
    names) is the scripts of the whole recording: the router reads the chunk again if its text does not fit them.
    `timing` is the word_timing mode asked for (None: the router's default, see align.py).

    A chunk that finds no room on the card climbs the out of memory ladder on its own (a retry after a wait, then
    ASR_SMALLER_MODEL, then ASR_CPU_MODEL), so the chunks already read are kept. `journal` collects the rungs used."""
    def on(m):
        return lambda: asr_once(wav, allowed, m, timing, device)
    smaller = [(ASR_SMALLER_MODEL, on(ASR_SMALLER_MODEL))] if ASR_SMALLER_MODEL and ASR_SMALLER_MODEL != model else []
    cpu = (ASR_CPU_MODEL, on(ASR_CPU_MODEL)) if ASR_CPU_MODEL and ASR_CPU_MODEL != model else None
    return ladder.climb("asr", on(model), label=model or SPEECH_MODEL, smaller=smaller, cpu=cpu, journal=journal, note=note).result


def asr_once(wav, allowed=None, model=None, timing=None, device=None):
    """asr_chunk without the ladder: one call. Raises ladder.NoRoom when the card had no room."""
    fields = [("model", model or SPEECH_MODEL), ("response_format", "json"), ("word_timestamps", "1")]
    if allowed:
        fields.append(("allowed_scripts", ",".join(sorted(allowed))))
    if model == SPEECH_MODELS[0]:   # a speech model asked directly gets the engine LID settings (see router.engine_language)
        fields.append(("lid_backend", "off"))
    elif model == align.EN_MODEL and not align.CPU_ENGLISH:
        fields.append(("language", "en"))
    if timing and not model:
        fields.append(("word_timing", timing))
    if device and not model:
        fields.append(("device", device))
    ctype, body = multipart(fields, ("file", "chunk.wav", "audio/wav", wav))
    tag = None if model else getattr(_ctx, "tag", None)   # only the router's own chunk route writes the route log line
    sent = {}
    if tag:
        if tag.get("job"):
            sent["X-Router-Job"] = re.sub(r"[^\w.:-]", "_", str(tag["job"]))[:64]
        sent["X-Router-Chunk"] = f"{tag['index']} {tag['span'][0]:.1f}-{tag['span'][1]:.1f}"
    extra = {"headers": sent} if sent else {}
    status, headers, raw = post(f"{SWAP if model else SELF}/v1/audio/transcriptions", body, ctype, ASR_TIMEOUT, RETRIES, **extra)
    if tag is not None and status == 200:
        tag["model"] = headers.get("X-Routed-Model", "") or ""
    if status != 200:
        ladder.check(status, raw, model or SPEECH_MODEL, devices.nvidia_free_mb)
        raise Upstream(f"transcription answered {status}: {raw[:200]!r}")
    try:
        j = json.loads(raw)
    except ValueError as e:
        raise Upstream(f"transcription sent something that is not JSON: {raw[:120]!r}") from e
    return (j.get("text") or "").strip(), j.get("words") or [], headers.get("X-Detected-Language", "") or ""


# ---- speech regions and chunks ----------------------------------------------------------------------------------------
def remote_regions(audio):
    """Speech regions from Silero VAD (the `preprocess` model, PREPROCESS_MODEL); None when it cannot answer."""
    ctype, body = multipart([], ("file", "audio.wav", "audio/wav", wav_bytes(audio)))
    try:
        status, _, raw = post(f"{SWAP}/upstream/{PREPROCESS_MODEL}/v1/preprocess", body, ctype, ASR_TIMEOUT)
        if status != 200:
            return None
        return [(g["start_ms"] / 1000.0, g["end_ms"] / 1000.0) for g in json.loads(raw).get("speech", [])]
    except (Upstream, ValueError, KeyError, TypeError):
        return None


def energy_regions(audio):
    """The fallback when Silero is not available: 30 ms frames above a threshold set from the quiet frames."""
    n = SAMPLE_RATE * 30 // 1000
    k = len(audio) // n
    if k == 0:
        return []
    rms = np.sqrt((audio[: k * n].reshape(k, n) ** 2).mean(axis=1))
    thr = max(0.004, min(float(np.percentile(rms, 10)) * 3.0, float(np.percentile(rms, 90)) * 0.5))
    regions, start = [], None
    for i, v in enumerate(rms > thr):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append((start * 0.03, i * 0.03))
            start = None
    if start is not None:
        regions.append((start * 0.03, k * 0.03))
    return regions


def merge_regions(regions, gap=0.35, min_len=0.2):
    out = []
    for a, b in sorted(regions):
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return [(a, b) for a, b in out if b - a >= min_len]


def speech_regions(audio, vad):
    duration = len(audio) / SAMPLE_RATE
    if not vad:
        return [(0.0, duration)] if duration > 0 else []
    regions = remote_regions(audio)
    if regions is None:
        regions = energy_regions(audio)
    return merge_regions(regions)


def quiet_point(audio, lo, hi):
    """The middle of the quietest 20 ms inside lo..hi seconds, a good place to cut speech."""
    a, b = int(lo * SAMPLE_RATE), int(hi * SAMPLE_RATE)
    n = SAMPLE_RATE // 50
    k = (b - a) // n
    if k < 1:
        return hi
    rms = np.sqrt((audio[a: a + k * n].reshape(k, n) ** 2).mean(axis=1))
    return (a + (int(np.argmin(rms)) + 0.5) * n) / SAMPLE_RATE


def plan_chunks(audio, regions, max_s, split_gap=None, floor=0.0, ceil=None):
    """Cut points: each chunk holds whole speech regions and lasts at most max_s seconds (plus 0.1 s of context
    each side). A region longer than max_s is cut at its quietest point. Regions are joined only across a pause shorter
    than split_gap (CHUNK_SPLIT_GAP, 0.45 s): a longer pause is where one turn ends and the next begins, and often
    where the language changes, and a chunk that holds two languages is decoded as one (the CTC model writes the second
    language in the first one's script, or the whole chunk goes to the English model and the other language is lost).
    floor and ceil bound the chunks when `regions` are those of one window of the file (see hear)."""
    split_gap = SPLIT_GAP if split_gap is None else split_gap
    duration = len(audio) / SAMPLE_RATE if ceil is None else ceil
    pieces = []
    for a, b in regions:
        while b - a > max_s:
            cut = quiet_point(audio, a + max_s * 0.6, a + max_s)
            pieces.append((a, cut))
            a = cut
        pieces.append((a, b))
    chunks = []
    for a, b in pieces:
        if chunks and a - chunks[-1][1] < split_gap and b - chunks[-1][0] <= max_s:
            chunks[-1] = (chunks[-1][0], b)
        else:
            chunks.append((a, b))
    pad, out, prev_end = 0.1, [], floor
    for i, (a, b) in enumerate(chunks):
        nxt = chunks[i + 1][0] if i + 1 < len(chunks) else duration
        s, e = max(prev_end, a - pad), min(duration, b + pad, nxt)
        if e > s:
            out.append((s, e))
            prev_end = e
    return out


# ---- words, language, segments ---------------------------------------------------------------------------------------
SCRIPT_LANG = {"TAMIL": "ta", "SINHALA": "si", "DEVANAGARI": "hi", "BENGALI": "bn", "GURMUKHI": "pa",
               "GUJARATI": "gu", "ORIYA": "or", "TELUGU": "te", "KANNADA": "kn", "MALAYALAM": "ml",
               "ARABIC": "ar", "HEBREW": "he", "CYRILLIC": "ru", "GREEK": "el", "THAI": "th",
               "HANGUL": "ko", "HIRAGANA": "ja", "KATAKANA": "ja", "CJK": "zh"}
SENT_END = set(".?!।॥。？！…")
# The languages a client may name for a recording (`languages` on /v1/transcribe) and the script each is written in. Urdu is the
# reason: it sounds like Hindi, so omniasr writes it in Devanagari unless the path is held to Arabic letters.
LANGUAGE_SCRIPT = {"ur": "ARABIC", "ar": "ARABIC", "fa": "ARABIC", "ps": "ARABIC", "sd": "ARABIC", "ug": "ARABIC",
                   "ta": "TAMIL", "si": "SINHALA", "hi": "DEVANAGARI", "mr": "DEVANAGARI", "ne": "DEVANAGARI",
                   "bn": "BENGALI", "pa": "GURMUKHI", "gu": "GUJARATI", "te": "TELUGU", "kn": "KANNADA", "ml": "MALAYALAM",
                   "en": "LATIN", "fr": "LATIN", "de": "LATIN", "es": "LATIN", "ru": "CYRILLIC", "th": "THAI", "he": "HEBREW",
                   "el": "GREEK", "ko": "EAST_ASIAN", "ja": "EAST_ASIAN", "zh": "EAST_ASIAN"}   # script names as router.script_of writes them


def chunk_language(header, text, named=None):
    """ISO code of one chunk: the router's guess when it made one (en, or a fastText code for Latin text),
    otherwise the dominant non Latin script of the text ("other" in the header means non Latin). `named` maps a script to
    the language the client said it is ({"ARABIC": "ur"}), for a script several languages share."""
    h = (header or "").strip().lower()
    if h and h != "other":
        return h
    count = {}
    for c in text:
        if c.isalpha():
            n = unicodedata.name(c, "?").split()[0]
            count[n] = count.get(n, 0) + 1
    if count:
        top = max(count, key=count.get)
        if top in (named or {}):
            return named[top]
        if top in SCRIPT_LANG:
            return SCRIPT_LANG[top]
    return "en"


def spread(words, t0, t1):
    """(word, start, end) for words spread over t0..t1 in proportion to their length."""
    total = sum(len(w) for w in words) or 1
    out, pos = [], t0
    for w in words:
        end = pos + (t1 - t0) * len(w) / total
        out.append((w, pos, end))
        pos = end
    return out


def chunk_words(text, words, start, end, lang):
    """Timed words for one chunk in file time. The router's words are used when they agree with the text;
    otherwise the words of the text are spread over the chunk."""
    plain = text.split()
    if words and len(words) == len(plain):
        return [{"word": str(w.get("word", "")).strip(), "start": start + float(w.get("start", 0.0)),
                 "end": start + float(w.get("end", 0.0)), "lang": lang, "timing_source": w.get("timing_source") or "own"}
                for w in words]
    return [{"word": w, "start": start + a, "end": start + b, "lang": lang, "timing_source": "own"}
            for w, a, b in spread(plain, 0.0, end - start)]


def build_segments(words, max_gap=1.0, max_len=15.0):
    """Group words into segments: at a sentence end, a pause over max_gap, a change of speaker or language, or
    after max_len seconds."""
    segs, cur = [], []

    def flush():
        if not cur:
            return
        seg = {"start": cur[0]["start"], "end": max(w["end"] for w in cur), "text": " ".join(w["word"] for w in cur),
               "words": [{"start": w["start"], "end": w["end"], "word": w["word"], "timing_source": w.get("timing_source", "own"),
                          **({"speaker": w["speaker"]} if w.get("speaker") else {})} for w in cur],
               "lang": cur[0]["lang"]}
        if cur[0].get("speaker"):
            seg["speaker"] = cur[0]["speaker"]
        segs.append(seg)
        cur.clear()

    for w in words:
        if cur:
            prev = cur[-1]
            if (prev["word"][-1:] in SENT_END or w["start"] - prev["end"] > max_gap or w.get("speaker") != prev.get("speaker")
                    or w["lang"] != prev["lang"] or w["end"] - cur[0]["start"] > max_len):
                flush()
        cur.append(w)
    flush()
    return segs


def assign_speakers(words, turns, reach=1.0):
    """Each word takes the speaker whose turn overlaps it most; a word in no turn takes the nearest turn within
    `reach` seconds, otherwise it stays unlabelled."""
    for w in words:
        best, best_ov, near, near_d = None, 0.0, None, reach
        for t in turns:
            ov = min(w["end"], t["end"]) - max(w["start"], t["start"])
            if ov > best_ov:
                best, best_ov = t["speaker"], ov
            elif best is None:
                d = max(t["start"] - w["end"], w["start"] - t["end"], 0.0)
                if d < near_d:
                    near, near_d = t["speaker"], d
        if best or near:
            w["speaker"] = best or near


# ---- translation: gemma4-e4b on the text ------------------------------------------------------------------------------
TRANSLATE_PROMPT = ("You translate speech transcripts into English. The user sends a JSON array of strings. "
                    "Translate each string into natural English, keeping names and numbers. Do not add, "
                    "drop or explain anything. Reply with a JSON array of strings only: the same length, "
                    "the same order, no code fence, no commentary.")


def warm_model(model):
    """Ask llama-swap for a model's health route: that loads the model when it is not loaded (the answer comes when it is up)
    and counts as a request, so its idle timer starts again. Failures are ignored: the first real call loads it the slow way."""
    try:
        with urllib.request.urlopen(f"{SWAP}/upstream/{model}/health", timeout=TRANSLATE_TIMEOUT) as r:
            r.read()
    except Exception as e:
        note(f"could not warm {model}: {type(e).__name__}: {e}")


class KeepWarm:
    """Keeps the models a job will call loaded while it runs. llama-swap unloads a model idle for its ttl (300 s), so a job that
    is Tamil for five minutes and then has English chunks waited for cohere to load in the middle of it (the "warm pass" that
    took 12 s instead of 2 s in the benchmark), and translation waited about 10 s for Gemma after the last chunk. All of them
    load together at the start, beside the speech map, and are touched every `every` seconds until the job ends."""

    def __init__(self, models, every=90.0):
        self.models, self.every, self.stop_event = list(dict.fromkeys(models)), every, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop_event.is_set():
            with ThreadPoolExecutor(len(self.models)) as pool:
                list(pool.map(warm_model, self.models))
            self.stop_event.wait(self.every)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()


def chat(messages, max_tokens=None, journal=None):
    """One chat completion's text. max_tokens stops a model that loops on a bad input from generating until its context is full.
    No room on the card climbs the ladder: a retry, then TRANSLATE_SMALLER_MODEL, then TRANSLATE_CPU_MODEL (each when named)."""
    def on(model):
        return lambda: chat_once(messages, max_tokens, model)
    smaller = [(TRANSLATE_SMALLER_MODEL, on(TRANSLATE_SMALLER_MODEL))] if TRANSLATE_SMALLER_MODEL else []
    cpu = (TRANSLATE_CPU_MODEL, on(TRANSLATE_CPU_MODEL)) if TRANSLATE_CPU_MODEL else None
    return ladder.climb("text", on(TRANSLATE_MODEL), label=TRANSLATE_MODEL, smaller=smaller, cpu=cpu, journal=journal, note=note).result


def chat_once(messages, max_tokens, model):
    request = {"model": model, "messages": messages, "temperature": 0, "stream": False}
    if max_tokens:
        request["max_tokens"] = int(max_tokens)
    body = json.dumps(request).encode()
    status, _, raw = post(f"{SWAP}/v1/chat/completions", body, "application/json", TRANSLATE_TIMEOUT, RETRIES)
    if status != 200:
        ladder.check(status, raw, model, devices.nvidia_free_mb)
        raise Upstream(f"translation answered {status}: {raw[:200]!r}")
    try:
        return json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise Upstream(f"translation sent an unreadable answer: {raw[:120]!r}") from e


def translate_one(text, journal=None):
    return chat([{"role": "system", "content": "Translate the user's text into natural English. Reply with the "
                  "translation only."}, {"role": "user", "content": text}], 128 + len(text), journal).strip()


def translate_batch(texts, journal=None):
    """English for each of `texts`, same order. The model answers a JSON array; when it loses the shape the batch is split
    in two and each half is asked again, down to one string, so one bad answer costs a few calls and not one per string."""
    content = chat([{"role": "system", "content": TRANSLATE_PROMPT},
                    {"role": "user", "content": json.dumps(texts, ensure_ascii=False)}],
                   256 + sum(len(t) for t in texts), journal).strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    try:
        got = json.loads(content)
        if isinstance(got, list) and len(got) == len(texts) and all(isinstance(x, str) for x in got):
            return [x.strip() for x in got]
    except ValueError:
        pass
    if len(texts) == 1:
        return [translate_one(texts[0], journal)]
    note(f"translation lost the shape of a batch of {len(texts)}; asking again in halves")
    mid = len(texts) // 2
    return translate_batch(texts[:mid], journal) + translate_batch(texts[mid:], journal)


def translate_texts(texts, cancel, workers=None, journal=None):
    """English for each of `texts`, same order. Equal texts are asked once. Batches of up to 16 strings or 2000 characters go
    to the model TRANSLATE_WORKERS at a time (llama-server runs several requests in parallel slots, and one stream does not
    use the card fully)."""
    workers = TRANSLATE_WORKERS if workers is None else workers
    unique = list(dict.fromkeys(texts))
    batches, batch, size = [], [], 0
    for t in unique:
        if batch and (len(batch) >= 16 or size + len(t) > 2000):
            batches.append(batch)
            batch, size = [], 0
        batch.append(t)
        size += len(t)
    if batch:
        batches.append(batch)

    def run(b):
        if cancel.is_set():
            raise Cancelled()
        t0 = time.time()
        got = translate_batch(b, journal)
        note(f"translated {len(b)} segments, {sum(map(len, b))} characters in {time.time() - t0:.1f}s")
        return got

    if workers <= 1 or len(batches) <= 1:
        done = [run(b) for b in batches]
    else:
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(run, b) for b in batches]
            try:
                done = [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    english = dict(zip(unique, [x for got in done for x in got]))
    return [english[t] for t in texts]


def translate_segments(segments, cancel, journal=None):
    """English segments for the same spans: segments already English, and those with no letters in them (a number, a
    mark), are copied; the others go through Gemma. Words of a translated segment are spread over its span, since English
    words have no audio times."""
    todo = [i for i, s in enumerate(segments) if s["lang"] != "en" and any(c.isalpha() for c in s["text"])]
    by_index = dict(zip(todo, translate_texts([segments[i]["text"] for i in todo], cancel, journal=journal) if todo else []))
    out = []
    for i, s in enumerate(segments):
        if i not in by_index:
            out.append(dict(s))
            continue
        text = by_index[i]
        item = {"start": s["start"], "end": s["end"], "text": text, "lang": "en",
                "words": [{"word": w, "start": a, "end": b, "timing_source": "estimated"} for w, a, b in spread(text.split(), s["start"], s["end"])]}
        if s.get("speaker"):
            item["speaker"] = s["speaker"]
            for w in item["words"]:
                w["speaker"] = s["speaker"]
        out.append(item)
    return out


# ---- rendering and the public shape --------------------------------------------------------------------------------------
def ts(seconds, sep=","):
    ms = int(round(max(seconds, 0.0) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def label(seg):
    text = seg["text"].strip()
    return f"[{seg['speaker']}] {text}" if seg.get("speaker") else text


def render(requested, segments):
    out = {}
    for f in requested:
        if f == "txt":
            out[f] = "\n".join(label(s) for s in segments).strip() + "\n"
        elif f == "srt":
            out[f] = "\n".join(f"{i}\n{ts(s['start'])} --> {ts(s['end'])}\n{label(s)}\n" for i, s in enumerate(segments, 1))
        elif f == "vtt":
            out[f] = "WEBVTT\n\n" + "\n".join(f"{ts(s['start'], '.')} --> {ts(s['end'], '.')}\n{label(s)}\n" for s in segments)
    return out


def public_segments(segments):
    """The `segments` of a reply. Each word keeps `start`, `end`, `text` (and `speaker`), and since WP-O7 also carries
    `timing_source` ("ctc_self", "mms" or "own") and `cut_start` and `cut_end` (the word with a 40 ms pad before and an 80 ms
    pad after, shortened where the pause is short, for cutting)."""
    flat = align.pad_cuts([{"start": w["start"], "end": w["end"]} for s in segments for w in s["words"]])
    cuts = iter(flat)
    out = []
    for s in segments:
        item = {"start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"].strip(), "language": s["lang"]}
        if s.get("speaker"):
            item["speaker"] = s["speaker"]
        item["words"] = []
        for w in s["words"]:
            cut = next(cuts)
            item["words"].append({"start": round(w["start"], 3), "end": round(w["end"], 3), "text": w["word"],
                                  **({"speaker": w["speaker"]} if w.get("speaker") else {}),
                                  "timing_source": w.get("timing_source", "own"), "cut_start": cut["cut_start"], "cut_end": cut["cut_end"]})
        out.append(item)
    return out


def body_of(segments, language, requested):
    return {"language": language, "text": " ".join(s["text"].strip() for s in segments),
            "segments": public_segments(segments), "rendered": render(requested, segments)}


# ---- speakers ---------------------------------------------------------------------------------------------------------
def speaker_turns(data, filename, model, journal=None):
    """Turns for a whole recording from the `speakers` model (pyannote). Returns the service's reply dict.

    No room on the card climbs the ladder: a retry after a wait, then the embedding batch of the next size (SPEAKER_BATCHES,
    8, 4, 1; the first is the service's own), then the processor."""
    def on(batch=0, cpu=False):
        extra = ([("embedding_batch", str(batch))] if batch else []) + ([("device", "cpu")] if cpu else [])
        return lambda: speakers_once(data, filename, model, extra)
    smaller = [(f"pyannote, embedding batch {b}", on(b)) for b in SPEAKER_BATCHES[1:]]
    return ladder.climb(SPEAKERS_MODEL, on(), label="pyannote", smaller=smaller, cpu=("pyannote on the processor", on(cpu=True)),
                        journal=journal, note=note).result


def speakers_once(data, filename, model, extra=()):
    ctype, body = multipart(([("speaker_model", model)] if model else []) + list(extra),
                            ("file", filename or "audio", "application/octet-stream", data))
    status, _, raw = post(f"{SWAP}/upstream/{SPEAKERS_MODEL}/v1/speakers", body, ctype, ASR_TIMEOUT)
    try:
        j = json.loads(raw)
    except ValueError:
        j = {"error": raw[:200].decode("utf-8", "replace")}
    if status != 200:
        ladder.check(status, raw, SPEAKERS_MODEL, devices.nvidia_free_mb)
        raise BadRequest(j.get("error", f"speakers answered {status}")) if status == 400 else Upstream(j.get("error", f"speakers answered {status}"))
    return j


# ---- the job ------------------------------------------------------------------------------------------------------------
def windows(audio, vad, size=None):
    """[(start, end)] seconds: the file cut into windows of about `size` s (VAD_WINDOW) at the quietest moment near each
    cut, so the speech map of a long file can be made one window at a time. One window when the map is not asked for."""
    size = VAD_WINDOW if size is None else size
    duration = len(audio) / SAMPLE_RATE
    cuts = [0.0]
    while vad and size > 0 and duration - cuts[-1] > size * 1.5:
        at = cuts[-1] + size
        cuts.append(quiet_point(audio, at - 5.0, at + 5.0))
    cuts.append(duration)
    return list(zip(cuts, cuts[1:]))


def hear(audio, vad, cancel, laps, workers=None, hint=None, timing=None, device=None, job_id=""):
    """(chunks, how many were planned). The chunks are [(start, end, text, heard words, language header)] in file order.

    The speech map is made one window at a time on this thread (Silero runs on the CPU and takes about 1.2 s per minute of
    audio) while the chunks of the windows done so far are transcribed by `workers` requests at once (ASR_WORKERS), so the CPU
    and the GPU work together instead of one after the other. Chunks with no sound are skipped. The first failure stops the
    rest."""
    workers = ASR_WORKERS if workers is None else workers

    def one(a, b, index):
        if cancel.is_set():
            raise Cancelled()
        piece = audio[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)]
        if not len(piece) or float(np.max(np.abs(piece))) < 1e-4:
            return None
        tag = _ctx.tag = {"job": job_id, "index": index, "span": (a, b)}
        try:
            got = asr_chunk(wav_bytes(piece), hint, journal=laps.journal, **opts(timing, device))
        finally:
            _ctx.tag = None
        laps.routes.append((b - a, tag.get("model") or "unknown"))
        return (a, b, *got)

    futures, planned, floor, mapped = [], 0, 0.0, 0.0
    with ThreadPoolExecutor(max(1, workers)) as pool:
        try:
            for wa, wb in windows(audio, vad):
                if cancel.is_set():
                    raise Cancelled()
                t0 = time.time()
                regions = [(a + wa, b + wa) for a, b in speech_regions(audio[int(wa * SAMPLE_RATE): int(wb * SAMPLE_RATE)], vad)]
                plan = plan_chunks(audio, regions, CHUNK_SECONDS, floor=floor, ceil=wb)
                mapped += time.time() - t0
                floor = plan[-1][1] if plan else floor
                futures += [pool.submit(one, a, b, planned + i) for i, (a, b) in enumerate(plan)]
                planned += len(plan)
            laps.add("vad", mapped)
            laps.t = time.time()
            heard = [r for r in (f.result() for f in futures) if r]
            laps.lap("asr_wait")
            if not hint:   # a client that named the languages has told the first pass the scripts already
                heard = second_look(audio, heard, cancel, workers, timing, device, laps.journal)
            laps.lap("second_look")
            return heard, planned
        except BaseException:
            for f in futures:
                f.cancel()
            raise


MAIN_SHARE = float(os.environ.get("MAIN_SCRIPT_SHARE", "0.04"))   # a script is the recording's own from this share of its non Latin letters
MAIN_CHUNKS = int(os.environ.get("MAIN_SCRIPT_CHUNKS", "2"))      # and when it is the main script of this many chunks
MAIN_SENTENCE = int(os.environ.get("MAIN_SCRIPT_SENTENCE", "60"))  # or when one chunk holds this many letters of it


EAST_ASIAN = {"CJK", "HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA", "HALFWIDTH", "HANGUL"}   # one group, as in router.script_of


def letters_by_script(text):
    """{"TAMIL": 12, "LATIN": 5}: the letters of `text` per script, from the Unicode name of each letter, named as router.script_of does."""
    count = {}
    for c in text:
        if c.isalpha():
            n = unicodedata.name(c, "?").split()[0]
            n = "EAST_ASIAN" if n in EAST_ASIAN else n
            count[n] = count.get(n, 0) + 1
    return count


def recording_scripts(chunks):
    """The non Latin scripts the recording is written in: those that are the main script of at least MAIN_CHUNKS chunks and
    hold MAIN_SHARE of its non Latin letters. A script that shows up in one chunk, or in a few that hold almost none of
    the letters (omniasr writing a Sinhala sentence in Devanagari, a Tamil tail in Malayalam letters), is not one of them."""
    total, lead, longest = {}, {}, {}
    for chunk in chunks:
        count = {s: n for s, n in letters_by_script(chunk[2]).items() if s != "LATIN"}
        for s, n in count.items():
            total[s] = total.get(s, 0) + n
            longest[s] = max(longest.get(s, 0), n)
        if count:
            top = max(count, key=count.get)
            lead[top] = lead.get(top, 0) + 1
    everything = sum(total.values())
    if not everything:
        return set()
    # a sentence in the script is the recording's own however few chunks there are (a one minute file of four clips has
    # one chunk of each language); a few letters are not
    return {s for s, n in total.items() if longest[s] >= MAIN_SENTENCE or (lead.get(s, 0) >= MAIN_CHUNKS and n >= MAIN_SHARE * everything)}


def doubtful(text, header, main):
    """True when a chunk's text may be in the wrong script for a recording written in `main`: letters in a script the
    recording does not have, two non Latin scripts in one chunk, or Latin letters the language ID read as another language
    than English (omniasr writes Sinhala and Tamil romanized when it is unsure). The router decides what to do about it."""
    count = letters_by_script(text)
    other = [s for s in count if s != "LATIN"]
    if any(s not in main for s in other) or len(other) >= 2:
        return True
    return bool(count) and not other and (header or "").strip().lower() not in ("", "en", "other")


# Scripts omniasr writes for speech in a script they resemble (same as router.CONFUSABLE; a test keeps the two equal).
CONFUSABLE_WITH = {"TAMIL": {"MALAYALAM", "TELUGU", "KANNADA"}}


def expected_scripts():
    """The scripts of the owner's languages, a set ("TAMIL", "SINHALA", "LATIN"), or an empty set when none are set. From the
    environment (EXPECTED_LANGUAGES="ta,si,en") or `languages` in the TOML file named by ROUTER_SETTINGS (a string or a list), read on
    every job so a change needs no restart. A request that names `languages` has its own hint and does not use this. Never raises."""
    raw = os.environ.get("EXPECTED_LANGUAGES")
    if raw is None:
        try:
            import tomllib
            raw = tomllib.loads(Path(os.environ["ROUTER_SETTINGS"]).read_text()).get("languages", "")
        except Exception:   # no setting, no file, no tomllib, a bad file: nothing is expected
            return set()
    if isinstance(raw, (list, tuple)):
        raw = ",".join(str(x) for x in raw)
    try:
        return parse_languages(str(raw))[0]
    except BadRequest:
        return set()


def unexpected_scripts(expected):
    """Scripts that only look like one of the owner's: Malayalam, Telugu and Kannada for an owner who speaks Tamil, unless
    the owner enabled them too. Sinhala, Arabic, Devanagari and the rest have nothing confusable and are never unexpected."""
    return {s for e in expected for s in CONFUSABLE_WITH.get(e, ())} - set(expected)


def map_to_tamil(chunk):
    """The chunk with its text and the text of each heard word written as Tamil, or the chunk as it was when a letter has no Tamil one."""
    a, b, text, heard, header = chunk
    mapped = transliterate.to_tamil(text)
    if transliterate.leftover(mapped):
        return chunk
    return (a, b, mapped, [{**w, "word": transliterate.to_tamil(str(w.get("word", "")))} if isinstance(w, dict) else w for w in heard], header)


def second_look(audio, chunks, cancel, workers=None, timing=None, device=None, journal=None, expected=None):
    """`chunks` with the doubtful ones read again by the router, which is told the scripts of the whole recording. The first
    pass cannot know them: omniasr has no language setting, so a short Sinhala sentence comes out in Devanagari or in
    Latin letters, and a Tamil sentence picks up a few words of Arabic, Sinhala or Malayalam letters from a mumbled tail.
    Only the doubtful chunks cost a second call. Nothing is done when there is no recording script to hold them to, or
    when more than half the chunks are doubtful (the recording's scripts are then not known well enough).

    `expected` (default: the owner's languages, see expected_scripts) settles the one case the recording cannot: a whole
    Tamil sentence written in Malayalam letters looks like a Malayalam recording. A script that only resembles an expected
    one is not the recording's own, its chunks are read again whatever their number, and the expected script it resembles is
    allowed for that read (the frames pick Tamil or Sinhala)."""
    expected = expected_scripts() if expected is None else expected
    workers = ASR_WORKERS if workers is None else workers
    seen = {s for c in chunks for s in letters_by_script(c[2])}
    wrong = unexpected_scripts(expected) & seen
    if wrong and "TAMIL" in expected:
        # The sister script is phonetically right, so it is written as Tamil letter by letter (texzel_trl). The chunks that
        # have a letter with no Tamil one stay as they are and take the read again below.
        chunks = [map_to_tamil(c) if wrong & set(letters_by_script(c[2])) else c for c in chunks]
        seen = {s for c in chunks for s in letters_by_script(c[2])}
        wrong = unexpected_scripts(expected) & seen
    main = recording_scripts(chunks) - wrong
    if not main and not wrong:   # no script of its own: only a stray chunk in a Latin recording is looked at
        return stray_second_look(audio, chunks, cancel, workers, timing, device, journal)
    main |= {e for e in expected if e != "LATIN"}   # the owner's scripts are the recording's own, and the candidates for a wrong one
    todo = [i for i, c in enumerate(chunks) if doubtful(c[2], c[4], main)]
    if len(todo) > len(chunks) / 2:
        todo = [i for i in todo if wrong & set(letters_by_script(chunks[i][2]))]   # only those in a script that is not the owner's
    if not todo:
        return chunks
    allowed = main | {"LATIN"}

    def again(i):
        if cancel.is_set():
            raise Cancelled()
        a, b = chunks[i][0], chunks[i][1]
        return i, asr_chunk(wav_bytes(audio[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)]), allowed, journal=journal, **opts(timing, device))

    out = list(chunks)
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for i, (text, heard, header) in pool.map(again, todo):
            # an empty answer is the router's: nothing is heard in the recording's scripts, and the first text was a word
            # or two of a breath or a tail written in a random script. It goes.
            out[i] = (chunks[i][0], chunks[i][1], text, heard, header) if text.strip() else None
    note(f"second look at {len(todo)} of {len(chunks)} chunks for scripts {sorted(main)}")
    return [c for c in out if c is not None]


STRAY_SECONDS = float(os.environ.get("STRAY_SECONDS", "1.5"))   # a chunk this short or shorter ...
STRAY_LETTERS = int(os.environ.get("STRAY_LETTERS", "15"))      # ... with this few non Latin letters is a stray, not a sentence
STRAY_LATIN = int(os.environ.get("STRAY_LATIN", "30"))          # and the recording is Latin when the other chunks hold this many Latin letters


def strays(chunks):
    """Indexes of the chunks that are noise written in a foreign script inside a recording that is Latin: short, few letters,
    none of them Latin, while the other chunks hold at least STRAY_LATIN Latin letters and five times the letters of the
    strays. A sentence, or a recording with no other text, has none."""
    cand, latin, other = [], 0, 0
    for i, c in enumerate(chunks):
        count = letters_by_script(c[2])
        foreign = sum(n for s, n in count.items() if s != "LATIN")
        if foreign and not count.get("LATIN") and foreign <= STRAY_LETTERS and c[1] - c[0] <= STRAY_SECONDS:
            cand.append(i)
            other += foreign
        else:
            latin += count.get("LATIN", 0)
    return cand if cand and latin >= STRAY_LATIN and latin >= 5 * other else []


def stray_second_look(audio, chunks, cancel, workers=None, timing=None, device=None, journal=None):
    """A recording with no non Latin script of its own has nothing to hold its chunks to, so a half second of noise that
    omniasr wrote in Arabic letters stayed in the text, counted as a language, and sent the job to translation. Each stray
    chunk is read again by the English model; what it writes in Latin letters replaces the chunk, anything else drops it."""
    todo = strays(chunks)
    if not todo:
        return chunks
    workers = ASR_WORKERS if workers is None else workers

    def again(i):
        if cancel.is_set():
            raise Cancelled()
        a, b = chunks[i][0], chunks[i][1]
        return i, asr_chunk(wav_bytes(audio[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)]), None, model=align.EN_MODEL, journal=journal, **opts(timing, device))

    out = list(chunks)
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for i, (text, heard, header) in pool.map(again, todo):
            fits = text.strip() and set(letters_by_script(text)) <= {"LATIN"}
            out[i] = (chunks[i][0], chunks[i][1], text, heard, "en") if fits else None
    note(f"stray chunks {todo} of {len(chunks)} read again by {align.EN_MODEL}")
    return [c for c in out if c is not None]


def sinhala_pass(audio, chunks, cancel, workers=None, journal=None):
    """`chunks` with those written in Sinhala read again by SINHALA_MODEL (a larger omniASR, loaded alone in its own group
    after the first pass: the 3B reads Sinhala at 61 percent CER, the 7B Q4 at 50). Only when the model is named, the job is
    staged (the router never holds two ASR models at once) and Sinhala is one of the recording's scripts."""
    if not (SINHALA_MODEL and STAGED) or "SINHALA" not in recording_scripts(chunks):
        return chunks
    todo = [i for i, c in enumerate(chunks) if max(letters_by_script(c[2]).items(), key=lambda kv: kv[1], default=("", 0))[0] == "SINHALA"]
    if not todo:
        return chunks
    workers = ASR_WORKERS if workers is None else workers

    def again(i):
        if cancel.is_set():
            raise Cancelled()
        a, b = chunks[i][0], chunks[i][1]
        return i, asr_chunk(wav_bytes(audio[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)]), model=SINHALA_MODEL, journal=journal)

    out = list(chunks)
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for i, (text, heard, header) in pool.map(again, todo):
            if text.strip():   # an empty answer keeps the first reading
                out[i] = (chunks[i][0], chunks[i][1], text, heard, chunks[i][4])
    note(f"sinhala pass: {len(todo)} of {len(chunks)} chunks read again by {SINHALA_MODEL}")
    return out


class Laps:
    """Seconds spent in each stage of one job, logged when it ends. The stages overlap: "vad" is the time spent making the
    speech map, which runs beside the transcription, and "asr" only what was left to wait for once the map was done."""

    def __init__(self):
        self.t = time.time()
        self.seconds = {}
        self.journal = ladder.Journal()   # the rungs of the out of memory ladder this job used
        self.routes = []       # (seconds, model the router chose) of each chunk of the first pass
        self.languages = {}    # language -> share of the words, set when the job has its words

    def add(self, stage, seconds):
        self.seconds[stage] = round(self.seconds.get(stage, 0.0) + seconds, 2)

    def lap(self, stage):
        now = time.time()
        self.add(stage, now - self.t)
        self.t = now

    def line(self, duration, chunks):
        return f"transcribe {duration:.0f}s audio, {chunks} chunks: " + ", ".join(f"{k} {v}s" for k, v in self.seconds.items())


def shares(counts):
    """{key: share of the total}, biggest first, as fractions with three decimals. {} for no counts."""
    total = sum(counts.values())
    return {k: round(v / total, 3) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])} if total else {}


def share_text(counts):
    """"en 97%, ta 3%": whole percents, biggest first; "none" for no counts."""
    return ", ".join(f"{k} {round(v * 100)}%" for k, v in shares(counts).items()) or "none"


def transcribe(audio, upload, filename, vad, speakers, translate, speaker_model, cancel, laps=None, languages=None, timing=None, device=None, job_id=""):
    if STAGED:  # run_job warms one stage at a time
        return run_job(audio, upload, filename, vad, speakers, translate, speaker_model, cancel, laps or Laps(), languages, timing, device, job_id)
    models = list(SPEECH_MODELS) + ([TRANSLATE_MODEL] if translate else [])
    with KeepWarm(models):
        return run_job(audio, upload, filename, vad, speakers, translate, speaker_model, cancel, laps or Laps(), languages, timing, device, job_id)


def run_job(audio, upload, filename, vad, speakers, translate, speaker_model, cancel, laps, languages, timing=None, device=None, job_id=""):
    duration = len(audio) / SAMPLE_RATE
    words = []
    named_scripts, named_codes = languages or (set(), {})
    with KeepWarm(list(SPEECH_MODELS)) if STAGED else contextlib.nullcontext():
        heard_chunks, planned = hear(audio, vad, cancel, laps, hint=(named_scripts | {"LATIN"}) if named_scripts else None, timing=timing, device=device, job_id=job_id)
    heard_chunks = sinhala_pass(audio, heard_chunks, cancel, journal=laps.journal)   # after KeepWarm ended: its own stage
    laps.lap("sinhala_pass")
    for a, b, text, heard, header in heard_chunks:
        if text:
            words += chunk_words(text, heard, a, b, chunk_language(header, text, named_codes))

    votes = {}
    for w in words:
        votes[w["lang"]] = votes.get(w["lang"], 0) + 1
    language = max(votes, key=votes.get) if votes else "en"
    laps.languages = shares(votes)

    segments, translated, turns, seconds = enrich(words, upload, filename, speakers, translate, speaker_model, cancel, laps, language)
    note(laps.line(duration, planned))
    by_model = {}
    for seconds_of, model in laps.routes:
        by_model[model] = by_model.get(model, 0.0) + seconds_of
    note(f"summary{' job=' + job_id if job_id else ''} {duration:.0f}s audio, {planned} chunks: languages {share_text(votes)}; "
         f"models {share_text(by_model)}")
    return duration, language, segments, translated, turns, seconds


def enrich(words, upload, filename, speakers, translate, speaker_model, cancel, laps, language=None):
    """The stages after the ASR, on timed words: speaker turns (pyannote on `upload`), segments, translation. Returns
    (segments, translated or None, turns or None, turn seconds). Shared by /v1/transcribe and the deferred /v1/enrich."""
    turns, seconds = None, 0.0
    if speakers:
        if cancel.is_set():
            raise Cancelled()
        if STAGED:
            warm_model(SPEAKERS_MODEL)  # the exclusive groups unload the ASR stage first
            laps.lap("swap_to_speakers")
        got = speaker_turns(upload, filename, speaker_model, laps.journal)
        turns, seconds = got["turns"], got.get("seconds", 0.0)
        assign_speakers(words, turns)
        laps.lap("speakers")

    segments = build_segments(words)
    translated = None
    if translate and language == "en":
        # the recording is English: a segment in another language is a stray or a quote, not a reason to load Gemma and
        # evict the ASR pair. The translation is the text itself.
        translated = [dict(s) for s in segments]
    elif translate:
        if cancel.is_set():
            raise Cancelled()
        if STAGED:
            warm_model(TRANSLATE_MODEL)  # swaps the speakers or ASR stage out, waits for requests still in flight
            laps.lap("swap_to_translate")
        translated = translate_segments(segments, cancel, laps.journal)
        laps.lap("translate")
    return segments, translated, turns, seconds


def parse_languages(raw):
    """({script names}, {script: language code}) for the `languages` field of /v1/transcribe: language codes or script names,
    comma separated ("ur", "ta,en", "ARABIC"). Unknown names are a 400."""
    scripts, codes = set(), {}
    for item in (x.strip() for x in raw.split(",") if x.strip()):
        code = item.lower()
        if code in LANGUAGE_SCRIPT:
            sc = LANGUAGE_SCRIPT[code]
            codes.setdefault(sc, code)
        elif item.upper() in set(LANGUAGE_SCRIPT.values()):
            sc = item.upper()
        else:
            raise BadRequest(f"unknown language {item!r}; use a language code ({', '.join(sorted(LANGUAGE_SCRIPT))}) or a script name")
        scripts.add(sc)
    return scripts, codes


def flag(fields, name, default):
    v = dict(fields).get(name, default).strip().lower()
    if v not in ("true", "false"):
        raise BadRequest(f"{name} must be true or false")
    return v == "true"


def public_reply(duration, language, segments, translated, turns, seconds, requested, languages=None):
    """The reply of /v1/transcribe and /v1/enrich."""
    out = {"duration": round(duration, 3), **body_of(segments, language, requested), "translation": None, "speakers": None,
           "languages": languages or {}}   # share of the words per language (additive; `language` is the biggest)
    if translated is not None:
        out["translation"] = body_of(translated, "en", requested)
    if turns is not None:
        out["speakers"] = {"count": len({t["speaker"] for t in turns}), "turns": turns, "seconds": seconds}
    return out


def transcribe_request(ctype, body):
    """(status, reply dict) for POST /v1/transcribe."""
    global _active
    fields, file = parse_form(ctype, body)
    if file is None:
        return 400, {"error": "missing file"}
    asked = [f.strip() for f in dict(fields).get("formats", "txt").split(",") if f.strip()]
    unknown = [f for f in asked if f not in FORMATS]
    if unknown:
        return 400, {"error": f"unknown formats {unknown}; allowed {list(FORMATS)}"}
    requested = asked or ["txt"]
    try:
        vad, speakers, translate = flag(fields, "vad", "true"), flag(fields, "speakers", "false"), flag(fields, "translate", "false")
        languages = parse_languages(dict(fields).get("languages", ""))
        timing = align.mode_from(fields)   # word_timing: ctc_self (default), mms (optional download), off
        timing = None if timing == align.default_mode() else timing   # the chunk route applies the same default itself
        asked_device = devices.requested(fields)   # device=auto|cpu|gpu: where Parakeet runs, passed to every chunk
    except (BadRequest, align.BadMode, devices.BadDevice) as e:
        return 400, {"error": str(e)}
    except align.Unavailable as e:
        return 503, {"error": str(e)}
    speaker_model = dict(fields).get("speaker_model", "").strip()
    job_id = dict(fields).get("job_id", "").strip()
    cancel = threading.Event()
    if job_id:
        with _jobs_lock:
            _jobs[job_id] = cancel
    suffix = os.path.splitext(file[1] or "")[1] or ".bin"
    tmp = tempfile.NamedTemporaryFile(prefix="router-up-", suffix=suffix, delete=False)
    try:
        tmp.write(file[3])
        tmp.close()
        with _active_lock:
            _active += 1
        try:
            laps = Laps()
            try:
                audio = decode(tmp.name)
            except Exception as e:
                return 400, {"error": f"could not read the audio: {e}"}
            laps.lap("decode")
            duration, language, segments, translated, turns, seconds = transcribe(
                audio, file[3], file[1], vad, speakers, translate, speaker_model, cancel, laps, languages, timing, asked_device, job_id)
        finally:
            with _active_lock:
                _active -= 1
        out = public_reply(duration, language, segments, translated, turns, seconds, requested, laps.languages)
        out["ladder"] = laps.journal.report()   # which rung each stage ended on (rung 0 and no steps: nothing went wrong)
        return 200, out
    except ladder.NoRoom as e:   # every rung failed: 503, the caller keeps the recording and asks again later
        note(f"transcribe: {e}")
        return ladder.no_room_reply(e)
    except Cancelled:
        return 499, {"cancelled": True, "job_id": job_id}
    except BadRequest as e:
        return 400, {"error": str(e)}
    except Exception as e:
        return 500, {"error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        if job_id:
            with _jobs_lock:
                _jobs.pop(job_id, None)


def segments_to_words(segments):
    """Timed words ({word, start, end, lang}) from the `segments` of an earlier /v1/transcribe reply. A segment without words
    spreads its text over its span. BadRequest when the list is not that shape."""
    if not isinstance(segments, list):
        raise BadRequest("segments must be the segments list of a /v1/transcribe reply")
    words = []
    try:
        for s in segments:
            lang = s.get("language") or s.get("lang") or "en"
            listed = [(str(w.get("text", w.get("word", ""))).strip(), float(w["start"]), float(w["end"]), w.get("timing_source") or "own")
                      for w in s.get("words") or []]
            if not listed:
                listed = [(w, a, b, "estimated") for w, a, b in spread(str(s.get("text", "")).split(), float(s["start"]), float(s["end"]))]
            words += [{"word": w, "start": a, "end": b, "lang": lang, "timing_source": src} for w, a, b, src in listed if w]
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        raise BadRequest(f"segments must be the segments list of a /v1/transcribe reply ({type(e).__name__}: {e})") from e
    return words


def enrich_request(ctype, body):
    """(status, reply dict) for POST /v1/enrich: speakers and translation for a recording that was transcribed earlier.

    A memo is transcribed alone (/v1/transcribe with speakers and translate false) and acted on at once; this call adds the
    rest later without hearing the audio again. Fields: `segments` (JSON, the `segments` of the earlier reply), `speakers`,
    `translate`, `speaker_model`, `formats`, `job_id` (as /v1/transcribe), and `file` (the same audio, needed only for
    speakers). The reply has the shape of /v1/transcribe; `duration` is the end of the last word."""
    global _active
    fields, file = parse_form(ctype, body)
    asked = [f.strip() for f in dict(fields).get("formats", "txt").split(",") if f.strip()]
    unknown = [f for f in asked if f not in FORMATS]
    if unknown:
        return 400, {"error": f"unknown formats {unknown}; allowed {list(FORMATS)}"}
    requested = asked or ["txt"]
    try:
        speakers, translate = flag(fields, "speakers", "false"), flag(fields, "translate", "false")
        if not (speakers or translate):
            raise BadRequest("nothing to do: set speakers or translate to true")
        if speakers and file is None:
            raise BadRequest("speakers needs the audio: send the same file as the transcription")
        try:
            listed = json.loads(dict(fields).get("segments") or "null")
        except ValueError as e:
            raise BadRequest(f"segments is not JSON: {e}") from e
        words = segments_to_words(listed)
        if speakers:
            for w in words:
                w.pop("speaker", None)
    except BadRequest as e:
        return 400, {"error": str(e)}
    if not words:
        return 400, {"error": "segments hold no words"}
    job_id = dict(fields).get("job_id", "").strip()
    cancel = threading.Event()
    if job_id:
        with _jobs_lock:
            _jobs[job_id] = cancel
    try:
        with _active_lock:
            _active += 1
        votes = {}
        for w in words:
            votes[w["lang"]] = votes.get(w["lang"], 0) + 1
        try:
            laps = Laps()
            segments, translated, turns, seconds = enrich(words, file[3] if file else b"", file[1] if file else "", speakers, translate,
                                                          dict(fields).get("speaker_model", "").strip(), cancel, laps, max(votes, key=votes.get))
        finally:
            with _active_lock:
                _active -= 1
        duration = max(w["end"] for w in words)
        note(laps.line(duration, 0).replace("transcribe ", "enrich ", 1))
        out = public_reply(duration, max(votes, key=votes.get), segments, translated, turns, seconds, requested, shares(votes))
        out["ladder"] = laps.journal.report()
        return 200, out
    except ladder.NoRoom as e:   # every rung failed: 503, the caller keeps the recording and asks again later
        note(f"enrich: {e}")
        return ladder.no_room_reply(e)
    except Cancelled:
        return 499, {"cancelled": True, "job_id": job_id}
    except BadRequest as e:
        return 400, {"error": str(e)}
    except Exception as e:
        return 500, {"error": f"{type(e).__name__}: {e}"}
    finally:
        if job_id:
            with _jobs_lock:
                _jobs.pop(job_id, None)


def health():
    with _active_lock:
        active = _active
    return {"status": "ok", "version": VERSION, "speech_model": SPEECH_MODEL, "translate_model": TRANSLATE_MODEL,
            "speakers_model": SPEAKERS_MODEL, "active": active, "oom": ladder.breaker(), "devices": devices.supported(), "device": devices.info(),
            "word_timing": {"profile": align.PROFILE, "default": align.default_mode(), "modes": list(align.MODES), "mms_enabled": align.MMS_SWITCH,
                            "mms_licence": align.MMS_LICENCE, "pad_ms": {"before": align.PAD_BEFORE_MS, "after": align.PAD_AFTER_MS}}}


# ---- GET /idle: requests in flight, per model, as this router sees them -------------------------------------------------
_chunks = 0       # OpenAI style chunk requests (what Texzel sends) being answered right now
_inflight = {}    # model -> requests this router has sent to it and not yet had answered
UPSTREAM = re.compile(r"/upstream/([^/]+)/")


@contextlib.contextmanager
def chunk_in_flight():
    global _chunks
    with _active_lock:
        _chunks += 1
    try:
        yield
    finally:
        with _active_lock:
            _chunks -= 1


@contextlib.contextmanager
def proxied(url):
    """Count a request to a model behind llama-swap while it is being answered (a model that is only resident has none)."""
    m = UPSTREAM.search(url)
    model = m.group(1) if m else "llama-swap"
    with _active_lock:
        _inflight[model] = _inflight.get(model, 0) + 1
    try:
        yield
    finally:
        with _active_lock:
            _inflight[model] -= 1


def fetch_running(base=None):
    """{model: state} from llama-swap's /running, or None when it cannot be asked."""
    try:
        with urllib.request.urlopen(f"{base or SWAP}/running", timeout=3) as r:
            return {m["model"]: m.get("state", "") for m in json.loads(r.read()).get("running", [])}
    except Exception:
        return None


def idle():
    """Read only: is the machine free for background work? Idle means zero requests in flight (router jobs and chunks, and per model what the
    router sent on) and no reason from a plugin's idle check. A model that is loaded and has no request (a translation model after a
    translation, a preloaded speech model) is idle. Traffic that does not pass the router is not seen here, except what a plugin reports.
    `reasons` says what is in the way."""
    reasons = []
    with _active_lock:
        active, chunks, per = _active, _chunks, {m: n for m, n in _inflight.items() if n > 0}
    if active or chunks:
        reasons.append(f"{active + chunks} speech request(s) in flight")
    for model, n in sorted(per.items()):
        reasons.append(f"{n} request(s) in flight to {model}")
    if fetch_running(SWAP) is None:
        reasons.append("llama-swap does not answer")
    reasons.extend(plugins.idle_reasons(SWAP))
    return {"idle": not reasons, "reasons": reasons, "active": active + chunks, "in_flight": per}



def cancel_job(job_id):
    with _jobs_lock:
        ev = _jobs.get(job_id)
    if ev is not None:
        ev.set()
        return {"cancelled": True, "job_id": job_id}
    return {"cancelled": False, "job_id": job_id, "reason": "unknown or finished"}


JOB_CANCEL = re.compile(r"^/v1/jobs/([^/]+)/cancel$")


def serve(handler, method, path, ctype="", body=b""):
    """Answer a route of this module on a router handler. Returns False when the path is not one of ours."""
    def reply(code, obj):
        handler.send(code, json.dumps(obj, ensure_ascii=False).encode())
        return True

    if method == "GET" and path == "/health":
        return reply(200, health())
    if method == "GET" and path == "/idle":
        return reply(200, idle())
    got = plugins.route(method, path, body, plugins.Context(swap=SWAP, jobs=lambda: _active + _chunks))   # routes a plugin added
    if got:
        return reply(*got)
    if method != "POST":
        return False
    if path in ("/v1/transcribe", "/v1/enrich", "/v1/speakers"):   # a plugin may refuse these (the box stack does while a voice lease is open)
        blocked = plugins.job_guard(path)
        if blocked:
            return reply(*blocked)
    m = JOB_CANCEL.match(path)
    if m:
        return reply(200, cancel_job(m.group(1)))
    if path == "/v1/transcribe":
        return reply(*transcribe_request(ctype, body))
    if path == "/v1/enrich":
        return reply(*enrich_request(ctype, body))
    if path == "/v1/speakers":
        try:
            status, _, raw = post(f"{SWAP}/upstream/{SPEAKERS_MODEL}/v1/speakers", body, ctype, ASR_TIMEOUT)
        except Upstream as e:
            return reply(500, {"error": f"Upstream: {e}"})
        handler.send(status, raw)
        return True
    return False

"""Chunks for Parakeet on the GPU.

The GPU Parakeet service pushes a whole request through the encoder at once, so its VRAM grows with the length of the request:
1.2 GB for 30 s, 8.4 GB for 5 minutes (measured on the box, docs/SETUP.md). The `parakeet-gpu` entry sits behind a 2000 MB
gpu-guard, so the router never sends it more than GPU_CHUNK_S seconds at a time: a longer request is cut into pieces (at the
quietest moment near each cut), the pieces go one after the other, and the replies are joined with their times moved back to the
timeline of the whole request. The CPU model takes the whole request as before. Standard library plus numpy.
"""

import io
import os
import wave

import numpy as np

GPU_CHUNK_S = float(os.environ.get("PARAKEET_GPU_CHUNK_S", "30"))
SEARCH_S = 3.0   # a cut is made at the quietest 50 ms in the last SEARCH_S seconds of a piece


def read_wav(data):
    """(samples int16 mono as a numpy array, sample rate) of 16 bit PCM WAV bytes, or None for anything else."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                return None
            frames, channels, rate = w.readframes(w.getnframes()), w.getnchannels(), w.getframerate()
    except (wave.Error, EOFError):
        return None
    samples = np.frombuffer(frames, dtype="<i2")
    return (samples.reshape(-1, channels)[:, 0] if channels > 1 else samples), rate


def wav_bytes(samples, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return buf.getvalue()


def cut_points(samples, rate, limit_s=None):
    """Sample indexes where the audio is cut so no piece is longer than limit_s seconds."""
    limit = int((GPU_CHUNK_S if limit_s is None else limit_s) * rate)
    cuts, start, n = [], 0, len(samples)
    win = max(1, int(0.05 * rate))
    while n - start > limit:
        end = start + limit
        lo = max(start + win, end - int(SEARCH_S * rate))
        seg = np.abs(samples[lo:end].astype(np.float32))
        usable = (len(seg) // win) * win
        if usable >= win:
            energy = seg[:usable].reshape(-1, win).mean(axis=1)
            end = lo + int(np.argmin(energy)) * win + win // 2
        cuts.append(end)
        start = end
    return cuts


def split(file, is_gpu, limit_s=None):
    """[(file tuple, offset seconds)] for one request. One piece, unchanged, when the model is not the GPU one, the file is not
    16 bit WAV (chunks from the router always are), or it is short enough."""
    if not is_gpu:
        return [(file, 0.0)]
    got = read_wav(file[3])
    limit = GPU_CHUNK_S if limit_s is None else limit_s
    if got is None or len(got[0]) <= limit * got[1]:
        return [(file, 0.0)]
    samples, rate = got
    bounds = [0] + cut_points(samples, rate, limit) + [len(samples)]
    name, fname, ctype, _ = file
    return [((name, fname, "audio/wav", wav_bytes(samples[a:b], rate)), a / rate) for a, b in zip(bounds, bounds[1:])]


def duration(pieces):
    """Seconds of audio in the pieces `split` made."""
    last, offset = pieces[-1]
    samples, rate = read_wav(last[3])
    return offset + len(samples) / rate


def merge_transcriptions(replies, offsets):
    """Join OpenAI shaped replies {"text", "words"?}: the texts with a space, the words with their times moved by the offset."""
    out = {"text": " ".join(r.get("text", "").strip() for r in replies if r.get("text", "").strip())}
    if any("words" in r for r in replies):
        out["words"] = [{**w, "start": round(w["start"] + off, 3), "end": round(w["end"] + off, 3)}
                        for r, off in zip(replies, offsets) for w in r.get("words") or []]
    return out


def merge_inference(replies, offsets, total_s):
    """Join CrispASR shaped /inference replies (one segment with tokens in ms) into one segment for the whole request."""
    tokens = [{**k, "t0": k["t0"] + int(round(off * 1000)), "t1": k["t1"] + int(round(off * 1000))}
              for r, off in zip(replies, offsets) for sg in r.get("segments") or [] for k in sg.get("tokens") or []]
    text = " ".join(r.get("text", "").strip() for r in replies if r.get("text", "").strip())
    return {"text": text, "segments": [{"t0": tokens[0]["t0"] if tokens else 0, "t1": int(total_s * 1000), "text": text, "tokens": tokens}]}

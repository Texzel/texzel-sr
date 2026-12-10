"""WP-A2: word times and confidence from CTC frame logits (omniasr) and from cohere's own tokens (English).

The replies are recorded shapes, written from the CrispASR v0.8.54 source (examples/cli/crispasr_server.cpp,
crispasr_output.cpp, crispasr_backend_omniasr.cpp, src/cohere.cpp), not captured on the box:

* /inference answers {"backend", "duration", "segments": [{"t0", "t1" (ms), "text", "tokens": [{"text", "confidence", "t0", "t1"}]}], "text"}.
  `confidence`, `t0` and `t1` are written only when the backend has them. The OpenAI route with response_format=json answers {"text"} only.
* return_logits=true adds "ctc_logits": {"n_frames", "n_vocab", "layout": "frame_major", "normalization": "logits", "vocab", "data"}.
  omniasr CTC gives one segment per request with no tokens; the LLM variant gives a confidence per token and no times;
  cohere gives a confidence per token and times from cross attention (DTW, 80 ms steps).
"""

import io
import json
import math

import pytest

from texzel_sr import router  # noqa: E402
from test_words import ENGLISH, MALAYALAM, TAMIL, ask, stack  # noqa: E402,F401

VOCAB = ["<s>", "<pad>", "</s>", "<unk>", "▁இன்று", "▁காலை", "▁நான்", "▁கடை", "க்கு", "▁போனேன்"]
# the greedy path, one symbol per 20 ms frame (0 is blank)
PATH = [0, 4, 4, 0, 5, 0, 0, 6, 0, 7, 7, 0, 8, 0, 9, 9, 9, 0]


def logits(path=PATH, weak=None, hi=9.0, normalization="logits"):
    """A recorded ctc_logits object for `path`. `weak` maps a frame to the logit its winning symbol has there."""
    rows = []
    for t, sym in enumerate(path):
        row = [0.0] * len(VOCAB)
        row[sym] = (weak or {}).get(t, hi)
        if normalization == "log_probs":
            lse = math.log(sum(math.exp(x) for x in row))
            row = [x - lse for x in row]
        rows.extend(row)
    return {"n_frames": len(path), "n_vocab": len(VOCAB), "layout": "frame_major", "normalization": normalization,
            "vocab": VOCAB, "data": rows}


def peak(logit, v=len(VOCAB)):
    return math.exp(logit) / (math.exp(logit) + v - 1)


def omniasr_reply(text, ctc, t1=360):
    return {"backend": "omniasr", "duration": t1 / 1000, "segments": [{"t0": 0, "t1": t1, "text": text}], "text": text, "ctc_logits": ctc}


# ---- the walker ----
def test_the_path_gives_word_times_and_confidence():
    words = router.ctc_words(logits(weak={12: 2.0, 2: 5.0}))
    assert [w["text"] for w in words] == ["இன்று", "காலை", "நான்", "கடைக்கு", "போனேன்"]
    assert [(w["t0"], w["t1"]) for w in words] == [(20, 60), (80, 100), (140, 160), (180, 260), (280, 340)]
    assert words[0]["p"] == pytest.approx(peak(9.0))      # a piece's peak is its best frame, not the weaker repeat
    assert words[3]["p"] == pytest.approx(peak(2.0))      # a word's p is the lowest of its pieces
    assert words[3]["p"] < 0.5 < words[1]["p"]


def test_log_probs_are_read_too():
    words = router.ctc_words(logits(normalization="log_probs", weak={12: 2.0}))
    assert [w["text"] for w in words][3] == "கடைக்கு" and words[3]["p"] == pytest.approx(peak(2.0))


def test_a_repeated_symbol_after_a_blank_is_a_new_piece():
    ctc = logits(path=[0, 4, 0, 4, 0], hi=9.0)
    assert [w["text"] for w in router.ctc_words(ctc)] == ["இன்று", "இன்று"]


def test_the_offset_moves_every_time():
    assert router.ctc_words(logits(), offset_ms=1000)[0]["t0"] == 1020


def test_special_symbols_are_not_words_and_unusable_input_gives_nothing():
    assert router.ctc_words(logits(path=[1, 2, 3, 0])) == []
    assert router.ctc_words(None) == [] and router.ctc_words({}) == []
    assert router.ctc_words({**logits(), "data": [0.0]}) == []
    assert router.ctc_words({**logits(), "vocab": VOCAB[:3]}) == []


# ---- words_for ----
def test_words_for_prefers_the_ctc_path_over_an_estimate():
    seg = [{"t0": 0, "t1": 360, "text": TAMIL}]
    out = router.words_for(seg, TAMIL, logits(weak={12: 2.0}))
    assert [w["word"] for w in out] == TAMIL.split() and not any(w["est"] for w in out)
    assert out[3] == {"word": "கடைக்கு", "start": 0.18, "end": 0.26, "p": round(peak(2.0), 3), "est": False}


def test_a_repair_that_changed_the_word_count_falls_back_to_estimates():
    seg = [{"t0": 0, "t1": 360, "text": TAMIL}]
    out = router.words_for(seg, "இன்று காலை நான்", logits())
    assert [w["word"] for w in out] == ["இன்று", "காலை", "நான்"] and all(w["est"] and w["p"] is None for w in out)


def test_cohere_tokens_carry_confidence_and_p_is_the_fallback_name():
    toks = [{"text": " the", "confidence": 0.99, "t0": 0, "t1": 160}, {"text": " inv", "confidence": 0.9, "t0": 160, "t1": 320},
            {"text": "oices", "confidence": 0.35, "t0": 320, "t1": 480}, {"text": " old", "p": 0.8, "t0": 480, "t1": 560},
            {"text": " late", "t0": 560, "t1": 640}]
    out = router.words_for([{"t0": 0, "t1": 640, "tokens": toks}], "the invoices old late")
    assert [(w["word"], w["p"], w["est"]) for w in out] == [("the", 0.99, False), ("invoices", 0.35, False), ("old", 0.8, False), ("late", None, False)]
    assert (out[1]["start"], out[1]["end"]) == (0.16, 0.48)


def test_llm_tokens_keep_confidence_but_their_times_are_estimated():
    """The omniasr LLM variant writes a confidence per token and no t0 or t1."""
    toks = [{"text": " the", "confidence": 0.95}, {"text": " invoices", "confidence": 0.4}, {"text": " are", "confidence": 0.9}]
    out = router.words_for([{"t0": 0, "t1": 900, "tokens": toks}], "the invoices are")
    assert [w["p"] for w in out] == [0.95, 0.4, 0.9] and all(w["est"] for w in out)
    assert out[0]["start"] == 0.0 and out[-1]["end"] == 0.9


# ---- through the handler, against recorded replies ----
def test_tamil_words_get_real_times_from_the_logits(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(MALAYALAM, logits(weak={12: 2.0}))
    j, headers = ask(base, extra=[("prefer_scripts", "TAMIL"), ("word_confidence", "1")])
    assert j["text"] == TAMIL and headers["X-Routed-Model"] == "omniasr"
    assert [w["word"] for w in j["words"]] == TAMIL.split()
    assert not any(w["est"] for w in j["words"])
    assert [(w["start"], w["end"]) for w in j["words"]] == [(0.02, 0.06), (0.08, 0.1), (0.14, 0.16), (0.18, 0.26), (0.28, 0.34)]
    assert j["words"][3]["p"] < 0.5 and j["words"][0]["p"] > 0.99
    assert j["language"] == "ta" and "ctc_logits" not in j and "segments" not in j
    asked = [body for path, body in swap.seen if path == "/upstream/omniasr/inference"]
    assert len(asked) == 2 and sum(b"return_logits" in b for b in asked) == 1
    assert not any(b"word_timestamps" in b or b"word_confidence" in b for _, b in swap.seen)


def test_word_timestamps_alone_never_asks_for_logits(stack):
    """With word_timing=off (WP-O7), the 60 MB reply is paid for only with word_confidence=1: the words are estimated without it (WP-12 behaviour)."""
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(MALAYALAM, logits())
    j, _ = ask(base, extra=[("prefer_scripts", "TAMIL"), ("word_timing", "off")])
    assert [w["word"] for w in j["words"]] == TAMIL.split() and all(w["est"] and w["p"] is None for w in j["words"])
    assert all(w["timing_source"] == "own" for w in j["words"])
    assert len([1 for path, _ in swap.seen if path == "/upstream/omniasr/inference"]) == 1
    assert not any(b"return_logits" in body for _, body in swap.seen)


def test_word_confidence_without_word_timestamps_asks_for_nothing(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(TAMIL, logits())
    j, _ = ask(base, words=False, extra=[("word_confidence", "1")])
    assert j == {"text": TAMIL}
    assert not any(b"return_logits" in body for _, body in swap.seen)


# ---- the reply is read as it arrives ----
class Slow(io.RawIOBase):
    """A reply that hands out at most `step` bytes a read, so numbers and keys are cut at every place."""
    def __init__(self, data, step):
        self.data, self.pos, self.step = data, 0, step

    def read(self, n=-1):
        n = self.step if n is None or n < 0 else min(n, self.step)
        out, self.pos = self.data[self.pos:self.pos + n], self.pos + n
        return out


def sorted_reply(ctc, **rest):
    """What CrispASR sends: the server parses its own JSON and dumps it again, so every key is sorted and `data` leads the object."""
    return json.dumps({**rest, "ctc_logits": ctc}, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


@pytest.mark.parametrize("step", [1, 7, 64, 1 << 20])
def test_the_reply_is_parsed_in_blocks_whatever_the_cut(step):
    ctc = logits(weak={12: 2.0})
    got = router.read_logits(Slow(sorted_reply(ctc, text="x", segments=[{"t0": 0, "t1": 360, "text": "x"}]), step), block=step)
    assert list(got) == sorted(ctc) and got["data"].dtype == "float32" and got["data"].shape == (len(ctc["data"]),)
    assert got["data"].tolist() == pytest.approx(ctc["data"]) and got["vocab"] == VOCAB and got["n_frames"] == len(PATH)
    assert [w["text"] for w in router.ctc_words(got)] == ["இன்று", "காலை", "நான்", "கடைக்கு", "போனேன்"]


def test_keys_after_the_data_array_are_read_too():
    ctc = logits()
    raw = json.dumps({"text": "x", "ctc_logits": {k: ctc[k] for k in ("n_frames", "n_vocab", "layout", "normalization", "vocab", "data")}}, separators=(",", ":")).encode()
    got = router.read_logits(Slow(raw, 100), block=100)
    assert got["n_vocab"] == len(VOCAB) and len(router.ctc_words(got)) == 5


def test_a_reply_without_logits_gives_none():
    assert router.read_logits(io.BytesIO(b'{"text":"x","segments":[{"t0":0,"t1":9,"text":"x","tokens":[]}]}')) is None
    assert router.read_logits(io.BytesIO(b"")) is None and router.read_logits(io.BytesIO(b"not json")) is None


def test_a_non_finite_logit_is_read_as_very_unlikely():
    got = router.read_logits(io.BytesIO(b'{"ctc_logits":{"data":[null,1.5,-2e3],"n_frames":1,"n_vocab":3}}'))
    assert got["data"].tolist() == pytest.approx([-1e30, 1.5, -2000.0])


def test_a_reply_that_ends_inside_the_array_is_an_error():
    with pytest.raises(ValueError):
        router.read_logits(io.BytesIO(b'{"ctc_logits":{"data":[1.0,2.0,3'))


def test_the_logits_are_never_held_as_python_floats():
    """A 12 s chunk is 600 frames of 10 288 values. The parse keeps one float32 array, not 6 million float objects."""
    import tracemalloc
    frames, vocab = 60, 10288
    row = ",".join(["-4.5"] * (vocab - 1))
    raw = ('{"ctc_logits":{"data":[' + ",".join(["9.1," + row] * frames) + '],"n_frames":%d,"n_vocab":%d}}' % (frames, vocab)).encode()
    tracemalloc.start()
    got = router.read_logits(io.BytesIO(raw), block=1 << 16)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert got["data"].size == frames * vocab
    assert peak < 3 * got["data"].nbytes + (2 << 20)    # as a list of floats it would be about 32 bytes a value


def test_without_the_field_no_logits_are_asked_for(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(TAMIL, logits())
    j, _ = ask(base, words=False)
    assert j == {"text": TAMIL}
    assert not any(b"return_logits" in body for _, body in swap.seen)


def test_english_never_pays_for_logits_with_word_timing_off(stack):
    """WP-O7: by default the English words are aligned on omniasr frames (test_align.py); with word_timing=off they are not."""
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ENGLISH, "segments": []}
    swap.replies["/upstream/cohere/inference"] = {"backend": "cohere", "duration": 1.0, "text": ENGLISH, "segments": [
        {"t0": 0, "t1": 960, "text": ENGLISH, "tokens": [{"text": " " + w, "confidence": 0.5 + i / 10, "t0": i * 240, "t1": (i + 1) * 240}
                                                           for i, w in enumerate(ENGLISH.split())]}]}
    j, _ = ask(base, extra=[("word_timing", "off")])
    assert [w["p"] for w in j["words"]] == [0.5, 0.6, 0.7, 0.8, 0.9] and not any(w["est"] for w in j["words"])
    assert {w["timing_source"] for w in j["words"]} == {"own"}
    assert not any(b"return_logits" in body for _, body in swap.seen)


def test_a_failed_logits_request_leaves_estimated_words(stack, monkeypatch):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(TAMIL, logits())
    monkeypatch.setattr(router, "ctc_logits", lambda fields, file: None)
    j, _ = ask(base, extra=[("word_confidence", "1")])
    assert [w["word"] for w in j["words"]] == TAMIL.split() and all(w["est"] and w["p"] is None for w in j["words"])


def test_the_llm_variant_asks_for_no_logits(stack):
    base, swap = stack
    toks = [{"text": " " + w, "confidence": 0.9} for w in TAMIL.split()]
    swap.replies["/upstream/omniasr/inference"] = {"text": TAMIL, "segments": [{"t0": 0, "t1": 3000, "text": TAMIL, "tokens": toks}]}
    j, _ = ask(base, extra=[("word_confidence", "1")])
    assert [w["p"] for w in j["words"]] == [0.9] * 5 and all(w["est"] for w in j["words"])
    assert not any(b"return_logits" in body for _, body in swap.seen)


def test_a_reply_is_json_serialisable_and_small(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(TAMIL, logits())
    j, _ = ask(base, extra=[("word_confidence", "1")])
    assert len(json.dumps(j, ensure_ascii=False)) < 2000

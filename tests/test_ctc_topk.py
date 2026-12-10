"""WP-A2c: the compact CTC logits (CrispASR with patches/crispasr/0001: logits_format=topk) and the fallback to the full ones.

recorded/fleurs-ta-1662.topk.json.gz is a real reply: CrispASR v0.8.54 plus the patch, omniASR CTC 3B v2 Q8_0 on a CPU, /inference with
return_logits=true, logits_format=topk, logits_k=64 for FLEURS ta 1662 (10 s, 506 frames, 14 words). recorded/fleurs-ta-1662.words.json
is what router.ctc_words made of the same clip's full logits (46 MB reply) on the same server. bench/topk_compare.py --fixture makes both.
"""

import base64
import gzip
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from texzel_sr import router  # noqa: E402
from test_ctc_words import PATH, VOCAB, Slow, logits, omniasr_reply  # noqa: E402,F401
from test_words import TAMIL, Swap, ask, stack  # noqa: E402,F401

RECORDED = Path(__file__).resolve().parent / "recorded"
CLIP = "fleurs-ta-1662"


def recorded_reply():
    return gzip.decompress((RECORDED / f"{CLIP}.topk.json.gz").read_bytes())


def expected():
    return json.loads((RECORDED / f"{CLIP}.words.json").read_text(encoding="utf-8"))


def encode_topk(ctc, k):
    """What the patched server writes (crispasr_ctc_logits_to_topk_json), made from a dense `ctc_logits` object."""
    T, V = ctc["n_frames"], ctc["n_vocab"]
    grid = np.asarray(ctc["data"], dtype=np.float64).reshape(T, V)
    if ctc["normalization"] != "log_probs":
        top = grid.max(axis=1, keepdims=True)
        grid = grid - (top + np.log(np.exp(grid - top).sum(axis=1, keepdims=True)))
    order = np.argsort(-grid, axis=1, kind="stable")[:, :k]
    body = b"".join(order[t].astype("<i4").tobytes() + grid[t, order[t]].astype("<f4").tobytes() for t in range(T))
    raw = struct.pack("<4s5I", b"CTK1", T, V, k, 8 * k, 0) + body
    return {"format": "topk", "encoding": "base64", "layout": "frame_major", "n_frames": T, "n_vocab": V, "k": k, "stride": 8 * k,
            "normalization": "log_probs", "vocab": ctc["vocab"], "data_b64": base64.b64encode(raw).decode()}


def as_reply(ctc, **rest):
    return json.dumps({**rest, "ctc_logits": ctc}, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


# ---- the recorded reply: the same words as the full logits gave, to 1 ms and 0.01 ----
def test_the_recorded_compact_reply_gives_the_words_of_the_full_logits():
    got = router.read_logits(io.BytesIO(recorded_reply()))
    assert got["n_frames"] == 506 and got["n_vocab"] == 10288 and got["normalization"] == "log_probs" and len(got["vocab"]) == 10288
    words, want = router.ctc_words(got), expected()["words"]
    assert [w["text"] for w in words] == [w["text"] for w in want] and len(words) == 14
    assert max(max(abs(a["t0"] - b["t0"]), abs(a["t1"] - b["t1"])) for a, b in zip(words, want)) <= 1
    assert max(abs(a["p"] - b["p"]) for a, b in zip(words, want)) <= 0.01


@pytest.mark.parametrize("step", [1, 1000, 1 << 20])
def test_the_compact_reply_is_read_in_blocks_whatever_the_cut(step):
    got = router.read_logits(Slow(recorded_reply(), step), block=step)
    assert [w["text"] for w in router.ctc_words(got)] == [w["text"] for w in expected()["words"]]


def test_the_recorded_reply_is_small():
    assert len(recorded_reply()) < 1_000_000   # against 46 MB for the full logits of the same clip


# ---- the format ----
@pytest.mark.parametrize("k", [1, 3, 10])
def test_any_k_gives_the_same_words_as_the_full_logits(k):
    ctc = logits(weak={12: 2.0, 2: 5.0})
    got = router.expand_topk(encode_topk(ctc, k))
    want = router.ctc_words(ctc)
    assert [(w["text"], w["t0"], w["t1"]) for w in router.ctc_words(got)] == [(w["text"], w["t0"], w["t1"]) for w in want]
    assert [w["p"] for w in router.ctc_words(got)] == pytest.approx([w["p"] for w in want], abs=1e-6)


def test_a_piece_that_is_not_listed_can_never_win_and_the_blank_takes_the_frame():
    got = router.expand_topk(encode_topk(logits(), 1))
    grid = got["data"].reshape(got["n_frames"], got["n_vocab"])
    assert got["normalization"] == "log_probs" and grid.argmax(axis=1).tolist() == PATH
    row = grid[1]   # only the winner (4) is listed; every other piece sits below it
    assert row[4] > row[5] == row[0] == row[9]


def test_the_script_rescue_reads_the_compact_form_too():
    ctc = logits()
    sets = [{"TAMIL", "LATIN"}, {"SINHALA", "LATIN"}]
    full, small = router.rescued_words(ctc, sets), router.rescued_words(router.expand_topk(encode_topk(ctc, 4)), sets)
    assert full[0] == small[0] == {"TAMIL", "LATIN"}
    assert [w["text"] for w in full[1]] == [w["text"] for w in small[1]]


@pytest.mark.parametrize("damage", ["magic", "stride", "short"])
def test_a_damaged_compact_reply_is_an_error(damage):
    enc = encode_topk(logits(), 4)
    raw = bytearray(base64.b64decode(enc["data_b64"]))
    if damage == "magic":
        raw[:4] = b"XXXX"
    elif damage == "stride":
        raw[16:20] = struct.pack("<I", 7)
    else:
        raw = raw[:-5]
    with pytest.raises(ValueError):
        router.read_logits(io.BytesIO(as_reply({**enc, "data_b64": base64.b64encode(bytes(raw)).decode()})))


def test_the_dense_form_is_still_read_as_before():
    got = router.read_logits(io.BytesIO(as_reply(logits())))
    assert got["data"].dtype == "float32" and len(router.ctc_words(got)) == 5


# ---- words split at the plain space piece the omniasr vocabulary has (found while recording the reply above) ----
SPACED = ["<s>", "<pad>", "</s>", "<unk>", " ", "அ", "ம", "ா", "க", "ு"]


def spaced(path):
    rows = []
    for sym in path:
        row = [0.0] * len(SPACED)
        row[sym] = 9.0
        rows.extend(row)
    return {"n_frames": len(path), "n_vocab": len(SPACED), "layout": "frame_major", "normalization": "logits", "vocab": SPACED, "data": rows}


def test_a_space_piece_starts_a_new_word():
    words = router.ctc_words(spaced([0, 5, 6, 7, 0, 4, 4, 8, 9, 9, 0, 4, 0]))
    assert [(w["text"], w["t0"], w["t1"]) for w in words] == [("அமா", 20, 80), ("கு", 140, 200)]


# ---- through the handler: ask for the compact form only from an engine that has it ----
REPLY = "/upstream/omniasr/inference"


@pytest.fixture
def engine(stack, monkeypatch):
    base, swap = stack
    monkeypatch.setattr(router, "_topk_probe", [0.0, False])
    monkeypatch.setattr(router, "CTC_TOPK", 64)
    swap.health = {"status": "ok", "backend": "omniasr"}
    swap.gets = []

    def do_GET(self):
        swap.gets.append(self.path)
        body = json.dumps(swap.health).encode()
        self.send_response(200 if swap.health is not None else 503)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    monkeypatch.setattr(Swap, "do_GET", do_GET, raising=False)
    return base, swap


def recorded_text():
    return expected()["text"]


def ask_words(base):
    return ask(base, extra=[("prefer_scripts", "TAMIL"), ("word_confidence", "1")])[0]


def logits_requests(swap):
    return [body for path, body in swap.seen if path == REPLY and b"return_logits" in body]


def test_an_engine_with_the_compact_form_is_asked_for_it_and_the_words_have_real_times(engine):
    base, swap = engine
    swap.health = {"status": "ok", "backend": "omniasr", "features": ["logits_topk"]}
    swap.replies[REPLY] = {"backend": "omniasr", "text": recorded_text(), "segments": [{"t0": 0, "t1": 10140, "text": recorded_text()}],
                           "ctc_logits": json.loads(recorded_reply())["ctc_logits"]}
    j = ask_words(base)
    want = expected()["words"]
    assert [w["word"] for w in j["words"]] == recorded_text().split() and not any(w["est"] for w in j["words"])
    assert max(abs(w["start"] - a["t0"] / 1000) for w, a in zip(j["words"], want)) <= 0.001
    assert max(abs(w["end"] - a["t1"] / 1000) for w, a in zip(j["words"], want)) <= 0.001
    assert max(abs(w["p"] - a["p"]) for w, a in zip(j["words"], want)) <= 0.01
    asked = logits_requests(swap)
    assert len(asked) == 1 and b'name="logits_format"' in asked[0] and b"topk" in asked[0] and b'name="logits_k"' in asked[0]
    assert swap.gets == ["/upstream/omniasr/health"]


def test_the_stock_engine_is_asked_for_the_full_logits_as_before(engine):
    base, swap = engine   # health without features: the v0.8.54 release
    swap.replies[REPLY] = omniasr_reply(recorded_text(), logits())
    ask_words(base)
    asked = logits_requests(swap)
    assert len(asked) == 1 and b"logits_format" not in asked[0] and b"logits_k" not in asked[0]


def test_a_full_reply_to_a_compact_request_is_read_all_the_same(engine):
    """The engine was swapped back to the stock build between the probe and the call: the reply says which form it is."""
    base, swap = engine
    swap.health = {"status": "ok", "features": ["logits_topk"]}
    swap.replies[REPLY] = omniasr_reply(TAMIL, logits(weak={12: 2.0}))
    j = ask_words(base)
    assert not any(w["est"] for w in j["words"]) and j["words"][3]["p"] < 0.5
    assert b"topk" in logits_requests(swap)[0]


def test_an_unreachable_or_old_engine_probe_is_not_remembered(engine):
    base, swap = engine
    swap.health = None   # 503: no features, and no answer worth keeping
    assert router.engine_has_topk() is False
    swap.health = {"features": ["logits_topk"]}
    assert router.engine_has_topk() is True
    swap.health = {}
    assert router.engine_has_topk() is True   # kept for TOPK_RECHECK seconds
    router._topk_probe[0] -= router.TOPK_RECHECK + 1
    assert router.engine_has_topk() is False


def test_ctc_topk_zero_never_asks(engine, monkeypatch):
    base, swap = engine
    monkeypatch.setattr(router, "CTC_TOPK", 0)
    swap.health = {"features": ["logits_topk"]}
    swap.replies[REPLY] = omniasr_reply(recorded_text(), logits())
    ask_words(base)
    assert swap.gets == [] and b"logits_format" not in logits_requests(swap)[0]


def test_a_damaged_compact_reply_leaves_estimated_words(engine):
    base, swap = engine
    swap.health = {"features": ["logits_topk"]}
    bad = {**encode_topk(logits(), 4), "data_b64": base64.b64encode(b"CTK1short").decode()}
    swap.replies[REPLY] = omniasr_reply(TAMIL, bad)
    j = ask_words(base)
    assert len(j["words"]) == 5 and all(w["est"] and w["p"] is None for w in j["words"])

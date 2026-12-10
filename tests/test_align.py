"""WP-O7: word timing. Forced alignment of the final text on omniASR CTC frames (ctc_self), the cut pad, the optional MMS aligner.

The recorded clip is the same real reply as test_ctc_topk.py (FLEURS ta 1662, 506 frames, 14 words, CrispASR v0.8.54 with the topk
patch). Its greedy words are the model's own spikes, so a forced alignment of the same text must land close to them.
The synthetic frames use a character vocabulary like the real one (one piece per character, a space piece, blank 0).
"""

import io
import json

import numpy as np
import pytest

from texzel_sr import align  # noqa: E402
from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402
from test_ctc_topk import expected, recorded_reply  # noqa: E402
from test_words import ENGLISH, ask, stack  # noqa: E402,F401

CHARS = ["<s>", "<pad>", "</s>", "<unk>", " "] + list("abcdehiklmnoprstuvwy") + list("ABC")
ID = {c: i for i, c in enumerate(CHARS)}


def frames(spec, hi=8.0):
    """CTC frames (log probabilities) for `spec`: a string with one symbol per 20 ms frame, "_" is the blank."""
    rows = []
    for ch in spec:
        row = np.zeros(len(CHARS))
        row[0 if ch == "_" else ID[ch]] = hi
        row = row - np.log(np.exp(row).sum())
        rows.append(row)
    return {"n_frames": len(spec), "n_vocab": len(CHARS), "normalization": "log_probs", "vocab": CHARS,
            "data": np.concatenate(rows).astype(np.float32)}


# ---- the aligner ----
def test_words_get_the_frames_of_their_letters():
    # "hi" holds frames 2..4 and "there" frames 10..20; the space piece is never heard, so its label takes a blank frame
    ctc = frames("__hhi_____ttthheerree__")
    assert align.ctc_self(ctc, ["hi", "there"]) == [(40, 100), (200, 420)]


def test_the_start_of_a_word_is_its_first_letter_frame_and_the_end_the_frame_after_its_last():
    ctc = frames("__a_____b___")
    assert align.ctc_self(ctc, ["a", "b"]) == [(40, 60), (160, 180)]


def test_case_follows_the_letter_the_model_is_sure_of():
    ctc = frames("__A__")
    assert align.ctc_self(ctc, ["a"]) == [(40, 60)]   # the model wrote a capital: "a" is forced onto the frames of "A"


def test_a_word_with_no_letter_the_model_writes_is_filled_in_between_its_neighbours():
    ctc = frames("_a___b_c___")
    got = align.ctc_self(ctc, ["a", "42", "c"])
    assert got is not None and got[0][1] <= got[1][0] < got[1][1] <= got[2][0] + 1 and got[0][0] == 20


def test_nothing_to_align_gives_none():
    assert align.ctc_self(frames("_a_"), ["42", "!!"]) is None          # no letter the model writes
    assert align.ctc_self(frames("_a_"), ["aaaa", "bbbb"]) is None      # fewer frames than letters
    assert align.ctc_self(None, ["a"]) is None and align.ctc_self({}, ["a"]) is None
    assert align.ctc_self(frames("_a_"), []) is None


def test_logits_are_normalised_like_log_probabilities():
    ctc = frames("__h_i__")
    plain = {**ctc, "normalization": "logits", "data": ctc["data"] + 3.0}   # a constant shift of a row is a log softmax of the same row
    assert align.ctc_self(plain, ["hi"]) == align.ctc_self(ctc, ["hi"])


def test_the_frame_offset_moves_every_time():
    ctc = frames("__a_")
    assert align.ctc_self(ctc, ["a"], 1000)[0][0] == align.ctc_self(ctc, ["a"])[0][0] + 1000


def test_the_same_letter_twice_in_a_row_needs_a_frame_between():
    ctc = frames("_l_l_")
    got = align.ctc_self(ctc, ["ll"])
    assert got == [(20, 80)]


# ---- the recorded clip ----
def clip():
    ctc = router.read_logits(io.BytesIO(recorded_reply()))
    return ctc, [w["text"] for w in expected()["words"]], expected()["words"]


def test_the_recorded_clip_aligns_to_the_models_own_spikes():
    ctc, words, own = clip()
    got = align.ctc_self(ctc, words)
    assert got is not None and len(got) == len(words) == 14
    starts = [abs(a - w["t0"]) for (a, _), w in zip(got, own)]
    assert sum(d <= 60 for d in starts) >= 12 and float(np.median(starts)) <= 40
    assert all(a < b for a, b in got) and all(got[i][1] <= got[i + 1][0] for i in range(len(got) - 1))
    assert got[0][0] >= 0 and got[-1][1] <= ctc["n_frames"] * 20


def test_the_recorded_clip_still_aligns_when_the_text_is_changed_a_little():
    ctc, words, _ = clip()
    words = list(words)
    words[4] = words[4][:-2]   # a correction of the transcript: a word that is not exactly what the model heard
    got = align.ctc_self(ctc, words)
    assert got is not None and len(got) == 14 and all(a < b for a, b in got)


# ---- the cut pad ----
def test_a_cut_has_40_ms_before_and_80_ms_after():
    words = align.pad_cuts([{"start": 1.0, "end": 1.5}, {"start": 3.0, "end": 3.4}])
    assert (words[0]["cut_start"], words[0]["cut_end"]) == (0.96, 1.58)
    assert (words[1]["cut_start"], words[1]["cut_end"]) == (2.96, 3.48)


def test_a_short_pause_is_shared_so_two_cuts_never_overlap():
    words = align.pad_cuts([{"start": 0.0, "end": 1.0}, {"start": 1.06, "end": 2.0}])   # 60 ms between, the pads want 120
    assert words[0]["cut_end"] == pytest.approx(1.04, abs=0.001) and words[1]["cut_start"] == pytest.approx(1.04, abs=0.001)


def test_touching_words_get_no_pad_between_them_and_the_edges_are_bounded():
    words = align.pad_cuts([{"start": 0.01, "end": 1.0}, {"start": 1.0, "end": 2.0}], ceil=2.05)
    assert words[0]["cut_start"] == 0.0 and words[0]["cut_end"] == 1.0 == words[1]["cut_start"] and words[1]["cut_end"] == 2.05


# ---- modes ----
def test_the_default_is_ctc_self_and_a_bad_value_is_ignored_in_the_environment(monkeypatch):
    monkeypatch.delenv("WORD_TIMING", raising=False)
    assert align.default_mode() == "ctc_self"
    monkeypatch.setenv("WORD_TIMING", "mms")
    assert align.default_mode() == "mms"
    monkeypatch.setenv("WORD_TIMING", "banana")
    assert align.default_mode() == "ctc_self"


def test_an_unknown_mode_is_a_bad_request():
    with pytest.raises(align.BadMode, match="word_timing must be one of"):
        align.mode_from([("word_timing", "banana")])
    assert align.mode_from([("word_timing", "OFF")]) == "off" and align.mode_from([]) == "ctc_self"


def test_mms_is_off_unless_the_owner_turned_it_on(monkeypatch):
    monkeypatch.setattr(align, "MMS_SWITCH", False)
    with pytest.raises(align.BadMode, match="CC BY-NC 4.0"):
        align.mode_from([("word_timing", "mms")])


def test_mms_fails_plainly_when_the_model_is_not_downloaded(monkeypatch, tmp_path):
    monkeypatch.setattr(align, "MMS_SWITCH", True)
    monkeypatch.setattr(align, "MMS_FILE", str(tmp_path / "mms-fa.pt"))
    with pytest.raises(align.Unavailable, match="MMS_ALIGN_FILE"):
        align.mode_from([("word_timing", "mms")])
    (tmp_path / "mms-fa.pt").write_bytes(b"x")
    assert align.mode_from([("word_timing", "mms")]) == "mms"


def test_retime_tags_every_word_and_never_changes_the_text():
    own = [{"word": "hi", "start": 0.5, "end": 0.9, "p": 0.9, "est": True}, {"word": "there", "start": 1.0, "end": 1.4, "p": None, "est": True}]
    ctc = frames("__hhi_____tthhere__")
    timed = align.retime(own, "ctc_self", ctc)
    assert [w["word"] for w in timed] == ["hi", "there"] and {w["timing_source"] for w in timed} == {"ctc_self"}
    assert not any(w["est"] for w in timed) and timed[0]["p"] == 0.9 and timed[0]["start"] == 0.04
    assert [w["timing_source"] for w in align.retime(own, "off")] == ["own", "own"] and own[0]["start"] == 0.5
    assert [w["timing_source"] for w in align.retime(own, "ctc_self", None)] == ["own", "own"]   # no frames: the model's own times
    assert align.retime([], "ctc_self", ctc) == []


# ---- through the handler ----
OMNI = "/upstream/omniasr/inference"
COHERE = "/upstream/cohere/inference"


def clip_reply():
    reply = json.loads(recorded_reply())
    reply["segments"] = [{"t0": 0, "t1": 10000, "text": reply.get("text") or expected()["text"]}]
    reply["text"] = expected()["text"]
    return reply


def test_omniasr_words_are_aligned_on_the_frames_by_default(stack):
    base, swap = stack
    swap.replies[OMNI] = clip_reply()
    j, _ = ask(base)
    own = expected()["words"]
    assert [w["word"] for w in j["words"]] == [w["text"] for w in own]
    assert {w["timing_source"] for w in j["words"]} == {"ctc_self"} and not any(w["est"] for w in j["words"])
    assert sum(abs(w["start"] * 1000 - o["t0"]) <= 60 for w, o in zip(j["words"], own)) >= 12
    assert all(w["start"] < w["end"] for w in j["words"]) and j["words"][0]["p"] is not None
    assert sum(b"return_logits" in body for path, body in swap.seen if path == OMNI) == 1   # the frames, one extra call
    assert all(b"word_timing" not in body for _, body in swap.seen)


def test_word_timing_off_is_the_old_reply_with_the_source_tagged_own(stack):
    base, swap = stack
    swap.replies[OMNI] = clip_reply()
    j, _ = ask(base, extra=[("word_timing", "off")])
    assert {w["timing_source"] for w in j["words"]} == {"own"} and all(w["est"] for w in j["words"])
    assert not any(b"return_logits" in body for _, body in swap.seen)


def test_cohere_english_text_is_aligned_on_omniasr_frames(stack):
    """Cohere's own times are late. The final English text is aligned on the CTC frames of omniASR, which is loaded in the ASR
    stage already (it probes every chunk first). Only calls to the two ASR models, nothing else."""
    base, swap = stack
    ctc = frames("_" * 3 + "tthheee_iinvoicees_aarree_ssttill_uunpaiid")
    swap.replies[OMNI] = {"text": ENGLISH, "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH}], "ctc_logits": {
        "n_frames": ctc["n_frames"], "n_vocab": ctc["n_vocab"], "normalization": "log_probs", "vocab": CHARS,
        "data": [float(x) for x in ctc["data"]]}}
    swap.replies[COHERE] = {"backend": "cohere", "duration": 1.2, "text": ENGLISH, "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH, "tokens": [
        {"text": ("" if i == 0 else " ") + w, "t0": i * 240, "t1": i * 240 + 200, "confidence": 0.95} for i, w in enumerate(ENGLISH.split())]}]}
    swap.replies["/v1/audio/transcriptions"] = {"text": ENGLISH}
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "cohere" and j["text"] == ENGLISH
    assert [w["word"] for w in j["words"]] == ENGLISH.split()
    assert {w["timing_source"] for w in j["words"]} == {"ctc_self"}
    assert j["words"][0]["start"] == 0.06 and j["words"][0]["p"] == 0.95   # the model's probability is kept, the time is the frames'
    assert {p for p, _ in swap.seen} <= {OMNI, COHERE, "/upstream/omniasr/health"}
    assert sum(b"return_logits" in body for path, body in swap.seen if path == OMNI) == 1


def test_cohere_words_keep_their_own_times_when_the_frames_cannot_be_read(stack):
    base, swap = stack
    swap.replies[OMNI] = {"text": ENGLISH, "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH}]}   # no ctc_logits in the reply
    swap.replies[COHERE] = {"backend": "cohere", "duration": 1.2, "text": ENGLISH, "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH, "tokens": [
        {"text": ("" if i == 0 else " ") + w, "t0": i * 240, "t1": i * 240 + 200, "confidence": 0.95} for i, w in enumerate(ENGLISH.split())]}]}
    j, _ = ask(base)
    assert {w["timing_source"] for w in j["words"]} == {"own"} and j["words"][2]["start"] == 0.48


def test_a_bad_word_timing_is_a_400_and_mms_without_the_switch_is_a_400(stack, monkeypatch):
    base, swap = stack
    swap.replies[OMNI] = clip_reply()
    for value in ("banana", "mms"):
        with pytest.raises(Exception) as e:
            ask(base, extra=[("word_timing", value)])
        assert e.value.code == 400 and b"word_timing" in e.value.read()
    assert not swap.seen   # nothing was sent to a model


def test_mms_without_its_model_is_a_503_that_names_the_licence(stack, monkeypatch, tmp_path):
    base, swap = stack
    monkeypatch.setattr(align, "MMS_SWITCH", True)
    monkeypatch.setattr(align, "MMS_FILE", str(tmp_path / "missing.pt"))
    with pytest.raises(Exception) as e:
        ask(base, extra=[("word_timing", "mms")])
    body = json.loads(e.value.read())
    assert e.value.code == 503 and "CC BY-NC 4.0" in body["error"] and "MMS_ALIGN_FILE" in body["error"]
    assert not swap.seen


def test_mms_words_come_from_the_aligner_service(stack, monkeypatch, tmp_path):
    base, swap = stack
    model = tmp_path / "mms-fa.pt"
    model.write_bytes(b"x")
    monkeypatch.setattr(align, "MMS_SWITCH", True)
    monkeypatch.setattr(align, "MMS_FILE", str(model))
    monkeypatch.setattr(align, "SWAP", router.SWAP)
    swap.replies[OMNI] = {"text": "hi there", "segments": []}   # not Latin enough to matter: the router sends English to cohere
    swap.replies[COHERE] = {"backend": "cohere", "duration": 1.0, "text": "hi there", "segments": [{"t0": 0, "t1": 1000, "text": "hi there", "tokens": [
        {"text": "hi", "t0": 0, "t1": 300, "confidence": 0.9}, {"text": " there", "t0": 400, "t1": 900, "confidence": 0.9}]}]}
    swap.replies["/v1/audio/transcriptions"] = {"text": "hi there"}
    swap.replies["/upstream/mms-align/v1/align"] = {"words": [{"start": 0.05, "end": 0.3}, {"start": 0.45, "end": 0.95}]}
    j, _ = ask(base, extra=[("word_timing", "mms")])
    assert [(w["word"], w["start"], w["end"], w["timing_source"]) for w in j["words"]] == [("hi", 0.05, 0.3, "mms"), ("there", 0.45, 0.95, "mms")]
    assert not any(b"return_logits" in body for path, body in swap.seen if path == OMNI)   # mms needs no CTC frames


def test_the_mms_service_gone_is_a_503_with_no_silent_fallback(monkeypatch, tmp_path):
    model = tmp_path / "mms-fa.pt"
    model.write_bytes(b"x")
    monkeypatch.setattr(align, "MMS_SWITCH", True)
    monkeypatch.setattr(align, "MMS_FILE", str(model))
    monkeypatch.setattr(align, "SWAP", "http://127.0.0.1:9")
    with pytest.raises(align.Unavailable, match="did not answer"):
        align.mms_spans(b"RIFF", ["hi"])


# ---- the long recording ----
def test_a_transcription_carries_timing_source_and_cut_times():
    words = [{"word": "hi", "start": 0.5, "end": 0.9, "lang": "en", "timing_source": "ctc_self"},
             {"word": "there", "start": 1.0, "end": 1.4, "lang": "en", "timing_source": "ctc_self"}]
    out = longform.public_segments(longform.build_segments(words))
    assert [(w["text"], w["timing_source"], w["cut_start"], w["cut_end"]) for w in out[0]["words"]] == [
        ("hi", "ctc_self", 0.46, 0.967), ("there", "ctc_self", 0.967, 1.48)]   # the 100 ms pause is shared 80:40, not padded by 120
    assert {"start", "end", "text"} <= set(out[0]["words"][0])   # the old fields are still there


def test_chunk_words_keep_the_source_and_estimates_say_own():
    heard = [{"word": "hi", "start": 0.1, "end": 0.3, "timing_source": "mms"}, {"word": "there", "start": 0.4, "end": 0.9}]
    assert [w["timing_source"] for w in longform.chunk_words("hi there", heard, 10.0, 11.0, "en")] == ["mms", "own"]
    assert {w["timing_source"] for w in longform.chunk_words("hi there", [], 10.0, 11.0, "en")} == {"own"}


def test_enrich_keeps_the_source_of_the_words_it_was_sent():
    segments = [{"start": 0, "end": 2, "text": "hi there", "language": "en", "words": [
        {"start": 0.1, "end": 0.3, "text": "hi", "timing_source": "ctc_self"}, {"start": 0.4, "end": 0.9, "text": "there"}]}]
    assert [w["timing_source"] for w in longform.segments_to_words(segments)] == ["ctc_self", "own"]


def test_asr_chunk_sends_the_mode_to_the_chunk_route_only(monkeypatch):
    seen = []

    def post(url, body, ctype, timeout, retries=0):
        seen.append((url, body))
        return 200, {}, b'{"text": "hi", "words": []}'

    monkeypatch.setattr(longform, "post", post)
    longform.asr_chunk(b"RIFF", timing="off")
    longform.asr_chunk(b"RIFF")
    longform.asr_chunk(b"RIFF", model="other", timing="off")
    assert b'name="word_timing"' in seen[0][1] and b'name="word_timing"' not in seen[1][1] and b'name="word_timing"' not in seen[2][1]


def test_health_reports_the_word_timing_settings():
    h = longform.health()["word_timing"]
    assert h["default"] == "ctc_self" and set(h["modes"]) == {"ctc_self", "mms", "off"} and h["pad_ms"] == {"before": 40, "after": 80}
    assert h["mms_enabled"] is False and "CC BY-NC 4.0" in h["mms_licence"]

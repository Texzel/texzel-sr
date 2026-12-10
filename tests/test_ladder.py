"""The out of memory ladder (ladder.py) with injected out of memory errors, and Parakeet's 30 s chunks (gpuchunks.py).

Rungs: 0 first, 1 retry after a wait, 2 smaller model, 3 processor, 4 wait (HTTP 503 "no room"). The recording is never lost:
a job that ends on a rung still answers 200 with the text, and a job with no rung left answers 503, not 500.

Run: pytest"""

import io
import json

import numpy as np
import pytest

from texzel_sr import gpuchunks  # noqa: E402
from texzel_sr import ladder  # noqa: E402
from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402
from test_longform import TAMIL, front, stack, tones, transcribe  # noqa: E402,F401  (stack and front are fixtures)

OOM_BODY = {"error": "CUDA error: out of memory"}
SPEAKERS_OOM = {"error": "MemoryError: batch_size (32) is probably too large"}


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(ladder, "RETRY_WAIT_S", 0.0)
    monkeypatch.setattr(ladder, "_breaker", {})
    monkeypatch.setattr(longform, "ASR_SMALLER_MODEL", "")
    monkeypatch.setattr(longform, "ASR_CPU_MODEL", "")
    monkeypatch.setattr(longform, "TRANSLATE_SMALLER_MODEL", "")
    monkeypatch.setattr(longform, "TRANSLATE_CPU_MODEL", "")
    monkeypatch.setattr(longform.devices, "nvidia_free_mb", lambda: 9000)


def failing(times, result="ok", log=None):
    """A stage call that has no room `times` times, then answers."""
    state = {"n": 0}

    def fn():
        state["n"] += 1
        if log is not None:
            log.append(state["n"])
        if state["n"] <= times:
            raise ladder.NoRoom("no room")
        return result
    return fn


# ---- reading a reply ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["CUDA error: out of memory", "cudaMalloc failed: out of memory",
                                   "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 3000 MiB failed",
                                   "torch.OutOfMemoryError: CUDA out of memory", "MemoryError: batch_size (32) is probably too large",
                                   "upstream command exited unexpectedly: exit status 75", '{"error": "no room"}'])
def test_known_out_of_memory_lines_are_no_room(text):
    assert ladder.is_no_room(500, text.encode())


def test_other_errors_are_not_no_room():
    assert not ladder.is_no_room(500, b"KeyError: 'turns'")
    assert not ladder.is_no_room(400, b"out of memory")   # a bad request is not about the card
    assert not ladder.is_no_room(502, b"bad gateway")


def test_a_model_that_exits_while_loading_is_no_room_whatever_the_free_memory_says_now():
    # the squeeze may be over when the reply is read (W5 2026-11-28): the guard refused it, so the ladder retries
    assert ladder.is_no_room(502, b"upstream command exited prematurely", free_mb=900, need_mb=1500)
    assert ladder.is_no_room(502, b"upstream command exited prematurely", free_mb=9000, need_mb=1500)
    assert ladder.is_no_room(502, b"upstream command exited prematurely", free_mb=None, need_mb=1500)


def test_a_smaller_model_that_is_named_nowhere_is_no_room_too():
    # found on the box (W5): the refusal of the 1B model was a plain 500, so the ladder never reached the processor; and with the card
    # free again at the moment the reply was read, the refusal of the first model became an empty text with HTTP 200
    body = b'{"error":"unspecific error: upstream command exited prematurely"}'
    for free in (800, 2000, 9000, None):
        with pytest.raises(ladder.NoRoom):
            ladder.check(500, body, "omniasr-1b", lambda: free)


def test_check_raises_only_for_no_room():
    ladder.check(200, b"")
    ladder.check(500, b"KeyError")
    with pytest.raises(ladder.NoRoom):
        ladder.check(500, b"out of memory", "speakers")


# ---- climb ---------------------------------------------------------------------------------------------------------------
def test_a_stage_that_fits_stays_on_rung_0():
    out = ladder.climb("speakers", lambda: "turns", label="pyannote", smaller=[("batch 4", lambda: "no")])
    assert (out.result, out.rung, out.rung_name) == ("turns", 0, "first")


def test_rung_1_waits_then_tries_the_same_model_once_more():
    waits, journal = [], ladder.Journal()
    out = ladder.climb("speakers", failing(1, "turns"), label="pyannote", journal=journal, sleep=waits.append, wait_s=10)
    assert (out.result, out.rung, out.rung_name) == ("turns", 1, "retry") and waits == [10]
    assert journal.report()["degraded"] is False   # only rung 2 and above are a lower quality answer


def test_rung_2_uses_the_next_smaller_model_in_order():
    def full():
        raise ladder.NoRoom("x")
    out = ladder.climb("speakers", failing(5), label="pyannote", smaller=[("batch 4", full), ("batch 1", lambda: "turns")],
                       sleep=lambda s: None, note=lambda m: None)
    assert (out.result, out.rung, out.rung_name, out.model) == ("turns", 2, "smaller", "batch 1")


def test_rung_3_runs_the_stage_on_the_processor():
    journal, lines = ladder.Journal(), []
    out = ladder.climb("text", failing(9), label="gemma4-e4b", smaller=[("gemma4-e2b", failing(9))], cpu=("gemma on the CPU", lambda: "english"),
                       journal=journal, sleep=lambda s: None, note=lines.append)
    assert (out.result, out.rung_name) == ("english", "cpu")
    report = journal.report()
    assert report["rung"] == 3 and report["degraded"] is True
    assert report["steps"][-1]["message"] == "The GPU ran out of memory. Texzel used the processor. This takes longer."
    assert any("waiting" in line and "once more" in line for line in lines) and any("rung 3 (cpu)" in line for line in lines)   # every step is logged


def test_no_rung_left_raises_no_room_with_the_whole_report():
    with pytest.raises(ladder.NoRoom) as e:
        ladder.climb("speakers", failing(99), label="pyannote", smaller=[("batch 1", failing(99))], cpu=("cpu", failing(99)),
                     sleep=lambda s: None, note=lambda m: None)
    report = e.value.report
    assert report["rung"] == 4 and report["rung_name"] == "wait" and [s["rung_name"] for s in report["steps"]] == ["first", "retry", "smaller", "cpu"]
    status, body = ladder.no_room_reply(e.value)
    assert status == 503 and body["state"] == "waiting_for_gpu"


def test_an_error_that_is_not_out_of_memory_is_not_retried():
    calls = []

    def broken():
        calls.append(1)
        raise ValueError("bad audio")
    with pytest.raises(ValueError):
        ladder.climb("speakers", broken, sleep=lambda s: None)
    assert calls == [1]


def test_three_out_of_memory_errors_in_an_hour_mark_the_setup_as_not_fitting():
    assert ladder.breaker()["fits"] is True
    for t in (0, 100, 200):
        ladder.record_oom("speakers", now=t)
    assert ladder.breaker(now=300) == {"oom_last_hour": {"speakers": 3}, "fits": False}
    assert ladder.breaker(now=4000)["fits"] is True   # the window is one hour


# ---- through the long recording job ---------------------------------------------------------------------------------------
def tamil(stack):
    stack.asr_replies += [(TAMIL, [], "other")]


def test_speakers_out_of_memory_climbs_to_a_smaller_batch_and_the_job_still_answers_200(front, stack):
    tamil(stack)
    stack.speaker_script = [(500, SPEAKERS_OOM), (500, SPEAKERS_OOM),
                            (200, {"turns": [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"}], "count": 1, "duration": 3.0, "seconds": 1.0})]
    status, j = transcribe(front, tones([(120, 3)]), vad="false", speakers="true")
    assert status == 200 and j["speakers"]["count"] == 1 and j["text"]   # the finished ASR chunks are not lost
    assert j["ladder"]["rung"] == 2 and j["ladder"]["degraded"] is True
    step = j["ladder"]["steps"][-1]
    assert step["stage"] == "speakers" and step["model"] == "pyannote, embedding batch 4" and step["outcome"] == "ok"
    assert [dict(f).get("embedding_batch") for f, _ in stack.speaker_calls] == [None, None, "4"]   # first, retry, then batch 4


def test_speakers_walk_down_the_batches_then_the_processor(front, stack):
    tamil(stack)
    ok = (200, {"turns": [], "count": 0, "duration": 3.0, "seconds": 1.0})
    stack.speaker_script = [(500, SPEAKERS_OOM)] * 4 + [ok]   # first, retry, batch 4, batch 1 fail; the processor answers
    status, j = transcribe(front, tones([(120, 3)]), vad="false", speakers="true")
    assert status == 200 and j["ladder"]["rung"] == 3
    sent = [dict(f) for f, _ in stack.speaker_calls]
    assert [f.get("embedding_batch") for f in sent] == [None, None, "4", "1", None] and sent[-1]["device"] == "cpu"


def test_with_no_rung_left_the_job_is_a_503_no_room_not_a_500(front, stack):
    tamil(stack)
    stack.speaker_script = [(500, SPEAKERS_OOM)] * 9
    status, j = transcribe(front, tones([(120, 3)]), vad="false", speakers="true")
    assert status == 503 and j["error"] == "no room" and j["state"] == "waiting_for_gpu" and j["ladder"]["rung"] == 4
    assert ladder.breaker()["oom_last_hour"]["speakers"] == 5


def test_translation_out_of_memory_uses_the_smaller_model_when_one_is_named(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "TRANSLATE_SMALLER_MODEL", "gemma4-e2b")
    tamil(stack)
    stack.chat_script = [(500, OOM_BODY), (500, OOM_BODY)]
    status, j = transcribe(front, tones([(120, 3)]), vad="false", translate="true")
    assert status == 200 and j["translation"]["text"] == "EN " + TAMIL and j["ladder"]["rung"] == 2
    assert [c["model"] for c in stack.chat_calls] == ["gemma4-e4b", "gemma4-e4b", "gemma4-e2b"]


def test_a_chunk_that_runs_out_of_memory_is_read_again_on_the_smaller_then_the_cpu_model(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "ASR_SMALLER_MODEL", "omniasr-1b")
    monkeypatch.setattr(longform, "ASR_CPU_MODEL", "omniasr-cpu")
    stack.asr_script = [(503, {"error": "no room"})] * 3   # first, retry, the smaller one
    stack.asr_replies += [(TAMIL, [], "other")]
    status, j = transcribe(front, tones([(120, 3)]), vad="false")
    assert status == 200 and j["text"] == TAMIL and j["ladder"]["rung"] == 3
    assert [f["model"] for f, _ in stack.asr] == ["auto", "auto", "omniasr-1b", "omniasr-cpu"]


def test_a_failure_that_is_not_memory_is_still_a_500(front, stack):
    stack.speaker_script = [(500, {"error": "KeyError: turns"})]
    tamil(stack)
    status, j = transcribe(front, tones([(120, 3)]), vad="false", speakers="true")
    assert status == 500 and len(stack.speaker_calls) == 1


# ---- the chunk route answers 503 for an upstream with no room --------------------------------------------------------------
def test_the_chunk_route_answers_503_when_the_model_has_no_room(monkeypatch, front):
    def no_room(*a, **k):
        raise ladder.NoRoom("omniasr has no room on the card")
    monkeypatch.setattr(router, "probe", no_room)
    ctype, body = router.build_multipart([("model", "auto"), ("response_format", "json")], ("file", "c.wav", "audio/wav", b"RIFF"))
    req = longform.urllib.request.Request(front + "/v1/audio/transcriptions", data=body, headers={"Content-Type": ctype})
    with pytest.raises(longform.urllib.error.HTTPError) as e:
        longform.urllib.request.urlopen(req)
    assert e.value.code == 503 and json.loads(e.value.read())["error"] == "no room"


# ---- the device that really ran -------------------------------------------------------------------------------------------
def test_the_reply_names_the_device_that_ran(monkeypatch):
    monkeypatch.setattr(router.align, "CPU_ENGLISH", True)
    monkeypatch.setattr(router, "EN_MODEL", "parakeet")   # PROFILE=cpu-english
    assert router.routed("en", "parakeet-gpu")["X-Device"] == "gpu"
    assert router.routed("en", "parakeet")["X-Device"] == "cpu"   # en_call returns the CPU model after a GPU failure
    monkeypatch.setattr(router.align, "CPU_ENGLISH", False)
    assert "X-Device" not in router.routed("en", "cohere")


# ---- Parakeet on the GPU gets 30 s at a time ------------------------------------------------------------------------------
def wav_of(seconds, rate=16000, level=3000):
    samples = (np.sin(np.arange(int(seconds * rate)) * 0.05) * level).astype("<i2")
    return gpuchunks.wav_bytes(samples, rate)


def test_a_5_minute_request_is_cut_into_pieces_of_30_seconds_or_less():
    pieces = gpuchunks.split(("file", "a.wav", "audio/wav", wav_of(300)), True)
    assert 10 <= len(pieces) <= 11
    sizes = [len(gpuchunks.read_wav(f[3])[0]) / 16000 for f, _ in pieces]
    assert max(sizes) <= 30.0 and sum(sizes) == pytest.approx(300.0, abs=0.01)
    assert [o for _, o in pieces][0] == 0.0 and gpuchunks.duration(pieces) == pytest.approx(300.0, abs=0.01)


def test_short_requests_and_the_cpu_model_are_not_cut():
    short = ("file", "a.wav", "audio/wav", wav_of(20))
    assert gpuchunks.split(short, True) == [(short, 0.0)]
    long = ("file", "a.wav", "audio/wav", wav_of(120))
    assert gpuchunks.split(long, False) == [(long, 0.0)]
    odd = ("file", "a.mp3", "audio/mpeg", b"not a wav")
    assert gpuchunks.split(odd, True) == [(odd, 0.0)]


def test_a_cut_falls_in_the_quietest_moment_near_the_limit():
    rate = 16000
    samples = (np.sin(np.arange(rate * 70) * 0.05) * 8000).astype("<i2")
    samples[int(28.5 * rate):int(28.7 * rate)] = 0   # a pause just before 30 s
    cut = gpuchunks.cut_points(samples, rate)[0]
    assert 28.5 * rate <= cut <= 28.7 * rate


def test_replies_are_joined_with_their_times_moved_back():
    got = gpuchunks.merge_transcriptions([{"text": "one two", "words": [{"word": "one", "start": 0.0, "end": 0.5, "p": 0.9}]},
                                          {"text": "three", "words": [{"word": "three", "start": 1.0, "end": 1.5, "p": 0.8}]}], [0.0, 30.0])
    assert got["text"] == "one two three" and got["words"][1]["start"] == 31.0 and got["words"][1]["end"] == 31.5

    def tok(t, a, b):
        return {"text": t, "t0": a, "t1": b, "p": 0.9}
    inf = gpuchunks.merge_inference([{"text": "a", "segments": [{"tokens": [tok(" a", 0, 400)]}]},
                                     {"text": "b", "segments": [{"tokens": [tok(" b", 100, 500)]}]}], [0.0, 29.5], 59.0)
    assert inf["text"] == "a b" and inf["segments"][0]["tokens"][1]["t0"] == 29600 and inf["segments"][0]["t1"] == 59000


def test_the_router_sends_the_gpu_parakeet_pieces_of_30_seconds(monkeypatch):
    seen = []

    def fake(fields, file, model, extra=(), lang="en"):
        seen.append((model, len(gpuchunks.read_wav(file[3])[0]) / 16000))
        return io.BytesIO(json.dumps({"text": "x", "segments": [{"tokens": [{"text": " x", "t0": 0, "t1": 100, "p": 0.9}]}]}).encode())
    monkeypatch.setattr(router, "open_inference", fake)
    out = json.loads(router.inference([], ("file", "a.wav", "audio/wav", wav_of(100)), router.device.GPU_MODEL))
    assert [m for m, _ in seen] == ["parakeet-gpu"] * len(seen) and len(seen) == 4 and max(s for _, s in seen) <= 30.0
    assert out["text"] == "x x x x" and out["segments"][0]["t1"] == 100000
    seen.clear()
    router.inference([], ("file", "a.wav", "audio/wav", wav_of(100)), router.device.CPU_MODEL)
    assert len(seen) == 1 and seen[0][1] == pytest.approx(100.0)   # the CPU model takes the whole request

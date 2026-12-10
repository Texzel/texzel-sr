"""Found on the box 2026-11-28 (W5, one clip in 100, a 9 s squeeze of the card): the job answered HTTP 200 with an empty text.

The chain: the first read (omniasr) failed with HTTP 500 "exited prematurely" because the guard refused the model; the card was free
again when the router read that reply, so `ladder.check` called it "some other fault" and the exception reached a bare
`except Exception` that set the text to "" ("the probe heard nothing"); an empty probe sends the chunk to the English model, which
wrote nothing for Tamil, and the router answered 200 with {"text": ""}. A read that failed was taken for a read that heard nothing.

Now a refusal of the model is no room (503, the caller's ladder climbs), any other failed read is retried once and then a 502 with
`code: asr_failed`. A chunk that was read and heard nothing is still a 200 with an empty text, because that is true.

Run: pytest"""

import io
import json
import urllib.error
import urllib.request

import pytest

from texzel_sr import ladder  # noqa: E402
from texzel_sr import router  # noqa: E402
from test_words import ask, stack  # noqa: E402,F401  (stack is a fixture)


def refusal(status=500, body=b'{"error":"unspecific error: upstream command exited prematurely"}'):
    return urllib.error.HTTPError("http://swap/upstream/omniasr/inference", status, "x", {}, io.BytesIO(body))


def ask_status(base):
    try:
        return ask(base)[0], 200
    except urllib.error.HTTPError as e:
        return json.loads(e.read()), e.code


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(ladder, "_breaker", {})
    monkeypatch.setattr(router, "PROBE_RETRY_WAIT_S", 0)
    monkeypatch.setattr(router.device, "nvidia_free_mb", lambda: 9000)   # the squeeze is over: the card has room again


def test_a_refused_first_read_with_a_free_card_is_a_503_no_room_not_an_empty_200(stack, monkeypatch):
    base, swap = stack
    swap.replies["/upstream/cohere/inference"] = {"text": "", "segments": []}   # what the English model writes for Tamil
    swap.replies["/v1/audio/transcriptions"] = {"text": ""}

    real = urllib.request.urlopen

    def refused(req, *a, **k):   # llama-swap answers 500 for the model the guard would not start
        if "/upstream/omniasr/inference" in getattr(req, "full_url", str(req)):
            raise refusal()
        return real(req, *a, **k)
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    body, status = ask_status(base)
    assert status == 503 and body["error"] == "no room" and body["state"] == "waiting_for_gpu"
    assert "/upstream/cohere/inference" not in [p for p, _ in swap.seen]   # the chunk did not go to the wrong model


def test_a_failed_read_that_is_not_about_memory_is_retried_once_then_a_502(stack, monkeypatch):
    base, swap = stack
    calls = []

    def broken(*a, **k):
        calls.append(1)
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(router, "open_inference", broken)
    body, status = ask_status(base)
    assert status == 502 and body["code"] == "asr_failed" and len(calls) == 2


def test_a_read_that_works_the_second_time_gives_the_text(stack, monkeypatch):
    base, swap = stack
    text = "வணக்கம் உலகம்"
    swap.replies["/upstream/omniasr/inference"] = {"text": text, "segments": [{"t0": 0, "t1": 3000, "text": text}]}
    real, calls = router.open_inference, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError("dropped")
        return real(*a, **k)
    monkeypatch.setattr(router, "open_inference", flaky)
    body, status = ask_status(base)
    assert status == 200 and body["text"] == text and len(calls) >= 2   # the 3rd call is the CTC frames for the word times


def test_a_chunk_that_was_read_and_heard_nothing_is_still_an_honest_empty_200(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": "", "segments": []}
    swap.replies["/upstream/cohere/inference"] = {"text": "", "segments": []}
    swap.replies["/v1/audio/transcriptions"] = {"text": ""}
    body, status = ask_status(base)
    assert status == 200 and body["text"] == ""


def test_the_ladder_retries_a_refused_read_and_the_job_has_a_text(monkeypatch):
    """Through asr_chunk: the first call is refused (NoRoom), the retry reads."""
    from texzel_sr import longform
    seen = []

    def once(wav, allowed, model, timing, device):
        seen.append(model)
        if len(seen) == 1:
            raise ladder.NoRoom("omniasr exited prematurely")
        return "வணக்கம்", [], "ta"
    monkeypatch.setattr(longform, "asr_once", once)
    out = longform.asr_chunk(b"wav", model="omniasr", journal=ladder.Journal())
    assert out[0] == "வணக்கம்" and len(seen) == 2

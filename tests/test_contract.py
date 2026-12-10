"""Every reply shape of the router fits its JSON Schema in contract/. The replies come from the same fake upstreams as the other tests.

Texzel and other clients copy contract/ and check their own fakes against it, so a reply that stops fitting is a breaking change."""

import json
from pathlib import Path

import jsonschema
import pytest

from texzel_sr import longform
from test_longform import TURNS, call, front, stack, tones, transcribe, words  # noqa: F401  (stack and front are fixtures)
from test_words import ENGLISH, MALAYALAM, ask  # noqa: F401
from test_words import stack as chunk_stack  # noqa: F401  (a fixture)

CONTRACT = Path(__file__).resolve().parents[1] / "contract"


def schema(name):
    return json.loads((CONTRACT / f"{name}.schema.json").read_text())


def get(front, path):
    with longform.urllib.request.urlopen(front + path, timeout=10) as r:
        return r.status, json.loads(r.read())


def check(name, reply):
    jsonschema.validate(reply, schema(name), format_checker=jsonschema.FormatChecker())


def test_every_schema_is_valid_json_schema():
    files = sorted(CONTRACT.glob("*.schema.json"))
    assert {f.name for f in files} == {f"{n}.schema.json" for n in ("health", "idle", "error", "cancel", "speakers", "transcribe", "chunk")}
    for f in files:
        jsonschema.Draft202012Validator.check_schema(json.loads(f.read_text()))


def test_health(front):
    status, j = get(front, "/health")
    assert status == 200
    check("health", j)


def test_health_version_is_the_api_version():
    assert schema("health")["properties"]["version"] == {"const": longform.VERSION}


def test_idle(front, monkeypatch):
    monkeypatch.setattr(longform, "fetch_running", lambda base=None: {"omniasr": "ready"})
    status, j = get(front, "/idle")
    assert status == 200
    check("idle", j)
    with longform.chunk_in_flight():
        check("idle", longform.idle())


def test_transcribe_plain_with_speakers_and_translation(front, stack):
    stack.english()
    _, plain = transcribe(front, tones([(120, 3)]), vad="false")
    check("transcribe", plain)
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    stack.asr_replies.append(("low voice. high voice.", words(("low", 0.1, 0.5), ("voice.", 0.6, 1.4), ("high", 2.1, 2.5), ("voice.", 2.6, 3.2)), "en"))
    _, with_speakers = transcribe(front, tones([(120, 2), (260, 2)]), vad="false", speakers="true", formats="txt,srt,vtt")
    check("transcribe", with_speakers)
    assert with_speakers["speakers"] is not None and set(with_speakers["rendered"]) == {"txt", "srt", "vtt"}


def test_speakers_and_cancel(front, stack):
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    status, j = call(front, "/v1/speakers", tones([(120, 4)]))
    assert status == 200
    check("speakers", j)
    status, j = call(front, "/v1/jobs/nope/cancel")
    assert status == 200
    check("cancel", j)


def test_errors(front, stack):
    status, j = call(front, "/v1/transcribe", b"", )
    assert status >= 400
    check("error", j)
    status, j = transcribe(front, tones([(120, 1)]), formats="nope")
    assert status == 400
    check("error", j)


def test_chunk_reply_with_and_without_words(chunk_stack):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": MALAYALAM, "segments": [{"t0": 0, "t1": 6000, "text": MALAYALAM}]}
    swap.replies["/v1/audio/transcriptions"] = {"text": ENGLISH}
    j, _ = ask(base, words=False, extra=[("prefer_scripts", "TAMIL")])
    check("chunk", j)
    j, _ = ask(base, words=True, extra=[("prefer_scripts", "TAMIL")])
    check("chunk", j)
    assert j["words"]


def test_a_schema_rejects_a_reply_that_lost_a_field(front):
    _, j = get(front, "/health")
    del j["word_timing"]
    with pytest.raises(jsonschema.ValidationError):
        check("health", j)

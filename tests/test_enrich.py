"""POST /v1/enrich: speakers and translation for a memo that was transcribed alone, without hearing the audio again.

Same stand-in llama-swap and router handler as test_longform.py.
"""
import json

from texzel_sr import longform  # noqa: E402
from test_longform import TAMIL, TURNS, call, front, stack, tones, transcribe, words  # noqa: E402,F401

TWO_VOICES = ("low voice. high voice.", words(("low", 0.1, 0.5), ("voice.", 0.6, 1.4), ("high", 2.1, 2.5), ("voice.", 2.6, 3.2)))


def asr_only(front, stack):
    """The memo's first call: ASR only (the defaults), the reply a client keeps."""
    stack.asr_replies.append((*TWO_VOICES, "en"))
    status, j = transcribe(front, tones([(120, 2), (260, 2)]), vad="false")
    assert status == 200 and j["speakers"] is None and j["translation"] is None
    assert stack.speaker_calls == [] and stack.chat_calls == []
    return j


def fields_only(front, path, **form):
    """A multipart form with no file part (a translation needs no audio)."""
    body = "".join(f'--b\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in form.items()) + "--b--\r\n"
    req = longform.urllib.request.Request(front + path, data=body.encode(), method="POST", headers={"Content-Type": "multipart/form-data; boundary=b"})
    try:
        with longform.urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except longform.urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def enrich(front, j, wav=None, **form):
    form = {"segments": json.dumps(j["segments"]), **form}
    return call(front, "/v1/enrich", wav, **form) if wav is not None else fields_only(front, "/v1/enrich", **form)


def test_speakers_are_added_later_without_a_second_asr_call(front, stack):
    first = asr_only(front, stack)
    asr_calls = len(stack.asr)
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    status, j = enrich(front, first, tones([(120, 2), (260, 2)]), speakers="true")
    assert status == 200
    assert len(stack.asr) == asr_calls                  # no ASR again
    assert set(j) == set(first)                         # the shape of /v1/transcribe
    assert j["speakers"] == {"count": 2, "turns": TURNS, "seconds": 1.2} and j["translation"] is None
    assert [s["speaker"] for s in j["segments"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert j["text"] == first["text"] and j["duration"] == 3.2
    assert stack.speaker_calls[0][1][:4] == b"RIFF"     # the audio of this call


def test_translation_is_added_later_from_the_text_alone(front, stack):
    stack.asr_replies.append((TAMIL, words(*[(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(TAMIL.split())]), ""))
    status, first = transcribe(front, tones([(120, 3)]), vad="false")
    assert status == 200 and first["segments"][0]["language"] == "ta"
    asr_calls = len(stack.asr)
    status, j = enrich(front, first, translate="true")   # no audio needed
    assert status == 200 and len(stack.asr) == asr_calls and stack.speaker_calls == []
    assert j["translation"]["text"] == "EN " + TAMIL and j["translation"]["language"] == "en"
    assert j["segments"] == first["segments"]


def test_both_at_once_and_the_formats(front, stack):
    first = asr_only(front, stack)
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 0.5})
    status, j = enrich(front, first, tones([(120, 2), (260, 2)]), speakers="true", translate="true", formats="txt,srt")
    assert status == 200 and set(j["rendered"]) == {"txt", "srt"}
    assert j["rendered"]["txt"] == "[SPEAKER_00] low voice.\n[SPEAKER_01] high voice.\n"
    assert j["translation"]["text"] == first["text"]    # English segments are copied, not sent to Gemma
    assert stack.chat_calls == []


def test_it_is_the_same_result_as_one_call_with_everything(front, stack):
    wav = tones([(120, 2), (260, 2)])
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    first = asr_only(front, stack)
    stack.asr_replies.append((*TWO_VOICES, "en"))
    _, whole = transcribe(front, wav, vad="false", speakers="true", translate="true")
    _, later = enrich(front, first, wav, speakers="true", translate="true")
    assert later["duration"] == 3.2 and whole["duration"] == 4.0   # the end of the last word, against the length of the file
    assert {k: v for k, v in later.items() if k != "duration"} == {k: v for k, v in whole.items() if k != "duration"}


def test_old_speakers_in_the_input_are_replaced(front, stack):
    first = asr_only(front, stack)
    for s in first["segments"]:
        s["speaker"] = "OLD"
        for w in s["words"]:
            w["speaker"] = "OLD"
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    _, j = enrich(front, first, tones([(120, 2), (260, 2)]), speakers="true")
    assert [s["speaker"] for s in j["segments"]] == ["SPEAKER_00", "SPEAKER_01"]


def test_a_segment_without_words_is_spread_over_its_span(front, stack):
    segments = [{"start": 0.0, "end": 2.0, "text": TAMIL, "language": "ta"}]
    status, j = fields_only(front, "/v1/enrich", segments=json.dumps(segments), translate="true")
    assert status == 200 and len(j["segments"][0]["words"]) == len(TAMIL.split()) and j["translation"]["text"] == "EN " + TAMIL


def test_bad_requests_are_a_400_that_says_why(front, stack):
    first = asr_only(front, stack)
    wav = tones([(120, 2)])
    assert "nothing to do" in enrich(front, first)[1]["error"]
    status, j = enrich(front, first, speakers="true")
    assert status == 400 and "needs the audio" in j["error"]
    assert fields_only(front, "/v1/enrich", translate="true")[0] == 400                      # no segments
    assert fields_only(front, "/v1/enrich", segments="not json", translate="true")[0] == 400
    assert fields_only(front, "/v1/enrich", segments=json.dumps({"a": 1}), translate="true")[0] == 400
    assert fields_only(front, "/v1/enrich", segments=json.dumps([{"start": "x"}]), translate="true")[0] == 400
    assert fields_only(front, "/v1/enrich", segments="[]", translate="true")[0] == 400       # no words
    assert enrich(front, first, translate="maybe")[0] == 400
    assert enrich(front, first, wav, translate="true", formats="docx")[0] == 400


def test_a_speakers_error_is_passed_on(front, stack):
    first = asr_only(front, stack)
    stack.speaker_reply = (500, {"error": "RuntimeError: could not load"})
    status, j = enrich(front, first, tones([(120, 2)]), speakers="true")
    assert status == 500 and "could not load" in j["error"]


def test_enrich_in_staged_mode_warms_speakers_then_gemma(front, stack, monkeypatch):
    first = asr_only(front, stack)
    events = []
    monkeypatch.setattr(longform, "STAGED", True)
    monkeypatch.setattr(longform, "warm_model", lambda m: events.append(m))
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    status, _ = enrich(front, first, tones([(120, 2)]), speakers="true", translate="true")
    assert status == 200 and events == ["speakers"]   # an English recording never loads Gemma

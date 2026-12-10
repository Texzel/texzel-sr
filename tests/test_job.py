"""WP-A4b: the long recording job, end to end speed and the second look at doubtful chunks.

* chunks are cut at the pauses where a turn, and often the language, changes (plan_chunks, CHUNK_SPLIT_GAP);
* the speech map is made a window at a time while the chunks already planned are transcribed, several at once (hear);
* translation loads its model during transcription, asks several batches at once, asks equal texts once, caps what the model
  may write, and splits a batch whose answer lost its shape instead of asking one string at a time;
* the chunks whose text does not fit the recording's scripts are read again (second_look).

Run: pytest"""

import json
import threading
import time

import numpy as np
import pytest

from texzel_sr import longform  # noqa: E402
from test_longform import RATE, front, stack, tones, transcribe, words  # noqa: E402,F401  (stack and front are fixtures)

TAMIL = "வணக்கம் நண்பர்களே இன்று எப்படி இருக்கிறீர்கள்"
DEVA = "आज मैं घर जा रहा हूँ"


def silence_then(*parts):
    """Audio of (seconds, level) stretches: level 0 is silence."""
    return np.concatenate([np.full(int(RATE * s), lv, dtype=np.float32) for s, lv in parts])


# ---- chunks are cut where the speaker pauses --------------------------------------------------------------------
def test_a_long_pause_ends_the_chunk_and_a_short_one_does_not():
    audio = np.zeros(RATE * 30, dtype=np.float32)
    apart = longform.plan_chunks(audio, [(1.0, 3.0), (4.0, 6.0)], 12.0)          # 1.0 s of silence between them
    together = longform.plan_chunks(audio, [(1.0, 3.0), (3.2, 6.0)], 12.0)       # 0.2 s
    assert len(apart) == 2 and apart[0][1] <= apart[1][0]
    assert len(together) == 1 and together[0][0] == pytest.approx(0.9) and together[0][1] == pytest.approx(6.1)


def test_the_pause_that_splits_chunks_can_be_set():
    audio = np.zeros(RATE * 30, dtype=np.float32)
    assert len(longform.plan_chunks(audio, [(1.0, 3.0), (3.6, 6.0)], 12.0, split_gap=0.5)) == 2
    assert len(longform.plan_chunks(audio, [(1.0, 3.0), (3.6, 6.0)], 12.0, split_gap=2.0)) == 1


def test_chunks_of_one_window_stay_inside_it():
    audio = np.zeros(RATE * 60, dtype=np.float32)
    plan = longform.plan_chunks(audio, [(31.0, 35.0), (50.0, 59.9)], 12.0, floor=30.5, ceil=40.0)
    assert plan[0][0] == pytest.approx(30.9) and all(a >= 30.5 and b <= 40.0 for a, b in plan)


def test_windows_cut_a_long_file_at_quiet_points_and_leave_a_short_one_whole():
    loud = np.full(RATE * 100, 0.3, dtype=np.float32)
    loud[int(RATE * 61.0): int(RATE * 61.2)] = 0.0                               # a pause near the 60 s mark
    cuts = longform.windows(loud, True, size=60.0)
    assert len(cuts) == 2 and 61.0 <= cuts[0][1] <= 61.2 and cuts[1] == (cuts[0][1], 100.0)
    assert longform.windows(loud, True, size=80.0) == [(0.0, 100.0)]              # under one and a half windows
    assert longform.windows(loud, False, size=10.0) == [(0.0, 100.0)]             # no speech map asked for


# ---- the pipeline: windows, and chunks in flight together ----------------------------------------------------------
@pytest.fixture
def flight(monkeypatch):
    """asr_chunk answers the chunk's start second as its text, after a delay that makes later chunks finish first."""
    st = {"now": 0, "peak": 0, "calls": []}
    lock = threading.Lock()

    def fake(wav, allowed=None, journal=None):
        n = len(wav)
        with lock:
            st["now"] += 1
            st["peak"] = max(st["peak"], st["now"])
            st["calls"].append(n)
            k = len(st["calls"])
        time.sleep(0.12 - 0.02 * min(k, 5))
        with lock:
            st["now"] -= 1
        return f"chunk{k}", [], "en"

    monkeypatch.setattr(longform, "asr_chunk", fake)
    return st


def test_chunks_are_transcribed_together_and_come_back_in_file_order(flight, monkeypatch):
    monkeypatch.setattr(longform, "ASR_WORKERS", 4)
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(i * 2.0, i * 2.0 + 1.5) for i in range(6)])
    audio = np.full(RATE * 14, 0.2, dtype=np.float32)
    got, planned = longform.hear(audio, False, threading.Event(), longform.Laps())
    assert planned == 6 and [c[0] for c in got] == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    assert flight["peak"] >= 2 and flight["peak"] <= 4
    assert [c[2] for c in got] == [f"chunk{i}" for i in range(1, 7)] or sorted(c[2] for c in got) == sorted(f"chunk{i}" for i in range(1, 7))


def test_one_worker_is_the_old_one_at_a_time(flight, monkeypatch):
    monkeypatch.setattr(longform, "ASR_WORKERS", 1)
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)])
    longform.hear(np.full(RATE * 6, 0.2, dtype=np.float32), False, threading.Event(), longform.Laps())
    assert flight["peak"] == 1


def test_the_speech_map_is_made_a_window_at_a_time_and_the_chunks_carry_file_time(monkeypatch):
    seen = []
    monkeypatch.setattr(longform, "VAD_WINDOW", 10.0)
    monkeypatch.setattr(longform, "ASR_WORKERS", 1)
    monkeypatch.setattr(longform, "speech_regions", lambda audio, vad: (seen.append(len(audio) / RATE), [(1.0, 3.0)])[1])
    monkeypatch.setattr(longform, "asr_chunk", lambda wav, allowed=None, journal=None: ("x", [], "en"))
    audio = np.full(RATE * 30, 0.2, dtype=np.float32)
    got, planned = longform.hear(audio, True, threading.Event(), longform.Laps())
    assert len(seen) >= 2 and sum(seen) == pytest.approx(30.0)
    starts = [c[0] for c in got]
    assert starts == sorted(starts) and starts[1] >= 5.0 and all(b > a for a, b, *_ in got)   # later windows start later in the file


def test_a_failing_chunk_stops_the_job_with_the_reason(monkeypatch):
    monkeypatch.setattr(longform, "ASR_WORKERS", 3)
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(i * 2.0, i * 2.0 + 1.5) for i in range(5)])

    def boom(wav, allowed=None, journal=None):
        raise longform.Upstream("transcription answered 500")

    monkeypatch.setattr(longform, "asr_chunk", boom)
    with pytest.raises(longform.Upstream):
        longform.hear(np.full(RATE * 11, 0.2, dtype=np.float32), False, threading.Event(), longform.Laps())


def test_stage_times_are_kept_and_logged(front, stack, capsys):
    stack.english()
    transcribe(front, tones([(120, 3)]), vad="false")
    out = capsys.readouterr().out
    assert "transcribe 3s audio, 1 chunks:" in out and "decode" in out and "vad" in out and "asr_wait" in out


# ---- the second look ---------------------------------------------------------------------------------------------------
def chunk(i, text, header="other"):
    return (i * 2.0, i * 2.0 + 1.5, text, [], header)


def test_the_recordings_scripts_are_those_with_a_real_share_of_its_letters():
    chunks = [chunk(i, TAMIL) for i in range(30)] + [chunk(30, DEVA)] + [chunk(31, "hello there friend", "en")]
    assert longform.recording_scripts(chunks) == {"TAMIL"}                      # one Devanagari chunk is not a script of the file
    assert longform.recording_scripts([chunk(0, "hello", "en")]) == set()
    both = [chunk(i, TAMIL) for i in range(5)] + [chunk(5 + i, "السلام عليكم") for i in range(3)]
    assert longform.recording_scripts(both) == {"TAMIL", "ARABIC"}
    one_chunk = [chunk(i, TAMIL) for i in range(5)] + [chunk(5, "السلام عليكم")]       # a script of one chunk is not the recording's
    assert longform.recording_scripts(one_chunk) == {"TAMIL"}
    sentence = [chunk(0, (TAMIL + " ") * 4), chunk(1, "السلام عليكم ورحمة الله وبركاته " * 3)]   # unless that chunk is a whole sentence
    assert longform.recording_scripts(sentence) == {"TAMIL", "ARABIC"}
    tiny = [chunk(i, TAMIL) for i in range(60)] + [chunk(60, "ا"), chunk(61, "ب")]      # two chunks, but 2 of 2000 letters
    assert longform.recording_scripts(tiny) == {"TAMIL"}


def test_which_chunks_are_doubtful():
    main = {"TAMIL", "ARABIC"}
    assert longform.doubtful(DEVA, "other", main)                               # a script the recording does not have
    assert longform.doubtful("வணக்கம் السلام", "other", main)                   # two scripts in one chunk
    assert longform.doubtful("boruwatulin mulu lowoma", "id", main)             # Latin that is not English
    assert not longform.doubtful(TAMIL, "other", main)
    assert not longform.doubtful("hello there friend", "en", main)
    assert not longform.doubtful("hello there friend", "", main)
    assert not longform.doubtful("42", "id", main)                              # no letters, nothing to doubt


def test_doubtful_chunks_are_asked_again_with_the_recordings_scripts(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(i * 2.0, i * 2.0 + 2.0) for i in range(10)])
    stack.asr_replies += [(TAMIL, [], "other"), ("आज मैं", [], "other")] + [(TAMIL, [], "other")] * 9   # the last reply is for the second look
    _, j = transcribe(front, tones([(120, 20)]), vad="false")
    assert len(stack.asr) == 11
    second = stack.asr[10][0]
    assert second["allowed_scripts"] == "LATIN,TAMIL" and "allowed_scripts" not in stack.asr[0][0]
    assert "आज" not in j["text"] and j["text"].count(TAMIL) == 10


def test_nothing_is_asked_again_when_every_chunk_fits(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(0.0, 2.0), (2.0, 4.0)])
    stack.asr_replies += [(TAMIL, [], "other"), (TAMIL, [], "other")]
    transcribe(front, tones([(120, 4)]), vad="false")
    assert len(stack.asr) == 2


def test_no_second_look_when_most_chunks_are_doubtful(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(i * 2.0, i * 2.0 + 2.0) for i in range(5)])
    stack.asr_replies += [(TAMIL, [], "other"), (TAMIL, [], "other"), (DEVA, [], "other"), ("السلام عليكم", [], "other"),
                          ("నేను ఇంటికి", [], "other")]   # three chunks in three scripts of one chunk each
    transcribe(front, tones([(120, 10)]), vad="false")
    assert len(stack.asr) == 5


def test_an_empty_answer_to_the_second_look_drops_the_chunk(front, stack, monkeypatch):
    """The router answers empty when nothing is heard in the recording's scripts and the first text was a word or two."""
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)])
    stack.asr_replies += [(TAMIL, [], "other"), (TAMIL, [], "other"), (DEVA, [], "other"), ("", [], "")]
    _, j = transcribe(front, tones([(120, 6)]), vad="false")
    assert DEVA not in j["text"] and j["text"].count(TAMIL) == 2


# ---- naming the languages (Urdu) -------------------------------------------------------------------------------------
def test_languages_are_codes_or_script_names():
    assert longform.parse_languages("ur") == ({"ARABIC"}, {"ARABIC": "ur"})
    assert longform.parse_languages(" ta , en ,SINHALA") == ({"TAMIL", "LATIN", "SINHALA"}, {"TAMIL": "ta", "LATIN": "en"})
    assert longform.parse_languages("") == (set(), {})
    with pytest.raises(longform.BadRequest, match="unknown language"):
        longform.parse_languages("klingon")


def test_the_chunk_route_is_told_the_scripts_from_the_first_pass_and_the_label_is_the_named_language(front, stack):
    stack.asr_replies += [("اردو خبریں", [], "other")]
    status, j = transcribe(front, tones([(120, 3)]), vad="false", languages="ur")
    assert status == 200 and stack.asr[0][0]["allowed_scripts"] == "ARABIC,LATIN"
    assert j["language"] == "ur" and j["segments"][0]["language"] == "ur"


def test_without_languages_the_chunk_route_is_not_told_and_arabic_is_arabic(front, stack):
    stack.asr_replies += [("اردو خبریں", [], "other")]
    _, j = transcribe(front, tones([(120, 3)]), vad="false")
    assert "allowed_scripts" not in stack.asr[0][0] and j["language"] == "ar"


def test_an_unknown_language_is_a_400(front, stack):
    status, j = transcribe(front, tones([(120, 3)]), vad="false", languages="klingon")
    assert status == 400 and "unknown language" in j["error"]
    assert stack.asr == []


def test_east_asian_letters_are_one_script_as_in_the_router():
    assert longform.letters_by_script("日本語のひらがな한국어") == {"EAST_ASIAN": 11}


# ---- translation -------------------------------------------------------------------------------------------------------
def test_the_models_a_job_will_call_are_loaded_together_at_the_start(front, stack, monkeypatch):
    asked, lock = [], threading.Lock()

    def record(model):
        with lock:
            asked.append(model)

    monkeypatch.setattr(longform, "warm_model", record)
    stack.asr_replies += [(TAMIL, [], "other")]
    transcribe(front, tones([(120, 3)]), vad="false", translate="true")
    time.sleep(0.2)
    assert sorted(asked) == ["cohere", "gemma4-e4b", "omniasr"]
    asked.clear()
    stack.english()
    transcribe(front, tones([(120, 3)]), vad="false")
    time.sleep(0.2)
    assert sorted(asked) == ["cohere", "omniasr"]   # no Gemma when no translation is asked for


def test_the_models_are_touched_again_while_a_long_job_runs_and_not_after_it(monkeypatch):
    touched = []
    monkeypatch.setattr(longform, "warm_model", touched.append)
    with longform.KeepWarm(["a", "b"], every=0.05):
        time.sleep(0.3)
    n = len(touched)
    assert n >= 6 and set(touched) == {"a", "b"}   # at the start and every 50 ms
    time.sleep(0.2)
    assert len(touched) <= n + 2                    # the thread has stopped: at most the round that was running


def test_warming_never_raises(stack):
    longform.warm_model("gemma4-e4b")   # the stand-in answers 501 to the health route: the job goes on


def test_equal_texts_are_translated_once_and_the_order_is_kept(stack, monkeypatch):
    monkeypatch.setattr(longform, "TRANSLATE_WORKERS", 1)
    out = longform.translate_texts(["a b", "c d", "a b", "e f"], threading.Event())
    assert out == ["EN a b", "EN c d", "EN a b", "EN e f"]
    assert json.loads(stack.chat_calls[0]["messages"][-1]["content"]) == ["a b", "c d", "e f"]


def test_batches_go_to_the_model_together_and_come_back_in_order(stack, monkeypatch):
    monkeypatch.setattr(longform, "TRANSLATE_WORKERS", 3)
    texts = [f"text number {i} " + "x" * 400 for i in range(12)]   # 2000 characters a batch: about 4 a batch
    seen = {"now": 0, "peak": 0}
    lock = threading.Lock()
    real = longform.translate_batch

    def slow(batch, journal=None):
        with lock:
            seen["now"] += 1
            seen["peak"] = max(seen["peak"], seen["now"])
        time.sleep(0.15)
        out = real(batch)
        with lock:
            seen["now"] -= 1
        return out

    monkeypatch.setattr(longform, "translate_batch", slow)
    assert longform.translate_texts(texts, threading.Event()) == ["EN " + t for t in texts]
    assert 2 <= seen["peak"] <= 3 and len(stack.chat_calls) >= 3


def test_what_the_model_may_write_is_capped(stack, monkeypatch):
    monkeypatch.setattr(longform, "TRANSLATE_WORKERS", 1)
    longform.translate_texts(["abc def"], threading.Event())
    assert stack.chat_calls[0]["max_tokens"] == 256 + len("abc def")


def test_a_batch_that_lost_its_shape_is_split_in_halves_not_asked_one_by_one(stack, monkeypatch):
    texts = [f"t{i}" for i in range(8)]
    answers = iter([None])   # the first call answers a wrong length; the halves answer properly

    real = longform.chat

    def chat(messages, max_tokens=None, journal=None):
        sent = json.loads(messages[-1]["content"]) if messages[0]["content"] == longform.TRANSLATE_PROMPT else None
        if sent is not None and len(sent) == 8:
            return json.dumps(["only one"])
        return real(messages, max_tokens)

    monkeypatch.setattr(longform, "chat", chat)
    assert longform.translate_batch(texts) == ["EN " + t for t in texts]
    asked = [json.loads(c["messages"][-1]["content"]) for c in stack.chat_calls]
    assert asked == [texts[:4], texts[4:]] and next(answers) is None


def test_a_single_string_that_will_not_come_back_as_an_array_is_asked_alone(stack, monkeypatch):
    real = longform.chat

    def chat(messages, max_tokens=None, journal=None):
        if messages[0]["content"] == longform.TRANSLATE_PROMPT:
            return "not json"
        return real(messages, max_tokens)

    monkeypatch.setattr(longform, "chat", chat)
    assert longform.translate_batch(["hello"]) == ["EN hello"]


def test_segments_with_no_letters_are_not_sent_to_the_model(front, stack):
    stack.asr_replies += [("42", [], "other")]
    _, j = transcribe(front, tones([(120, 3)]), vad="false", translate="true")
    assert j["translation"]["text"] == "42" and stack.chat_calls == []

"""A short stray chunk must not flip a recording (the JFK clip came back with "سك نات" in the middle of English, and
the Arabic segment sent the whole job to Gemma, which evicted the ASR pair).

* a short chunk of foreign script in a recording that is Latin is read again by the English model, and dropped when that
  model hears no English;
* a real sentence in another script, and a short recording in a non Latin script, are left alone (Tamil, Sinhala, code switching);
* translation only runs when the recording's own language is not English.

Run: pytest"""


import pytest

from texzel_sr import longform  # noqa: E402
from test_longform import front, stack, tones, transcribe, words  # noqa: E402,F401  (stack and front are fixtures)

TAMIL = "வணக்கம் நண்பர்களே இன்று எப்படி இருக்கிறீர்கள்"
ENGLISH_A = ("And so, my fellow Americans.", words(("And", 0.1, 0.3), ("so,", 0.3, 0.6)), "en")
ENGLISH_B = ("Ask what you can do for your country.", words(("Ask", 0.1, 0.3), ("what", 0.3, 0.6), ("you", 0.6, 0.9)), "en")
ARABIC_NOISE = ("سك نات.", [], "other")


def plan(*spans):
    return lambda audio, regions, max_s, **w: list(spans)


def test_a_short_arabic_noise_chunk_in_an_english_clip_is_read_again_by_the_english_model(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", plan((0.0, 2.2), (3.6, 4.3), (5.4, 8.0)))
    stack.asr_replies += [ENGLISH_A, ARABIC_NOISE, ENGLISH_B, ("Ask not", [], "")]
    _, j = transcribe(front, tones([(120, 8)]), vad="false")
    assert j["text"] == "And so, my fellow Americans. Ask not Ask what you can do for your country."
    assert j["language"] == "en" and {s["language"] for s in j["segments"]} == {"en"}
    assert stack.asr[-1][0]["model"] == longform.align.EN_MODEL   # the stray chunk went to the English model


@pytest.mark.parametrize("again", [("", [], ""), ("سك نات", [], "")])
def test_the_noise_chunk_is_dropped_when_the_english_model_hears_no_English(front, stack, monkeypatch, again):
    monkeypatch.setattr(longform, "plan_chunks", plan((0.0, 2.2), (3.6, 4.3), (5.4, 8.0)))
    stack.asr_replies += [ENGLISH_A, ARABIC_NOISE, ENGLISH_B, again]
    _, j = transcribe(front, tones([(120, 8)]), vad="false")
    assert j["text"] == "And so, my fellow Americans. Ask what you can do for your country."
    assert j["language"] == "en"


def test_translation_never_runs_for_an_english_recording_even_with_a_foreign_segment(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", plan((0.0, 2.2), (3.6, 5.0), (5.4, 8.0)))
    monkeypatch.setattr(longform, "STAGED", True)
    swaps = []
    monkeypatch.setattr(longform, "warm_model", lambda m: swaps.append(m))
    stack.asr_replies += [ENGLISH_A, ("Bonjour tout le monde, comment allez vous.", [], "fr"), ENGLISH_B]
    _, j = transcribe(front, tones([(120, 8)]), vad="false", translate="true")
    assert j["language"] == "en" and stack.chat_calls == []
    assert longform.TRANSLATE_MODEL not in swaps
    assert j["translation"]["text"] == j["text"]


def test_a_real_tamil_sentence_in_an_english_clip_is_kept(front, stack, monkeypatch):
    """Code switching: a sentence is not a stray chunk, so it is not read again and not dropped."""
    monkeypatch.setattr(longform, "plan_chunks", plan((0.0, 2.2), (3.6, 6.6), (7.0, 9.0)))
    stack.asr_replies += [ENGLISH_A, (TAMIL, [], "other"), ENGLISH_B]
    _, j = transcribe(front, tones([(120, 9)]), vad="false")
    assert TAMIL in j["text"] and len(stack.asr) == 3


def test_a_short_tamil_recording_with_one_tiny_english_chunk_is_not_touched(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", plan((0.0, 3.0), (3.5, 4.3)))
    stack.asr_replies += [(TAMIL, [], "other"), ("okay", [], "en")]
    _, j = transcribe(front, tones([(120, 5)]), vad="false", translate="true")
    assert j["language"] == "ta" and len(stack.asr) == 2 and len(stack.chat_calls) == 1

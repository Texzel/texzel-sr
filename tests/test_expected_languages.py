"""Tamil speech written in Malayalam letters (fixture mix_c000: ta, en, si clips joined in one file).

omniasr has no language setting and shares phonetics across the Dravidian scripts, so a Tamil sentence can come out in
Malayalam letters. A whole sentence in Malayalam counts as one of the recording's own scripts (recording_scripts), so the second
look never doubted it and the job labelled it "ml". The owner's languages (settings.toml `languages`, or the request's
`languages`) say Malayalam is not expected: a chunk in a script that only looks like an expected one is read again from the
frames, with the expected scripts allowed and the wrong one not. The audio then picks Tamil or Sinhala.

Run: pytest"""


import pytest

from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402
from test_longform import front, stack, tones, transcribe, words  # noqa: E402,F401  (stack and front are fixtures)

TAMIL = "வணக்கம் நண்பர்களே இன்று எப்படி இருக்கிறீர்கள் நாங்கள் எல்லோரும் நலமாக இருக்கிறோம் நன்றி நண்பர்களே இன்று மிகவும் நல்ல நாள்"
MALAYALAM = "".join(chr(ord(c) - 0x0B80 + 0x0D00) if 0x0B80 <= ord(c) <= 0x0BFF else c for c in TAMIL)
SINHALA = "මම අද ගෙදර යනවා මොකද මට වැඩ කිසිවක් නැහැ අපි හෙට හමුවෙමු ඔබට ස්තූතියි අද දවස ගොඩක් හොඳයි මට සතුටුයි"
ENGLISH = "And so, my fellow Americans, ask what you can do for your country."
OWNER = {"TAMIL", "SINHALA", "LATIN"}   # Tamil, Sinhala, English


def three(*spans):
    return lambda audio, regions, max_s, **w: list(spans)


MIX = three((0.0, 4.0), (4.5, 8.0), (8.5, 12.0))


def test_a_malayalam_sentence_alone_is_a_recording_script_so_nothing_doubted_it():
    """The cause: the first pass wrote Tamil in Malayalam, and a sentence of 60 letters makes the script the recording's own."""
    chunks = [(0, 4, MALAYALAM, [], "other"), (4.5, 8, ENGLISH, [], "en"), (8.5, 12, SINHALA, [], "other")]
    assert "MALAYALAM" in longform.recording_scripts(chunks)
    assert not longform.doubtful(MALAYALAM, "other", longform.recording_scripts(chunks))


def test_the_confusables_match_the_router():
    assert longform.CONFUSABLE_WITH == router.CONFUSABLE


def test_unexpected_scripts_are_those_that_only_look_like_an_expected_one():
    assert longform.unexpected_scripts(OWNER) == {"MALAYALAM", "TELUGU", "KANNADA"}
    assert longform.unexpected_scripts(OWNER | {"MALAYALAM"}) == {"TELUGU", "KANNADA"}
    assert longform.unexpected_scripts({"SINHALA", "LATIN"}) == set()      # nothing is confusable with Sinhala
    assert longform.unexpected_scripts(set()) == set()


UNMAPPABLE = "കൎ" * 20   # a Malayalam sign with no Tamil letter: the mapping cannot be done, the audio is read again


def test_mix_c000_tamil_in_malayalam_letters_is_written_as_tamil_with_no_second_call(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", MIX)
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER)
    stack.asr_replies += [(MALAYALAM, [], "other"), (ENGLISH, [], "en"), (SINHALA, [], "other")]
    _, j = transcribe(front, tones([(120, 12)]), vad="false")
    assert len(stack.asr) == 3
    assert MALAYALAM not in j["text"] and TAMIL in j["text"] and SINHALA in j["text"] and ENGLISH in j["text"]
    assert {s["language"] for s in j["segments"]} <= {"ta", "en", "si"} and "ml" not in {s["language"] for s in j["segments"]}


def test_a_pure_tamil_recording_written_in_malayalam_is_written_as_tamil(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", three((0.0, 4.0), (4.5, 8.0), (8.5, 12.0)))
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER)
    stack.asr_replies += [(MALAYALAM, [], "other")] * 3
    _, j = transcribe(front, tones([(120, 12)]), vad="false")
    assert len(stack.asr) == 3 and j["text"].count(TAMIL) == 3 and MALAYALAM not in j["text"]
    assert j["language"] == "ta"


def test_chunks_that_cannot_be_mapped_are_read_again_with_the_owners_scripts(front, stack, monkeypatch):
    """The fallback: the old re-read, every chunk of a recording in the wrong script, whatever their number."""
    monkeypatch.setattr(longform, "plan_chunks", three((0.0, 4.0), (4.5, 8.0), (8.5, 12.0)))
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER)
    stack.asr_replies += [(UNMAPPABLE, [], "other")] * 3 + [(TAMIL, [], "other")] * 3
    _, j = transcribe(front, tones([(120, 12)]), vad="false")
    assert len(stack.asr) == 6 and j["text"].count(TAMIL) == 3
    allowed = set(stack.asr[3][0]["allowed_scripts"].split(","))
    assert "MALAYALAM" not in allowed and {"TAMIL", "SINHALA", "LATIN"} <= allowed


def test_nothing_changes_without_expected_languages(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", MIX)
    monkeypatch.setattr(longform, "expected_scripts", lambda: set())
    stack.asr_replies += [(MALAYALAM, [], "other"), (ENGLISH, [], "en"), (SINHALA, [], "other"), (SINHALA, [], "other")]
    _, j = transcribe(front, tones([(120, 12)]), vad="false")
    assert MALAYALAM in j["text"] and TAMIL not in j["text"]


def test_a_malayalam_speaker_who_enables_it_is_left_alone(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", MIX)
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER | {"MALAYALAM"})
    stack.asr_replies += [(MALAYALAM, [], "other"), (ENGLISH, [], "en"), (SINHALA, [], "other")]
    _, j = transcribe(front, tones([(120, 12)]), vad="false")
    assert len(stack.asr) == 3 and MALAYALAM in j["text"]


def test_sinhala_english_and_tamil_that_are_already_right_cost_no_second_call(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", MIX)
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER)
    stack.asr_replies += [(TAMIL, [], "other"), (ENGLISH, [], "en"), (SINHALA, [], "other")]
    _, j = transcribe(front, tones([(120, 12)]), vad="false")
    assert len(stack.asr) == 3 and TAMIL in j["text"] and SINHALA in j["text"]


def test_a_request_that_names_languages_still_wins_and_is_not_read_twice(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", MIX)
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER)
    stack.asr_replies += [(TAMIL, [], "other"), (ENGLISH, [], "en"), (SINHALA, [], "other")]
    transcribe(front, tones([(120, 12)]), vad="false", languages="ta,si,en")
    assert len(stack.asr) == 3 and set(stack.asr[0][0]["allowed_scripts"].split(",")) == OWNER


# ---- where the owner's languages come from ----------------------------------------------------------------------------
def test_expected_scripts_come_from_the_environment_then_settings_toml(monkeypatch, tmp_path):
    monkeypatch.delenv("EXPECTED_LANGUAGES", raising=False)
    file = tmp_path / "settings.toml"
    monkeypatch.setenv("ROUTER_SETTINGS", str(file))
    assert longform.expected_scripts() == set()                      # no file, no default: nothing changes
    file.write_text('languages = "ta, si, en"\n')
    assert longform.expected_scripts() == OWNER
    file.write_text('languages = ["ta", "en"]\n')
    assert longform.expected_scripts() == {"TAMIL", "LATIN"}
    file.write_text('languages = "klingon"\n')
    assert longform.expected_scripts() == set()                      # a bad value never fails a job
    monkeypatch.setenv("EXPECTED_LANGUAGES", "si,en")
    assert longform.expected_scripts() == {"SINHALA", "LATIN"}       # the environment wins

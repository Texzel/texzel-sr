"""Script to script in the job: Malayalam, Telugu and Kannada letters written for Tamil speech become Tamil letters.

omniasr hears Tamil and writes it in a sister script (mix_c000: "അഷ്വെൻസ് തമിഴ്മണം കമഴും പലകാരം"). That text is phonetically right, so
the second look maps it letter by letter instead of reading the audio again with the wrong script banned (which lost letters and
marks). The table itself and its tests live in the texzel-trl package (tests/test_texzel_trl.py in that repo). The tests here
go through the router's own job code.

Run: pytest"""

import threading

import pytest

from texzel_sr import longform  # noqa: E402
import texzel_trl  # noqa: E402
from test_longform import front, stack, tones, transcribe  # noqa: E402,F401  (stack and front are fixtures)

MIX_C000 = "അഷ്വെൻസ് തമിഴ്മണം കമഴും പലകാരം."
MIX_C000_TAMIL = "அஷ்வென்ஸ் தமிழ்மணம் கமழும் பலகாரம்."


def test_the_router_uses_the_texzel_trl_table():
    assert longform.transliterate is texzel_trl
    assert texzel_trl.to_tamil(MIX_C000) == MIX_C000_TAMIL


# ---- in the job -----------------------------------------------------------------------------------------------------
OWNER = {"TAMIL", "SINHALA", "LATIN"}


def test_the_second_look_writes_the_sister_script_as_tamil_with_no_second_call(monkeypatch):
    calls = []
    monkeypatch.setattr(longform, "asr_chunk", lambda *a, **k: calls.append(a) or ("never", [], ""))
    words = [{"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4, "timing_source": "ctc_self"} for i, w in enumerate(MIX_C000.split())]
    chunks = [(0.0, 3.0, MIX_C000, words, "other")]
    out = longform.second_look(None, chunks, threading.Event(), expected=OWNER)
    assert calls == [] and out[0][2] == MIX_C000_TAMIL
    assert [w["word"] for w in out[0][3]] == MIX_C000_TAMIL.split()
    assert [w["start"] for w in out[0][3]] == [0.0, 0.5, 1.0, 1.5]            # the times stay


def test_with_ml_listed_the_malayalam_stays_malayalam(monkeypatch):
    monkeypatch.setattr(longform, "asr_chunk", lambda *a, **k: pytest.fail("no second call"))
    chunks = [(0.0, 3.0, MIX_C000, [], "other")]
    assert longform.second_look(None, chunks, threading.Event(), expected=OWNER | {"MALAYALAM"})[0][2] == MIX_C000


def test_a_chunk_that_cannot_be_mapped_is_read_again(monkeypatch):
    again = []
    monkeypatch.setattr(longform, "asr_chunk", lambda wav, allowed=None, **k: again.append(allowed) or ("தமிழ்", [], "other"))
    import numpy as np
    chunks = [(0.0, 3.0, "കൎ" * 8, [], "other")]
    out = longform.second_look(np.zeros(16000 * 4, dtype=np.float32), chunks, threading.Event(), expected=OWNER)
    assert len(again) == 1 and "MALAYALAM" not in again[0] and out[0][2] == "தமிழ்"


def test_mix_c000_through_the_whole_job(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: [(0.0, 4.0)])
    monkeypatch.setattr(longform, "expected_scripts", lambda: OWNER)
    stack.asr_replies += [(MIX_C000, [], "other")]
    _, j = transcribe(front, tones([(120, 4)]), vad="false")
    assert len(stack.asr) == 1 and j["text"] == MIX_C000_TAMIL and j["language"] == "ta"

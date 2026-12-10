"""PROFILE=cpu-english (optional, processor only): English chunks go to Parakeet, timed by its own word times (`timing_source` is
"parakeet"), padded by the same cut rule. `auto` is unchanged. The Parakeet replies are a recorded sherpa-onnx result of the JFK clip
(tests/recorded/jfk.parakeet.json: the text, the duration and the word pieces a Parakeet service answered for it)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
from texzel_sr import align  # noqa: E402
from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402
from test_words import ENGLISH, SINHALA, ask, stack  # noqa: E402,F401

RECORDED = json.loads((HERE / "recorded/jfk.parakeet.json").read_text())
JFK = RECORDED["text"]
PIECES = RECORDED["pieces"]
OMNI, PARA = "/upstream/omniasr/inference", "/upstream/parakeet/inference"


def parakeet_reply(text, pieces, duration):
    """The CrispASR shape of one decode: one segment with the pieces as tokens."""
    return {"text": text, "segments": [{"t0": pieces[0]["t0"] if pieces else 0, "t1": int(duration * 1000), "text": text, "tokens": pieces}]}


@pytest.fixture
def cpu_english(monkeypatch):
    monkeypatch.setattr(align, "PROFILE", "cpu-english")
    monkeypatch.setattr(align, "CPU_ENGLISH", True)
    monkeypatch.setattr(router, "EN_MODEL", "parakeet")


def hears_english(swap):
    swap.replies[OMNI] = {"text": JFK, "segments": [{"t0": 0, "t1": 11000, "text": JFK}]}
    swap.replies[PARA] = parakeet_reply(JFK, PIECES, RECORDED["duration"])


def test_auto_is_the_default_and_cohere_stays_the_english_model():
    assert align.PROFILE == "auto" and align.CPU_ENGLISH is False and router.EN_MODEL == "cohere"
    assert longform.SPEECH_MODELS == ("omniasr", "cohere") and longform.health()["word_timing"]["profile"] == "auto"


def run_align(env):
    return subprocess.run([sys.executable, "-c", "from texzel_sr import align; print(align.PROFILE, align.EN_MODEL)"], cwd=HERE.parent, env=env,
                          capture_output=True, text=True)


def test_the_profile_is_read_from_the_environment_and_a_bad_one_stops_the_router(monkeypatch):
    import os
    base = {**os.environ, "PROFILE": "cpu-english"}
    r = run_align(base)
    assert r.returncode == 0 and r.stdout.split() == ["cpu-english", "parakeet"]
    assert run_align({**base, "EN_MODEL": "cohere"}).stdout.split() == ["cpu-english", "cohere"]
    bad = run_align({**base, "PROFILE": "gpu-only"})
    assert bad.returncode != 0 and "PROFILE must be one of auto, cpu-english" in bad.stderr


def test_english_goes_to_parakeet_with_its_own_times_tagged_parakeet(stack, cpu_english):
    base, swap = stack
    hears_english(swap)
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "parakeet" and j["text"] == JFK
    assert " ".join(w["word"] for w in j["words"]) == JFK
    assert {w["timing_source"] for w in j["words"]} == {"parakeet"} and not any(w["est"] for w in j["words"])
    assert (j["words"][0]["word"], j["words"][0]["start"], j["words"][0]["p"] > 0.9) == ("And", 0.24, True)
    assert not any(b"return_logits" in body for _, body in swap.seen)   # no CTC frames: Parakeet's times are the times
    assert all(p != "/upstream/cohere/inference" for p, _ in swap.seen)


def test_word_timing_off_is_still_the_models_own_times_tagged_own(stack, cpu_english):
    base, swap = stack
    hears_english(swap)
    j, _ = ask(base, extra=[("word_timing", "off")])
    assert {w["timing_source"] for w in j["words"]} == {"own"} and j["words"][0]["start"] == 0.24


def test_the_cut_rule_is_the_same_for_parakeet_words(stack, cpu_english):
    base, swap = stack
    hears_english(swap)
    j, _ = ask(base)
    words = [{"word": w["word"], "start": w["start"], "end": w["end"], "lang": "en", "timing_source": w["timing_source"]} for w in j["words"]]
    out = longform.public_segments(longform.build_segments(words))
    flat = [w for s in out for w in s["words"]]
    assert {w["timing_source"] for w in flat} == {"parakeet"}
    assert flat[0]["cut_start"] == 0.2   # 40 ms before "And" (0.24)
    assert all(a["cut_end"] <= b["cut_start"] + 1e-9 for a, b in zip(flat, flat[1:]))   # two cuts never overlap
    assert all(w["cut_end"] - w["end"] <= 0.08 + 1e-9 and w["start"] - w["cut_start"] <= 0.04 + 1e-9 for w in flat)
    ask_gap = [w for a, w in zip(flat, flat[1:]) if w["start"] - a["end"] >= 0.12]   # a long pause: the full pads
    assert ask_gap and all(abs(w["start"] - w["cut_start"] - 0.04) < 1e-9 for w in ask_gap)


def test_the_openai_route_of_parakeet_is_the_fallback_and_is_tagged_too(stack, cpu_english):
    base, swap = stack
    swap.replies[OMNI] = {"text": JFK, "segments": [{"t0": 0, "t1": 11000, "text": JFK}]}
    swap.replies["/v1/audio/transcriptions"] = {"text": JFK, "words": [{"word": w, "start": i * 0.3, "end": i * 0.3 + 0.2, "p": 0.9}
                                                                        for i, w in enumerate(JFK.split())]}
    j, headers = ask(base)   # /upstream/parakeet/inference is not answered: the words come from the OpenAI route
    assert headers["X-Routed-Model"] == "parakeet" and {w["timing_source"] for w in j["words"]} == {"parakeet"}
    assert any(b"word_timestamps" in body for p, body in swap.seen if p == "/v1/audio/transcriptions")


def test_other_languages_are_unchanged_by_the_profile(stack, cpu_english):
    base, swap = stack
    swap.replies[OMNI] = {"text": SINHALA, "segments": [{"t0": 0, "t1": 4000, "text": SINHALA}]}
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "omniasr" and j["text"] == SINHALA
    assert all(p != PARA for p, _ in swap.seen)

"""PARAKEET_DEVICE=auto|cpu|gpu and the per-request `device` field. No GPU, no nvidia-smi and no sherpa-onnx are used: the free VRAM
reading, the busy check and llama-swap are all stand-ins."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
from texzel_sr import device  # noqa: E402
from texzel_sr import longform  # noqa: E402
from test_profile import JFK, OMNI, PARA, cpu_english, hears_english  # noqa: E402,F401
from test_words import ask, stack  # noqa: E402,F401


@pytest.fixture(autouse=True)
def card(monkeypatch):
    """A card with 6000 MB free, no render, no earlier failure, PARAKEET_DEVICE=auto."""
    state = {"free": 6000, "busy": None}
    monkeypatch.setattr(device, "free_mb", lambda *a: state["free"])
    monkeypatch.setattr(device, "render_busy", lambda: state["busy"])
    monkeypatch.setattr(device, "_failed", [0.0])
    monkeypatch.setattr(device, "DEFAULT", "auto")
    return state


def test_cpu_and_gpu_are_taken_as_asked(card):
    card["free"] = 100   # even a full card: gpu is the caller's choice (gpu-guard waits for room)
    assert device.pick("gpu")[0] == "parakeet-gpu"
    card["free"] = 6000
    assert device.pick("cpu")[0] == "parakeet"


def test_auto_uses_the_gpu_when_the_card_has_room(card):
    model, why = device.pick("auto")
    assert model == "parakeet-gpu" and "6000 MB free" in why
    card["free"] = device.GPU_NEED_MB
    assert device.pick(None)[0] == "parakeet-gpu"   # no value at all means PARAKEET_DEVICE, here auto


def test_auto_uses_the_cpu_when_the_card_is_full_missing_or_in_use(card):
    card["free"] = device.GPU_NEED_MB - 1
    assert device.pick("auto")[0] == "parakeet"
    card["free"] = None
    model, why = device.pick("auto")
    assert model == "parakeet" and "no NVIDIA card" in why
    card.update(free=6000, busy="another program holds 1 open lease(s)")
    model, why = device.pick("auto")
    assert model == "parakeet" and "lease" in why


def test_a_plugin_idle_check_is_a_busy_card(monkeypatch):
    from texzel_sr import plugins
    monkeypatch.undo()   # the autouse card fixture replaces render_busy; this test wants the real one
    plugins.clear()
    assert device.render_busy() is None   # no plugin: never busy
    plugins.register_idle_check(lambda swap: "a render is running")
    try:
        assert device.render_busy() == "a render is running"
    finally:
        plugins.clear()


def test_auto_stays_on_the_cpu_for_a_minute_after_a_gpu_failure(card, monkeypatch):
    device.note_failure()
    assert device.pick("auto")[0] == "parakeet"
    assert device.pick("gpu")[0] == "parakeet-gpu"   # an explicit choice still goes to the GPU
    monkeypatch.setattr(device, "_failed", [device.time.time() - device.FAIL_COOLDOWN_S - 1])
    assert device.pick("auto")[0] == "parakeet-gpu"


def test_the_request_wins_over_the_environment_default(card, monkeypatch):
    monkeypatch.setattr(device, "DEFAULT", "cpu")
    assert device.pick(None)[0] == "parakeet" and device.pick("gpu")[0] == "parakeet-gpu"
    monkeypatch.setattr(device, "DEFAULT", "gpu")
    assert device.pick(None)[0] == "parakeet-gpu" and device.pick("cpu")[0] == "parakeet"


def test_a_bad_device_value_is_refused():
    assert device.requested([("device", " GPU ")]) == "gpu" and device.requested([("device", "")]) is None and device.requested([]) is None
    with pytest.raises(device.BadDevice, match="auto, cpu, gpu"):
        device.requested([("device", "tpu")])


def test_the_environment_default_is_read_and_a_bad_one_stops_the_router():
    import os
    code = "from texzel_sr import device; print(device.DEFAULT)"
    ok = subprocess.run([sys.executable, "-c", code], cwd=HERE.parent, env={**os.environ, "PARAKEET_DEVICE": "GPU"}, capture_output=True, text=True)
    assert ok.stdout.split() == ["gpu"]
    bad = subprocess.run([sys.executable, "-c", code], cwd=HERE.parent, env={**os.environ, "PARAKEET_DEVICE": "vulkan"}, capture_output=True, text=True)
    assert bad.returncode != 0 and "PARAKEET_DEVICE must be one of auto, cpu, gpu" in bad.stderr


def test_health_lists_the_devices_each_model_supports():
    h = longform.health()
    assert h["devices"]["parakeet"] == ["cpu", "gpu"] and h["devices"]["omniasr"] == ["gpu"]
    assert h["device"]["default"] == "auto" and h["device"]["choices"] == ["auto", "cpu", "gpu"] and h["device"]["models"]["gpu"] == "parakeet-gpu"


# ---- through the HTTP handler ----
GPU_PARA = "/upstream/parakeet-gpu/inference"


def hears_on_gpu(swap):
    hears_english(swap)
    swap.replies[GPU_PARA] = swap.replies[PARA]


def test_auto_sends_english_to_the_gpu_model_with_the_same_timing_source(stack, cpu_english):
    base, swap = stack
    hears_on_gpu(swap)
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "parakeet-gpu" and j["text"] == JFK
    assert {w["timing_source"] for w in j["words"]} == {"parakeet"}
    assert all(p != PARA for p, _ in swap.seen)
    assert not any(b'name="device"' in body for _, body in swap.seen)   # the models never see the field


def test_the_request_field_chooses_the_cpu_and_beats_the_gpu_default(stack, cpu_english, monkeypatch):
    base, swap = stack
    hears_on_gpu(swap)
    monkeypatch.setattr(device, "DEFAULT", "gpu")
    j, headers = ask(base, extra=[("device", "cpu")])
    assert headers["X-Routed-Model"] == "parakeet" and {w["timing_source"] for w in j["words"]} == {"parakeet"}
    assert all(p != GPU_PARA for p, _ in swap.seen)


def test_a_gpu_failure_falls_back_to_the_cpu_with_a_log_line(stack, cpu_english, capsys):
    base, swap = stack
    hears_english(swap)   # the stand-in has no reply for the GPU model: the call fails as an out of memory crash would
    j, headers = ask(base, extra=[("device", "gpu")])
    assert headers["X-Routed-Model"] == "parakeet" and j["text"] == JFK and {w["timing_source"] for w in j["words"]} == {"parakeet"}
    out = capsys.readouterr().out
    assert "parakeet-gpu failed" in out and "falling back to parakeet on the CPU" in out
    assert device.pick("auto")[0] == "parakeet"   # and auto keeps off the GPU for a while


def test_a_gpu_failure_on_the_openai_route_also_falls_back(stack, cpu_english):
    base, swap = stack
    swap.replies[OMNI] = {"text": JFK, "segments": [{"t0": 0, "t1": 11000, "text": JFK}]}
    swap.replies["/v1/audio/transcriptions"] = {"text": JFK, "words": [{"word": w, "start": i * 0.3, "end": i * 0.3 + 0.2, "p": 0.9}
                                                                        for i, w in enumerate(JFK.split())]}
    # neither /upstream/parakeet-gpu/inference nor /upstream/parakeet/inference answers: both token paths fail, the OpenAI route answers
    j, headers = ask(base, extra=[("device", "gpu")])
    assert j["text"] == JFK and {w["timing_source"] for w in j["words"]} == {"parakeet"}
    assert headers["X-Routed-Model"] in ("parakeet", "parakeet-gpu")


def test_a_bad_device_is_a_400(stack, cpu_english):
    import urllib.error
    base, swap = stack
    hears_on_gpu(swap)
    with pytest.raises(urllib.error.HTTPError) as e:
        ask(base, extra=[("device", "tpu")])
    assert e.value.code == 400 and b"device must be one of" in e.value.read()


def test_the_device_field_changes_nothing_when_the_english_model_is_cohere(stack, monkeypatch):
    base, swap = stack
    swap.replies[OMNI] = {"text": JFK, "segments": [{"t0": 0, "t1": 11000, "text": JFK}]}
    swap.replies["/upstream/cohere/inference"] = {"text": JFK, "segments": [{"t0": 0, "t1": 11000, "text": JFK, "tokens": []}]}
    _, headers = ask(base, extra=[("device", "gpu")])
    assert headers["X-Routed-Model"] == "cohere"


def test_the_long_recording_route_passes_the_device_to_every_chunk(monkeypatch):
    seen = []
    monkeypatch.setattr(longform, "multipart", lambda fields, f: (seen.append(dict(fields)) or ("multipart/form-data; boundary=x", b"")))
    monkeypatch.setattr(longform, "post", lambda *a, **k: (200, {}, json.dumps({"text": "hi", "words": []}).encode()))
    longform.asr_chunk(b"RIFF", device="gpu")
    longform.asr_chunk(b"RIFF")
    assert seen[0]["device"] == "gpu" and "device" not in seen[1]

"""GET /idle: is the machine free for background work (read only). Idle is zero requests in flight and no reason from a plugin. A model that is
loaded with no request (a translation model after a translation, a preloaded speech model) is idle. llama-swap is replaced; nothing is asked
of a real machine."""

import pytest

from texzel_sr import longform, plugins


@pytest.fixture(autouse=True)
def no_plugins():
    plugins.clear()
    yield
    plugins.clear()


def world(monkeypatch, running):
    monkeypatch.setattr(longform, "fetch_running", lambda base=None: running)


def test_idle_with_the_asr_group_resident(monkeypatch):
    world(monkeypatch, {"omniasr": "ready", "cohere": "ready", "auto": "ready", "preprocess": "ready"})
    assert longform.idle() == {"idle": True, "reasons": [], "active": 0, "in_flight": {}}


def test_gemma_resident_with_no_request_is_idle(monkeypatch):
    world(monkeypatch, {"gemma4-e4b": "ready", "omniasr": "ready"})
    assert longform.idle()["idle"] is True


def test_a_translation_in_progress_is_busy_and_idle_again_when_it_ends(monkeypatch):
    world(monkeypatch, {"gemma4-e4b": "ready"})
    with longform.proxied("http://127.0.0.1:8090/upstream/gemma4-e4b/v1/chat/completions"):
        out = longform.idle()
        assert out["idle"] is False and out["in_flight"] == {"gemma4-e4b": 1} and "gemma4-e4b" in out["reasons"][0]
    assert longform.idle()["idle"] is True


def test_a_transcription_in_flight_is_busy(monkeypatch):
    world(monkeypatch, {"omniasr": "ready", "auto": "ready"})
    with longform.chunk_in_flight():
        out = longform.idle()
    assert out["idle"] is False and out["active"] == 1 and "in flight" in out["reasons"][0]
    assert longform.idle()["idle"] is True


def test_llama_swap_not_answering_is_not_idle(monkeypatch):
    world(monkeypatch, None)
    assert longform.idle()["idle"] is False


def test_a_plugin_reason_is_busy_and_is_listed(monkeypatch):
    world(monkeypatch, {"omniasr": "ready"})
    plugins.register_idle_check(lambda swap: "a render is running")
    out = longform.idle()
    assert out["idle"] is False and out["reasons"] == ["a render is running"]


def test_a_plugin_that_sees_nothing_leaves_the_machine_idle(monkeypatch):
    world(monkeypatch, {"omniasr": "ready"})
    plugins.register_idle_check(lambda swap: None)
    assert longform.idle()["idle"] is True


def test_a_plugin_check_that_raises_is_a_reason_not_a_crash(monkeypatch):
    world(monkeypatch, {"omniasr": "ready"})

    def broken(swap):
        raise RuntimeError("boom")

    plugins.register_idle_check(broken)
    out = longform.idle()
    assert out["idle"] is False and "boom" in out["reasons"][0]

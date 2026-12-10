"""The router's long recording API (longform.py), through the real router handler.

llama-swap, the `auto` ASR chunk route, `preprocess`, `speakers` and gemma4-e4b are one small stand-in HTTP server,
so the tests need no GPU and no models, but the whole path (upload, decode, VAD, chunking, ASR calls, segments,
speakers, translation, rendering, HTTP) is the real one.

Run: pytest  (needs pytest, numpy; av for the decoder test)
"""
import io
import json
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402

REAL_DECODE = longform.decode
RATE = 16000
TAMIL = "வணக்கம் நண்பர்களே இன்று எப்படி இருக்கிறீர்கள்"


def tones(plan):
    """A mono 16 kHz WAV. Each (hz, seconds) is one stretch of one voice."""
    parts = []
    for hz, secs in plan:
        t = np.arange(int(RATE * secs)) / RATE
        parts.append(sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3)) * 0.3)
    pcm = (np.concatenate(parts) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav(path):
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def words(*items):
    return [{"word": w, "start": a, "end": b, "p": 0.9, "est": False} for w, a, b in items]


class Stack:
    """llama-swap and the router's chunk route: records every call, answers from what a test set."""

    def __init__(self):
        self.asr, self.asr_replies, self.asr_status, self.asr_gate = [], [], 200, None
        self.vad_calls, self.vad_status, self.vad_regions = 0, 200, [{"start_ms": 0, "end_ms": 3000}]
        self.chat_calls = []
        self.speaker_calls, self.speaker_reply = [], (200, {"turns": [], "count": 0, "duration": 0.0, "seconds": 0.1})
        self.speaker_script, self.asr_script, self.chat_script = [], [], []   # (status, body) answered first, one per call (out of memory tests)

    def english(self):
        self.asr_replies.append(("hello there friend.", words(("hello", 0.1, 0.5), ("there", 0.6, 1.0), ("friend.", 1.1, 1.6)), "en"))


@pytest.fixture
def stack(monkeypatch):
    st = Stack()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, code, obj, headers=None):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/v1/audio/transcriptions":
                fields, file = longform.parse_form(self.headers["Content-Type"], body)
                st.asr.append((dict(fields), file[3]))
                if st.asr_script:
                    return self.reply(*st.asr_script.pop(0))
                if st.asr_gate is not None and len(st.asr) == 1:
                    st.asr_gate.wait(5)
                if st.asr_status != 200:
                    return self.reply(st.asr_status, {"error": "boom"})
                text, w, header = st.asr_replies.pop(0) if st.asr_replies else ("", [], "")
                return self.reply(200, {"text": text, "words": w}, {"X-Detected-Language": header, "X-Routed-Model": "cohere" if header == "en" else "omniasr"} if header else None)
            if self.path == "/upstream/preprocess/v1/preprocess":
                st.vad_calls += 1
                return self.reply(st.vad_status, {"speech": st.vad_regions} if st.vad_status == 200 else {"error": "down"})
            if self.path == "/upstream/speakers/v1/speakers":
                fields, file = longform.parse_form(self.headers["Content-Type"], body)
                st.speaker_calls.append((dict(fields), file[3] if file else None))
                if st.speaker_script:
                    return self.reply(*st.speaker_script.pop(0))
                return self.reply(*st.speaker_reply)
            if self.path == "/v1/chat/completions":
                req = json.loads(body)
                st.chat_calls.append(req)
                if st.chat_script:
                    return self.reply(*st.chat_script.pop(0))
                user = req["messages"][-1]["content"]
                try:
                    content = json.dumps(["EN " + x for x in json.loads(user)], ensure_ascii=False)
                except ValueError:
                    content = "EN " + user
                return self.reply(200, {"choices": [{"message": {"content": content}}]})
            self.reply(404, {"error": "not found"})

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setattr(longform, "SWAP", url)
    monkeypatch.setattr(longform, "SELF", url)
    monkeypatch.setattr(longform, "decode", read_wav)
    # one request at a time, so the canned replies come back in the order the tests list them (tests of the pool say otherwise)
    monkeypatch.setattr(longform, "ASR_WORKERS", 1)
    monkeypatch.setattr(longform, "TRANSLATE_WORKERS", 1)
    yield st
    httpd.shutdown()


@pytest.fixture
def front():
    """The real router handler on its own port."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), router.H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def call(front, path, wav=None, **form):
    fields = list(form.items())
    if wav is None:
        req = longform.urllib.request.Request(front + path, data=b"", method="POST")
    else:
        ctype, body = longform.multipart(fields, ("file", "a.wav", "audio/wav", wav))
        req = longform.urllib.request.Request(front + path, data=body, method="POST", headers={"Content-Type": ctype})
    try:
        with longform.urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except longform.urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def transcribe(front, wav, **form):
    return call(front, "/v1/transcribe", wav, **form)


# ---- /v1/transcribe: fields and shape --------------------------------------------------------------------------
def test_an_english_clip_has_the_documented_shape(front, stack):
    stack.english()
    status, j = transcribe(front, tones([(120, 3)]), formats="txt,srt,vtt", vad="false")
    assert status == 200
    assert set(j) == {"duration", "language", "text", "segments", "rendered", "translation", "speakers", "ladder", "languages"}
    assert j["ladder"]["rung"] == 0 and j["ladder"]["steps"] == []   # nothing went wrong
    assert j["language"] == "en" and j["duration"] == 3.0 and j["text"] == "hello there friend."
    assert j["translation"] is None and j["speakers"] is None
    assert set(j["rendered"]) == {"txt", "srt", "vtt"} and j["rendered"]["txt"] == "hello there friend.\n"
    assert "00:00:00,100 --> 00:00:01,600" in j["rendered"]["srt"] and j["rendered"]["vtt"].startswith("WEBVTT")
    (seg,) = j["segments"]
    assert set(seg) == {"start", "end", "text", "language", "words"}
    assert [w["text"] for w in seg["words"]] == ["hello", "there", "friend."]
    assert all(set(w) == {"start", "end", "text", "timing_source", "cut_start", "cut_end"} for w in seg["words"])   # WP-O7 added the last three


def test_the_chunk_route_gets_the_fields_Texzel_uses(front, stack):
    stack.english()
    transcribe(front, tones([(120, 3)]), vad="false")
    fields, body = stack.asr[0]
    assert fields == {"model": "auto", "response_format": "json", "word_timestamps": "1"} and b"RIFF" in body


def test_formats_default_to_txt_and_unknown_ones_are_a_400(front, stack):
    stack.english()
    assert set(transcribe(front, tones([(120, 3)]), vad="false")[1]["rendered"]) == {"txt"}
    status, j = transcribe(front, tones([(120, 3)]), formats="json")
    assert status == 400 and "unknown formats" in j["error"]
    status, j = transcribe(front, tones([(120, 3)]), translate="maybe")
    assert status == 400 and "translate must be" in j["error"]
    assert call(front, "/v1/transcribe")[0] == 400   # no file


def test_the_language_comes_from_the_script_and_translation_is_asked_for(front, stack):
    stack.asr_replies += [(TAMIL, [], "other"), (TAMIL, [], "other")]
    _, plain = transcribe(front, tones([(120, 3)]), vad="false")
    assert plain["language"] == "ta" and plain["translation"] is None and plain["segments"][0]["language"] == "ta"
    _, j = transcribe(front, tones([(120, 3)]), vad="false", translate="true")
    t = j["translation"]
    assert set(t) == {"language", "text", "segments", "rendered"} and t["language"] == "en"
    assert t["text"] == "EN " + TAMIL and t["rendered"]["txt"] == "EN " + TAMIL + "\n"
    assert t["segments"][0]["start"] == j["segments"][0]["start"] and t["segments"][0]["language"] == "en"
    assert len(stack.chat_calls) == 1 and stack.chat_calls[0]["model"] == "gemma4-e4b"


def test_english_segments_are_not_sent_to_gemma(front, stack):
    stack.english()
    _, j = transcribe(front, tones([(120, 3)]), vad="false", translate="true")
    assert j["translation"]["text"] == "hello there friend." and stack.chat_calls == []


def test_a_latin_language_guess_from_the_router_is_used(front, stack):
    stack.asr_replies.append(("bonjour mes amis", [], "fr"))
    assert transcribe(front, tones([(120, 3)]), vad="false")[1]["language"] == "fr"


def test_words_without_times_are_spread_over_the_chunk(front, stack):
    stack.asr_replies.append(("one two three", [], "en"))
    w = transcribe(front, tones([(120, 3)]), vad="false")[1]["segments"][0]["words"]
    assert [x["text"] for x in w] == ["one", "two", "three"]
    assert w[0]["start"] < w[1]["start"] < w[2]["start"] <= w[2]["end"] <= 3.0


def test_chunks_keep_their_place_in_the_file(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **window: [(0.0, 2.0), (2.0, 4.0)])
    stack.asr_replies += [("first.", words(("first.", 0.2, 0.9)), "en"), ("second.", words(("second.", 0.3, 1.0)), "en")]
    _, j = transcribe(front, tones([(120, 4)]), vad="false")
    assert [(s["text"], s["words"][0]["start"]) for s in j["segments"]] == [("first.", 0.2), ("second.", 2.3)]


def test_silence_gives_an_empty_transcript(front, stack):
    status, j = transcribe(front, tones([(0, 2)]), vad="false")
    assert status == 200 and j["segments"] == [] and j["rendered"]["txt"] == "\n" and j["language"] == "en"


def test_vad_asks_silero_and_falls_back_to_an_energy_gate(front, stack):
    stack.english()
    transcribe(front, tones([(120, 3)]), vad="true")
    assert stack.vad_calls == 1 and len(stack.asr) == 1
    stack.vad_status = 500
    stack.english()
    assert transcribe(front, tones([(120, 3)]), vad="true")[1]["text"] == "hello there friend."
    stack.english()
    calls = stack.vad_calls
    transcribe(front, tones([(120, 3)]), vad="false")
    assert stack.vad_calls == calls


def test_a_model_that_is_down_is_a_500_that_says_so(front, stack, monkeypatch):
    stack.asr_status = 503
    status, j = transcribe(front, tones([(120, 3)]), vad="false")
    assert status == 500 and "Upstream" in j["error"] and "503" in j["error"]
    monkeypatch.setattr(longform, "SELF", "http://127.0.0.1:9")
    status, j = transcribe(front, tones([(120, 3)]), vad="false")
    assert status == 500 and "unreachable" in j["error"]


def test_audio_that_cannot_be_read_is_a_400(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "decode", lambda p: (_ for _ in ()).throw(RuntimeError("no such codec")))
    status, j = transcribe(front, b"not audio")
    assert status == 400 and "could not read the audio" in j["error"]


# ---- speakers ---------------------------------------------------------------------------------------------------
TURNS = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}, {"start": 2.0, "end": 4.0, "speaker": "SPEAKER_01"}]


def test_speakers_label_segments_and_words(front, stack):
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    stack.asr_replies.append(("low voice. high voice.", words(("low", 0.1, 0.5), ("voice.", 0.6, 1.4), ("high", 2.1, 2.5), ("voice.", 2.6, 3.2)), "en"))
    _, j = transcribe(front, tones([(120, 2), (260, 2)]), vad="false", speakers="true", speaker_model="Revai/reverb-diarization-v2")
    assert j["speakers"] == {"count": 2, "turns": TURNS, "seconds": 1.2}
    assert [s["speaker"] for s in j["segments"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert all(w["speaker"] == s["speaker"] for s in j["segments"] for w in s["words"])
    assert j["rendered"]["txt"] == "[SPEAKER_00] low voice.\n[SPEAKER_01] high voice.\n"
    fields, data = stack.speaker_calls[0]
    assert fields == {"speaker_model": "Revai/reverb-diarization-v2"} and data[:4] == b"RIFF"   # the original upload


def test_a_speakers_error_is_passed_on(front, stack):
    stack.speaker_reply = (400, {"error": "speakers need HF_TOKEN (environment or the env file)"})
    stack.english()
    status, j = transcribe(front, tones([(120, 3)]), vad="false", speakers="true")
    assert status == 400 and "HF_TOKEN" in j["error"]
    stack.speaker_reply = (500, {"error": "RuntimeError: could not load"})
    stack.english()
    status, j = transcribe(front, tones([(120, 3)]), vad="false", speakers="true")
    assert status == 500 and "could not load" in j["error"]


def test_v1_speakers_is_forwarded_as_it_is(front, stack):
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    status, j = call(front, "/v1/speakers", tones([(120, 4)]), speaker_model="X/y")
    assert status == 200 and set(j) == {"turns", "count", "duration", "seconds"} and set(j["turns"][0]) == {"start", "end", "speaker"}
    assert stack.speaker_calls[0][0] == {"speaker_model": "X/y"}
    stack.speaker_reply = (400, {"error": "could not read the audio: x"})
    assert call(front, "/v1/speakers", b"x")[0] == 400


# ---- health, cancel, the rest of the router ----------------------------------------------------------------------------
def test_health_shape(front):
    with longform.urllib.request.urlopen(front + "/health", timeout=10) as r:
        j = json.loads(r.read())
    timing = j.pop("word_timing")   # WP-O7, tested in test_align.py
    assert timing["default"] == "ctc_self"
    assert j.pop("oom") == {"oom_last_hour": {}, "fits": True}
    assert j.pop("devices") == {"parakeet": ["cpu", "gpu"], "omniasr": ["gpu"], "cohere": ["gpu"]} and j.pop("device")["default"] == "auto"
    assert j == {"status": "ok", "version": 2, "speech_model": "auto", "translate_model": "gemma4-e4b",
                 "speakers_model": "speakers", "active": 0}


def test_cancelling_an_unknown_job(front):
    assert call(front, "/v1/jobs/nope/cancel") == (200, {"cancelled": False, "job_id": "nope", "reason": "unknown or finished"})


def test_cancelling_a_running_job_ends_it_with_499(front, stack, monkeypatch):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **window: [(0.0, 1.0), (1.0, 2.0)])
    stack.asr_gate = threading.Event()
    stack.asr_replies += [("a.", words(("a.", 0.1, 0.5)), "en")]
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(transcribe, front, tones([(120, 2)]), vad="false", job_id="j1")
        for _ in range(200):
            if stack.asr:
                break
            time.sleep(0.05)
        assert call(front, "/v1/jobs/j1/cancel")[1]["cancelled"] is True
        stack.asr_gate.set()
        status, j = fut.result(10)
    assert status == 499 and j == {"cancelled": True, "job_id": "j1"} and len(stack.asr) == 1


def test_the_old_whisper_server_routes_do_not_exist(front):
    for path in ("/transcribe", "/diarize", "/cancel"):
        assert call(front, path, b"x")[0] == 404


# ---- planning and decoding -------------------------------------------------------------------------------------------------
def test_chunks_hold_at_most_max_seconds_and_cover_every_region():
    audio = np.random.default_rng(1).normal(0, 0.1, RATE * 60).astype(np.float32)
    regions = [(1.0, 30.0), (31.0, 33.0), (50.0, 52.0)]
    chunks = longform.plan_chunks(audio, regions, 12.0)
    assert all(b - a <= 12.0 + 0.21 for a, b in chunks)
    assert all(chunks[i][1] <= chunks[i + 1][0] for i in range(len(chunks) - 1))
    for a, b in regions:
        assert sum(max(0.0, min(b, e) - max(a, s)) for s, e in chunks) == pytest.approx(b - a, abs=0.05)


def test_the_decoder_reads_a_wav_with_pyav(tmp_path):
    pytest.importorskip("av")
    p = tmp_path / "a.wav"
    p.write_bytes(tones([(120, 1)]))
    a = REAL_DECODE(str(p))
    assert len(a) == RATE and a.dtype == np.float32 and float(np.abs(a).max()) > 0.1


# ---- a command line client (transcribe-remote.py of the box stack) against the same router ---------------------------------
# The client is not part of this package. Set TRANSCRIBE_CLIENT to its path to run these two tests; they skip without it.
def load_client():
    import importlib.util
    import os
    path = os.environ.get("TRANSCRIBE_CLIENT")
    if not path:
        pytest.skip("TRANSCRIBE_CLIENT is not set")
    spec = importlib.util.spec_from_file_location("transcribe_remote", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_client_writes_the_outputs_through_the_router_routes(front, stack, tmp_path, monkeypatch):
    client = load_client()
    monkeypatch.setattr(client, "API", "")   # the test router is reached directly, not through llama-swap's /upstream/auto
    stack.english()
    src = tmp_path / "talk.mp3"
    src.write_bytes(tones([(120, 3)]))
    monkeypatch.setattr(client, "_prep_upload", lambda p: (p, None, ""))
    monkeypatch.setattr(sys, "argv", ["transcribe-remote.py", str(src), "--server", front, "--formats", "txt,srt", "--no-pause"])
    assert client.main() == 0
    assert (tmp_path / "talk.en.txt").read_text() == "hello there friend.\n"
    assert "00:00:00,100 --> 00:00:01,600" in (tmp_path / "talk.en.srt").read_text()


def test_staged_mode_warms_one_stage_at_a_time(front, stack, monkeypatch):
    """ROUTER_STAGED: ASR models only while hearing, then speakers, then Gemma. Never all of them together."""
    events = []

    class FakeWarm:
        def __init__(self, models, every=90.0):
            events.append(("keepwarm", tuple(models)))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            events.append(("keepwarm ended",))

    monkeypatch.setattr(longform, "STAGED", True)
    monkeypatch.setattr(longform, "KeepWarm", FakeWarm)
    monkeypatch.setattr(longform, "warm_model", lambda m: events.append(("warm", m)))
    stack.speaker_reply = (200, {"turns": TURNS, "count": 2, "duration": 4.0, "seconds": 1.2})
    stack.asr_replies.append(("low voice. high voice.", words(("low", 0.1, 0.5), ("voice.", 0.6, 1.4), ("high", 2.1, 2.5), ("voice.", 2.6, 3.2)), "en"))
    status, _ = transcribe(front, tones([(120, 2), (260, 2)]), vad="false", speakers="true", translate="true")
    assert status == 200
    assert events == [("keepwarm", longform.SPEECH_MODELS), ("keepwarm ended",), ("warm", "speakers")]   # an English recording never loads Gemma


SINHALA = "ආයුබෝවන් මම හොඳින් ඉන්නවා ඔබට කොහොමද අද දවස ගැන"


def test_sinhala_pass_reads_only_sinhala_chunks_again_with_the_named_model(monkeypatch):
    chunks = [(0.0, 3.0, SINHALA, [], "si"), (3.0, 6.0, TAMIL, [], "ta"), (6.0, 9.0, SINHALA, [], "si")]
    seen = []

    def again(wav, allowed=None, model=None, journal=None):
        seen.append(model)
        return "7B reading", [], "si"

    monkeypatch.setattr(longform, "asr_chunk", again)
    monkeypatch.setattr(longform, "SINHALA_MODEL", "omniasr-si")
    monkeypatch.setattr(longform, "STAGED", True)
    audio = np.zeros(9 * RATE, dtype=np.float32)
    out = longform.sinhala_pass(audio, chunks, threading.Event())
    assert seen == ["omniasr-si", "omniasr-si"]
    assert [c[2] for c in out] == ["7B reading", TAMIL, "7B reading"]
    assert out[0][:2] == (0.0, 3.0) and out[0][4] == "si"


def test_sinhala_pass_does_nothing_when_off_unstaged_or_without_sinhala(monkeypatch):
    chunks = [(0.0, 3.0, SINHALA, [], "si")]
    monkeypatch.setattr(longform, "asr_chunk", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not be called")))
    audio = np.zeros(3 * RATE, dtype=np.float32)
    for model, staged, text in (("", True, SINHALA), ("omniasr-si", False, SINHALA), ("omniasr-si", True, TAMIL)):
        monkeypatch.setattr(longform, "SINHALA_MODEL", model)
        monkeypatch.setattr(longform, "STAGED", staged)
        assert longform.sinhala_pass(audio, [(0.0, 3.0, text, [], "x")], threading.Event()) == [(0.0, 3.0, text, [], "x")]


def test_the_client_says_what_to_do_when_the_router_is_down(tmp_path, monkeypatch, capsys):
    client = load_client()
    src = tmp_path / "a.mp3"
    src.write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["transcribe-remote.py", str(src), "--server", "http://127.0.0.1:9", "--no-pause"])
    assert client.main() == 2
    assert "speech router unreachable" in capsys.readouterr().out

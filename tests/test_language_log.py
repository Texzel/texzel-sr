"""Detected language and chosen model in the router's log, and the language shares in the /v1/transcribe reply.

* the chunk route logs one `route` line per decision: job id and chunk place when the long job sent them, the language,
  the two scores (Latin share and fastText), the model it chose;
* /v1/transcribe logs one `summary` line per job: duration, language share, model share, and answers the same shares in
  `languages` (additive: `language` was already the dominant one);
* nothing about routing changes: the chunk reply body is what it was, the language stays in X-Detected-Language.

Run: pytest"""

import re
import urllib.request

import numpy as np
import pytest

from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402
import test_longform  # noqa: E402
import test_words  # noqa: E402
from test_longform import TAMIL, front, stack as job_stack, tones, transcribe  # noqa: E402,F401  (front and job_stack are fixtures)
from test_words import ENGLISH, SINHALA, stack as chunk_stack  # noqa: E402,F401  (chunk_stack is a fixture)

RATE = 16000


def lines(out, prefix):
    return [ln for ln in out.splitlines() if re.match(rf"\d\d:\d\d:\d\d {prefix} ", ln)]


def ask_with(base, headers=(), extra=()):
    fields = [("model", "auto"), ("response_format", "json"), ("word_timestamps", "1")] + list(extra)
    ctype, body = router.build_multipart(fields, ("file", "chunk.wav", "audio/wav", b"RIFF"))
    req = urllib.request.Request(base + "/v1/audio/transcriptions", data=body, headers={"Content-Type": ctype, **dict(headers)})
    with urllib.request.urlopen(req) as r:
        return r.read(), r.headers


# ---- the chunk route: one line per decision ----------------------------------------------------------------------
def test_a_tamil_chunk_logs_its_language_and_model(chunk_stack, capsys):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": test_words.TAMIL, "segments": [{"t0": 0, "t1": 6000, "text": test_words.TAMIL}]}
    _, headers = test_words.ask(base)
    (line,) = lines(capsys.readouterr().out, "route")
    assert "lang=ta" in line and "model=omniasr" in line and "latin=0.00" in line
    assert headers["X-Detected-Language"] == "other" and headers["X-Routed-Model"] == "omniasr"   # the headers are what they were


def test_an_english_chunk_logs_cohere(chunk_stack, capsys):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ENGLISH, "segments": []}
    swap.replies["/upstream/cohere/inference"] = {"backend": "cohere", "duration": 1.2, "text": ENGLISH,
                                                  "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH, "tokens": test_words.tokens(ENGLISH.split(), step=240)}]}
    test_words.ask(base)
    (line,) = lines(capsys.readouterr().out, "route")
    assert "lang=en" in line and "model=cohere" in line and "latin=1.00" in line


def test_a_sinhala_chunk_is_logged_with_its_script_language(chunk_stack, capsys):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    test_words.ask(base, words=False)
    (line,) = lines(capsys.readouterr().out, "route")
    assert "lang=si" in line and "model=omniasr" in line


def test_the_job_id_and_the_place_of_the_chunk_are_in_the_line(chunk_stack, capsys):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    ask_with(base, headers={"X-Router-Job": "memo-7", "X-Router-Chunk": "3 12.0-24.5"})
    (line,) = lines(capsys.readouterr().out, "route")
    assert "job=memo-7 chunk=3 12.0-24.5s " in line


def test_a_chunk_without_a_job_has_no_job_in_its_line(chunk_stack, capsys):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    ask_with(base)
    (line,) = lines(capsys.readouterr().out, "route")
    assert "job=" not in line and "chunk=" not in line


def test_a_dropped_chunk_is_logged_as_dropped(chunk_stack, capsys):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": "la la la", "segments": []}
    ask_with(base, extra=[("sound_tags", '{"music": 0.9, "speech": 0.1}')])
    (line,) = lines(capsys.readouterr().out, "route")
    assert "model=dropped" in line


def test_the_chunk_reply_body_is_unchanged(chunk_stack):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": test_words.MALAYALAM, "segments": []}
    swap.replies["/v1/audio/transcriptions"] = {"text": ENGLISH}
    j, _ = test_words.ask(base, words=False, extra=[("prefer_scripts", "TAMIL")])
    assert j == {"text": test_words.TAMIL}


def test_the_tag_headers_never_reach_speech_swap(chunk_stack):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    ask_with(base, headers={"X-Router-Job": "memo-7", "X-Router-Chunk": "3 12.0-24.5"})
    assert swap.seen and all(b"memo-7" not in body for _, body in swap.seen)


# ---- the long job: tag sent, summary logged, shares answered -----------------------------------------------------
@pytest.fixture
def tagged(job_stack, monkeypatch):
    """The stand-in chunk route also keeps the tag headers it got, and answers X-Routed-Model as the router does."""
    seen = []
    real = longform.post

    def post(url, body, ctype, timeout, retries=0, headers=None):
        if "/v1/audio/transcriptions" in url:
            seen.append(dict(headers or {}))
        return real(url, body, ctype, timeout, retries, headers) if headers else real(url, body, ctype, timeout, retries)

    monkeypatch.setattr(longform, "post", post)
    return seen


def plan(monkeypatch, spans):
    monkeypatch.setattr(longform, "plan_chunks", lambda audio, regions, max_s, **w: list(spans))


def test_the_job_tags_every_chunk_with_its_job_id_and_place(front, job_stack, tagged, monkeypatch):
    plan(monkeypatch, [(0.0, 2.0), (2.0, 5.5)])
    job_stack.asr_replies += [(TAMIL, [], "other"), ("hello there friend.", [], "en")]
    status, _ = transcribe(front, tones([(120, 6)]), vad="false", job_id="job-42")
    assert status == 200
    assert tagged == [{"X-Router-Job": "job-42", "X-Router-Chunk": "0 0.0-2.0"}, {"X-Router-Job": "job-42", "X-Router-Chunk": "1 2.0-5.5"}]


def test_a_job_without_an_id_sends_only_the_place(front, job_stack, tagged, monkeypatch):
    plan(monkeypatch, [(0.0, 2.0)])
    job_stack.asr_replies += [(TAMIL, [], "other")]
    transcribe(front, tones([(120, 3)]), vad="false")
    assert tagged == [{"X-Router-Chunk": "0 0.0-2.0"}]


def test_the_summary_line_and_the_shares_in_the_reply(front, job_stack, monkeypatch, capsys):
    plan(monkeypatch, [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0)])
    job_stack.asr_replies += [("hello there friend.", [], "en")] * 3 + [(TAMIL, [], "other")]
    status, j = transcribe(front, tones([(120, 8)]), vad="false", job_id="job-9")
    assert status == 200 and j["language"] == "en"
    assert set(j["languages"]) == {"en", "ta"} and j["languages"]["en"] + j["languages"]["ta"] == pytest.approx(1.0, abs=0.01)
    assert j["languages"]["en"] > j["languages"]["ta"]
    (line,) = lines(capsys.readouterr().out, "summary")
    assert "job=job-9" in line and "8s" in line
    assert re.search(r"languages en \d+%, ta \d+%", line)
    assert "models cohere 75%, omniasr 25%" in line


def test_a_silent_file_has_empty_shares(front, job_stack, capsys):
    status, j = transcribe(front, tones([(120, 3)]), vad="false")
    assert status == 200 and j["languages"] == {}
    (line,) = lines(capsys.readouterr().out, "summary")
    assert "languages none" in line


def test_the_old_keys_of_the_reply_are_all_still_there(front, job_stack):
    job_stack.english()
    _, j = transcribe(front, tones([(120, 3)]), vad="false")
    assert {"duration", "language", "text", "segments", "rendered", "translation", "speakers", "ladder"} <= set(j)
    assert j["languages"] == {"en": 1.0}


def test_share_text_orders_the_biggest_first_and_rounds_to_whole_percent():
    assert longform.share_text({"ta": 3.0, "en": 97.0}) == "en 97%, ta 3%"
    assert longform.share_text({}) == "none"
    assert longform.shares({"a": 1, "b": 3}) == {"b": 0.75, "a": 0.25}


# ---- the engines are told, so they stop guessing the language themselves -----------------------------------------
def sent_to(swap, path):
    return [body for p, body in swap.seen if p == path]


def test_omniasr_is_asked_with_its_language_id_off(chunk_stack):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    test_words.ask(base, words=False)
    (body,) = sent_to(swap, "/upstream/omniasr/inference")
    assert b'name="lid_backend"\r\n\r\noff' in body and b'name="language"' not in body


def test_cohere_is_told_the_language_is_english(chunk_stack):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ENGLISH, "segments": []}
    swap.replies["/upstream/cohere/inference"] = {"backend": "cohere", "duration": 1.2, "text": ENGLISH,
                                                  "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH, "tokens": test_words.tokens(ENGLISH.split(), step=240)}]}
    test_words.ask(base)
    (body,) = sent_to(swap, "/upstream/cohere/inference")
    assert b'name="language"\r\n\r\nen' in body and b"lid_backend" not in body
    assert b"lid_backend" in sent_to(swap, "/upstream/omniasr/inference")[0]   # the first read by omniasr is no different


def test_the_openai_route_of_cohere_is_told_too(chunk_stack):
    base, swap = chunk_stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ENGLISH, "segments": []}
    swap.replies["/v1/audio/transcriptions"] = {"text": ENGLISH}
    test_words.ask(base, words=False)
    (body,) = sent_to(swap, "/v1/audio/transcriptions")
    assert b'name="model"\r\n\r\ncohere' in body and b'name="language"\r\n\r\nen' in body


def test_engine_language_leaves_other_models_alone():
    assert router.engine_language("omniasr") == [("lid_backend", "off")]
    assert router.engine_language("cohere") == [("language", "en")]
    assert router.engine_language("cohere", "ar") == [("language", "ar")] and router.engine_language("cohere", "ta") == [("language", "en")]
    assert router.engine_language("parakeet") == [] and router.engine_language("omniasr-1b") == []


def test_a_direct_chunk_to_cohere_is_told_too(monkeypatch):
    seen = []

    def post(url, body, ctype, timeout, retries=0, headers=None):
        seen.append(body)
        return 200, {}, b'{"text": "hi", "words": []}'

    monkeypatch.setattr(longform, "post", post)
    longform.asr_once(b"RIFF", model="cohere")
    longform.asr_once(b"RIFF")
    assert b'name="language"\r\n\r\nen' in seen[0] and b'name="language"' not in seen[1] and b"lid_backend" not in seen[1]

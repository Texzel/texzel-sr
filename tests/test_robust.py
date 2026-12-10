"""WP-A4b, blocker 1: the HTTP 500 from /v1/transcribe ("RemoteDisconnected" from the router itself).

The cause was in the router, not in a model: fastText answers [] for Latin text made of words it has never seen ("a b",
"ab cd"), the router indexed that, the handler thread died and the socket closed with no reply. These tests pin the fix
(no guess means no crash), the net under it (any failure inside a request is a 500 with a JSON error, never a dropped
connection) and the bounded retry that is only a safety net.

Run: pytest"""

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from texzel_sr import longform  # noqa: E402
from texzel_sr import router  # noqa: E402
from test_words import ENGLISH, SINHALA, ask, stack  # noqa: E402,F401  (stack is a fixture)


class NoGuess:
    """fastText on text it has never seen a word of: predict answers an empty list."""

    def __init__(self):
        self.f = self

    def predict(self, text, k, threshold, mode):
        return []


@pytest.fixture
def blind(monkeypatch):
    monkeypatch.setattr(router, "ftlid", NoGuess())


# ---- the cause ---------------------------------------------------------------------------------------------------
def test_no_guess_from_fasttext_is_not_a_crash(blind):
    assert router.lid_guess("a b c") == ("", 0.0)
    assert router.text_lang("ab cd ef gh") == ("en", 1.0)   # unjudgeable Latin text counts as English, as short text does


def test_a_run_fasttext_cannot_judge_is_labelled_unsure_by_its_script(blind):
    words = [{"word": "ا"}, {"word": "ب"}]
    line, unsure = router.label_words(words)
    assert line == "ar" and unsure and [w["lang"] for w in words] == ["ar", "ar"]
    latin = [{"word": "a"}, {"word": "b"}]
    assert router.label_words(latin) == ("en", True)


def test_a_chunk_of_unknown_latin_words_gets_an_answer(stack, blind):
    """The reproduction: omniasr's text for a Tanglish chunk had a Latin run fastText has no guess for."""
    base, swap = stack
    text = "வணக்கம் a b"
    swap.replies["/upstream/omniasr/inference"] = {"text": text, "segments": [{"t0": 0, "t1": 3000, "text": text}]}
    j, headers = ask(base)
    assert j["text"] == text and [w["word"] for w in j["words"]] == text.split()
    assert headers["X-Routed-Model"] == "omniasr"


# ---- the net under it --------------------------------------------------------------------------------------------
def test_any_failure_inside_a_request_is_a_500_with_a_reason(stack, monkeypatch):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": [{"t0": 0, "t1": 4000, "text": SINHALA}]}

    def boom(*a, **k):
        raise IndexError("list index out of range")

    with monkeypatch.context() as m:
        m.setattr(router, "words_for", boom)
        with pytest.raises(urllib.error.HTTPError) as e:
            ask(base)
    assert e.value.code == 500 and "IndexError" in json.loads(e.value.read())["error"]
    j, _ = ask(base, words=False)   # the next request on the same server still works
    assert j["text"] == SINHALA


# ---- the retry (a safety net, never the fix) -------------------------------------------------------------------
class Flaky(BaseHTTPRequestHandler):
    """Closes the connection without a reply for the first `drop` requests, then answers 200."""
    protocol_version = "HTTP/1.1"
    drop, seen = 0, 0

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Flaky.seen += 1
        if Flaky.seen <= Flaky.drop:
            self.close_connection = True
            return
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def flaky(monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(longform.time, "sleep", lambda s: None)
    Flaky.seen = 0
    yield lambda drop: (setattr(Flaky, "drop", drop), setattr(Flaky, "seen", 0), f"http://127.0.0.1:{httpd.server_address[1]}/x")[2]
    httpd.shutdown()


def test_a_dropped_connection_is_tried_again_a_bounded_number_of_times(flaky):
    url = flaky(2)
    status, _, raw = longform.post(url, b"x", "text/plain", 5, retries=2)
    assert status == 200 and json.loads(raw) == {"ok": True} and Flaky.seen == 3


def test_the_retry_gives_up_and_says_what_failed(flaky):
    url = flaky(5)
    with pytest.raises(longform.Upstream, match="RemoteDisconnected"):
        longform.post(url, b"x", "text/plain", 5, retries=2)
    assert Flaky.seen == 3   # one try and two retries, not an endless loop


def test_without_retries_the_first_drop_is_the_error(flaky):
    url = flaky(1)
    with pytest.raises(longform.Upstream):
        longform.post(url, b"x", "text/plain", 5)
    assert Flaky.seen == 1


def test_an_error_status_is_an_answer_and_is_not_retried(flaky, monkeypatch):
    class Bad(Flaky):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            Bad.seen += 1
            body = b'{"error": "no"}'
            self.send_response(503)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    Bad.seen = 0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Bad)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    status, _, _ = longform.post(f"http://127.0.0.1:{httpd.server_address[1]}/x", b"x", "text/plain", 5, retries=2)
    httpd.shutdown()
    assert status == 503 and Bad.seen == 1

"""Word timestamps in the router's replies, on synthetic CrispASR replies (no GPU, no llama-swap).

Run: pytest (needs only pytest; the router does not import faster_whisper or fastText here)."""

import http.server
import json
import threading
import urllib.request

import pytest

from texzel_sr import router  # noqa: E402

TAMIL = "இன்று காலை நான் கடைக்கு போனேன்"
# the same sentence as omniasr writes it when it picks the wrong script: Tamil letters moved to the Malayalam block
MALAYALAM = "".join(chr(ord(c) - 0x0B80 + 0x0D00) if 0x0B80 <= ord(c) <= 0x0BFF else c for c in TAMIL)
SINHALA = "අද උදේ මම කඩේට ගියා"
ENGLISH = "the invoices are still unpaid"


def tokens(words, step=400, start=0, p=0.9):
    """CrispASR tokens for words: each token begins with a space, as cohere writes them."""
    return [{"text": " " + w, "t0": start + i * step, "t1": start + (i + 1) * step, "p": p} for i, w in enumerate(words)]


# ---- words_for ----
def test_token_times_become_words():
    seg = [{"t0": 0, "t1": 1200, "text": ENGLISH, "tokens": tokens(ENGLISH.split(), step=240)}]
    out = router.words_for(seg, ENGLISH)
    assert [w["word"] for w in out] == ENGLISH.split()
    assert out[0] == {"word": "the", "start": 0.0, "end": 0.24, "p": 0.9, "est": False}
    assert out[-1]["end"] == 1.2


def test_word_p_is_the_lowest_token_p():
    toks = [{"text": " inv", "t0": 0, "t1": 100, "p": 0.9}, {"text": "oice", "t0": 100, "t1": 250, "p": 0.4},
            {"text": " late", "t0": 250, "t1": 400, "p": 0.8}]
    out = router.words_for([{"t0": 0, "t1": 400, "tokens": toks}], "invoice late")
    assert [(w["word"], w["start"], w["end"], w["p"]) for w in out] == [("invoice", 0.0, 0.25, 0.4), ("late", 0.25, 0.4, 0.8)]


def test_sentencepiece_marks_start_words():
    toks = [{"text": "▁கடை", "t0": 0, "t1": 200}, {"text": "க்கு", "t0": 200, "t1": 400}, {"text": "▁போனேன்", "t0": 400, "t1": 700}]
    out = router.words_for([{"t0": 0, "t1": 700, "tokens": toks}], "கடைக்கு போனேன்")
    assert [(w["word"], w["start"], w["end"], w["p"]) for w in out] == [("கடைக்கு", 0.0, 0.4, None), ("போனேன்", 0.4, 0.7, None)]


def test_one_span_without_tokens_is_estimated():
    """omniasr answers one span per request and no tokens."""
    out = router.words_for([{"t0": 0, "t1": 5000, "text": TAMIL}], TAMIL)
    assert [w["word"] for w in out] == TAMIL.split()
    assert all(w["est"] and w["p"] is None for w in out)
    assert out[0]["start"] == 0.0 and out[-1]["end"] == 5.0
    assert all(a["end"] == b["start"] for a, b in zip(out, out[1:]))
    assert out[1]["end"] - out[1]["start"] == pytest.approx(5.0 * len(TAMIL.split()[1]) / sum(map(len, TAMIL.split())), abs=0.002)


def test_a_repair_that_changes_the_word_count_falls_back_to_estimates():
    seg = [{"t0": 0, "t1": 800, "tokens": tokens(["one", "7", "two"], step=100)}]
    out = router.words_for(seg, "one two")  # the repair removed the spurious word "7"
    assert [w["word"] for w in out] == ["one", "two"] and all(w["est"] for w in out)


def test_nothing_to_time_gives_no_words():
    assert router.words_for([], "hello there") == []
    assert router.words_for([{"t0": 0, "t1": 0, "text": "hello"}], "hello") == []
    assert router.words_for([{"t0": 0, "t1": 900}], "") == []


# ---- through the HTTP handler, against a stand-in for llama-swap ----
class Swap(http.server.BaseHTTPRequestHandler):
    replies: dict = {}
    seen: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Swap.seen.append((self.path, body))
        data = json.dumps(Swap.replies[self.path], ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()  # as CrispASR writes it
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def stack(monkeypatch):
    swap = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Swap)
    front = http.server.ThreadingHTTPServer(("127.0.0.1", 0), router.H)
    for s in (swap, front):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(router, "SWAP", f"http://127.0.0.1:{swap.server_address[1]}")
    monkeypatch.setattr(router, "ftlid", None)
    monkeypatch.setattr(router, "_recent", [])
    Swap.replies, Swap.seen = {}, []
    yield f"http://127.0.0.1:{front.server_address[1]}", Swap
    for s in (swap, front):
        s.shutdown()


def ask(base, words=True, path="/v1/audio/transcriptions", extra=()):
    fields = [("model", "auto"), ("response_format", "json")] + ([("word_timestamps", "1")] if words else []) + list(extra)
    ctype, body = router.build_multipart(fields, ("file", "chunk.wav", "audio/wav", b"RIFF"))
    req = urllib.request.Request(base + path, data=body, headers={"Content-Type": ctype})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read()), r.headers


def test_tamil_words_come_after_the_script_repair(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": MALAYALAM, "segments": [{"t0": 0, "t1": 6000, "text": MALAYALAM}]}
    j, headers = ask(base, extra=[("prefer_scripts", "TAMIL")])   # the owner's profile says Tamil
    assert j["text"] == TAMIL
    assert [w["word"] for w in j["words"]] == TAMIL.split()
    assert all(router.script_of(c) == "TAMIL" for w in j["words"] for c in w["word"])
    assert " ".join(w["word"] for w in j["words"]) == j["text"]
    assert all(w["est"] for w in j["words"])
    assert headers["X-Routed-Model"] == "omniasr"


def test_sinhala_passes_through_with_its_script(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": [{"t0": 0, "t1": 4000, "text": SINHALA}]}
    j, _ = ask(base)
    assert j["text"] == SINHALA and " ".join(w["word"] for w in j["words"]) == SINHALA
    assert all(router.script_of(c) == "SINHALA" for w in j["words"] for c in w["word"])


def test_english_words_use_cohere_token_times(stack):
    """The OpenAI route answers {"text"} only; the words come from cohere's own /inference tokens."""
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ENGLISH, "segments": []}
    swap.replies["/upstream/cohere/inference"] = {"backend": "cohere", "duration": 1.2, "text": ENGLISH,
                                                  "segments": [{"t0": 0, "t1": 1200, "text": ENGLISH, "tokens": tokens(ENGLISH.split(), step=240)}]}
    swap.replies["/v1/audio/transcriptions"] = {"text": ENGLISH}
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "cohere" and j["text"] == ENGLISH
    assert [w["word"] for w in j["words"]] == ENGLISH.split() and not any(w["est"] for w in j["words"])
    assert j["words"][2]["start"] == 0.48
    assert j["language"] == "en" and "segments" not in j
    assert "/v1/audio/transcriptions" not in [p for p, _ in swap.seen]


def test_english_without_the_field_still_uses_the_openai_route(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ENGLISH, "segments": []}
    swap.replies["/v1/audio/transcriptions"] = {"text": ENGLISH}
    j, _ = ask(base, words=False)
    assert j == {"text": ENGLISH}
    assert "/upstream/cohere/inference" not in [p for p, _ in swap.seen]


def test_without_the_field_the_reply_is_what_it_was(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": MALAYALAM, "segments": [{"t0": 0, "t1": 6000, "text": MALAYALAM}]}
    j, _ = ask(base, words=False, extra=[("prefer_scripts", "TAMIL")])
    assert j == {"text": TAMIL}


def test_the_field_never_reaches_speech_swap(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    ask(base, extra=[("prefer_scripts", "TAMIL"), ("sound_tags", '{"speech": 0.9}')])
    assert swap.seen and all(b"word_timestamps" not in body and b"prefer_scripts" not in body and b"sound_tags" not in body for _, body in swap.seen)


def test_no_segments_means_no_words_key(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": SINHALA, "segments": []}
    j, _ = ask(base)
    assert j["text"] == SINHALA and j["words"] == []

"""The FastAPI app: the OpenAPI schema agrees with contract/, /docs serves, requests run off the event loop, and the routes that http.server
answered by default (any GET is ok, any unknown POST is a 404) still do."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from test_longform import front, stack  # noqa: F401  (fixtures)
from texzel_sr import app as appmod, longform, plugins
from texzel_sr.app import ROUTES, contract


@pytest.fixture(autouse=True)
def no_plugins():
    plugins.clear()
    yield
    plugins.clear()


def fetch(url, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


@pytest.fixture
def openapi(front):
    status, body, _ = fetch(front + "/openapi.json")
    assert status == 200
    return json.loads(body)


def test_every_route_is_in_the_schema_and_nothing_else(openapi):
    got = {(m.upper(), p) for p, ops in openapi["paths"].items() for m in ops}
    assert got == {(method, path) for method, path, *_ in ROUTES}


@pytest.mark.parametrize("route", ROUTES, ids=lambda r: f"{r[0]} {r[1]}")
def test_the_reply_schema_is_the_contract_schema(openapi, route):
    method, path, _, name, _, _, errors = route
    op = openapi["paths"][path][method.lower()]
    ok = op["responses"]["200"]["content"]["application/json"]["schema"]
    assert ok == contract(name)
    assert ok["title"] and "$schema" not in ok and "$id" not in ok
    for code in errors:
        assert op["responses"][str(code)]["content"]["application/json"]["schema"] == contract("error")


def test_the_contract_files_are_all_used():
    used = {r[3] for r in ROUTES} | {"error"}
    assert used == {"health", "idle", "transcribe", "speakers", "cancel", "chunk", "error"}


def test_the_form_routes_say_what_they_take(openapi):
    body = openapi["paths"]["/v1/transcribe"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert body["properties"]["file"]["format"] == "binary" and "job_id" in body["properties"]
    assert openapi["paths"]["/v1/jobs/{job_id}/cancel"]["post"]["parameters"][0]["name"] == "job_id"


def test_docs_serve(front):
    status, body, headers = fetch(front + "/docs")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert b"swagger" in body.lower() and b"/openapi.json" in body


def test_unknown_routes_answer_as_http_server_did(front):
    assert fetch(front + "/nothing/here")[:2] == (200, b'{"status":"ok"}')
    assert fetch(front + "/health/")[0] == 200   # a trailing slash is ignored
    assert json.loads(fetch(front + "/health/")[1])["status"] == "ok"
    status, body, headers = fetch(front + "/nothing", "POST", b"x")
    assert (status, json.loads(body)) == (404, {"error": "not found"}) and headers["Content-Type"] == "application/json"
    assert fetch(front + "/nothing", "DELETE")[0] == 404
    assert fetch(front + "/health?x=1")[0] == 200   # a query string is not part of the path


def test_a_job_that_waits_does_not_block_the_other_requests(front):
    started, release = threading.Event(), threading.Event()

    def slow(method, path, body, ctx):
        started.set()
        release.wait(10)
        return 200, {"done": True}

    plugins.register_routes("/v1/slow", slow)
    got = []
    t = threading.Thread(target=lambda: got.append(fetch(front + "/v1/slow")))
    t.start()
    try:
        assert started.wait(5)
        assert fetch(front + "/health")[0] == 200   # answered while the slow request still holds its thread
    finally:
        release.set()
        t.join(10)
    assert json.loads(got[0][1]) == {"done": True}


def test_more_than_the_default_pool_of_requests_can_wait_at_once(front):
    """http.server had a thread for every request. The app's pool is raised (REQUEST_THREADS), so 60 waiting jobs leave /health free."""
    assert appmod.REQUEST_THREADS > 60
    release, waiting = threading.Event(), []

    def slow(method, path, body, ctx):
        waiting.append(1)
        release.wait(20)
        return 200, {}

    plugins.register_routes("/v1/slow", slow)
    threads = [threading.Thread(target=fetch, args=(front + "/v1/slow",)) for _ in range(60)]
    for t in threads:
        t.start()
    try:
        for _ in range(200):
            if len(waiting) == 60:
                break
            threading.Event().wait(0.05)
        assert len(waiting) == 60
        assert fetch(front + "/health")[0] == 200
    finally:
        release.set()
        for t in threads:
            t.join(20)


def test_a_plugin_that_raises_is_a_500_with_an_error_body(front):
    def boom(method, path, body, ctx):
        raise RuntimeError("nope")

    plugins.register_routes("/v1/boom", boom)
    status, body, _ = fetch(front + "/v1/boom")
    assert status == 500 and json.loads(body) == {"error": "RuntimeError: nope"}


def test_parse_form_reads_fields_and_the_file():
    ctype = "multipart/form-data; boundary=XX"
    body = (b'--XX\r\nContent-Disposition: form-data; name="a"\r\n\r\nvalue \xe0\xae\x95\r\n'
            b'--XX\r\nContent-Disposition: form-data; name="file"; filename="c.wav"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n\x00\r\n'
            b'--XX--\r\n')
    fields, file = longform.parse_form(ctype, body)
    assert fields == [("a", "value க")]
    assert file == ("file", "c.wav", "audio/wav", b"RIFF\r\n\x00")


def test_parse_form_of_something_that_is_not_multipart_is_empty():
    assert longform.parse_form("application/json", b"{}") == ([], None)
    assert longform.parse_form("", b"") == ([], None)
    assert longform.parse_form("multipart/form-data; boundary=XX", b"not a form") == ([], None)

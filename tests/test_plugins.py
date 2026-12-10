"""The plugin hooks: extra routes through the real HTTP handler, a job guard that refuses, loading by module name from ROUTER_PLUGINS."""

import json
import sys

import pytest

from test_longform import front, stack, tones, transcribe  # noqa: F401  (stack and front are fixtures)
from texzel_sr import plugins


@pytest.fixture(autouse=True)
def no_plugins():
    plugins.clear()
    yield
    plugins.clear()


def call(front, method, path, body=b""):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(front + path, data=body or None, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_a_plugin_route_answers_and_gets_the_context(front):
    seen = []

    def handler(method, path, body, ctx):
        seen.append((method, path, ctx.swap, ctx.jobs()))
        return (200, {"hello": path}) if path == "/v1/hello" else None

    plugins.register_routes("/v1/hello", handler)
    assert call(front, "GET", "/v1/hello") == (200, {"hello": "/v1/hello"})
    assert seen[0][0] == "GET" and seen[0][3] == 0 and seen[0][2].startswith("http://")


def test_a_path_no_plugin_owns_is_not_found(front):
    plugins.register_routes("/v1/hello", lambda *a: None)
    assert call(front, "DELETE", "/v1/hello/x")[0] == 404


def test_a_job_guard_refuses_the_jobs_and_a_clean_guard_lets_them_through(front):
    plugins.register_job_guard(lambda path: (503, {"code": "waiting", "path": path}))
    status, body = call(front, "POST", "/v1/speakers", b"x")
    assert status == 503 and body == {"code": "waiting", "path": "/v1/speakers"}
    plugins.clear()
    plugins.register_job_guard(lambda path: None)
    assert call(front, "POST", "/v1/speakers", b"x")[0] != 503


def test_a_plugin_module_is_loaded_once_by_name(tmp_path, monkeypatch):
    (tmp_path / "my_site_plugin.py").write_text("calls = []\n\ndef register(plugins):\n    calls.append(1)\n    plugins.register_idle_check(lambda swap: 'site')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("ROUTER_PLUGINS", "my_site_plugin, ")
    plugins.load_from_env()
    plugins.load_from_env()
    import my_site_plugin
    assert my_site_plugin.calls == [1] and plugins.idle_reasons("http://x") == ["site"]
    sys.modules.pop("my_site_plugin", None)

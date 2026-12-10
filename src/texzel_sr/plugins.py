"""Plugin hooks. The router runs on its own. A plugin adds what belongs to one site: extra routes, extra reasons for GET /idle, and a guard
that can refuse a job.

A plugin is a Python module with a function `register(plugins)`. Name the modules in the environment variable ROUTER_PLUGINS, separated by
commas, and they are imported and registered when the router starts. The module must be importable (put its folder on PYTHONPATH).

    def register(plugins):
        plugins.register_idle_check(lambda swap: "the card is in use" if card_in_use() else None)
        plugins.register_routes("/v1/lease", handle_lease)
        plugins.register_job_guard(lambda path: (503, {"error": "wait"}) if must_wait() else None)

The three hooks:

* `register_idle_check(fn)`. `fn(swap)` gets the base URL of llama-swap and returns a reason (a string) when the machine is busy with
  something the router does not see, or None. The reasons are listed in GET /idle, and the device choice reads them too (a busy card sends
  `auto` to the processor). A check that raises counts as a reason.
* `register_routes(prefix, handler)`. `handler(method, path, body, ctx)` answers every path that starts with `prefix`. It returns
  `(status, json_object)`, or None when the path is not its own. `ctx.swap` is the llama-swap URL and `ctx.jobs()` is how many speech
  requests are in flight.
* `register_job_guard(fn)`. `fn(path)` runs before /v1/transcribe, /v1/enrich, /v1/speakers and the chunk routes. It returns
  `(status, json_object)` to refuse the job, or None to let it through.
"""

import importlib
import os
import sys
from dataclasses import dataclass
from typing import Callable

_idle_checks = []
_routes = []
_job_guards = []
_loaded = set()


@dataclass
class Context:
    swap: str
    jobs: Callable[[], int]


def register_idle_check(fn):
    _idle_checks.append(fn)


def register_routes(prefix, handler):
    _routes.append((prefix, handler))


def register_job_guard(fn):
    _job_guards.append(fn)


def clear():
    """Forget every hook and every loaded module (for tests)."""
    _idle_checks.clear()
    _routes.clear()
    _job_guards.clear()
    _loaded.clear()


def load(module_name):
    """Import a plugin module and call its register(plugins). A module is loaded once."""
    if module_name in _loaded:
        return
    importlib.import_module(module_name).register(sys.modules[__name__])
    _loaded.add(module_name)


def load_from_env():
    for name in os.environ.get("ROUTER_PLUGINS", "").split(","):
        if name.strip():
            load(name.strip())


def idle_reasons(swap):
    """The reasons the registered checks give, in the order they were registered."""
    out = []
    for check in list(_idle_checks):
        try:
            reason = check(swap)
        except Exception as e:
            reason = f"an idle check failed: {type(e).__name__}: {e}"
        if reason:
            out.append(reason)
    return out


def busy_reason(swap):
    """The first reason, or None. The device choice asks this."""
    reasons = idle_reasons(swap)
    return reasons[0] if reasons else None


def route(method, path, body, ctx):
    """(status, object) from the plugin that owns the path, or None."""
    for prefix, handler in list(_routes):
        if path.startswith(prefix):
            got = handler(method, path, body, ctx)
            if got:
                return got
    return None


def job_guard(path):
    """(status, object) when a guard refuses the job, else None."""
    for guard in list(_job_guards):
        got = guard(path)
        if got:
            return got
    return None

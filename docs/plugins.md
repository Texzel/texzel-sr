# Plugins

A plugin adds what belongs to one site: extra routes, extra reasons for `GET /idle`, and a guard that can refuse a job. It is a Python module with a `register(plugins)` function. Name it in `ROUTER_PLUGINS` and put its folder on `PYTHONPATH`.

Where each hook acts on a request:

```mermaid
sequenceDiagram
    participant C as Client
    participant R as texzel-sr
    participant P as Plugin
    participant M as Model server
    Note over R,P: At start, register(plugins) adds routes, idle checks and a job guard
    C->>R: POST /v1/transcribe
    R->>P: job guard(path)
    alt guard refuses
        P-->>R: (503, {"error": ...})
        R-->>C: 503
    else guard allows
        P-->>R: None
        R->>M: model calls
        M-->>R: text
        R-->>C: transcript
    end
    C->>R: GET /idle
    R->>P: idle checks
    P-->>R: "a render is running" or None
    R-->>C: {idle, reasons, ...}
    C->>R: GET /v1/your-route
    R->>P: route handler(method, path, body, ctx)
    P-->>R: (status, object)
    R-->>C: reply
```

The maintainers' own deployment uses a plugin to share one GPU with an image renderer: it adds routes that open and close a GPU lease, reports an open lease in `/idle`, and refuses speech jobs while the lease is open. This smaller example does the same with a flag file. Save it as `render_guard.py`:

```python
"""A texzel-sr plugin: keep speech jobs off the GPU while another program renders."""
import os

FLAG = os.environ.get("RENDER_FLAG", "/tmp/render-running")   # the other program creates this file while it renders

def busy():
    return os.path.exists(FLAG)

def status(method, path, body, ctx):
    if method == "GET" and path == "/v1/render":
        return 200, {"rendering": busy(), "speech_requests": ctx.jobs()}
    return None   # not our path: the router answers it

def register(plugins):
    plugins.register_idle_check(lambda swap: "a render is running" if busy() else None)
    plugins.register_routes("/v1/render", status)
    plugins.register_job_guard(lambda path: (503, {"error": "a render is running", "code": "busy"}) if busy() else None)
```

Start the router from the same folder:

```
PYTHONPATH=. ROUTER_PLUGINS=render_guard python -m texzel_sr --port 8099
```

In a second terminal, create the flag and send a chunk:

```
touch /tmp/render-running
curl -s http://127.0.0.1:8099/v1/render
curl -s http://127.0.0.1:8099/v1/audio/transcriptions -F model=auto -F file=@chunk.wav
```

The replies are:

```
{"rendering": true, "speech_requests": 0}
{"error": "a render is running", "code": "busy"}
```

| Hook | Called with | Returns |
|---|---|---|
| `register_idle_check(fn)` | `fn(swap)`, the llama-swap URL | A reason string when the GPU is busy, else `None`. Listed in `/idle`. With `PARAKEET_DEVICE=auto` a reason also keeps Parakeet on the CPU. A check that raises counts as a reason. |
| `register_routes(prefix, handler)` | `handler(method, path, body, ctx)` for every path that starts with `prefix`. `ctx.swap` is the llama-swap URL, `ctx.jobs()` the speech requests in flight. | `(status, json_object)`, or `None` to let the router answer. |
| `register_job_guard(fn)` | `fn(path)` before `/v1/transcribe`, `/v1/enrich`, `/v1/speakers` and both chunk routes | `(status, json_object)` to refuse the job, or `None`. |

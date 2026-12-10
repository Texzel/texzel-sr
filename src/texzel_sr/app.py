"""The FastAPI app of texzel-sr: the routes of the router, with an OpenAPI schema (/openapi.json) and a docs page (/docs).

Every route runs the same code as the http.server version did (router.Exchange, longform.serve): the app only moves the bytes in and
out. The work (model calls over urllib, long jobs) is blocking, so each request runs in a thread (run_in_threadpool), never on the event
loop. The routes read the raw body and parse the multipart form themselves (python-multipart, in longform.parse_form), so a bad form
is answered as it always was, with `{"error": ...}` and not with FastAPI's own validation reply.

The reply shapes in OpenAPI are the JSON Schemas of contract/ (copied into the package when it is built).
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

import anyio.to_thread
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from starlette.exceptions import HTTPException

from . import __version__, router

# http.server made a thread for every request. The default pool of the app is 40 threads, so a long job could starve /health and the
# cancel route. A thread here is one open request, and the workers inside a job are the job's own (ASR_WORKERS and the like).
REQUEST_THREADS = 1024

CONTRACT_DIRS = (Path(__file__).parent / "contract", Path(__file__).resolve().parents[2] / "contract")   # the built package, then the repo


def contract(name):
    """The JSON Schema contract/<name>.schema.json as an OpenAPI schema object (the $schema and $id keys left out), or None."""
    for folder in CONTRACT_DIRS:
        path = folder / f"{name}.schema.json"
        if path.exists():
            return {k: v for k, v in json.loads(path.read_text()).items() if k not in ("$schema", "$id")}
    return None


def form(*names, file=False):
    """An OpenAPI request body for a multipart form with these text fields (and the audio `file`)."""
    props = {n: {"type": "string"} for n in names}
    if file:
        props = {"file": {"type": "string", "format": "binary"}, **props}
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {"type": "object", "properties": props}}}}}


TRANSCRIBE = form("formats", "vad", "translate", "speakers", "speaker_model", "job_id", "languages", "word_timing", "device", file=True)
CHUNK = form("model", "language", "response_format", "word_timestamps", "word_confidence", "prefer_scripts", "sound_tags",
             "allowed_scripts", "word_timing", "device", file=True)

# (method, path, summary, reply schema, extra OpenAPI, other reply content types, error statuses)
ROUTES = [
    ("GET", "/health", "Health, models and word timing", "health", {}, {}, ()),
    ("GET", "/idle", "Is the machine free for background work", "idle", {}, {}, ()),
    ("POST", "/v1/transcribe", "Transcribe a whole recording", "transcribe", TRANSCRIBE, {}, (400, 499, 500, 503)),
    ("POST", "/v1/enrich", "Speakers and translation for an earlier transcription", "transcribe",
     form("segments", "speakers", "translate", "speaker_model", "formats", "job_id", file=True), {}, (400, 499, 500, 503)),
    ("POST", "/v1/speakers", "Speaker turns of a recording", "speakers", form("speaker_model", file=True), {}, (400, 500, 503)),
    ("POST", "/v1/jobs/{job_id}/cancel", "Cancel a running job", "cancel",
     {"parameters": [{"name": "job_id", "in": "path", "required": True, "schema": {"type": "string"}}]}, {}, ()),
    ("POST", "/v1/audio/transcriptions", "Transcribe a chunk (OpenAI style)", "chunk", CHUNK,
     {"application/x-subrip": {"schema": {"type": "string"}}}, (400, 502, 503)),
    ("POST", "/inference", "Transcribe a chunk (whisper.cpp style)", "chunk", CHUNK,
     {"application/x-subrip": {"schema": {"type": "string"}}}, (400, 502, 503)),
]


def respond(method, path, headers, body):
    """The whole reply of one request, as a Response. Blocking."""
    try:
        code, data, ctype, extra = router.Exchange(path, headers, body).run(method)
    except Exception as e:   # never leave a request without a reply
        router.log(f"{path} failed: {type(e).__name__}: {e}")
        code, data, ctype, extra = 500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json", {}
    return Response(content=data, status_code=code, media_type=ctype, headers=extra)


async def endpoint(request: Request):
    body = await request.body()
    return await run_in_threadpool(respond, request.method, request.scope["path"], request.headers, body)


@asynccontextmanager
async def lifespan(app):
    anyio.to_thread.current_default_thread_limiter().total_tokens = REQUEST_THREADS
    yield


def create_app():
    app = FastAPI(title="texzel-sr", version=__version__, lifespan=lifespan,
                  description="A speech router: an OpenAI style speech API in front of llama-swap.")

    @app.exception_handler(HTTPException)
    async def refused(request, exc):
        return Response(json.dumps({"error": str(exc.detail)}).encode(), exc.status_code, media_type="application/json")

    error = contract("error")
    for method, path, summary, name, extra, others, errors in ROUTES:
        reply = contract(name)
        responses = {200: {"description": "The reply", "content": {"application/json": {"schema": reply}, **others}}}
        responses.update({code: {"description": "An error", "content": {"application/json": {"schema": error}}} for code in errors})
        app.add_api_route(path, endpoint, methods=[method], summary=summary, responses=responses, openapi_extra=extra)
    # Everything else is answered as before: any GET is `{"status":"ok"}`, the plugin routes (/v1/lease) and the paths with a
    # trailing slash go through the same code, and an unknown POST or DELETE is a 404.
    app.add_api_route("/{path:path}", endpoint, methods=["GET", "POST", "DELETE"], include_in_schema=False)
    return app


app = create_app()

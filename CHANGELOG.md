# Changelog

This project follows semantic versioning. A `0.x` version may still break between minor versions. The API version is the `version` field of `GET /health` (now 2). It is not the package version. A new optional field in a reply is a minor change. A removed or renamed field, route or error code is a major change.

## 0.2.0

The router is a FastAPI app served by uvicorn, the same stack as the Texzel server. Routes, methods, status codes, headers, reply bodies, plugin hooks, `--port` and every environment variable are as they were.

* Changed: the HTTP layer is `texzel_sr.app` (FastAPI) and `router.Exchange` replaces the `router.H` request handler class. Every request runs in a thread, so model calls and long jobs never block the event loop. The pool is 1024 threads (it was one thread per request).
* Changed: multipart forms are parsed with python-multipart (`longform.parse_form`), not the standard library mail parser. A body that is not multipart is answered `missing file` (400).
* New: `GET /openapi.json` and `GET /docs`. The reply shapes in the OpenAPI schema are the schemas of `contract/`, which is also copied into the wheel. `GET /docs` and `GET /openapi.json` used to answer `{"status":"ok"}` like every other unknown GET.
* New dependencies: `fastapi>=0.115`, `uvicorn[standard]>=0.32` and `python-multipart>=0.0.12`.
* A reply no longer has a `Server` or `Date` header from `http.server` (uvicorn sends its own).

## 0.1.0

First release. The code and the tests come from the speech router of the Texzel box stack. The router behaves as it did there, with these changes:

* It is a package (`texzel_sr`). Start it with `python -m texzel_sr --port 8099`.
* New: plugin hooks (`texzel_sr.plugins`) for extra routes, extra reasons for `GET /idle`, and a guard that can refuse a job. They replace the GPU lease routes and the render check that were built in. Name plugin modules in `ROUTER_PLUGINS`.
* New: `GET /idle` checks that llama-swap answers by itself. It no longer needs a helper script.
* New settings: `PREPROCESS_MODEL`, `SPEECH_MODEL`, `SPEAKERS_MODEL`, `ROUTER_HOST` and `ROUTER_SETTINGS` (it was `STACK_SETTINGS`).
* Changed defaults: `TEXT_LID`, `ROUTER_LAPS_FILE`, `MMS_ALIGN_FILE` and `ROUTER_SETTINGS` have no default path. Set them to use the feature they enable.
* The error text for `word_timing=mms` names `MMS_ALIGN_FILE` and no longer names a fetch command.
* New: `contract/` holds a JSON Schema for each reply.

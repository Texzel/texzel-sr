# Changelog

This project follows semantic versioning. A `0.x` version may still break between minor versions. The API version is the `version` field of `GET /health` (now 2). It is not the package version. A new optional field in a reply is a minor change. A removed or renamed field, route or error code is a major change.

## 0.1.0

First release. The code and the tests come from the speech router of the Texzel box stack. The router behaves as it did there, with these changes:

* It is a package (`texzel_sr`). Start it with `python -m texzel_sr --port 8099`.
* New: plugin hooks (`texzel_sr.plugins`) for extra routes, extra reasons for `GET /idle`, and a guard that can refuse a job. They replace the GPU lease routes and the render check that were built in. Name plugin modules in `ROUTER_PLUGINS`.
* New: `GET /idle` checks that llama-swap answers by itself. It no longer needs a helper script.
* New settings: `PREPROCESS_MODEL`, `SPEECH_MODEL`, `SPEAKERS_MODEL`, `ROUTER_HOST` and `ROUTER_SETTINGS` (it was `STACK_SETTINGS`).
* Changed defaults: `TEXT_LID`, `ROUTER_LAPS_FILE`, `MMS_ALIGN_FILE` and `ROUTER_SETTINGS` have no default path. Set them to use the feature they enable.
* The error text for `word_timing=mms` names `MMS_ALIGN_FILE` and no longer names a fetch command.
* New: `contract/` holds a JSON Schema for each reply.

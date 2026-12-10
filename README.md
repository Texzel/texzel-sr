# texzel-sr: speech router

If you run your own speech-to-text models, each one is good at different things. One reads any language but is weaker at English. Another is great at English but useless for Tamil. A third is fast on a plain processor. Your apps should not have to know any of that.

texzel-sr is a small web server that sits in front of your models and gives your apps one speech-to-text address. You send it audio. It decides which model should read each piece, fixes common mistakes, and sends back one clean transcript. It speaks the same API as OpenAI's transcription endpoint, so most apps work with it unchanged.

It runs no model itself and needs no GPU. It calls your models over HTTP (through llama-swap, or any server with the same routes).

## What it does for you

* **Picks the right model per piece of audio.** Every piece is read first by a model that knows many languages. If the result looks like English, a better English model reads it again.
* **Fixes the wrong alphabet.** Some models write Tamil in Malayalam, Telugu or Kannada letters. The router rewrites them in Tamil letters (with [texzel-trl](https://github.com/Texzel/texzel-trl)).
* **Gives every word a time,** so editors can cut audio exactly at a word.
* **Handles long recordings.** Upload an hour of audio and get one transcript back. It can also translate and say who spoke when.
* **Does not fall over when the graphics card is full.** It retries, then tries a smaller model, then the processor, and only then answers "no room" (503). It never drops a job quietly.
* **Lets you add your own rules** through small plugins (for example, "wait while a render is running").

## Where it fits in Texzel

Texzel is a self-hosted voice recorder system. You wear a small recorder, it records your day, and your own server turns the audio into searchable text, summaries and notes. Nothing goes to someone else's cloud unless you choose it. It works in English, Tamil, Sinhala and mixed speech.

texzel-sr is the speech step of that system:

```
recorder ──▶ phone app ──▶ Texzel server ──▶ texzel-sr ──▶ your speech-to-text models
                                                │              (any language, English,
                                                │               processor-only, ...)
                                                ├─ texzel-trl fixes Tamil in the wrong alphabet
                                                └─ speaker turns and translation models
```

1. The recorder sends audio through the phone app to your Texzel server.
2. The server sends the audio to texzel-sr.
3. texzel-sr picks a model for each piece, repairs the text, times the words, and returns the transcript to the server.

You can use texzel-sr without the rest of Texzel. Any app that can call OpenAI's transcription API can use it.

| Repository | What it is |
|---|---|
| [texzel-trl](https://github.com/Texzel/texzel-trl) | Tamil alphabet fix |
| texzel-sr (this one) | Speech router |
| more | The extension kit, the device protocol and the server stack follow, one at a time |

## Install

Install both packages from their GitHub release tags:

```
pip install "texzel-trl @ git+https://github.com/Texzel/texzel-trl.git@v0.1.0" \
            "texzel-sr @ git+https://github.com/Texzel/texzel-sr.git@v0.2.0"
```

Since 0.2.0 the router is a FastAPI app served by uvicorn. The install adds `fastapi`, `uvicorn[standard]` and `python-multipart`.

For the English check, also install fastText and download its `lid.176.ftz` file:

```
pip install fasttext-wheel
```

Python 3.10 or later.

## First example

Start the router with llama-swap on port 8090 and your models named `omniasr` (any language) and `cohere` (English):

```
TEXT_LID=/path/to/lid.176.ftz python -m texzel_sr --port 8099
```

Send it a short chunk, as you would send it to OpenAI:

```
curl -s http://127.0.0.1:8099/v1/audio/transcriptions \
  -F model=auto -F response_format=json -F word_timestamps=1 -F file=@chunk.wav
```

Send it a whole recording:

```
curl -s http://127.0.0.1:8099/v1/transcribe -F file=@talk.mp3 -F formats=txt,srt
```

If you run it as a llama-swap model with the id `auto`, clients reach it under `/upstream/auto`.

## Routes

| Route | What it does |
|---|---|
| `GET /health` | Status, the API `version` (2), the model names, devices and word timing settings. |
| `POST /v1/transcribe` | A whole recording. Multipart `file` and the fields `formats`, `vad`, `translate`, `speakers`, `speaker_model`, `job_id`, `languages`, `word_timing`, `device`. |
| `POST /v1/enrich` | Speakers and translation for segments you got earlier, without hearing the audio again. |
| `POST /v1/speakers` | Speaker turns only. |
| `POST /v1/jobs/{job_id}/cancel` | Stops a running job. The job answers 499. |
| `GET /idle` | Read only. `{idle, reasons, active, in_flight}`. |
| `POST /v1/audio/transcriptions` | A short chunk, OpenAI style. With `word_timestamps=1` it adds words with times. The header `X-Detected-Language` names the language. |
| `POST /inference` | The whisper.cpp style chunk route, for tools that expect it. |

Errors are JSON with an `error` message. The shape of every reply is written as a JSON Schema in `contract/`. Copy that folder into your own project and check your fakes against it.

Do not ask for `verbose_json`. The script repair applies only to `json` and `srt`.

## Configuration

All settings are environment variables. The defaults work with llama-swap on `127.0.0.1:8090`.

| Variable | Default | Meaning |
|---|---|---|
| `--port` (argument) | 8099 | The port to listen on. |
| `ROUTER_HOST` | `127.0.0.1` | The address to listen on. |
| `SWAP_URL` | `http://127.0.0.1:8090` | The base URL of llama-swap. |
| `SPEECH_MODEL` | `auto` | The model id of this router in llama-swap. |
| `OTHER_MODEL` | `omniasr` | The model that reads every chunk first. |
| `EN_MODEL` | `cohere` | The model that reads English and Arabic chunks again. |
| `TRANSLATE_MODEL` | `gemma4-e4b` | The model that translates. |
| `SPEAKERS_MODEL` | `speakers` | The model that gives speaker turns. |
| `PREPROCESS_MODEL` | `preprocess` | The model that finds speech regions. If it is down, an energy gate is used. |
| `TEXT_LID` | none | Path of fastText `lid.176.ftz`. Without it the text language check is off. |
| `EXPECTED_LANGUAGES` | none | Your languages, for example `ta,si,en`. A script that only looks like one of them is read again. |
| `ROUTER_SETTINGS` | none | A TOML file with a `languages` key, read on every job. `EXPECTED_LANGUAGES` wins. |
| `ROUTER_PLUGINS` | none | Plugin modules, separated by commas. See "Plugins". |
| `ROUTER_LAPS_FILE` | none | A file that gets one timing line per finished job. |
| `WORD_TIMING` | `ctc_self` | `ctc_self`, `mms` or `off`. A request can set `word_timing`. |
| `PROFILE` | `auto` | `cpu-english` sends English to Parakeet on the processor. |
| `PARAKEET_DEVICE` | `auto` | `auto`, `cpu` or `gpu` for Parakeet. A request can set `device`. |
| `PARAKEET_MODEL`, `PARAKEET_GPU_MODEL` | `parakeet`, `parakeet-gpu` | The model ids of Parakeet. |
| `PARAKEET_GPU_MB` | 1500 | Free video memory that `auto` needs before it takes the GPU. |
| `MMS_ALIGN`, `MMS_ALIGN_FILE`, `MMS_ALIGN_MODEL` | off, none, `mms-align` | The optional MMS aligner (non-commercial licence). |
| `CHUNK_SECONDS`, `ASR_WORKERS`, `TRANSLATE_WORKERS` | 12, 3, 3 | Chunk length and parallel work. |

The file `src/texzel_sr/router.py` and `src/texzel_sr/longform.py` hold the other thresholds, each with a comment.

## Plugins

A plugin is a Python module with a `register(plugins)` function. Put its folder on `PYTHONPATH` and name it in `ROUTER_PLUGINS`.

```python
def register(plugins):
    plugins.register_idle_check(lambda swap: "a render is running" if render_running() else None)
    plugins.register_routes("/v1/lease", handle_lease)
    plugins.register_job_guard(lambda path: (503, {"error": "wait"}) if must_wait() else None)
```

* `register_idle_check(fn)` adds a reason to `GET /idle`. The device choice reads it too, so a busy card sends `auto` to the processor.
* `register_routes(prefix, handler)` mounts routes. `handler(method, path, body, ctx)` returns `(status, object)` or `None`.
* `register_job_guard(fn)` runs before the jobs. `fn(path)` returns `(status, object)` to refuse the job, or `None`.

## Versioning

texzel-sr follows semantic versioning. A version that starts with 0 may still break between minor versions.

* A new optional field in a reply is a minor change.
* A removed or renamed field, route or error code is a major change.
* The `version` in `GET /health` is the API version. It changes only on a major change.

The changelog is in `CHANGELOG.md`.

## Development

```
uv pip install "texzel-trl @ git+https://github.com/Texzel/texzel-trl.git@v0.1.0"
uv run pytest -q
```

The tests run on the processor with no model. They use recorded replies and fake upstream servers. `tools/ci.sh` runs the tests, the scrub check and a clean install.

## Licence and credits

Apache-2.0. See `LICENSE`, `NOTICE` and `CREDITS.md`. The models you route to have their own licences. Used by Texzel.

## Contributing

Open an issue first for a large change. Every change needs a test. Keep text plain: short sentences, no dashes as punctuation.

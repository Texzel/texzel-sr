# API

The OpenAPI page is at `/docs` and the schema at `/openapi.json`. Every reply shape is a JSON Schema in `contract/`, and the wheel ships a copy. You can check your own test fakes against them.

| Route | Purpose | Reply (schema in `contract/`) |
|---|---|---|
| `POST /v1/audio/transcriptions` | One chunk, OpenAI style | `{text, words?, language?, language_unsure?}` (`chunk`) |
| `POST /inference` | One chunk, whisper.cpp style, for tools that expect it | the speech engine's JSON (see [What the router calls](configuration.md#what-the-router-calls)) with repaired text, or SRT (`chunk`) |
| `POST /v1/transcribe` | A whole recording | `{duration, language, languages, text, segments, rendered, translation, speakers, ladder}` (`transcribe`) |
| `POST /v1/enrich` | Speakers and translation for an earlier `/v1/transcribe` reply | as `/v1/transcribe`; `duration` is the end of the last word (`transcribe`) |
| `POST /v1/speakers` | Speaker turns only, passed through from the speakers model | `{turns, count, duration, seconds}` (`speakers`) |
| `POST /v1/jobs/{job_id}/cancel` | Stop a running `/v1/transcribe` or `/v1/enrich` | `{cancelled, job_id, reason?}` (`cancel`); the job itself answers 499 |
| `GET /health` | Status, API version, model names, device and word timing settings | `{status, version, ...}` (`health`) |
| `GET /idle` | Read only: is the machine free for background work (no request in flight, llama-swap answers, no plugin reason) | `{idle, reasons, active, in_flight}` (`idle`) |

## Chunk fields

Send them as multipart fields. `file` is required. The router chooses the model, so `model` and `language` are not passed on.

| Field | Values | Meaning |
|---|---|---|
| `response_format` | `json` (default), `srt` | Only these two get the script repair, and only `json` can carry `words`. Any other value (`verbose_json`, `text`) is passed to the model as is, without the repair. |
| `word_timestamps` | `1` | Add `words` (on `/v1/audio/transcriptions` only). |
| `word_timing` | `ctc_self`, `mms`, `off` | How words are timed. Default `WORD_TIMING`. `ctc_self` aligns on omniASR's frames; `mms` uses Meta's optional MMS aligner (see `MMS_ALIGN` under Configuration); `off` keeps the model's own times. |
| `word_confidence` | `1` | Ask omniASR for its frame scores even when `word_timing` is `off` or `mms`, so its words get a confidence `p`. |
| `prefer_scripts` | for example `TAMIL,SINHALA` | The speaker's scripts. Turns on the Tamil script repair. |
| `allowed_scripts` | for example `TAMIL,LATIN` | The scripts of the whole recording. A chunk that does not fit is read again with only these. |
| `sound_tags` | JSON, for example `{"speech": 0.1, "music": 0.9}` | Scores from a sound classifier. Music, horn or traffic at 0.6 or more with speech under 0.5 drops the chunk. |
| `device` | `auto`, `cpu`, `gpu` | Where NVIDIA's Parakeet English model runs. Used only with `PROFILE=cpu-english` (see [Configuration](configuration.md)). |

Any other field is passed on to the model. In `words`, `p` is a confidence from 0 to 1 (or `null`), `est: true` means the time was estimated by spreading the words over the chunk, and `timing_source` is `ctc_self`, `mms`, `parakeet` or `own` (the model's own times or an estimate).

## Recording fields

These are the fields of `/v1/transcribe`, sent as multipart. `file` is required.

| Field | Default | Meaning |
|---|---|---|
| `formats` | `txt` | Comma separated `txt`, `srt`, `vtt`. Returned in `rendered`. |
| `vad` | `true` | `false` treats the whole file as speech. |
| `speakers` | `false` | Add speaker turns. |
| `speaker_model` | none | Passed to the speakers model, which may load another diarization model. |
| `translate` | `false` | Add an English translation in `translation`. |
| `languages` | none | Language codes (`ur`, `ta,en`) or script names (`ARABIC`). Holds every chunk to those scripts from the first pass. Use it for Urdu, which omniASR otherwise writes in Devanagari. |
| `job_id` | none | Lets you cancel the job, and tags its log lines. |
| `word_timing`, `device` | as above | Passed to every chunk. |

Each segment has `start`, `end`, `text`, `language`, `speaker` (with speakers) and `words`. Each word has `start`, `end`, `text`, `timing_source`, `cut_start`, `cut_end` and `speaker` (with speakers). In `translation`, English words have no audio of their own, so they are spread over the segment and their `timing_source` is `estimated`. `ladder` reports whether a stage had to fall back to a smaller model or the CPU (see below).

`/v1/enrich` takes `segments` (the JSON `segments` list of an earlier reply), `speakers` and `translate` (at least one `true`), `file` (the same audio; needed only for speakers), `speaker_model`, `formats` and `job_id`.

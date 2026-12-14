# texzel-sr: speech router

A FastAPI server (run by uvicorn) that puts one OpenAI style speech-to-text API in front of several self-hosted models and chooses the model for each piece of audio by its language.

omniASR (Meta's open multilingual model) reads more than 1,600 languages but is weaker at English. Cohere Transcribe (Cohere's open model) reads English and Arabic well but not Tamil. If you host both, your apps send all audio to texzel-sr and the router picks the model.

For each chunk (a piece of audio of at most 12 s) that arrives on the API, the router:

1. sends it to the multilingual model first;
2. has the English model read it again when the text is English or Arabic;
3. repairs text written in the wrong script (writing system), such as Tamil written in Malayalam letters;
4. gives every word a start and end time.

For a whole recording it also cuts the audio at pauses, asks a speaker model (pyannote) who spoke when, and asks a language model (Google's Gemma) for an English translation.

texzel-sr runs no model itself. It calls the models over HTTP through llama-swap, a proxy that starts and stops model servers on demand. In Texzel that model server is [texzel-ms](https://github.com/Texzel/texzel-ms), the GPU model stack. Any other server with the same routes works too (see [What the router calls](docs/configuration.md#what-the-router-calls)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/router-dark.png">
    <img src="docs/img/router-light.png" alt="An app sends audio to texzel-sr. The router sends each piece to omniASR first, has Cohere Transcribe read English and Arabic again, repairs the script, and for a whole recording also uses Silero VAD, pyannote and Gemma." width="90%">
  </picture>
</p>

## Highlights

* The API has the OpenAI form. `POST /v1/audio/transcriptions` takes the same fields as OpenAI's transcription API. Headers say which language was seen (`X-Detected-Language`) and which model answered (`X-Routed-Model`).
* No language hint is needed. Every chunk is read by omniASR first, and English and Arabic text is read again by Cohere Transcribe. Measured CER (character error rate) through the router is 1.7% for English and 2.9% for Arabic (2026-12-09, RTX 3060 12 GB, see [Performance](docs/performance.md)).
* Every word gets a time, for every language, from forced alignment on omniASR's 20 ms frames. Each word also has padded cut points for editing audio.
* `POST /v1/transcribe` takes a whole recording in one call. It returns text, timed segments, txt, srt and vtt, plus speaker turns and an English translation on request.
* Script repair rewrites Tamil written in Malayalam, Telugu or Kannada letters into Tamil script with [texzel-trl](https://github.com/Texzel/texzel-trl).
* When the GPU is full, the router retries, then tries a smaller model, then the CPU, then answers HTTP 503 with `retry_after_s`. A failed read returns an error such as 502 `asr_failed`, never an empty transcript with HTTP 200.
* Each reply shape is a JSON Schema in `contract/`, and the OpenAPI page is at `/docs`. The test suite runs with no model and no GPU.

## Quick start

Install `texzel-trl` first, then `texzel-sr`, both from their GitHub release tags. texzel-sr depends on texzel-trl, and neither is on PyPI yet, so pip cannot find texzel-trl by itself. Python 3.10 or later; CI runs on Python 3.12.

```
pip install "texzel-trl @ git+https://github.com/Texzel/texzel-trl.git@v0.1.0"
pip install "texzel-sr @ git+https://github.com/Texzel/texzel-sr.git@v0.2.0"
```

Start the router. It listens on `127.0.0.1:8099` and expects llama-swap on `127.0.0.1:8090` (both are settings):

```
python -m texzel_sr --port 8099
```

In a second terminal, ask it whether it is up and whether the models are free:

```
curl -s http://127.0.0.1:8099/idle
```

With no llama-swap running, the reply is:

```
{"idle": false, "reasons": ["llama-swap does not answer"], "active": 0, "in_flight": {}}
```

Once llama-swap serves the models listed under [What the router calls](docs/configuration.md#what-the-router-calls), send a chunk as you would send it to OpenAI. Replace `chunk.wav` with your own audio file:

```
curl -s http://127.0.0.1:8099/v1/audio/transcriptions \
  -F model=auto -F response_format=json -F word_timestamps=1 -F file=@chunk.wav
```

The reply has this shape (the full schema is `contract/chunk.schema.json`):

```
{"text": "...", "language": "en", "language_unsure": false,
 "words": [{"word": "...", "start": 0.06, "end": 0.42, "p": 0.95, "est": false,
            "lang": "en", "lang_unsure": false, "timing_source": "ctc_self"}]}
```

A whole recording, in any format PyAV (the FFmpeg binding the router uses) can decode, with an SRT file in the reply:

```
curl -s http://127.0.0.1:8099/v1/transcribe -F file=@talk.mp3 -F formats=txt,srt
```

If you run the router itself as a llama-swap model with the id `auto`, clients reach it at `http://<llama-swap host>:8090/upstream/auto`.

Text language ID is optional. Without fastText the router treats all Latin text as English (see [Failure behaviour](docs/limits.md)). To turn it on, install it and download `lid.176.ftz` from the [fastText language identification page](https://fasttext.cc/docs/en/language-identification.html), then give its path. The package builds on Python 3.12; it did not build on Python 3.13 or 3.14 on Linux when we tried (2026-12-10). Replace the path with yours:

```
pip install fasttext-wheel
TEXT_LID=/path/to/lid.176.ftz python -m texzel_sr --port 8099
```

## How it works

Some terms first:

| Term | Meaning |
|---|---|
| **Script** | A writing system (Latin, Tamil, Arabic), not a language. Urdu and Arabic share one script. |
| **CTC** | Connectionist temporal classification: a kind of speech model that scores every symbol for every 20 ms frame of audio. omniASR is one. |
| **Forced alignment** | Fitting a known text onto those frame scores to find where each word starts and ends. |
| **VAD** | Voice activity detection: finding the stretches of audio that hold speech. |
| **Diarization** | Finding who spoke when. The result is a list of speaker turns. |
| **CER, WER** | Character and word error rates: the share of characters or words that are wrong. Lower is better. |

### System design

texzel-sr holds no model. It is a FastAPI app between your clients and a model server (llama-swap), which starts and stops the models on the GPU or CPU as they are asked for. Every model call is plain HTTP to llama-swap by model name.

```mermaid
flowchart LR
    subgraph Clients
        A[Texzel server]
        B[Any OpenAI style client]
    end
    subgraph SR["texzel-sr (FastAPI, uvicorn)"]
        R[Routes: chunk, whole recording, enrich, speakers, cancel, idle, health]
        P[Pipeline: chunking, routing, script repair, alignment, segments]
        T[texzel-trl]
        G[Plugins: extra routes, idle reasons, job guard]
        R --> P
        P --> T
        G -.-> R
    end
    subgraph MS["Model server (llama-swap)"]
        VAD["preprocess: Silero VAD"]
        O["omniasr: omniASR CTC, any language"]
        C["cohere: Cohere Transcribe, English and Arabic"]
        PK["parakeet: English on CPU"]
        SP["speakers: pyannote"]
        TR["translate: Gemma"]
    end
    A -->|HTTP| R
    B -->|HTTP| R
    P -->|HTTP by model name| VAD
    P --> O
    P --> C
    P --> PK
    P --> SP
    P --> TR
```

### The pipeline

A whole recording goes through these stages. A single chunk sent to `/v1/audio/transcriptions` goes through stages 2 to 4 only.

```mermaid
flowchart TD
    IN[Audio file] --> D[Decode to 16 kHz mono]
    D --> S1
    subgraph S1["1. Chunking"]
        V{Silero VAD answers?}
        V -->|yes| VS[Speech regions from VAD]
        V -->|no| EG[Energy gate]
        VS --> CU[Cut chunks: at most 12 s, break at pauses over 0.45 s]
        EG --> CU
    end
    CU -->|3 chunks at a time| S2
    subgraph S2["2 to 4. Per chunk"]
        L[Language detection and routing] --> SR2[Script repair] --> AL[Word alignment]
    end
    S2 --> S5["5. Second look: re-read chunks in the wrong script, then build segments"]
    S5 --> Q1{Speakers asked for?}
    Q1 -->|yes| S6["6. Speaker turns, each word gets a speaker"]
    Q1 -->|no| Q2
    S6 --> Q2{Translation asked for?}
    Q2 -->|yes, and not mostly English| S7["7. Translate segments"]
    Q2 -->|no| OUT
    S7 --> OUT[Reply: text, segments, words, txt, srt, vtt]
```

## Documentation

| Page | What is in it |
|---|---|
| [The pipeline, step by step](docs/pipeline.md) | Chunking, language detection, script repair, word times, speakers and translation |
| [API](docs/api.md) | Every route, its fields and its reply |
| [Configuration](docs/configuration.md) | Every environment variable |
| [Failure behaviour and limits](docs/limits.md) | What happens when a model is down or short of memory, and the known gaps |
| [Performance](docs/performance.md) | Measured speed and accuracy, with the hardware and the date |
| [Plugins](docs/plugins.md) | How to add routes and change the pipeline without a fork |

## Where it fits in Texzel

Texzel is a self-hosted voice recorder system: you wear a small recorder, and your own server turns the day's audio into searchable text, summaries and notes. It works in English, Tamil, Sinhala and mixed speech.

The Texzel server reaches texzel-sr over HTTP:

```mermaid
flowchart LR
    subgraph Wear["On the body"]
        FW["Recorder firmware<br/>texzel-fw"]
    end
    subgraph Phone["Phone and desktop"]
        APP["Relay app<br/>texzel-app"]
        TRAY["Desktop tray<br/>texzel-tray"]
    end
    subgraph Server["Your server"]
        SRV["Texzel server<br/>recordings, search, Ask, voices, web UI, API"]
        EXT["Extensions<br/>built with texzel-ext"]
        RT["Extension sandbox<br/>texzel-rt"]
        VE["Voice prints<br/>texzel-ve"]
    end
    subgraph GPU["Model server (can be the same machine)"]
        SR["Speech router<br/>texzel-sr"]
        TRL["Tamil correction<br/>texzel-trl"]
        MS["Model stack<br/>texzel-ms: llama-swap and the models"]
    end
    PROTO[["Device protocol<br/>texzel-proto"]]
    FW -->|Bluetooth, sealed audio| APP
    APP -->|HTTPS| SRV
    TRAY -->|HTTPS| SRV
    SRV --> RT --> EXT
    SRV --> VE
    SRV -->|HTTP| SR
    SR --> TRL
    SR -->|HTTP| MS
    PROTO -.-> FW
    PROTO -.-> APP
    PROTO -.-> SRV
    style SR fill:#E5482B,color:#fff,stroke:#E5482B
```

The highlighted box is this repository. Dotted lines mean "shares the format": the firmware, the app and the server all speak the device protocol.

| Repository | What it is |
|---|---|
| [texzel-trl](https://github.com/Texzel/texzel-trl) | Tamil transliteration correction, used by the script repair |
| texzel-sr (this one) | Speech router |
| [texzel-ms](https://github.com/Texzel/texzel-ms) | GPU model stack: serves the models texzel-sr calls |
| [texzel-ext](https://github.com/Texzel/texzel-ext) | Extension SDK |
| [texzel-extensions](https://github.com/Texzel/texzel-extensions) | The official extensions |
| [texzel-proto](https://github.com/Texzel/texzel-proto) | Device protocol |
| [texzel-fw](https://github.com/Texzel/texzel-fw) | Firmware for wearable recorders |

You can use texzel-sr without the rest of Texzel. It needs texzel-trl and a llama-swap (or a server with the same routes) with your models; any app that can call OpenAI's transcription API can use it.

## Development

```
uv run pytest -q
SCRUB_FLAGS=--neutral CI_PREINSTALL="git+https://github.com/Texzel/texzel-trl@v0.1.0" bash tools/ci.sh
```

Both need [uv](https://docs.astral.sh/uv/) and network access. `uv run` takes texzel-trl from its release tag (`[tool.uv.sources]` in `pyproject.toml`).

The tests need no GPU: they replace llama-swap and the models with small local HTTP servers and recorded model replies.

`tools/ci.sh` runs, in order:

1. the tests;
2. the scrub check (no secrets or private paths in tracked files);
3. the vendor check;
4. a build of the wheel, installed in a clean virtual environment.

## Versioning, licence, credits, contributing

* Versioning follows semver. A `0.x` version may still break between minor versions. A new optional reply field is a minor change; a removed or renamed field, route or error code is a major change. `version` in `GET /health` is the API version (2), separate from the package version. See `CHANGELOG.md`.
* Licence: Apache 2.0. See `LICENSE` and `NOTICE`. The name Texzel and the logo are not open licensed.
* Credits: `CREDITS.md` lists the test data and the models the router was tested with. No model is shipped; each has its own licence, and the MMS aligner's is non-commercial.
* Contributing: open an issue first for a large change. Every change needs a test.

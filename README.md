# texzel-sr: speech router

A FastAPI server (run by uvicorn) that puts one OpenAI style speech-to-text API in front of several self-hosted models and chooses the model for each piece of audio by its language.

Self-hosted speech-to-text models each have a strength. omniASR, Meta's open multilingual model, reads more than 1,600 languages but is weaker at English. Cohere Transcribe, Cohere's open model, reads English and Arabic well but not Tamil. texzel-sr takes audio on one API, sends each chunk (a piece of audio of at most 12 s) to the multilingual model first, has the English model read it again when the text is English or Arabic, repairs text written in the wrong script (writing system, such as Tamil written in Malayalam letters), and gives every word a start and end time. For a whole recording it also cuts the audio at pauses, asks a speaker model (pyannote) who spoke when, and asks a language model (Google's Gemma) for an English translation. It runs no model itself, so it must be paired with a server that serves the models: it calls them over HTTP through llama-swap, a proxy that starts and stops model servers on demand. In Texzel that server is [texzel-ms](https://github.com/Texzel/texzel-ms), the GPU model stack (coming soon); until then you supply your own (see "What the router calls"). It is for developers who host their own speech models and want one endpoint for their apps.

## Highlights

* **One API, the OpenAI form.** `POST /v1/audio/transcriptions` takes the same multipart fields as OpenAI's transcription API. The router picks the model; the reply headers say which language it saw (`X-Detected-Language`) and which model answered (`X-Routed-Model`).
* **No language hint needed.** omniASR reads every chunk first. Text that is mostly Latin letters and that fastText (a small text language identifier) reads as English goes to Cohere Transcribe, and so does text that fastText reads as Arabic. Through the router on public test clips (2026-12-09, one RTX 3060 12 GB), the character error rate (CER) was 1.7% for English and 2.9% for Arabic (see Performance).
* **A time on every word.** By default each word is timed by forced alignment: the final text is fitted onto omniASR's scores for each 20 ms of audio. This works for any text omniASR can write, English included. Each word also carries `cut_start` and `cut_end`, its time with 40 ms of padding before and 80 ms after, for cutting audio without clipping it.
* **Whole recordings in one call.** `POST /v1/transcribe` returns text, timed segments, txt, srt and vtt, and on request speaker turns and an English translation. `POST /v1/enrich` adds speakers and translation later without reading the audio again.
* **Script repair.** Tamil that a model wrote in Malayalam, Telugu or Kannada letters is rewritten in Tamil script with [texzel-trl](https://github.com/Texzel/texzel-trl) when the caller says the speaker uses Tamil. A chunk in a script the rest of the recording does not use is read again with only the recording's scripts allowed.
* **A full GPU is not a lost job.** In a whole recording, a stage that runs out of GPU memory is retried after a wait, then moved to a smaller setting or model and then to the CPU (built in for speaker turns; for speech and translation when you name the fallback models). When nothing fits, the reply is HTTP 503 with `retry_after_s`. A read that failed is never answered as an empty transcript with HTTP 200.
* **Documented contract.** Each reply shape is a JSON Schema in `contract/`. The OpenAPI page is at `/docs`. The test suite runs with no model and no GPU.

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

With no llama-swap running, this is the real reply:

```
{"idle": false, "reasons": ["llama-swap does not answer"], "active": 0, "in_flight": {}}
```

Once llama-swap serves the models listed under "What the router calls" below, send a chunk as you would send it to OpenAI. Replace `chunk.wav` with your own audio file:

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

**Optional: text language ID.** Without fastText the router treats all Latin text as English (see Failure behaviour). To turn it on, install it and download `lid.176.ftz` from the [fastText language identification page](https://fasttext.cc/docs/en/language-identification.html), then give its path. The package builds on Python 3.12; it did not build on Python 3.13 or 3.14 on Linux when we tried (2026-12-10). Replace the path with yours:

```
pip install fasttext-wheel
TEXT_LID=/path/to/lid.176.ftz python -m texzel_sr --port 8099
```

## How it works

Some terms first. A **script** is a writing system (Latin, Tamil, Arabic), not a language: Urdu and Arabic share one script. **CTC** (connectionist temporal classification) is a kind of speech model that scores every symbol for every 20 ms frame of audio; omniASR is one. **Forced alignment** fits a known text onto those frame scores to find where each word starts and ends. **VAD** (voice activity detection) finds the stretches of audio that hold speech. **Diarization** finds who spoke when; its result is a list of speaker turns. **CER** and **WER** are character and word error rates: the share of characters or words that are wrong, so lower is better.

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

### 1. Chunking

Speech models read short pieces of audio best, and short pieces can run in parallel, so a recording is cut into chunks first.

* The file is decoded to 16 kHz mono with PyAV.
* Silero VAD (a small open VAD model, served as `preprocess`) finds the speech, 120 s of audio at a time. If that service does not answer, an energy gate is used instead: a loudness threshold set from the file's own quiet and loud parts.
* Speech is cut into chunks of at most 12 s (`CHUNK_SECONDS`). A pause longer than 0.45 s always ends a chunk, because that is where speakers, and often languages, change. Silence between chunks is never sent to a model.
* The chunks go through the router's own chunk route, 3 at a time (`ASR_WORKERS`).

### 2. Language detection and routing

The router does not need a language hint. It reads the chunk once with a model that knows every language, looks at the text, and decides whether a specialist should read it again.

```mermaid
flowchart TD
    C[Chunk] --> O[omniASR CTC reads it, any language]
    O -->|read failed| ER[502 asr_failed, retry_after_s]
    O --> N{"Caller's sound tags say music or noise?"}
    N -->|yes| DR
    N -->|no| E{Any text?}
    E -->|no| Q[Cohere tries: quiet English]
    Q --> QC{Confident?}
    QC -->|yes| KC[Keep Cohere's text]
    QC -->|no, words asked for| DR[Empty reply, X-Routed-Model: dropped]
    E -->|yes| SC{Script of the letters}
    SC -->|mostly Latin| FT{fastText}
    FT -->|English| CE[Cohere reads it again, told en]
    FT -->|other language, score under 0.6| CK[Cohere reads it too]
    CK --> G{"Cohere text is English at 0.8+, 3+ words, confidence 0.8+?"}
    G -->|yes| KC
    G -->|no| KO[Keep omniASR's text]
    FT -->|other language, sure| KO
    SC -->|90%+ Arabic, fastText says Arabic| CA[Cohere reads it again, told ar]
    SC -->|any other script| KO
    CE --> KC
    CA --> KC
    KC --> NX[Script repair, then word alignment]
    KO --> NX
```

* Language detection works on the text, not the audio: the script of the letters omniASR wrote, plus fastText (a small text language identifier, `TEXT_LID`) for Latin and Arabic text.
* Latin text that fastText reads as another language, with a score under 0.6: Cohere reads the chunk too. Its text is taken only when fastText reads it as English at 0.8 or more, it has at least 3 words, and Cohere's mean confidence over the pieces of text (tokens) it wrote is 0.8 or more. Otherwise omniASR's text stays. This keeps French, Malay or Tagalog from being forced into English, and keeps Cohere from writing English over Sinhala.
* omniASR heard nothing: Cohere tries (quiet English). When words were asked for and Cohere is not confident, the chunk is answered as empty with `X-Routed-Model: dropped`, so a breath does not become "Thank you."
* The reply says what was decided: `X-Detected-Language` names the language, `X-Routed-Model` the model whose text was kept, and each word and line carries a language label.

### 3. Script repair

A model can write the right sounds in the wrong script. The router fixes the common cases.

* Digits that omniASR puts inside words of Indian and Sri Lankan scripts (Tamil, Sinhala, Devanagari and the like) are removed.
* When `prefer_scripts` includes `TAMIL`, Malayalam, Telugu and Kannada letters are rewritten as Tamil with [texzel-trl](https://github.com/Texzel/texzel-trl), unless 3 of the last 8 chunks (within 90 s) were in that script, which means the speaker really uses it.

### 4. Word alignment

Each word gets a start and end time, so an editor can cut the audio exactly at a word.

* The router makes one more call to omniASR for its frame scores and fits the final text onto them with forced alignment (`timing_source: "ctc_self"`). This works for any text omniASR can write, including the English text Cohere wrote, because the alignment only needs the letters.
* Each word also gets `cut_start` and `cut_end`: the word padded 40 ms before and 80 ms after, shortened so that two cuts never overlap, so a cut does not clip the first or last sound.
* If the speech engine behind omniASR lists `logits_topk` in its `/health` features, the router asks only for the 64 best symbols per frame: the recorded reply in the tests is under 1 MB, against 46 MB for the full scores of the same 10 s clip.
* `word_timing=mms` uses Meta's MMS aligner instead (a separate model, non-commercial licence, off by default). `word_timing=off` skips this stage.

### 5. Second look and segments

* After all chunks are read, the router works out which scripts the recording uses and reads again the chunks whose text does not fit (for example Sinhala speech written in Devanagari, the script of Hindi), with only those scripts allowed.
* Words are grouped into segments at a sentence end, a pause over 1 s, a change of speaker or language, or after 15 s.

### 6. Speaker turns (on request)

The `speakers` model (pyannote, diarization) returns who spoke when. Each word takes the speaker whose turn overlaps it most; a word in no turn takes the nearest turn within 1 s, otherwise it has no speaker.

### 7. Translation (on request)

Segments that are not English are translated by the translation model (Gemma). If most of the recording is English, the translation is a copy and the model is not called.

## API

The OpenAPI page is at `/docs` and the schema at `/openapi.json`. Every reply shape is a JSON Schema in `contract/`, and the wheel ships a copy. You can check your own test fakes against them.

| Route | Purpose | Reply (schema in `contract/`) |
|---|---|---|
| `POST /v1/audio/transcriptions` | One chunk, OpenAI style | `{text, words?, language?, language_unsure?}` (`chunk`) |
| `POST /inference` | One chunk, whisper.cpp style, for tools that expect it | the speech engine's JSON (see "What the router calls") with repaired text, or SRT (`chunk`) |
| `POST /v1/transcribe` | A whole recording | `{duration, language, languages, text, segments, rendered, translation, speakers, ladder}` (`transcribe`) |
| `POST /v1/enrich` | Speakers and translation for an earlier `/v1/transcribe` reply | as `/v1/transcribe`; `duration` is the end of the last word (`transcribe`) |
| `POST /v1/speakers` | Speaker turns only, passed through from the speakers model | `{turns, count, duration, seconds}` (`speakers`) |
| `POST /v1/jobs/{job_id}/cancel` | Stop a running `/v1/transcribe` or `/v1/enrich` | `{cancelled, job_id, reason?}` (`cancel`); the job itself answers 499 |
| `GET /health` | Status, API version, model names, device and word timing settings | `{status, version, ...}` (`health`) |
| `GET /idle` | Read only: is the machine free for background work (no request in flight, llama-swap answers, no plugin reason) | `{idle, reasons, active, in_flight}` (`idle`) |

**Chunk fields** (multipart). `file` is required. The router chooses the model, so `model` and `language` are not passed on.

| Field | Values | Meaning |
|---|---|---|
| `response_format` | `json` (default), `srt` | Only these two get the script repair, and only `json` can carry `words`. Any other value (`verbose_json`, `text`) is passed to the model as is, without the repair. |
| `word_timestamps` | `1` | Add `words` (on `/v1/audio/transcriptions` only). |
| `word_timing` | `ctc_self`, `mms`, `off` | How words are timed. Default `WORD_TIMING`. `ctc_self` aligns on omniASR's frames; `mms` uses Meta's optional MMS aligner (see `MMS_ALIGN` under Configuration); `off` keeps the model's own times. |
| `word_confidence` | `1` | Ask omniASR for its frame scores even when `word_timing` is `off` or `mms`, so its words get a confidence `p`. |
| `prefer_scripts` | for example `TAMIL,SINHALA` | The speaker's scripts. Turns on the Tamil script repair. |
| `allowed_scripts` | for example `TAMIL,LATIN` | The scripts of the whole recording. A chunk that does not fit is read again with only these. |
| `sound_tags` | JSON, for example `{"speech": 0.1, "music": 0.9}` | Scores from a sound classifier. Music, horn or traffic at 0.6 or more with speech under 0.5 drops the chunk. |
| `device` | `auto`, `cpu`, `gpu` | Where NVIDIA's Parakeet English model runs. Used only with `PROFILE=cpu-english` (see Configuration). |

Any other field is passed on to the model. In `words`, `p` is a confidence from 0 to 1 (or `null`), `est: true` means the time was estimated by spreading the words over the chunk, and `timing_source` is `ctc_self`, `mms`, `parakeet` or `own` (the model's own times or an estimate).

**Recording fields** (`/v1/transcribe`, multipart). `file` is required.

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

**`/v1/enrich` fields:** `segments` (the JSON `segments` list of an earlier reply), `speakers` and `translate` (at least one `true`), `file` (the same audio; needed only for speakers), `speaker_model`, `formats`, `job_id`.

## Configuration

Settings are environment variables, read when the router starts (`WORD_TIMING`, `EXPECTED_LANGUAGES` and `ROUTER_SETTINGS` are read again for each request). The port is the `--port` argument, default 8099.

**Where things are**

| Variable | Default | Meaning |
|---|---|---|
| `ROUTER_HOST` | `127.0.0.1` | The address to listen on. |
| `SWAP_URL` | `http://127.0.0.1:8090` | The base URL of llama-swap. |
| `SPEECH_MODEL` | `auto` | This router's own model id in llama-swap. |
| `OTHER_MODEL` | `omniasr` | The model that reads every chunk first. |
| `EN_MODEL` | `cohere` (`parakeet` with `PROFILE=cpu-english`) | The model for English and Arabic chunks. |
| `PREPROCESS_MODEL` | `preprocess` | The VAD service. |
| `SPEAKERS_MODEL` | `speakers` | The diarization service. |
| `TRANSLATE_MODEL` | `gemma4-e4b` | The translation model. |
| `TEXT_LID` | none | Path of fastText's `lid.176.ftz`. Without it, see "Failure behaviour". |
| `ROUTER_PLUGINS` | none | Plugin modules, comma separated (see Plugins). |
| `ROUTER_LAPS_FILE` | none | A file that gets one timing line per finished job. The router always logs to standard output: one `route` line per chunk (language, scores, model chosen) and one `summary` line per recording. |

**Languages and routing**

| Variable | Default | Meaning |
|---|---|---|
| `EXPECTED_LANGUAGES` | none | The speaker's languages for whole recordings, for example `ta,si,en`. With Tamil listed, Malayalam, Telugu and Kannada chunks are rewritten as Tamil. |
| `ROUTER_SETTINGS` | none | A TOML file with a `languages` key, used when `EXPECTED_LANGUAGES` is not set. Needs Python 3.11 or later. |
| `PREFER_SCRIPTS` | none | The default `prefer_scripts` for a chunk request that sends none. |
| `AR_ROUTE` | `1` | `0` keeps Arabic on omniASR. |
| `LATIN_MIN`, `UNSURE_MAX`, `EN_ACCEPT`, `EN_CONF` | 0.6, 0.6, 0.8, 0.8 | The English route: Latin share, the fastText score below which Cohere is asked too, the fastText score and the Cohere confidence its text needs. |
| `AR_MIN`, `AR_LID` | 0.9, 0.8 | The Arabic route: share of Arabic letters, fastText score. |
| `NOISE_P`, `LABEL_MIN_P` | 0.6, 0.55 | The `sound_tags` score that drops a chunk; the fastText score a word's language label needs to be marked sure. |
| `MINORITY_MAX`, `SHORT_GARBAGE`, `LATIN_KEEP` | 0.45, 3, 0.3 | Second look on a chunk: the share of a second script still treated as a real language, the word count under which a chunk with nothing heard in the allowed scripts is dropped, the Latin share that keeps Latin allowed. |
| `MAIN_SCRIPT_SHARE`, `MAIN_SCRIPT_CHUNKS`, `MAIN_SCRIPT_SENTENCE` | 0.04, 2, 60 | When a script counts as the recording's own: its share of the letters, the chunks it leads, or the letters of one chunk. |
| `STRAY_SECONDS`, `STRAY_LETTERS`, `STRAY_LATIN` | 1.5, 15, 30 | A stray chunk in a Latin script recording: its length, its letters, and the Latin letters the rest must have. Strays are read again by the English model. |

**Words and chunks**

| Variable | Default | Meaning |
|---|---|---|
| `WORD_TIMING` | `ctc_self` | Default `word_timing`. An unknown value falls back to `ctc_self`. |
| `WORD_PAD_BEFORE_MS`, `WORD_PAD_AFTER_MS` | 40, 80 | The padding of `cut_start` and `cut_end`. |
| `CTC_FRAME_MS`, `CTC_TOPK` | 20, 64 | The CTC frame length; symbols per frame to ask of an engine with `logits_topk` (`0` never asks). |
| `MMS_ALIGN`, `MMS_ALIGN_FILE`, `MMS_ALIGN_MODEL` | off, none, `mms-align` | The optional aligner for `word_timing=mms`, a service around Meta's MMS forced aligner. Its model is CC BY-NC 4.0 (non-commercial use only), so it is off unless `MMS_ALIGN=1` and `MMS_ALIGN_FILE` points to the downloaded model. |
| `CHUNK_SECONDS`, `CHUNK_SPLIT_GAP`, `VAD_WINDOW` | 12, 0.45, 120 | Longest chunk (s), the pause that always ends a chunk (s), audio per VAD request (s). |
| `ASR_WORKERS`, `TRANSLATE_WORKERS` | 3, 3 | Chunks and translation batches in flight at once. |
| `UPSTREAM_RETRIES`, `PROBE_RETRY_WAIT_S` | 2, 2 | Retries of a dropped connection; the wait before the one retry of a failed first read (s). |

**GPU memory**

| Variable | Default | Meaning |
|---|---|---|
| `ROUTER_STAGED` | off | `1` runs a recording one stage at a time (speech, then speakers, then translation) and loads each stage's model before it starts. Pair it with llama-swap groups (its setting for which models may be loaded together) that hold one stage on the GPU at a time. |
| `SINHALA_MODEL` | none | With `ROUTER_STAGED=1`, a larger model that reads the Sinhala chunks again. |
| `ASR_SMALLER_MODEL`, `ASR_CPU_MODEL` | none | Fallback models for speech when the GPU is full. |
| `TRANSLATE_SMALLER_MODEL`, `TRANSLATE_CPU_MODEL` | none | Fallback models for translation. |
| `SPEAKER_LADDER_BATCHES` | `8,4,1` | Speaker embedding batch sizes to step down through. |
| `LADDER_NEED_MB`, `LADDER_DEFAULT_NEED_MB` | none, 1500 | Free GPU memory (MB) each model needs, as `name=MB,name=MB`; the default for models not named. |
| `PROFILE` | `auto` | `cpu-english` sends English to NVIDIA Parakeet TDT 0.6B, a small English model (llama-swap id `parakeet`, on the CPU), instead of Cohere, and turns the Arabic route off. Any other value stops the router at start. |
| `PARAKEET_DEVICE` | `auto` | `cpu`, `gpu` or `auto`. `auto` takes the GPU (`parakeet-gpu`) only with `PARAKEET_GPU_MB` free (read with `nvidia-smi`) and no plugin reporting the GPU busy. |
| `PARAKEET_MODEL`, `PARAKEET_GPU_MODEL` | `parakeet`, `parakeet-gpu` | The Parakeet model ids. |
| `PARAKEET_GPU_MB`, `PARAKEET_GPU_CHUNK_S` | 1500, 30 | Free MB that `auto` needs; the longest piece sent to the GPU Parakeet (s). |

### What the router calls

The models are not part of this repository. texzel-sr is meant to be paired with a model server; in Texzel that is [texzel-ms](https://github.com/Texzel/texzel-ms) (coming soon), which serves these models behind llama-swap. Any server works if it answers these routes under `SWAP_URL`:

| Route | Used for |
|---|---|
| `POST /upstream/{OTHER_MODEL}/inference` and `POST /upstream/{EN_MODEL}/inference` | Chunks, in the JSON of the CrispASR speech engine server: `text`, `segments` with `t0` and `t1` in ms, `tokens` with `confidence`, and `ctc_logits` (the frame scores) when asked with `return_logits=true`. |
| `POST /v1/audio/transcriptions` | The OpenAI route, with `model` set to the chosen model. |
| `POST /upstream/{PREPROCESS_MODEL}/v1/preprocess` | VAD: `{"speech": [{"start_ms", "end_ms"}]}`. |
| `POST /upstream/{SPEAKERS_MODEL}/v1/speakers` | Diarization: `{"turns": [{"start", "end", "speaker"}], "count", "seconds"}`. |
| `POST /v1/chat/completions` | Translation, OpenAI chat format. |
| `GET /running`, `GET /upstream/{model}/health` | llama-swap's list of running models (for `/idle`); loading a model before a job. |

## Failure behaviour and limits

Errors are JSON with an `error` message, and some add a `code`. These replies are real, from a router with no llama-swap behind it:

```
$ curl -s http://127.0.0.1:8099/v1/audio/transcriptions -F model=auto -F file=@chunk.wav
{"error": "omniasr could not read this audio (URLError: <urlopen error [Errno 111] Connection refused>)", "code": "asr_failed", "retry_after_s": 30}

$ curl -s http://127.0.0.1:8099/v1/transcribe -F file=@chunk.wav -F formats=docx
{"error": "unknown formats ['docx']; allowed ['txt', 'srt', 'vtt']"}
```

| Status | When |
|---|---|
| 400 | Bad input: no `file`, audio that cannot be decoded, an unknown format, language, `word_timing` or `device`, a flag that is not `true` or `false`. |
| 499 | The job was cancelled. Body `{"cancelled": true, "job_id": ...}`. |
| 500 | A model or service failed on a whole recording (`"Upstream: ..."`), or an unexpected error. Every request gets a reply; none is left hanging. |
| 502 | The first read of a chunk failed twice (one retry after 2 s): `code: "asr_failed"`, `retry_after_s: 30`. Or the English model failed on a chunk. |
| 503 | No room on the GPU after every fallback (`code: "no_room"`, `state: "waiting_for_gpu"`, `retry_after_s: 600`), `word_timing=mms` without its model, or a plugin guard. |

What a stage of a whole recording does when the GPU is full (the ladder):

```mermaid
flowchart LR
    A[Stage runs] --> O{Out of GPU memory?}
    O -->|no| OK[Done]
    O -->|yes| R[Wait 10 s, retry]
    R --> O2{Still out?}
    O2 -->|no| OK
    O2 -->|yes| SM{"Smaller setting or model configured?<br/>speakers: always"}
    SM -->|yes| S[Run it smaller<br/>degraded: true]
    SM -->|no| CPU{CPU model configured?}
    S --> O3{Still out?}
    O3 -->|no| OK
    O3 -->|yes| CPU
    CPU -->|yes| C[Run on the CPU<br/>degraded: true]
    CPU -->|no| NR[503 no_room, retry_after_s 600<br/>chunks already read are kept]
    C --> OK
```

* **Out of GPU memory.** The chunk routes answer 503 at once, so the caller decides when to try again. In a whole recording each stage climbs a ladder: retry after 10 s, then a smaller setting or model, then the CPU, then 503. Speaker turns step down by themselves (embedding batches of 4, then 1, then the CPU). Speech and translation take the smaller and CPU steps only when `ASR_SMALLER_MODEL`, `ASR_CPU_MODEL`, `TRANSLATE_SMALLER_MODEL` or `TRANSLATE_CPU_MODEL` name a model; otherwise they go from the retry to 503. Chunks already read are kept. `ladder` in the reply names the step each stage ended on; `degraded: true` means a smaller model or the CPU was used. Three out of memory errors on one stage within an hour set `fits: false` under `oom` in `/health`.
* **Services that are down.** VAD down: an energy gate finds the speech. A dropped connection on a chunk or translation call is retried twice. A translation reply that loses its shape is split in halves and asked again.
* **No fastText** (`TEXT_LID` unset): Latin text always counts as English, the Arabic route is off, and language labels in scripts that several languages share (Arabic, Cyrillic, Devanagari, Latin) are marked `lang_unsure`.
* **Unknown routes.** Any `GET` to an unknown path answers 200 `{"status":"ok"}`, as older health checks expect. An unknown `POST` or `DELETE` is 404.
* **No authentication and no TLS.** The router listens on `127.0.0.1` by default. Put a proxy in front of it before you expose it.
* **Everything in memory.** Uploads are read whole into memory, with no size limit. Running jobs live in the process, so a restart loses them. Each request runs in its own thread, up to 1,024 at once.
* **No model configuration yet.** This repository has no ready made llama-swap configuration for the models. Until texzel-ms is published, you write the model entries yourself, to the routes under "What the router calls".
* **One process, shared state.** The Tamil script repair counts the last 90 s of chunks across all callers, not per caller.
* **Accuracy follows the models.** Sinhala is read at 61% CER (see Performance). The router cannot do better than the model it routes to.
* `ROUTER_SETTINGS` needs `tomllib` (Python 3.11); on Python 3.10 it is ignored.

## Performance

Measured by the maintainers on one NVIDIA RTX 3060 12 GB, with the router behind llama-swap. Models: omniASR CTC 3B and Cohere Transcribe 2, both quantized to about 4 bits per weight (Q4), Gemma 4 E4B for translation and pyannote community-1 for speakers. The raw results are in the maintainers' deployment notes, which are not public yet.

**Latency, 2026-12-10.** A 3 s English chunk took about 8 to 9 s cold (models loading) and about 1.35 s warm. A `/v1/transcribe` call on a 3 s clip returned word times.

**Accuracy, 2026-12-09.** Clips from public speech datasets (FLEURS for English, Arabic and Tamil, OpenSLR for Sinhala, about 50 each) through the live router's chunk route. Mixes are such clips joined into one file, so the language changes inside it.

| | All | English | Arabic | Tamil | Sinhala | Mixes |
|---|---|---|---|---|---|---|
| CER % | 8.4 | 1.7 | 2.9 | 8.5 | 61.2 | 16.4 |
| WER % | 20.5 | 4.7 | 10.1 | 35.6 | 77.6 | |

Tamil reads 8.5% here because these requests sent no `prefer_scripts`, so the Tamil script repair was off.

**Against faster-whisper large-v3, 2026-11-24.** The same machine and clips, the router with Cohere Transcribe 1 at the time. The texzel-sr runs had translation on, which adds to their wall time. The rows for public clips come from the benchmark's own copy of the routing rules, which also applied the Tamil script repair; the rows for mixes and for wall time went through the router itself.

| | faster-whisper large-v3 | texzel-sr |
|---|---|---|
| CER %, all public clips | 16.6 | 9.0 |
| CER %, Tamil / Sinhala / English | 24.0 / 84.7 / 1.8 | 7.8 / 61.2 / 2.4 |
| CER %, mixes | 67.8 | 9.5 |
| Words in a wrong script, mixes | 24.1% | 1.7% |
| Wall time, 30 minute recording, warm | 73.7 s | 102.4 s |

**One stage at a time, 2026-11-24** (`ROUTER_STAGED=1`, Cohere Transcribe 1). A 30 minute recording with speakers and translation took 203.5 s with a GPU memory peak of 5,401 MiB, against 197.0 s and 10,913 MiB with every model loaded together. The cost is on short files: a 20 s memo with speakers and translation, repeated with the models warm, took 30.7 to 36.8 s staged against 3.5 s with every model loaded, because each stage loads its model again.

## Plugins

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

The real replies:

```
{"rendering": true, "speech_requests": 0}
{"error": "a render is running", "code": "busy"}
```

| Hook | Called with | Returns |
|---|---|---|
| `register_idle_check(fn)` | `fn(swap)`, the llama-swap URL | A reason string when the GPU is busy, else `None`. Listed in `/idle`. With `PARAKEET_DEVICE=auto` a reason also keeps Parakeet on the CPU. A check that raises counts as a reason. |
| `register_routes(prefix, handler)` | `handler(method, path, body, ctx)` for every path that starts with `prefix`. `ctx.swap` is the llama-swap URL, `ctx.jobs()` the speech requests in flight. | `(status, json_object)`, or `None` to let the router answer. |
| `register_job_guard(fn)` | `fn(path)` before `/v1/transcribe`, `/v1/enrich`, `/v1/speakers` and both chunk routes | `(status, json_object)` to refuse the job, or `None`. |

## Where it fits in Texzel

Texzel is a self-hosted voice recorder system: you wear a small recorder, and your own server turns the day's audio into searchable text, summaries and notes. It works in English, Tamil, Sinhala and mixed speech.

texzel-sr is its speech step:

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
    subgraph GPU["GPU box (can be the same machine)"]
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
| [texzel-ms](https://github.com/Texzel/texzel-ms) | GPU model stack: serves the models texzel-sr calls (coming soon) |
| [texzel-ext](https://github.com/Texzel/texzel-ext) | Extension kit (coming soon) |
| [texzel-proto](https://github.com/Texzel/texzel-proto) | Device protocol (coming soon) |
| [texzel-ve](https://github.com/Texzel/texzel-ve) | Voice prints (coming soon) |
| [texzel-rt](https://github.com/Texzel/texzel-rt) | Extension sandbox (coming soon) |

You can use texzel-sr without the rest of Texzel. It needs texzel-trl and a llama-swap (or a server with the same routes) with your models; any app that can call OpenAI's transcription API can use it.

## Development

```
uv run pytest -q
SCRUB_FLAGS=--neutral CI_PREINSTALL="git+https://github.com/Texzel/texzel-trl@v0.1.0" bash tools/ci.sh
```

Both need [uv](https://docs.astral.sh/uv/) and network access. `uv run` takes texzel-trl from its release tag (`[tool.uv.sources]` in `pyproject.toml`). The tests replace llama-swap and the models with small local HTTP servers and recorded model replies, so they need no GPU. `tools/ci.sh` runs the tests, the scrub check (no secrets or private paths in tracked files), the vendor check, and a build of the wheel installed in a clean virtual environment.

## Versioning, licence, credits, contributing

* Versioning follows semver. A `0.x` version may still break between minor versions. A new optional reply field is a minor change; a removed or renamed field, route or error code is a major change. `version` in `GET /health` is the API version (2), separate from the package version. See `CHANGELOG.md`.
* Licence: Apache 2.0. See `LICENSE` and `NOTICE`. The name Texzel and the logo are not open licensed.
* Credits: `CREDITS.md` lists the test data and the models the router was tested with. No model is shipped; each has its own licence, and the MMS aligner's is non-commercial.
* Contributing: open an issue first for a large change. Every change needs a test.

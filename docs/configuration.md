# Configuration

Settings are environment variables, read when the router starts (`WORD_TIMING`, `EXPECTED_LANGUAGES` and `ROUTER_SETTINGS` are read again for each request). The port is the `--port` argument, default 8099.

## Where things are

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
| `TEXT_LID` | none | Path of fastText's `lid.176.ftz`. Without it, see [Failure behaviour](limits.md). |
| `ROUTER_PLUGINS` | none | Plugin modules, comma separated (see [Plugins](plugins.md)). |
| `ROUTER_LAPS_FILE` | none | A file that gets one timing line per finished job. The router always logs to standard output: one `route` line per chunk (language, scores, model chosen) and one `summary` line per recording. |

## Languages and routing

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

## Words and chunks

| Variable | Default | Meaning |
|---|---|---|
| `WORD_TIMING` | `ctc_self` | Default `word_timing`. An unknown value falls back to `ctc_self`. |
| `WORD_PAD_BEFORE_MS`, `WORD_PAD_AFTER_MS` | 40, 80 | The padding of `cut_start` and `cut_end`. |
| `CTC_FRAME_MS`, `CTC_TOPK` | 20, 64 | The CTC frame length; symbols per frame to ask of an engine with `logits_topk` (`0` never asks). |
| `MMS_ALIGN`, `MMS_ALIGN_FILE`, `MMS_ALIGN_MODEL` | off, none, `mms-align` | The optional aligner for `word_timing=mms`, a service around Meta's MMS forced aligner. Its model is CC BY-NC 4.0 (non-commercial use only), so it is off unless `MMS_ALIGN=1` and `MMS_ALIGN_FILE` points to the downloaded model. |
| `CHUNK_SECONDS`, `CHUNK_SPLIT_GAP`, `VAD_WINDOW` | 12, 0.45, 120 | Longest chunk (s), the pause that always ends a chunk (s), audio per VAD request (s). |
| `ASR_WORKERS`, `TRANSLATE_WORKERS` | 3, 3 | Chunks and translation batches in flight at once. |
| `UPSTREAM_RETRIES`, `PROBE_RETRY_WAIT_S` | 2, 2 | Retries of a dropped connection; the wait before the one retry of a failed first read (s). |

## GPU memory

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

## What the router calls

The models are not part of this repository. texzel-sr is meant to be paired with a model server; in Texzel that is [texzel-ms](https://github.com/Texzel/texzel-ms), which serves these models behind llama-swap. Any server works if it answers these routes under `SWAP_URL`:

| Route | Used for |
|---|---|
| `POST /upstream/{OTHER_MODEL}/inference` and `POST /upstream/{EN_MODEL}/inference` | Chunks, in the JSON of the CrispASR speech engine server: `text`, `segments` with `t0` and `t1` in ms, `tokens` with `confidence`, and `ctc_logits` (the frame scores) when asked with `return_logits=true`. |
| `POST /v1/audio/transcriptions` | The OpenAI route, with `model` set to the chosen model. |
| `POST /upstream/{PREPROCESS_MODEL}/v1/preprocess` | VAD: `{"speech": [{"start_ms", "end_ms"}]}`. |
| `POST /upstream/{SPEAKERS_MODEL}/v1/speakers` | Diarization: `{"turns": [{"start", "end", "speaker"}], "count", "seconds"}`. |
| `POST /v1/chat/completions` | Translation, OpenAI chat format. |
| `GET /running`, `GET /upstream/{model}/health` | llama-swap's list of running models (for `/idle`); loading a model before a job. |

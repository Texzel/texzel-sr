# Failure behaviour and limits

Errors are JSON with an `error` message, and some add a `code`. These replies come from a router with no llama-swap behind it:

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

* When the GPU is out of memory:
  * The chunk routes answer 503 at once, so the caller decides when to try again.
  * In a whole recording each stage climbs the ladder above: retry after 10 s, then a smaller setting or model, then the CPU, then 503. Chunks already read are kept.
  * Speaker turns step down by themselves (embedding batches of 4, then 1, then the CPU).
  * Speech and translation take the smaller and CPU steps only when `ASR_SMALLER_MODEL`, `ASR_CPU_MODEL`, `TRANSLATE_SMALLER_MODEL` or `TRANSLATE_CPU_MODEL` name a model. Otherwise they go from the retry straight to 503.
  * In the reply, `ladder` names the step each stage ended on, and `degraded: true` means a smaller model or the CPU was used.
  * Three out of memory errors on one stage within an hour set `fits: false` under `oom` in `/health`.
* When VAD is down, an energy gate finds the speech. A dropped connection on a chunk or translation call is retried twice. A translation reply that loses its shape is split in halves and asked again.
* Without fastText (`TEXT_LID` unset), Latin text always counts as English, the Arabic route is off, and language labels in scripts that several languages share (Arabic, Cyrillic, Devanagari, Latin) are marked `lang_unsure`.
* Any `GET` to an unknown path answers 200 `{"status":"ok"}`, as older health checks expect. An unknown `POST` or `DELETE` is 404.
* The router has no authentication and no TLS. It listens on `127.0.0.1` by default. Put a proxy in front of it before you expose it.
* Uploads are read whole into memory, with no size limit. Running jobs live in the process, so a restart loses them. Each request runs in its own thread, up to 1,024 at once.
* This repository has no llama-swap configuration for the models. [texzel-ms](https://github.com/Texzel/texzel-ms) ships one; with another server, you write the model entries yourself, to the routes under [What the router calls](configuration.md#what-the-router-calls).
* The router is one process with shared state. The Tamil script repair counts the last 90 s of chunks across all callers, not per caller.
* Accuracy follows the models. Sinhala is read at 61% CER (see [Performance](performance.md)). The router cannot do better than the model it routes to.
* `ROUTER_SETTINGS` needs `tomllib` (Python 3.11); on Python 3.10 it is ignored.

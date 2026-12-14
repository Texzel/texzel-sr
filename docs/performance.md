# Performance

Measured by the maintainers on one NVIDIA RTX 3060 12 GB, with the router behind llama-swap. Models: omniASR CTC 3B and Cohere Transcribe 2, both quantized to about 4 bits per weight (Q4), Gemma 4 E4B for translation and pyannote community-1 for speakers. The raw results are in the maintainers' deployment notes, which are not public yet.

## Latency, 2026-12-10

A 3 s English chunk took about 8 to 9 s cold (models loading) and about 1.35 s warm. A `/v1/transcribe` call on a 3 s clip returned word times.

## Accuracy, 2026-12-09

Clips from public speech datasets (FLEURS for English, Arabic and Tamil, OpenSLR for Sinhala, about 50 each) through the live router's chunk route. Mixes are such clips joined into one file, so the language changes inside it.

| | All | English | Arabic | Tamil | Sinhala | Mixes |
|---|---|---|---|---|---|---|
| CER % | 8.4 | 1.7 | 2.9 | 8.5 | 61.2 | 16.4 |
| WER % | 20.5 | 4.7 | 10.1 | 35.6 | 77.6 | |

Tamil reads 8.5% here because these requests sent no `prefer_scripts`, so the Tamil script repair was off.

## Against faster-whisper large-v3, 2026-11-24

The same machine and clips were used, with the router on Cohere Transcribe 1 at the time and translation on in the texzel-sr runs, which adds to their wall time. The rows for public clips come from the benchmark's own copy of the routing rules, which also applied the Tamil script repair; the rows for mixes and for wall time went through the router itself.

| | faster-whisper large-v3 | texzel-sr |
|---|---|---|
| CER %, all public clips | 16.6 | 9.0 |
| CER %, Tamil / Sinhala / English | 24.0 / 84.7 / 1.8 | 7.8 / 61.2 / 2.4 |
| CER %, mixes | 67.8 | 9.5 |
| Words in a wrong script, mixes | 24.1% | 1.7% |
| Wall time, 30 minute recording, warm | 73.7 s | 102.4 s |

## One stage at a time, 2026-11-24

This run used `ROUTER_STAGED=1` and Cohere Transcribe 1. Staging loads one model at a time, which saves GPU memory but costs time on short files, because each stage loads its model again:

| Recording | Staged | Every model loaded together |
|---|---|---|
| 30 min, with speakers and translation | 203.5 s, GPU peak 5,401 MiB | 197.0 s, GPU peak 10,913 MiB |
| 20 s memo, with speakers and translation, models warm | 30.7 to 36.8 s | 3.5 s |

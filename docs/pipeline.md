# The pipeline, step by step

## 1. Chunking

Speech models read short pieces of audio best, and short pieces can run in parallel, so a recording is cut into chunks first.

* The file is decoded to 16 kHz mono with PyAV.
* Silero VAD (a small open VAD model, served as `preprocess`) finds the speech, 120 s of audio at a time. If that service does not answer, an energy gate is used instead: a loudness threshold set from the file's own quiet and loud parts.
* Speech is cut into chunks of at most 12 s (`CHUNK_SECONDS`). A pause longer than 0.45 s always ends a chunk, because that is where speakers, and often languages, change. Silence between chunks is never sent to a model.
* The chunks go through the router's own chunk route, 3 at a time (`ASR_WORKERS`).

## 2. Language detection and routing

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
* Latin text that fastText reads as another language, with a score under 0.6 (unsure): Cohere reads the chunk too. Its text is taken only when all three hold:
  * fastText reads Cohere's text as English at 0.8 or more;
  * it has at least 3 words;
  * Cohere's mean confidence over the tokens (pieces of text) it wrote is 0.8 or more.

  Otherwise omniASR's text stays. This keeps French, Malay or Tagalog from being forced into English, and keeps Cohere from writing English over Sinhala.
* omniASR heard nothing: Cohere tries (quiet English). When words were asked for and Cohere is not confident, the chunk is answered as empty with `X-Routed-Model: dropped`, so a breath does not become "Thank you."
* The reply says what was decided: `X-Detected-Language` names the language, `X-Routed-Model` the model whose text was kept, and each word and line carries a language label.

## 3. Script repair

A model can write the right sounds in the wrong script. The router fixes the common cases.

* Digits that omniASR puts inside words of Indian and Sri Lankan scripts (Tamil, Sinhala, Devanagari and the like) are removed.
* When `prefer_scripts` includes `TAMIL`, Malayalam, Telugu and Kannada letters are rewritten as Tamil with [texzel-trl](https://github.com/Texzel/texzel-trl), unless 3 of the last 8 chunks (within 90 s) were in that script, which means the speaker really uses it.

## 4. Word alignment

Each word gets a start and end time, so an editor can cut the audio exactly at a word.

* The router makes one more call to omniASR for its frame scores and fits the final text onto them with forced alignment (`timing_source: "ctc_self"`). This works for any text omniASR can write, including the English text Cohere wrote, because the alignment only needs the letters.
* Each word also gets `cut_start` and `cut_end`: the word padded 40 ms before and 80 ms after, shortened so that two cuts never overlap, so a cut does not clip the first or last sound.
* If the speech engine behind omniASR lists `logits_topk` in its `/health` features, the router asks only for the 64 best symbols per frame: the recorded reply in the tests is under 1 MB, against 46 MB for the full scores of the same 10 s clip.
* `word_timing=mms` uses Meta's MMS aligner instead (a separate model, non-commercial licence, off by default). `word_timing=off` skips this stage.

## 5. Second look and segments

* After all chunks are read, the router works out which scripts the recording uses and reads again the chunks whose text does not fit (for example Sinhala speech written in Devanagari, the script of Hindi), with only those scripts allowed.
* Words are grouped into segments at a sentence end, a pause over 1 s, a change of speaker or language, or after 15 s.

## 6. Speaker turns (on request)

The `speakers` model (pyannote, diarization) returns who spoke when. Each word takes the speaker whose turn overlaps it most; a word in no turn takes the nearest turn within 1 s, otherwise it has no speaker.

## 7. Translation (on request)

Segments that are not English are translated by the translation model (Gemma). If most of the recording is English, the translation is a copy and the model is not called.

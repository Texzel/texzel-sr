"""WP-A4b, blocker 3: words in the wrong script, and English written over speech that is not English.

Causes found on the benchmark (docs/asr-bench-2026-11/summary.md, "Re-run after router fixes"):

* chunks that held two languages (the planner joined regions across any pause), decoded as one: the model wrote the second
  language in the first one's script, or the whole chunk went to the English model. Fixed in longform.plan_chunks (test_job.py).
* omniasr has no language setting, so short or mumbled speech comes out in a random script (Sinhala in Devanagari, a Tamil
  tail in Arabic or Malayalam letters) or romanized. The recording's own scripts are known once every chunk is in, so the
  doubtful chunks are read again from the frame logits with a path that may only use those scripts.
* cohere, asked for a second opinion, writes confident looking English over Sinhala ("I'm going to tell you...") at a mean
  token confidence of 0.56; real English scores 0.91 to 1.0.

Run: pytest. The frame logits are synthetic, written the way CrispASR writes them."""

import json

import pytest

from texzel_sr import router  # noqa: E402
from test_languages import StubLid  # noqa: E402
from test_words import ask, stack  # noqa: E402,F401  (stack is a fixture)

# blank, a special, then one piece in each script (the frame logits below use these ids)
VOCAB = ["<s>", "<unk>", "▁இன்று", "▁நான்", "▁අද", "▁මම", "▁आज", "▁मैं", "▁hello", "▁there", "▁اليوم", "▁انا", "▁12"]
TA1, TA2, SI1, SI2, HI1, HI2, EN1, EN2, AR1, AR2, NUM = range(2, 13)
TAMIL, SINHALA, DEVA = "இன்று நான்", "අද මම", "आज मैं"


def frames(rows, v=len(VOCAB)):
    """Frame logits: each row is {id: logit}, everything else 0. A row may name several symbols (a winner and a runner up)."""
    data = []
    for row in rows:
        line = [0.0] * v
        for sym, x in row.items():
            line[sym] = x
        data.extend(line)
    return {"n_frames": len(rows), "n_vocab": v, "layout": "frame_major", "normalization": "logits", "vocab": VOCAB, "data": data}


def omniasr_reply(text, ctc, t1=400):
    return {"backend": "omniasr", "duration": t1 / 1000, "segments": [{"t0": 0, "t1": t1, "text": text}], "text": text, "ctc_logits": ctc}


# the model wrote Sinhala speech in Devanagari: it likes the Devanagari pieces best, the Sinhala ones second
SINHALA_AS_DEVANAGARI = frames([{HI1: 9, SI1: 7}, {0: 9}, {HI2: 9, SI2: 7}, {0: 9}])


# ---- the vocabulary and the constrained path ---------------------------------------------------------------------
def test_pieces_know_their_script_and_blank_and_numbers_have_none():
    got = router.piece_scripts(VOCAB)
    assert got[:2] == [None, None] and got[TA1] == "TAMIL" and got[SI1] == "SINHALA" and got[HI1] == "DEVANAGARI"
    assert got[EN1] == "LATIN" and got[AR1] == "ARABIC" and got[NUM] is None


def test_banned_pieces_are_those_outside_the_allowed_scripts():
    ban = router.banned_pieces(VOCAB, {"SINHALA", "LATIN"})
    assert [i for i, b in enumerate(ban) if b] == [TA1, TA2, HI1, HI2, AR1, AR2]


def test_a_path_limited_to_a_script_reads_the_same_audio_in_it():
    plain = router.ctc_words(SINHALA_AS_DEVANAGARI)
    assert [w["text"] for w in plain] == ["आज", "मैं"]
    limited = router.ctc_words(SINHALA_AS_DEVANAGARI, allowed={"SINHALA", "LATIN"})
    assert [w["text"] for w in limited] == ["අද", "මම"]
    assert [(w["t0"], w["t1"]) for w in limited] == [(0, 20), (40, 60)]   # the same frames, so the same times


def test_scripts_the_audio_does_not_fit_score_lower():
    assert router.script_score(SINHALA_AS_DEVANAGARI, {"DEVANAGARI"}) > router.script_score(SINHALA_AS_DEVANAGARI, {"SINHALA"})
    assert router.script_score(SINHALA_AS_DEVANAGARI, {"SINHALA"}) > router.script_score(SINHALA_AS_DEVANAGARI, {"TAMIL"})


def test_the_best_of_several_scripts_is_chosen_by_the_frames():
    best, words = router.rescued_words(SINHALA_AS_DEVANAGARI, [{"TAMIL", "LATIN"}, {"SINHALA", "LATIN"}])
    assert best == {"SINHALA", "LATIN"} and [w["text"] for w in words] == ["අද", "මම"]
    assert router.rescued_words(None, [{"TAMIL"}]) == (None, [])
    assert router.rescued_words(SINHALA_AS_DEVANAGARI, []) == (None, [])


# ---- which chunks get a second look ------------------------------------------------------------------------------
MAIN = {"TAMIL", "SINHALA", "ARABIC", "LATIN"}


def test_a_script_the_recording_does_not_have_is_read_again():
    sets = router.rescue_sets(DEVA, MAIN)   # Devanagari is Indic: Sinhala and Tamil are the candidates, Arabic is not
    assert sorted(sorted(s) for s in sets) == [["SINHALA"], ["TAMIL"]]   # and no Latin: that is not how Hindi sounding speech is written
    sets = router.rescue_sets("السلام", {"TAMIL", "SINHALA", "LATIN"})   # nothing of its kind in the recording: all of them
    assert sorted(sorted(s) for s in sets) == [["SINHALA"], ["TAMIL"]]
    assert router.rescue_sets(DEVA, {"ARABIC", "LATIN"}) == [{"ARABIC"}]
    sets = router.rescue_sets("आज hello there", MAIN)   # a real share of Latin letters in the text: Latin stays allowed
    assert sorted(sorted(s) for s in sets) == [["LATIN", "SINHALA"], ["LATIN", "TAMIL"]]


def test_vowel_signs_and_viramas_are_in_their_scripts_too():
    """A path limited to Sinhala must not be able to write a Devanagari vowel sign: those pieces are marks, not letters."""
    got = router.piece_scripts(["<s>", "्", "ा", "ු", "x"])
    assert got == [None, "DEVANAGARI", "DEVANAGARI", "SINHALA", "LATIN"]


def test_a_stray_run_in_another_script_is_read_again_in_the_chunk_own_script():
    text = "வணக்கம் நண்பர்களே இன்று எப்படி இருக்கிறீர்கள் நல்லா இருக்கீங்களா අදමම"
    assert router.rescue_sets(text, MAIN) == [{"TAMIL", "LATIN"}]
    assert router.rescue_sets("அது " + DEVA, {"TAMIL", "LATIN"}) == [{"TAMIL", "LATIN"}]   # outside the recording, chunk is mostly Tamil


def test_a_real_second_language_in_the_chunk_is_left_alone():
    half = "வணக்கம் நண்பர்களே السلام عليكم"   # eleven letters of each
    assert router.rescue_sets(half, MAIN) == []
    assert router.rescue_sets("please say السلام عليكم to him", MAIN) == []   # Latin and Arabic: Latin is always fine


def test_nothing_to_hold_a_chunk_to_means_no_second_look():
    assert router.rescue_sets(DEVA, set()) == [] and router.rescue_sets(DEVA, {"LATIN"}) == []
    assert router.rescue_sets("hello there", MAIN) == [] and router.rescue_sets("", MAIN) == []


def test_allowed_scripts_come_from_the_request_and_never_reach_the_models(stack):
    assert router.allowed_from([("allowed_scripts", "sinhala, TAMIL ,LATIN")]) == {"SINHALA", "TAMIL", "LATIN"}
    assert router.allowed_from([]) is None
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(TAMIL, frames([{TA1: 9}, {0: 9}]))
    ask(base, extra=[("allowed_scripts", "TAMIL,LATIN")])
    assert all(b"allowed_scripts" not in body for _, body in swap.seen)


# ---- through the handler ---------------------------------------------------------------------------------------------
def test_sinhala_written_in_devanagari_is_read_again_with_the_recordings_scripts(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(DEVA, SINHALA_AS_DEVANAGARI)
    j, headers = ask(base, extra=[("allowed_scripts", "SINHALA,LATIN")])
    assert j["text"] == SINHALA and [w["word"] for w in j["words"]] == ["අද", "මම"]
    assert [(w["start"], w["end"]) for w in j["words"]] == [(0.0, 0.02), (0.04, 0.06)] and not any(w["est"] for w in j["words"])
    assert j["language"] == "si" and headers["X-Routed-Model"] == "omniasr"
    assert any("return_logits" in body.decode("utf-8", "replace") for _, body in swap.seen)


def test_without_allowed_scripts_the_chunk_is_answered_as_before_and_no_logits_are_asked_for(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(DEVA, SINHALA_AS_DEVANAGARI)
    j, _ = ask(base, extra=[("word_timing", "off")])   # the frames also time the words since WP-O7 (test_align.py)
    assert j["text"] == DEVA
    assert not any("return_logits" in body.decode("utf-8", "replace") for _, body in swap.seen)


def test_a_chunk_that_fits_the_recording_costs_no_second_call(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(TAMIL, frames([{TA1: 9}, {0: 9}, {TA2: 9}]))
    j, _ = ask(base, extra=[("allowed_scripts", "TAMIL,SINHALA,LATIN"), ("word_timing", "off")])
    assert j["text"] == TAMIL and len(swap.seen) == 1


def test_a_word_or_two_that_read_as_nothing_in_the_recordings_scripts_are_dropped_but_a_longer_text_is_kept(stack):
    base, swap = stack
    silence = frames([{0: 9}] * 4)   # every frame is blank: nothing to read in any script
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply("आज मैं", silence)
    j, _ = ask(base, extra=[("allowed_scripts", "SINHALA,LATIN")])
    assert j["text"] == "" and j["words"] == []
    long = "आज मैं घर जा रहा हूँ अभी"
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(long, silence)
    j, _ = ask(base, extra=[("allowed_scripts", "SINHALA,LATIN")])
    assert j["text"] == long   # may be speech the model could not place: kept


def test_a_failed_logits_call_keeps_the_first_answer(stack, monkeypatch):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(DEVA, SINHALA_AS_DEVANAGARI)
    monkeypatch.setattr(router, "ctc_logits", lambda fields, file: None)
    j, _ = ask(base, extra=[("allowed_scripts", "SINHALA,LATIN")])
    assert j["text"] == DEVA


# ---- English over speech that is not English -----------------------------------------------------------------------
def cohere_reply(text, confidence):
    toks = [{"text": " " + w, "confidence": confidence, "t0": i * 300, "t1": (i + 1) * 300} for i, w in enumerate(text.split())]
    return {"backend": "cohere", "duration": 2.4, "text": text,
            "segments": [{"t0": 0, "t1": 2400, "text": text, "tokens": toks}]}


ROMAN = "Boruwatulin mulu lowoma."
GUESS = "I'm going to tell you, I'm going to go to the woman."


@pytest.fixture
def romanized(stack, monkeypatch):
    """omniasr wrote Sinhala in Latin letters; the language ID calls it Indonesian with little confidence."""
    monkeypatch.setattr(router, "ftlid", StubLid([("Boruwa", "id", 0.31), ("going", "en", 0.99)]))
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = omniasr_reply(ROMAN, SINHALA_AS_DEVANAGARI)
    swap.replies["/v1/audio/transcriptions"] = {"text": GUESS}
    return base, swap


def test_cohere_guessing_english_over_other_speech_is_not_taken(romanized):
    base, swap = romanized
    swap.replies["/upstream/cohere/inference"] = cohere_reply(GUESS, 0.56)
    j, headers = ask(base, words=False)
    assert headers["X-Routed-Model"] == "omniasr" and j["text"] == ROMAN


def test_cohere_sure_of_english_is_taken(romanized):
    base, swap = romanized
    swap.replies["/upstream/cohere/inference"] = cohere_reply(GUESS, 0.95)
    j, headers = ask(base, words=False)
    assert headers["X-Routed-Model"] == "cohere" and j["text"] == GUESS


def test_a_reply_with_no_confidences_is_trusted_as_before(romanized):
    base, swap = romanized
    swap.replies["/upstream/cohere/inference"] = {"text": GUESS, "segments": [{"t0": 0, "t1": 2400, "text": GUESS}]}
    assert ask(base, words=False)[1]["X-Routed-Model"] == "cohere"


def test_romanized_speech_is_read_again_in_the_recordings_script(romanized):
    base, swap = romanized
    swap.replies["/upstream/cohere/inference"] = cohere_reply(GUESS, 0.56)
    j, headers = ask(base, extra=[("allowed_scripts", "SINHALA,LATIN")])
    assert j["text"] == SINHALA and headers["X-Routed-Model"] == "omniasr"
    assert all(router.script_of(c) == "SINHALA" for w in j["words"] for c in w["word"])


def test_romanized_speech_stays_as_it_is_without_a_script_to_hold_it_to(romanized):
    base, swap = romanized
    swap.replies["/upstream/cohere/inference"] = cohere_reply(GUESS, 0.56)
    j, _ = ask(base, extra=[("allowed_scripts", "LATIN")])
    assert j["text"] == ROMAN


def test_cohere_guessing_over_silence_is_dropped_but_sure_english_is_kept(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": "", "segments": []}
    swap.replies["/upstream/cohere/inference"] = cohere_reply("Thank you.", 0.42)
    swap.replies["/v1/audio/transcriptions"] = {"text": "Thank you."}
    j, headers = ask(base)
    assert j == {"text": ""} and headers["X-Routed-Model"] == "dropped"
    swap.replies["/upstream/cohere/inference"] = cohere_reply("Thank you very much.", 0.97)
    swap.replies["/v1/audio/transcriptions"] = {"text": "Thank you very much."}
    j, headers = ask(base)
    assert j["text"] == "Thank you very much." and headers["X-Routed-Model"] == "cohere"


def test_mean_confidence_reads_either_name_and_skips_junk():
    raw = json.dumps({"segments": [{"tokens": [{"confidence": 0.5}, {"p": 0.9}, {"text": "x"}, {"confidence": -1}]}]}).encode()
    assert router.mean_confidence(raw) == pytest.approx(0.7)
    assert router.mean_confidence(b"not json") is None and router.mean_confidence(b'{"segments": []}') is None

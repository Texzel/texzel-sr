"""Combining marks (pulli, vowel signs) in a re-read chunk.

Found on the box 2026-11-30: mix_c000 (Tamil sung as "തമിഴ്മണം") came back after the second look as "தமிழமணம" with every pulli and
vowel sign gone. No filter strips marks (script_of and ctc_words keep category M); the model's frames put their mass on the
MALAYALAM sign pieces, and with those banned the Tamil sign pieces (only 0 or a little less in the frames) lose to blank. The
signs of a script that only resembles an allowed one are therefore allowed in the constrained path and written as the
allowed script's sign at the same place in the Brahmic block (virama U+0D4D -> U+0BCD, u sign U+0D41 -> U+0BC1). Letters are
never mapped: that is the lossy transliteration, and it stays out.

Run: pytest"""

import unicodedata

from texzel_sr import router  # noqa: E402

# blank and a special, then Tamil, Malayalam and Sinhala pieces
VOCAB = ["<s>", "<unk>",
         "▁த", "மி", "ழ", "ம", "்", "ு", "ம", "ங",                       # Tamil letters and the virama and u sign
         "▁ത", "മി", "ഴ", "മ", "്", "ു",                                  # Malayalam: the same sounds, the same signs
         "▁සි", "ං", "ා", "ි", "ක",                                        # Sinhala letters and signs (Mn and Mc)
         "▁hello"]
(T_TA, T_MI, T_ZHA, T_MA, T_VIR, T_U, T_MA2, T_NGA,
 M_TA, M_MI, M_ZHA, M_MA, M_VIR, M_U,
 S_SI, S_ANU, S_AA, S_I, S_KA, EN) = range(2, 22)

TAMIL_WORD = "தமிழ்மணம்"


def frames(rows, vocab=VOCAB):
    v = len(vocab)
    data = []
    for row in rows:
        line = [0.0] * v
        for sym, x in row.items():
            line[sym] = x
        data.extend(line)
    return {"n_frames": len(rows), "n_vocab": v, "layout": "frame_major", "normalization": "logits", "vocab": vocab, "data": data}


BLANK = {0: 9}
# Tamil speech the way omniasr hears it: the Malayalam pieces win every frame, the Tamil ones are a close second for the letters
# and nowhere for the signs
TAMIL_AS_MALAYALAM = frames([
    {M_TA: 9, T_TA: 7}, BLANK, {M_MI: 9, T_MI: 7}, BLANK, {M_ZHA: 9, T_ZHA: 7}, BLANK, {M_VIR: 9}, BLANK,
    {M_MA: 9, T_MA: 7}, BLANK, {M_U: 9}, BLANK, {M_MA: 9, T_MA: 7}, BLANK, {M_VIR: 9},
])
TAMIL_TEXT = "த" + "மி" + "ழ" + "்" + "ம" + "ு" + "ம" + "்"   # pulli and u sign included


def joined(ctc, allowed=None):
    return "".join(w["text"] for w in router.ctc_words(ctc, allowed=allowed))


def test_without_the_fix_idea_the_free_path_is_malayalam_with_its_signs():
    assert joined(TAMIL_AS_MALAYALAM) == "ത" + "മി" + "ഴ" + "്" + "മ" + "ു" + "മ" + "്"


def test_the_signs_of_the_wrong_script_are_kept_as_the_signs_of_the_right_one():
    got = joined(TAMIL_AS_MALAYALAM, {"TAMIL", "LATIN"})
    assert got == TAMIL_TEXT                                      # the pulli (U+0BCD) and the u sign (U+0BC1) are there
    assert not any(0x0D00 <= ord(c) <= 0x0D7F for c in got)       # nothing of Malayalam is left


def test_a_letter_of_the_wrong_script_is_never_mapped():
    letter_only = frames([{M_MA: 9}, BLANK, {M_VIR: 9}])
    assert joined(letter_only, {"TAMIL", "LATIN"}) == "்"    # the sign stays, the letter has no Tamil piece that wins


def test_a_script_that_is_enabled_keeps_its_own_pieces():
    got = joined(TAMIL_AS_MALAYALAM, {"MALAYALAM", "LATIN"})
    assert "്" in got and not any(0x0B80 <= ord(c) <= 0x0BFF for c in got)


def test_the_marks_map_only_where_the_allowed_script_has_the_same_sign():
    assert router.mark_map("്", "TAMIL") == "்" and router.mark_map("ു", "TAMIL") == "ு"
    assert router.mark_map("ം", "TAMIL") is None             # the anusvara is a letter sequence in Tamil, not a sign
    assert router.mark_map("ൃ", "TAMIL") is None             # vocalic r has no Tamil sign
    assert router.mark_map("മ", "TAMIL") is None             # a letter


def test_sinhala_vowel_signs_stay_when_sinhala_is_allowed():
    """Sinhala signs are Mc and Mn too: the constrained path must not lose them."""
    sinhala = frames([{S_SI: 9}, BLANK, {S_ANU: 9}, BLANK, {S_AA: 9}, BLANK, {S_I: 9}, BLANK, {S_KA: 9}])
    got = "".join(w["text"] for w in router.ctc_words(sinhala, allowed={"SINHALA", "LATIN"}))
    assert got == "සිංාික"
    assert {unicodedata.category(c) for c in got if not c.isalpha()} <= {"Mn", "Mc"}


def test_real_strings_keep_their_marks_through_the_script_helpers():
    for text in ("கமழும் பலகாரம்", "തമിഴ്മണം കമഴും", "සම්පූර්ණයෙන්ම ලියලා දෙන්න"):
        assert router.script_counts(text) and all(router.script_of(c) for c in text if unicodedata.category(c).startswith("M"))
        assert router.repair(text, []) == text                    # no profile: the text is untouched, marks included

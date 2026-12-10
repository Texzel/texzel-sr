"""Open languages in the router (WP-L1): the noise rule follows the sound tags and not the scripts a chunk mixes, the Malayalam to
Tamil repair follows the owner's profile, and every word and line gets a language label, for any language.

Run: pytest. fastText is a stand-in with a few rules, so no model file is needed."""

import json

import pytest

from texzel_sr import router  # noqa: E402
from test_words import MALAYALAM, SINHALA, TAMIL, ask, stack, tokens  # noqa: E402,F401  (stack is a fixture)

ARABIC = "السلام عليكم ورحمة الله وبركاته"
URDU = "آپ کیسے ہیں میں بالکل ٹھیک ہوں"
TAMIL_WITH_ARABIC = "நாளை நான் السلام عليكم என்று சொல்வேன்"
ENGLISH_WITH_ARABIC = "please say السلام عليكم to him tomorrow"
SEGMENT = lambda text: {"text": text, "segments": [{"t0": 0, "t1": 6000, "text": text}]}  # noqa: E731


class StubLid:
    """fastText's predict, answering by the first rule whose letters appear in the text: [(substring, language, p)]."""

    def __init__(self, rules):
        self.rules = rules
        self.f = self

    def predict(self, text, k, threshold, mode):
        for part, lang, p in self.rules:
            if part in text:
                return [(p, "__label__" + lang)]
        return [(0.3, "__label__en")]


@pytest.fixture
def lid(monkeypatch):
    monkeypatch.setattr(router, "ftlid", StubLid([("آپ", "ur", 0.96), ("السلام", "ar", 0.97), ("please", "en", 0.99)]))


def langs(j):
    return [(w["word"], w["lang"], w["lang_unsure"]) for w in j["words"]]


# ---- the noise rule: sound tags, not scripts ----
@pytest.mark.parametrize("text", [ARABIC, URDU, TAMIL_WITH_ARABIC, ENGLISH_WITH_ARABIC, TAMIL + " " + SINHALA])
def test_mixed_scripts_are_never_noise_by_themselves(text):
    assert router.noise(text) is False
    assert router.noise(text, {"speech": 0.9, "music": 0.1}) is False


def test_music_in_the_audio_is_noise_whatever_the_text():
    assert router.noise(ARABIC, {"speech": 0.1, "music": 0.8}) is True
    assert router.noise("la la la", {"speech": 0.2, "traffic": 0.7}) is True
    assert router.noise(TAMIL, {"music": 0.7, "speech": 0.55}) is False   # music behind speech is still speech
    assert router.noise(TAMIL, {"tv": 0.9}) is False                      # a loudspeaker is speech, Texzel marks it as background
    assert router.noise("", {"music": 0.9}) is False


def test_a_tagged_music_chunk_is_dropped_and_a_mixed_language_chunk_is_kept(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(TAMIL_WITH_ARABIC)
    j, headers = ask(base, extra=[("sound_tags", json.dumps({"speech": 0.1, "music": 0.9}))])
    assert j == {"text": ""} and headers["X-Routed-Model"] == "dropped"
    j, headers = ask(base, extra=[("sound_tags", json.dumps({"speech": 0.9, "music": 0.1}))])
    assert j["text"] == TAMIL_WITH_ARABIC and headers["X-Routed-Model"] == "omniasr"
    j, _ = ask(base)   # no tags at all
    assert j["text"] == TAMIL_WITH_ARABIC


# ---- PREFER_SCRIPTS from the profile ----
def test_the_repair_runs_only_when_the_profile_says_tamil(stack):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(MALAYALAM)
    assert ask(base)[0]["text"] == MALAYALAM                                              # no profile, no repair
    assert ask(base, extra=[("prefer_scripts", "SINHALA")])[0]["text"] == MALAYALAM       # a profile without Tamil
    assert ask(base, extra=[("prefer_scripts", "SINHALA,TAMIL")])[0]["text"] == TAMIL     # Tamil among others


def test_the_environment_default_is_empty():
    assert router.PREFER_SCRIPTS == [] or router.os.environ.get("PREFER_SCRIPTS")
    assert router.prefer_from([("prefer_scripts", "tamil, sinhala")]) == ["TAMIL", "SINHALA"]
    assert router.prefer_from([("prefer_scripts", "")]) == []


# ---- language labels ----
def test_arabic_alone(stack, lid):
    """Pure Arabic is read again by cohere (Cohere Transcribe 2, AR_ROUTE), told the language is Arabic."""
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(ARABIC)
    swap.replies["/upstream/cohere/inference"] = {"backend": "cohere", "duration": 2.0, "text": ARABIC,
                                                  "segments": [{"t0": 0, "t1": 2000, "text": ARABIC, "tokens": tokens(ARABIC.split(), step=400)}]}
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "cohere" and headers["X-Detected-Language"] == "ar"
    (body,) = [b for p, b in swap.seen if p == "/upstream/cohere/inference"]
    assert b'name="language"\r\n\r\nar' in body and b'name="language"\r\n\r\nen' not in body
    assert [w["word"] for w in j["words"]] == ARABIC.split()   # words with times, as English gets them
    assert j["language"] == "ar" and j["language_unsure"] is False
    assert {l for _, l, _ in langs(j)} == {"ar"} and not any(u for *_, u in langs(j))


def test_arabic_stays_on_omniasr_with_the_route_off(stack, lid, monkeypatch):
    monkeypatch.setattr(router, "AR_ROUTE", False)
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(ARABIC)
    j, headers = ask(base)
    assert headers["X-Routed-Model"] == "omniasr" and j["text"] == ARABIC and j["language"] == "ar"


@pytest.mark.parametrize("text", [URDU, TAMIL_WITH_ARABIC, "السلام عليكم"])   # another language in the script, a mixed chunk, 2 words
def test_what_is_not_surely_arabic_stays_on_omniasr(stack, lid, text):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(text)
    assert ask(base)[1]["X-Routed-Model"] == "omniasr"
    assert router.is_arabic(text) is False


def test_arabic_stays_on_omniasr_when_the_recording_leaves_arabic_out(stack, lid):
    """languages=en,ta,si (allowed_scripts without ARABIC): no Arabic read by cohere; with ARABIC allowed it goes."""
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(ARABIC)
    _, headers = ask(base, extra=[("allowed_scripts", "LATIN,SINHALA,TAMIL")])
    assert headers["X-Routed-Model"] == "omniasr"
    assert not [b for p, b in swap.seen if p == "/upstream/cohere/inference"]
    swap.replies["/upstream/cohere/inference"] = {"backend": "cohere", "duration": 2.0, "text": ARABIC,
                                                  "segments": [{"t0": 0, "t1": 2000, "text": ARABIC, "tokens": tokens(ARABIC.split(), step=400)}]}
    assert ask(base, extra=[("allowed_scripts", "ARABIC,LATIN")])[1]["X-Routed-Model"] == "cohere"


def test_an_unsure_text_model_keeps_arabic_on_omniasr(stack, monkeypatch):
    monkeypatch.setattr(router, "ftlid", StubLid([("السلام", "ar", 0.5)]))
    assert router.is_arabic(ARABIC) is False
    monkeypatch.setattr(router, "ftlid", None)
    assert router.is_arabic(ARABIC) is False


def test_urdu_is_told_from_arabic_by_the_text_model(stack, lid):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(URDU)
    j, _ = ask(base)
    assert j["language"] == "ur" and j["language_unsure"] is False
    assert {l for _, l, _ in langs(j)} == {"ur"}


def test_an_unsure_text_model_marks_the_label(stack, monkeypatch):
    monkeypatch.setattr(router, "ftlid", StubLid([("آپ", "ur", 0.30)]))
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(URDU)
    j, _ = ask(base)
    assert j["language"] == "ar" and j["language_unsure"] is True   # the script's default, marked
    monkeypatch.setattr(router, "ftlid", StubLid([("آپ", "he", 0.99)]))   # a label that cannot be written in this script
    assert ask(base)[0]["language_unsure"] is True


def test_without_a_text_model_a_shared_script_is_marked(stack, monkeypatch):
    monkeypatch.setattr(router, "ftlid", None)
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(ARABIC)
    j, _ = ask(base)
    assert j["language"] == "ar" and j["language_unsure"] is True


def test_tamil_with_arabic_words_labels_each_run(stack, lid):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(TAMIL_WITH_ARABIC)
    j, _ = ask(base, extra=[("prefer_scripts", "TAMIL")])
    assert [(w, l) for w, l, _ in langs(j)] == [("நாளை", "ta"), ("நான்", "ta"), ("السلام", "ar"), ("عليكم", "ar"), ("என்று", "ta"), ("சொல்வேன்", "ta")]
    assert j["language"] == "ta" and j["language_unsure"] is False   # Tamil spells most of the line
    assert [w for w, *_ in langs(j)] == TAMIL_WITH_ARABIC.split()


def test_english_with_arabic_words_labels_each_run(stack, lid):
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = SEGMENT(ENGLISH_WITH_ARABIC)
    swap.replies["/v1/audio/transcriptions"] = SEGMENT(ENGLISH_WITH_ARABIC)
    j, _ = ask(base)
    got = {w: l for w, l, _ in langs(j)}
    assert got["please"] == "en" and got["السلام"] == "ar" and got["him"] == "en"


def test_a_number_takes_the_language_of_the_word_before_it(stack, lid):
    words = [{"word": "நான்"}, {"word": "24"}, {"word": "السلام"}, {"word": "عليكم"}, {"word": "5"}]
    line, _ = router.label_words(words)
    assert [w["lang"] for w in words] == ["ta", "ta", "ar", "ar", "ar"] and line in ("ar", "ta")


def test_other_scripts_need_no_model():
    for text, lang in [("สวัสดีครับ", "th"), ("שלום עולם", "he"), ("γειά σου κόσμε", "el"), ("안녕하세요 여러분", "ko"), ("ආයුබෝවන් මිත්‍රවරුනි", "si"),
                       ("こんにちは 世界", "ja"), ("ሰላም ልዑል", "am")]:
        words = [{"word": w} for w in text.split()]
        line, unsure = router.label_words(words)
        assert line == lang and not unsure, text


def test_kana_makes_kanji_japanese():
    words = [{"word": "世界"}, {"word": "です"}]
    assert router.label_words(words)[0] == "ja"
    alone = [{"word": "世界"}, {"word": "你好"}]
    assert router.label_words(alone) == ("zh", True)   # Han alone could be either: the default, marked


def test_a_reply_without_words_still_gets_a_line_language(stack, lid, monkeypatch):
    monkeypatch.setattr(router, "AR_ROUTE", False)   # an omniasr reply; pure Arabic would go to cohere (test_arabic_alone)
    base, swap = stack
    swap.replies["/upstream/omniasr/inference"] = {"text": ARABIC, "segments": []}
    j, _ = ask(base)
    assert j["words"] == [] and j["language"] == "ar"

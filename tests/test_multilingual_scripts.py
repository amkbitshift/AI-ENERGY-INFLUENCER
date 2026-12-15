import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.ai.multilingual import (
    LANGUAGE_TARGETS,
    build_translation_prompt,
    check_duration_parity,
    prepare_english_script,
    sanitize_multilingual_script,
    translate_script,
    validate_multilingual_script,
)
from app.ai.script_generator import (
    TARGET_MAX_WORDS,
    TARGET_MIN_WORDS,
    build_english_prompt,
    count_words,
    estimate_speaking_seconds,
    extract_script_sections,
    generate_script,
    validate_english_script,
)


SAMPLE_ARTICLE = {
    "title": "In-state refineries supply most of the transportation fuels consumed in Alaska",
    "summary": (
        "Alaska's transportation fuel market is heavily influenced by its vast geography, "
        "subarctic climate, and rugged terrain. Jet fuel demand is particularly strong in Alaska "
        "because air travel is necessary to connect remote communities. Distillate fuel demand, "
        "which includes diesel fuel demand, in Alaska is boosted by oil production and resource "
        "extraction, as well as marine transport."
    ),
    "source": "EIA Today in Energy",
    "link": "https://www.eia.gov/todayinenergy/detail.php?id=68605",
}


def _make_word_text(word: str, count: int) -> str:
    # Build complete sentences of exact word count
    words = [word] * count
    return " ".join(words) + "."


class TestEnglishScriptGeneration(unittest.TestCase):
    def test_english_prompt_includes_word_budget_and_structure(self):
        prompt = build_english_prompt(SAMPLE_ARTICLE)
        self.assertIn(f"{TARGET_MIN_WORDS}", prompt)
        self.assertIn(f"{TARGET_MAX_WORDS}", prompt)
        self.assertIn("55 to 65 seconds", prompt)
        self.assertIn("Opening hook", prompt)
        self.assertIn("Real-world relevance", prompt)
        self.assertIn(SAMPLE_ARTICLE["link"], prompt)

    def test_validate_english_script_accepts_concise_and_rejects_bloated(self):
        body = _make_word_text("energy", 118)
        good_script = (
            "TITLE:\nHow Alaska Fuels Remote Communities\n\n"
            f"SCRIPT:\n{body}\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        ok = validate_english_script(good_script, expected_link=SAMPLE_ARTICLE["link"])
        self.assertTrue(ok.is_valid, ok.issues)
        self.assertEqual(ok.spoken_word_count, 118)
        self.assertGreaterEqual(ok.estimated_seconds, 50.0)
        self.assertLessEqual(ok.estimated_seconds, 68.0)

        bloated_script = good_script + "\nKEY FACTS:\n- Extra bullet point.\n*(Visual: map)*\n"
        bad = validate_english_script(bloated_script, expected_link=SAMPLE_ARTICLE["link"])
        self.assertFalse(bad.is_valid)
        self.assertGreaterEqual(len(bad.issues), 2)

    def test_generate_script_retries_when_first_draft_too_long(self):
        too_long = (
            "TITLE:\nAlaska Energy\n\n"
            f"SCRIPT:\n{_make_word_text('fuel', 190)}\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        just_right = (
            "TITLE:\nAlaska Energy\n\n"
            f"SCRIPT:\n{_make_word_text('fuel', 120)}\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text=too_long),
            SimpleNamespace(text=just_right),
        ]

        result = generate_script(SAMPLE_ARTICLE, client=mock_client)
        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        _, body, _ = extract_script_sections(result)
        self.assertEqual(count_words(body), 120)


class TestMultilingualGenerationAndValidation(unittest.TestCase):
    def test_translation_prompts_specify_concise_targets_for_hindi_and_malayalam(self):
        en_script = (
            "TITLE:\nAlaska Fuel\n\n"
            f"SCRIPT:\n{_make_word_text('energy', 120)}\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        hi_prompt = build_translation_prompt(en_script, "Hindi")
        ml_prompt = build_translation_prompt(en_script, "Malayalam")

        self.assertIn("105 and 120 Hindi words", hi_prompt)
        self.assertIn("75 and 95 Malayalam words", ml_prompt)
        self.assertIn("55 to 65 seconds", hi_prompt)
        self.assertIn("NEVER truncating sentences", ml_prompt)

    def test_prepare_english_script_condenses_oversized_input_via_client(self):
        oversized = (
            "TITLE:\nAlaska Energy\n\n"
            "SCRIPT:\n*(Visual: map)*\n**Presenter:**\n"
            f"{_make_word_text('energy', 180)}\n\n"
            "KEY FACTS:\n- Fact one.\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        condensed = (
            "TITLE:\nAlaska Energy\n\n"
            f"SCRIPT:\n{_make_word_text('energy', 120)}\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text=condensed)

        result = prepare_english_script(oversized, client=mock_client)
        self.assertTrue(validate_multilingual_script(result, "english", SAMPLE_ARTICLE["link"]).is_valid)

    def test_translate_script_retries_on_preamble_or_word_count_overflow(self):
        en_script = (
            "TITLE:\nAlaska Fuel\n\n"
            f"SCRIPT:\n{_make_word_text('energy', 120)}\n\n"
            f"SOURCE:\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        bad_hindi = (
            "यहाँ आपका अनुवाद है:\n"
            "शीर्षक (TITLE):\nअलास्का ऊर्जा\n\n"
            f"SCRIPT:\n{_make_word_text('ऊर्जा', 210)}\n\n"
            f"स्रोत (SOURCE):\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        good_hindi = (
            "शीर्षक (TITLE):\nअलास्का ऊर्जा\n\n"
            f"SCRIPT:\n{_make_word_text('ऊर्जा', 112)}\n\n"
            f"स्रोत (SOURCE):\nEIA Today in Energy ({SAMPLE_ARTICLE['link']})\n"
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(text=bad_hindi),
            SimpleNamespace(text=good_hindi),
        ]

        buf = io.StringIO()
        with redirect_stdout(buf):
            translated = translate_script(mock_client, en_script, "Hindi")

        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        check = validate_multilingual_script(translated, "hindi", SAMPLE_ARTICLE["link"])
        self.assertTrue(check.is_valid, check.issues)

        accented = good_hindi.replace("ऊर्जा", "Administración", 1)
        accent_check = validate_multilingual_script(accented, "hindi", SAMPLE_ARTICLE["link"])
        self.assertFalse(accent_check.is_valid)

    def test_equal_duration_parity_across_three_languages(self):
        en = sanitize_multilingual_script(
            f"TITLE:\nAlaska Fuel\n\nSCRIPT:\n{_make_word_text('fuel', 120)}\n\n"
            f"SOURCE:\nEIA ({SAMPLE_ARTICLE['link']})\n",
            "english",
        )
        hi = sanitize_multilingual_script(
            f"शीर्षक (TITLE):\nअलास्का\n\nSCRIPT:\n{_make_word_text('ईंधन', 110)}\n\n"
            f"स्रोत (SOURCE):\nEIA ({SAMPLE_ARTICLE['link']})\n",
            "hindi",
        )
        ml = sanitize_multilingual_script(
            f"ശീർഷകം:\nഅലാസ്ക\n\nSCRIPT:\n{_make_word_text('ഇന്ധനം', 82)}\n\n"
            f"സ്രോതസ്സ്:\nEIA ({SAMPLE_ARTICLE['link']})\n",
            "malayalam",
        )

        durations = {
            code: estimate_speaking_seconds(txt, LANGUAGE_TARGETS[code].words_per_second)
            for code, txt in (("english", en), ("hindi", hi), ("malayalam", ml))
        }
        parity_ok, spread = check_duration_parity(durations)
        self.assertTrue(parity_ok, f"Duration spread too wide: {durations} ({spread}s)")
        for code, sec in durations.items():
            self.assertGreaterEqual(sec, 50.0, code)
            self.assertLessEqual(sec, 68.0, code)


if __name__ == "__main__":
    unittest.main()

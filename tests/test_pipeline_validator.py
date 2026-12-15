import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.video.pipeline_validator import validate_all_languages
from app.video.voice_generator import LANGUAGES, clean_script


class TestVoiceAndPipelineValidator(unittest.TestCase):
    def test_malayalam_voice_name_is_valid_sobhana(self):
        self.assertEqual(LANGUAGES["malayalam"], "ml-IN-SobhanaNeural")

    def test_clean_script_removes_structural_headers_and_urls(self):
        raw = (
            "TITLE:\nHow Alaska Fuels Remote Communities\n\n"
            "SCRIPT:\nShort spoken narration.\n\n"
            "SOURCE:\nEIA Today in Energy (https://www.eia.gov/todayinenergy/detail.php?id=68605)\n"
        )
        cleaned = clean_script(raw)
        self.assertNotIn("TITLE:", cleaned)
        self.assertNotIn("SCRIPT:", cleaned)
        self.assertNotIn("SOURCE:", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("How Alaska Fuels Remote Communities", cleaned)
        self.assertIn("EIA Today in Energy", cleaned)

    def test_pipeline_validator_reports_duration_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            voices = root / "voices"
            reels = root / "reels"
            scripts.mkdir()
            voices.mkdir()
            reels.mkdir()

            for lang, suffix in (("english", "TITLE:"), ("hindi", "शीर्षक (TITLE):"), ("malayalam", "ശീർഷകം:")):
                (scripts / f"{lang}_script.txt").write_text(
                    f"{suffix}\nTitle\n\nSCRIPT:\n" + ("word " * 115) + "\n\nSOURCE:\nEIA\n",
                    encoding="utf-8",
                )
                (voices / f"{lang}_voice.mp3").write_bytes(b"mp3")
                (reels / f"{lang}_presenter_reel.mp4").write_bytes(b"mp4")

            # Simulate matching 60s vs mismatched 145s
            def fake_probe(path: Path, _ffprobe: str):
                if "hindi" in path.name:
                    return 145.0, None
                return 60.0, None

            with patch("app.video.pipeline_validator.ensure_ffmpeg_available", return_value=("ffmpeg", "ffprobe")):
                with patch("app.video.pipeline_validator.probe_audio_duration", side_effect=fake_probe):
                    reports, ok = validate_all_languages(
                        script_dir=scripts,
                        voiceover_dir=voices,
                        reels_dir=reels,
                    )

            self.assertFalse(ok)
            by_lang = {r.language: r for r in reports}
            self.assertTrue(by_lang["english"].passed)
            self.assertFalse(by_lang["hindi"].passed)
            self.assertTrue(by_lang["malayalam"].passed)


if __name__ == "__main__":
    unittest.main()

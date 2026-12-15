import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.video.video_generator import (
    DEFAULT_SCRIPT_DIR,
    MissingInputError,
    build_caption_timeline,
    build_ffmpeg_command,
    generate_ass_subtitles,
    parse_script_file,
    probe_audio_duration,
    render_language_reel,
    split_into_caption_chunks,
)


class TestScriptParsing(unittest.TestCase):
    def test_parse_existing_multilingual_scripts(self):
        for lang in ("english", "hindi", "malayalam"):
            script_path = DEFAULT_SCRIPT_DIR / f"{lang}_script.txt"
            parsed = parse_script_file(script_path)

            self.assertTrue(parsed.title, f"{lang} title should not be empty")
            self.assertGreaterEqual(len(parsed.paragraphs), 1, f"{lang} should have spoken text")
            chunks = split_into_caption_chunks(parsed.paragraphs)
            self.assertGreaterEqual(len(chunks), 3, f"{lang} should produce multiple caption cards")
            self.assertIn("EIA Today in Energy", parsed.source)
            self.assertIn("https://www.eia.gov/todayinenergy/detail.php?id=68605", parsed.source)

            joined = " ".join(parsed.paragraphs)
            self.assertNotIn("Visual:", joined)
            self.assertNotIn("KEY FACTS:", joined)
            self.assertNotIn("विजुअल:", joined)
            self.assertNotIn("ദൃശ്യം:", joined)

    def test_missing_or_empty_script_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(MissingInputError):
                parse_script_file(tmp_dir / "does_not_exist.txt")

            empty_file = tmp_dir / "empty.txt"
            empty_file.write_text("   \n", encoding="utf-8")
            with self.assertRaises(MissingInputError):
                parse_script_file(empty_file)


class TestCaptionAndSubtitleGeneration(unittest.TestCase):
    def test_caption_chunking_and_timeline_coverage(self):
        paragraphs = [
            "First short sentence. Second sentence is a bit longer to test wrapping properly.",
            "Final closing call to action!",
        ]
        chunks = split_into_caption_chunks(paragraphs, max_chars_per_line=34, max_lines=3)
        self.assertGreaterEqual(len(chunks), 2)

        abbr_chunks = split_into_caption_chunks(
            ["According to the U.S. Energy Information Administration, Alaska is unique."],
            max_chars_per_line=40,
            max_lines=3,
        )
        self.assertEqual(len(abbr_chunks), 1)

        timeline = build_caption_timeline(chunks, total_duration=30.0)
        self.assertEqual(len(timeline), len(chunks))
        self.assertAlmostEqual(timeline[0].start, 0.0)
        self.assertAlmostEqual(timeline[-1].end, 30.0)
        for seg in timeline:
            self.assertLess(seg.start, seg.end)

    def test_generate_ass_subtitles_contains_required_elements(self):
        parsed = parse_script_file(DEFAULT_SCRIPT_DIR / "english_script.txt")
        chunks = split_into_caption_chunks(parsed.paragraphs)
        timeline = build_caption_timeline(chunks, total_duration=25.0)

        with tempfile.TemporaryDirectory() as tmp:
            ass_path = Path(tmp) / "captions.ass"
            generate_ass_subtitles(
                parsed=parsed,
                timeline=timeline,
                language_label="ENGLISH",
                total_duration=25.0,
                ass_path=ass_path,
            )
            content = ass_path.read_text(encoding="utf-8-sig")
            self.assertIn("PlayResX: 1080", content)
            self.assertIn("PlayResY: 1920", content)
            self.assertIn("AI ENERGY BRIEF  |  ENGLISH", content)
            self.assertIn("Source: EIA Today in Energy", content)
            self.assertIn("Dialogue: 2,", content)


class TestAudioAndErrorHandling(unittest.TestCase):
    def test_probe_missing_and_empty_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            duration, reason = probe_audio_duration(tmp_dir / "missing.mp3", "ffprobe")
            self.assertIsNone(duration)
            self.assertIn("does not exist", reason)

            zero_file = tmp_dir / "zero.mp3"
            zero_file.write_bytes(b"")
            duration, reason = probe_audio_duration(zero_file, "ffprobe")
            self.assertIsNone(duration)
            self.assertIn("empty", reason)

    def test_render_handles_missing_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with patch("app.video.video_generator.shutil.which", return_value=None):
                result = render_language_reel("english", output_dir=tmp_dir)
            self.assertFalse(result.success)
            self.assertIn("not found on PATH", result.message)

    def test_render_handles_missing_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            result = render_language_reel(
                "english",
                script_dir=tmp_dir / "no_scripts",
                voiceover_dir=tmp_dir / "no_audio",
                output_dir=tmp_dir / "reels",
            )
            self.assertFalse(result.success)
            self.assertIn("Script file not found", result.message)

    def test_render_handles_ffmpeg_failure_and_silent_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script_dir = tmp_dir / "scripts"
            script_dir.mkdir()
            (script_dir / "english_script.txt").write_text(
                "TITLE:\nTest Title\n\nSCRIPT:\nHello energy world.\n\nSOURCE:\nEIA\n",
                encoding="utf-8",
            )

            failed_proc = MagicMock(returncode=1, stderr="simulated ffmpeg error", stdout="")
            with patch("app.video.video_generator.shutil.which", side_effect=lambda x: x):
                with patch("app.video.video_generator.subprocess.run", return_value=failed_proc):
                    result = render_language_reel(
                        "english",
                        script_dir=script_dir,
                        voiceover_dir=tmp_dir / "missing_voices",
                        output_dir=tmp_dir / "reels",
                    )

            self.assertFalse(result.success)
            self.assertFalse(result.used_voiceover)
            self.assertIn("FFmpeg exited with code 1", result.message)
            self.assertIn("simulated ffmpeg error", result.message)

    def test_build_ffmpeg_command_uses_anullsrc_when_no_audio(self):
        cmd = build_ffmpeg_command(
            ffmpeg_bin="ffmpeg",
            ass_path=Path("captions.ass"),
            output_path=Path("out.mp4"),
            duration=20.0,
            audio_path=None,
        )
        self.assertIn("anullsrc=channel_layout=stereo:sample_rate=44100", cmd)
        self.assertIn("1080:1920", " ".join(cmd))


if __name__ == "__main__":
    unittest.main()

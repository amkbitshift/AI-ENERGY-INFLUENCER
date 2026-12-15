import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from app.video.presenter import (
    DEFAULT_PRESENTER_IMAGE,
    PresenterAssetError,
    PresenterConfig,
    build_presenter_ffmpeg_command,
    build_presenter_filter_complex,
    generate_presenter_ass_subtitles,
    prepare_presenter_card,
    render_presenter_reel,
    validate_presenter_image,
)
from app.video.video_generator import (
    DEFAULT_SCRIPT_DIR,
    build_caption_timeline,
    parse_script_file,
    split_into_caption_chunks,
)


class TestPresenterAssetsAndLayout(unittest.TestCase):
    def test_default_presenter_image_exists_and_is_valid(self):
        width, height = validate_presenter_image(DEFAULT_PRESENTER_IMAGE)
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)

    def test_missing_or_corrupt_presenter_image_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(PresenterAssetError):
                validate_presenter_image(tmp_dir / "missing.png")

            empty_png = tmp_dir / "empty.png"
            empty_png.write_bytes(b"")
            with self.assertRaises(PresenterAssetError):
                validate_presenter_image(empty_png)

            bad_png = tmp_dir / "bad.png"
            bad_png.write_text("not an image", encoding="utf-8")
            with self.assertRaises(PresenterAssetError):
                validate_presenter_image(bad_png)

    def test_prepare_presenter_card_produces_expected_rgba_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_card = Path(tmp) / "card.png"
            prepare_presenter_card(
                image_path=DEFAULT_PRESENTER_IMAGE,
                output_path=out_card,
                width=436,
                height=460,
                corner_radius=24,
            )
            self.assertTrue(out_card.exists())
            with Image.open(out_card) as img:
                self.assertEqual(img.size, (436, 460))
                self.assertEqual(img.mode, "RGBA")
                # Rounded corners should be transparent at pixel (0, 0)
                self.assertEqual(img.getpixel((0, 0))[3], 0)

    def test_generate_presenter_ass_and_filter_complex(self):
        parsed = parse_script_file(DEFAULT_SCRIPT_DIR / "english_script.txt")
        chunks = split_into_caption_chunks(parsed.paragraphs)
        timeline = build_caption_timeline(chunks, total_duration=30.0)

        with tempfile.TemporaryDirectory() as tmp:
            ass_path = Path(tmp) / "presenter.ass"
            generate_presenter_ass_subtitles(
                parsed=parsed,
                timeline=timeline,
                language_label="ENGLISH",
                total_duration=30.0,
                ass_path=ass_path,
                anchor_label="AI PRESENTER",
            )
            ass_text = ass_path.read_text(encoding="utf-8-sig")
            self.assertIn("AI PRESENTER", ass_text)
            self.assertIn("Source: EIA Today in Energy", ass_text)
            self.assertIn(r"\pos(540,1245)", ass_text)

            fc, audio_map = build_presenter_filter_complex(
                ass_path=ass_path,
                enable_motion=True,
                enable_waveform=True,
            )
            self.assertIn("showwaves=", fc)
            self.assertIn("sin(2*PI*t/4.0)", fc)
            self.assertEqual(audio_map, "[a_out]")

    def test_build_presenter_ffmpeg_command_uses_looped_avatar_and_silent_fallback(self):
        cmd = build_presenter_ffmpeg_command(
            ffmpeg_bin="ffmpeg",
            ass_path=Path("p.ass"),
            presenter_card_path=Path("card.png"),
            output_path=Path("out.mp4"),
            duration=20.0,
            audio_path=None,
            config=PresenterConfig(),
        )
        self.assertIn("anullsrc=channel_layout=stereo:sample_rate=44100", cmd)
        self.assertIn("-loop", cmd)
        self.assertIn("-filter_complex", cmd)


class TestPresenterErrorHandling(unittest.TestCase):
    def test_render_presenter_handles_missing_avatar_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PresenterConfig(image_path=Path(tmp) / "missing_avatar.png")
            result = render_presenter_reel(
                language="english",
                presenter_config=cfg,
                output_dir=Path(tmp) / "reels",
            )
            self.assertFalse(result.success)
            self.assertIn("Presenter image not found", result.message)

    def test_render_presenter_handles_ffmpeg_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script_dir = tmp_dir / "scripts"
            script_dir.mkdir()
            (script_dir / "english_script.txt").write_text(
                "TITLE:\nTest Title\n\nSCRIPT:\nHello energy world.\n\nSOURCE:\nEIA\n",
                encoding="utf-8",
            )
            failed_proc = MagicMock(returncode=1, stderr="simulated presenter ffmpeg error", stdout="")
            with patch("app.video.presenter.shutil.which", side_effect=lambda x: x):
                with patch("app.video.presenter.subprocess.run", return_value=failed_proc):
                    result = render_presenter_reel(
                        language="english",
                        presenter_config=PresenterConfig(),
                        script_dir=script_dir,
                        voiceover_dir=tmp_dir / "missing_voices",
                        output_dir=tmp_dir / "reels",
                    )
            self.assertFalse(result.success)
            self.assertIn("FFmpeg exited with code 1", result.message)
            self.assertIn("simulated presenter ffmpeg error", result.message)


if __name__ == "__main__":
    unittest.main()

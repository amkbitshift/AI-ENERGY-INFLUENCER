"""Reusable AI presenter overlay module for 9:16 vertical energy-news Reels.

Loads a single reusable presenter portrait from ``assets/avatar/presenter.png``,
frames it into a clean studio card with rounded corners, and composites it into
the 1080x1920 Reel layout with subtle breathing motion and an audio-reactive
broadcast waveform indicator using FFmpeg (no paid APIs).

Limitation note:
    True neural lip-sync (such as Wav2Lip or SadTalker) requires PyTorch,
    facial landmark models, and heavyweight pretrained weights that are not
    installed in this lightweight local environment. Instead, this module
    provides a consistent studio presenter overlay with subtle floating motion
    and a real-time audio-reactive voice waveform bar.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Sequence

from PIL import Image, ImageDraw, ImageOps

from app.video.video_generator import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SCRIPT_DIR,
    DEFAULT_VOICEOVER_DIR,
    FONT_NAME,
    LANGUAGE_CONFIGS,
    PROJECT_ROOT,
    THEME_GRADIENT,
    THEME_GRID,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    ParsedScript,
    RenderResult,
    VideoGenerationError,
    build_caption_timeline,
    ensure_ffmpeg_available,
    escape_ass_text,
    estimate_reading_duration,
    format_ass_timestamp,
    parse_script_file,
    probe_audio_duration,
    split_into_caption_chunks,
)

logger = logging.getLogger(__name__)

DEFAULT_PRESENTER_IMAGE = PROJECT_ROOT / "assets" / "avatar" / "presenter.png"

# Coordinates for the 1080x1920 AI-energy-news presenter layout
PRESENTER_CARD_X = 310
PRESENTER_CARD_Y = 405
PRESENTER_CARD_W = 460
PRESENTER_CARD_H = 510

PRESENTER_PORTRAIT_W = 436
PRESENTER_PORTRAIT_H = 460
PRESENTER_PORTRAIT_X = PRESENTER_CARD_X + (PRESENTER_CARD_W - PRESENTER_PORTRAIT_W) // 2
PRESENTER_PORTRAIT_BASE_Y = PRESENTER_CARD_Y + 12

STUDIO_BAR_Y = PRESENTER_CARD_Y + PRESENTER_CARD_H - 65
STUDIO_BAR_H = 63

CAPTION_CENTER_X = VIDEO_WIDTH // 2
CAPTION_CENTER_Y = 1245


class PresenterAssetError(VideoGenerationError):
    """Raised when the presenter image asset is missing or unreadable."""


@dataclass(frozen=True)
class PresenterConfig:
    """Configuration for framing and animating the reusable AI presenter."""

    image_path: Path = DEFAULT_PRESENTER_IMAGE
    anchor_label: str = "AI PRESENTER"
    portrait_width: int = PRESENTER_PORTRAIT_W
    portrait_height: int = PRESENTER_PORTRAIT_H
    corner_radius: int = 24
    enable_motion: bool = True
    enable_waveform: bool = True


def validate_presenter_image(image_path: Path = DEFAULT_PRESENTER_IMAGE) -> tuple[int, int]:
    """Validate that ``image_path`` exists and is a readable image; return ``(w, h)``."""
    if not image_path.exists():
        raise PresenterAssetError(
            f"Presenter image not found: {image_path}. "
            "Place a reusable PNG portrait at assets/avatar/presenter.png."
        )
    if image_path.stat().st_size == 0:
        raise PresenterAssetError(f"Presenter image is empty (0 bytes): {image_path}")

    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            return img.size
    except Exception as exc:
        raise PresenterAssetError(f"Presenter image is unreadable ({exc}): {image_path}") from exc


def prepare_presenter_card(
    image_path: Path,
    output_path: Path,
    width: int = PRESENTER_PORTRAIT_W,
    height: int = PRESENTER_PORTRAIT_H,
    corner_radius: int = 24,
) -> Path:
    """Resize, head-bias crop, and apply rounded studio corners to the presenter PNG."""
    validate_presenter_image(image_path)

    with Image.open(image_path) as raw_img:
        rgba = raw_img.convert("RGBA")
        # Bias vertical centering slightly upward (0.22) so head/hair are never cropped
        fitted = ImageOps.fit(
            rgba,
            (width, height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.22),
        )

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=corner_radius, fill=255)

    alpha = fitted.getchannel("A")
    combined_alpha = Image.composite(alpha, Image.new("L", (width, height), 0), mask)
    fitted.putalpha(combined_alpha)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fitted.save(output_path, format="PNG")
    return output_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    posix = path.resolve().as_posix()
    return posix.replace(":", r"\:").replace("'", r"\'")


def generate_presenter_ass_subtitles(
    parsed: ParsedScript,
    timeline: Sequence,
    language_label: str,
    total_duration: float,
    ass_path: Path,
    anchor_label: str = "AI PRESENTER",
) -> Path:
    """Write ASS subtitles positioned for the AI-energy-news presenter layout."""
    end_ts = format_ass_timestamp(total_duration)
    duration_ms = max(100, int(round(total_duration * 1000)))

    title_wrapped = textwrap.fill(parsed.title, width=32)
    source_text = f"Source: {parsed.source}" if parsed.source else ""
    source_wrapped = textwrap.fill(source_text, width=56) if source_text else ""

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {VIDEO_WIDTH}",
        f"PlayResY: {VIDEO_HEIGHT}",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Header,{FONT_NAME},28,&H00A3E500,&H000000FF,&H00101010,"
            "&H00000000,1,0,0,0,100,100,2,0,1,0,0,8,60,60,64,1"
        ),
        (
            f"Style: Title,{FONT_NAME},42,&H00FFFFFF,&H000000FF,&H0008121B,"
            "&H80000000,1,0,0,0,100,100,0,0,1,2,0,8,85,85,142,1"
        ),
        (
            f"Style: AnchorTag,{FONT_NAME},22,&H00A3E500,&H000000FF,&H00050E17,"
            "&H00000000,1,0,0,0,100,100,1,0,1,0,0,4,0,0,0,1"
        ),
        (
            f"Style: Caption,{FONT_NAME},50,&H00FFFFFF,&H000000FF,&H0008121B,"
            "&HAA000000,1,0,0,0,100,100,0,0,1,2,1,5,105,95,0,1"
        ),
        (
            f"Style: Source,{FONT_NAME},26,&H00E2E8D0,&H000000FF,&H0008121B,"
            "&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,85,85,82,1"
        ),
        (
            f"Style: Progress,{FONT_NAME},20,&H00A3E500,&H000000FF,&H00A3E500,"
            "&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 1,0:00:00.00,{end_ts},Header,,0,0,0,,AI ENERGY BRIEF  |  {language_label}",
        f"Dialogue: 1,0:00:00.00,{end_ts},Title,,0,0,0,,{escape_ass_text(title_wrapped)}",
        (
            f"Dialogue: 3,0:00:00.00,{end_ts},AnchorTag,,0,0,0,,"
            rf"{{\an4\pos(334,{STUDIO_BAR_Y + STUDIO_BAR_H // 2})}}"
            f"{escape_ass_text(anchor_label)}"
        ),
    ]

    if source_wrapped:
        lines.append(
            f"Dialogue: 1,0:00:00.00,{end_ts},Source,,0,0,0,,{escape_ass_text(source_wrapped)}"
        )

    # Animated energy-green progress bar above the source attribution card
    lines.append(
        "Dialogue: 2,0:00:00.00,"
        f"{end_ts},Progress,,0,0,0,,"
        r"{\pos(0,0)\an7\p1\bord0\shad0\1c&H00A3E500&"
        r"\clip(60,1712,60,1718)"
        rf"\t(0,{duration_ms},\clip(60,1712,1020,1718))"
        r"}m 60 1712 l 1020 1712 1020 1718 60 1718{\p0}"
    )

    for seg in timeline:
        start_ts = format_ass_timestamp(seg.start)
        seg_end_ts = format_ass_timestamp(seg.end)
        lines.append(
            f"Dialogue: 2,{start_ts},{seg_end_ts},Caption,,0,0,0,,"
            rf"{{\an5\pos({CAPTION_CENTER_X},{CAPTION_CENTER_Y})\fad(150,150)}}"
            + escape_ass_text(seg.text)
        )

    ass_path.write_text("\n".join(lines), encoding="utf-8-sig")
    return ass_path


def build_presenter_filter_complex(
    ass_path: Path,
    enable_motion: bool = True,
    enable_waveform: bool = True,
) -> tuple[str, str]:
    """Return ``(filter_complex, audio_map_label)`` for the presenter Reel layout."""
    ass_escaped = _escape_ffmpeg_filter_path(ass_path)
    y_expr = (
        f"'{PRESENTER_PORTRAIT_BASE_Y}+3*sin(2*PI*t/4.0)'"
        if enable_motion
        else str(PRESENTER_PORTRAIT_BASE_Y)
    )

    bg_chain = ",".join(
        [
            f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=bilinear",
            THEME_GRID,
            # Top headline card
            "drawbox=x=60:y=115:w=960:h=5:c=#00E5A3@0.95:t=fill",
            "drawbox=x=60:y=120:w=960:h=255:c=#071828@0.80:t=fill",
            "drawbox=x=60:y=120:w=960:h=255:c=#1EC8A5@0.35:t=2",
            # Presenter studio frame backdrop
            (
                f"drawbox=x={PRESENTER_CARD_X}:y={PRESENTER_CARD_Y}:"
                f"w={PRESENTER_CARD_W}:h={PRESENTER_CARD_H}:c=#071828@0.88:t=fill"
            ),
            # Caption card below presenter
            "drawbox=x=60:y=945:w=960:h=600:c=#050E17@0.84:t=fill",
            "drawbox=x=60:y=945:w=960:h=600:c=#1EC8A5@0.40:t=2",
            "drawbox=x=60:y=945:w=8:h=600:c=#00E5A3@0.95:t=fill",
            # Bottom progress track and source attribution card
            "drawbox=x=60:y=1712:w=960:h=6:c=#1EC8A5@0.22:t=fill",
            "drawbox=x=60:y=1730:w=960:h=120:c=#050E17@0.88:t=fill",
            "drawbox=x=60:y=1730:w=960:h=120:c=#1EC8A5@0.30:t=2",
        ]
    )

    stages = [
        f"[0:v]{bg_chain}[bg]",
        "[2:v]format=rgba[avatar]",
        f"[bg][avatar]overlay=x={PRESENTER_PORTRAIT_X}:y={y_expr}:shortest=1[with_avatar]",
        # Lower-third studio nameplate bar + crisp outer border on top of portrait
        (
            f"[with_avatar]"
            f"drawbox=x={PRESENTER_CARD_X + 2}:y={STUDIO_BAR_Y}:"
            f"w={PRESENTER_CARD_W - 4}:h={STUDIO_BAR_H}:c=#050E17@0.94:t=fill,"
            f"drawbox=x={PRESENTER_CARD_X + 2}:y={STUDIO_BAR_Y}:"
            f"w={PRESENTER_CARD_W - 4}:h=2:c=#00E5A3@0.85:t=fill,"
            f"drawbox=x={PRESENTER_CARD_X}:y={PRESENTER_CARD_Y}:"
            f"w={PRESENTER_CARD_W}:h={PRESENTER_CARD_H}:c=#1EC8A5@0.65:t=3"
            "[studio_framed]"
        ),
    ]

    if enable_waveform:
        stages.extend(
            [
                "[1:a]asplit=2[a_out][a_wave]",
                (
                    f"[a_wave]showwaves=s=210x42:mode=cline:scale=sqrt:rate={VIDEO_FPS}:"
                    "colors=#00E5A3,format=rgba,colorkey=0x000000:0.12:0.15[waves]"
                ),
                (
                    f"[studio_framed][waves]overlay=x={PRESENTER_CARD_X + 230}:"
                    f"y={STUDIO_BAR_Y + 11}:shortest=1[with_waves]"
                ),
                f"[with_waves]ass='{ass_escaped}':shaping=1[v_out]",
            ]
        )
        audio_map = "[a_out]"
    else:
        stages.append(f"[studio_framed]ass='{ass_escaped}':shaping=1[v_out]")
        audio_map = "1:a:0"

    return ";".join(stages), audio_map


def build_presenter_ffmpeg_command(
    ffmpeg_bin: str,
    ass_path: Path,
    presenter_card_path: Path,
    output_path: Path,
    duration: float,
    audio_path: Path | None,
    config: PresenterConfig,
) -> list[str]:
    """Build the FFmpeg command to render a presenter-enhanced 1080x1920 MP4 Reel."""
    video_input = f"{THEME_GRADIENT}:d={duration:.3f}"
    filter_complex, audio_map = build_presenter_filter_complex(
        ass_path=ass_path,
        enable_motion=config.enable_motion,
        enable_waveform=config.enable_waveform,
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        video_input,
    ]

    if audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    else:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"])

    cmd.extend(
        [
            "-loop",
            "1",
            "-framerate",
            str(VIDEO_FPS),
            "-t",
            f"{duration:.3f}",
            "-i",
            str(presenter_card_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v_out]",
            "-map",
            audio_map,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-t",
            f"{duration:.3f}",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def render_presenter_reel(
    language: str,
    presenter_config: PresenterConfig | None = None,
    script_dir: Path = DEFAULT_SCRIPT_DIR,
    voiceover_dir: Path = DEFAULT_VOICEOVER_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    output_suffix: str = "_presenter_reel.mp4",
) -> RenderResult:
    """Render a vertical 9:16 Reel with the reusable AI presenter overlay."""
    lang_key = language.lower().strip()
    if lang_key not in LANGUAGE_CONFIGS:
        supported = ", ".join(LANGUAGE_CONFIGS.keys())
        raise ValueError(f"Unsupported language '{language}'. Choose from: {supported}")

    cfg = LANGUAGE_CONFIGS[lang_key]
    p_cfg = presenter_config or PresenterConfig()
    script_path = script_dir / cfg["script_file"]
    voice_path = voiceover_dir / cfg["voice_file"]
    output_name = f"{lang_key}{output_suffix}"
    output_path = output_dir / output_name

    try:
        ffmpeg_bin, ffprobe_bin = ensure_ffmpeg_available()
        validate_presenter_image(p_cfg.image_path)
        parsed = parse_script_file(script_path)
    except VideoGenerationError as exc:
        logger.error("[%s] Presenter setup failed: %s", lang_key, exc)
        return RenderResult(
            language=lang_key,
            success=False,
            output_path=None,
            duration=0.0,
            used_voiceover=False,
            message=str(exc),
        )

    chunks = split_into_caption_chunks(parsed.paragraphs)

    audio_duration, audio_issue = probe_audio_duration(voice_path, ffprobe_bin)
    if audio_duration is not None:
        duration = audio_duration
        selected_audio: Path | None = voice_path
        used_voiceover = True
        logger.info("[%s] Using voiceover %s (%.2fs)", lang_key, voice_path.name, duration)
    else:
        duration = estimate_reading_duration(chunks)
        selected_audio = None
        used_voiceover = False
        logger.warning(
            "[%s] Voiceover unavailable (%s). Falling back to silent audio (%.2fs).",
            lang_key,
            audio_issue,
            duration,
        )

    timeline = build_caption_timeline(chunks, duration)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"presenter_{lang_key}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        ass_path = tmp_root / f"{lang_key}_presenter.ass"
        card_path = tmp_root / "presenter_card.png"
        temp_output_path = tmp_root / output_name

        prepare_presenter_card(
            image_path=p_cfg.image_path,
            output_path=card_path,
            width=p_cfg.portrait_width,
            height=p_cfg.portrait_height,
            corner_radius=p_cfg.corner_radius,
        )
        generate_presenter_ass_subtitles(
            parsed=parsed,
            timeline=timeline,
            language_label=cfg["label"],
            total_duration=duration,
            ass_path=ass_path,
            anchor_label=p_cfg.anchor_label,
        )
        cmd = build_presenter_ffmpeg_command(
            ffmpeg_bin=ffmpeg_bin,
            ass_path=ass_path,
            presenter_card_path=card_path,
            output_path=temp_output_path,
            duration=duration,
            audio_path=selected_audio,
            config=p_cfg,
        )

        logger.info("[%s] Rendering presenter Reel to %s...", lang_key, output_path)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

        if proc.returncode != 0:
            stderr_tail = "\n".join(proc.stderr.strip().splitlines()[-12:])
            error_msg = f"FFmpeg exited with code {proc.returncode}:\n{stderr_tail}"
            logger.error("[%s] %s", lang_key, error_msg)
            return RenderResult(
                language=lang_key,
                success=False,
                output_path=None,
                duration=duration,
                used_voiceover=used_voiceover,
                message=error_msg,
            )

        rendered_duration, verify_issue = probe_audio_duration(temp_output_path, ffprobe_bin)
        if rendered_duration is None:
            error_msg = f"Rendered presenter video verification failed ({verify_issue})"
            logger.error("[%s] %s", lang_key, error_msg)
            return RenderResult(
                language=lang_key,
                success=False,
                output_path=None,
                duration=duration,
                used_voiceover=used_voiceover,
                message=error_msg,
            )

        shutil.move(str(temp_output_path), str(output_path))

    status_note = (
        "rendered with presenter + voiceover"
        if used_voiceover
        else "rendered with presenter + silent fallback audio"
    )
    logger.info("[%s] SUCCESS (%s): %s", lang_key, status_note, output_path)
    return RenderResult(
        language=lang_key,
        success=True,
        output_path=output_path,
        duration=duration,
        used_voiceover=used_voiceover,
        message=status_note,
    )


def render_all_presenter_reels(
    languages: Sequence[str] | None = None,
    presenter_config: PresenterConfig | None = None,
    script_dir: Path = DEFAULT_SCRIPT_DIR,
    voiceover_dir: Path = DEFAULT_VOICEOVER_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    output_suffix: str = "_presenter_reel.mp4",
) -> list[RenderResult]:
    """Render presenter-enabled Reels for all configured (or selected) languages."""
    targets = list(languages) if languages else list(LANGUAGE_CONFIGS.keys())
    return [
        render_presenter_reel(
            language=lang,
            presenter_config=presenter_config,
            script_dir=script_dir,
            voiceover_dir=voiceover_dir,
            output_dir=output_dir,
            output_suffix=output_suffix,
        )
        for lang in targets
    ]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 1080x1920 multilingual Reels with a consistent AI presenter."
    )
    parser.add_argument(
        "--language",
        "-l",
        choices=list(LANGUAGE_CONFIGS.keys()),
        action="append",
        help="Render only the specified language (can be repeated). Defaults to all.",
    )
    parser.add_argument(
        "--presenter-image",
        type=Path,
        default=DEFAULT_PRESENTER_IMAGE,
        help=f"Path to reusable presenter PNG (default: {DEFAULT_PRESENTER_IMAGE}).",
    )
    parser.add_argument(
        "--script-dir",
        type=Path,
        default=DEFAULT_SCRIPT_DIR,
        help=f"Directory containing multilingual scripts (default: {DEFAULT_SCRIPT_DIR}).",
    )
    parser.add_argument(
        "--voiceover-dir",
        type=Path,
        default=DEFAULT_VOICEOVER_DIR,
        help=f"Directory containing voiceover MP3s (default: {DEFAULT_VOICEOVER_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save presenter reels (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--no-motion",
        action="store_true",
        help="Disable subtle floating presenter motion.",
    )
    parser.add_argument(
        "--no-waveform",
        action="store_true",
        help="Disable audio-reactive waveform indicator.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for rendering multilingual AI presenter Reels."""
    args = _parse_args(argv)
    config = PresenterConfig(
        image_path=args.presenter_image,
        enable_motion=not args.no_motion,
        enable_waveform=not args.no_waveform,
    )

    print("\nAI PRESENTER REEL GENERATION")
    print("=" * 44)

    results = render_all_presenter_reels(
        languages=args.language,
        presenter_config=config,
        script_dir=args.script_dir,
        voiceover_dir=args.voiceover_dir,
        output_dir=args.output_dir,
    )

    succeeded = sum(1 for item in results if item.success)
    failed = len(results) - succeeded

    print("\nPRESENTER VIDEO SUMMARY")
    print("=" * 44)
    for item in results:
        state = "OK" if item.success else "FAILED"
        target = str(item.output_path) if item.output_path else "-"
        print(f"- {item.language:10s} [{state}] ({item.duration:.1f}s) -> {target} | {item.message}")
    print(f"Total: {succeeded}/{len(results)} succeeded, {failed} failed.")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

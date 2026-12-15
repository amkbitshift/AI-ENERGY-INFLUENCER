"""Vertical Instagram Reel video generator using FFmpeg via subprocess.

Generates 1080x1920 (9:16) energy-technology themed Reel videos for English,
Hindi, and Malayalam using existing multilingual scripts in ``output/multilingual/``
and optional voiceovers in ``output/voiceovers/``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Sequence

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project paths and render configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCRIPT_DIR = PROJECT_ROOT / "output" / "multilingual"
DEFAULT_VOICEOVER_DIR = PROJECT_ROOT / "output" / "voiceovers"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "reels"

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 24
FONT_NAME = "Nirmala UI"

# Energy-technology visual theme (consistent across all languages)
THEME_GRADIENT = (
    f"gradients=s=270x480:r={VIDEO_FPS}:n=4:"
    "c0=#06131F:c1=#0B253C:c2=#0D3B46:c3=#071B2E:"
    "speed=0.015:type=linear"
)
THEME_GRID = "drawgrid=w=90:h=90:t=1:c=#1EC8A5@0.09"

LANGUAGE_CONFIGS: dict[str, dict[str, str]] = {
    "english": {
        "label": "ENGLISH",
        "script_file": "english_script.txt",
        "voice_file": "english_voice.mp3",
        "output_file": "english_reel.mp4",
    },
    "hindi": {
        "label": "HINDI",
        "script_file": "hindi_script.txt",
        "voice_file": "hindi_voice.mp3",
        "output_file": "hindi_reel.mp4",
    },
    "malayalam": {
        "label": "MALAYALAM",
        "script_file": "malayalam_script.txt",
        "voice_file": "malayalam_voice.mp3",
        "output_file": "malayalam_reel.mp4",
    },
}

# Section markers used across English, Hindi, and Malayalam generated scripts
_TITLE_MARKERS = ("TITLE:", "शीर्षक", "ശീർഷകം")
_SOURCE_MARKERS = ("SOURCE:", "स्रोत", "സ്രോതസ്സ്")
_STOP_MARKERS = (
    "KEY FACTS:",
    "UNVERIFIED OR MISSING INFORMATION:",
    "SOURCE:",
    "स्रोत",
    "സ്രോതസ്സ്",
)

# Regex to remove emojis/pictographs that lack glyphs in standard UI fonts
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)
_SPEAKER_PREFIX_RE = re.compile(
    r"^\*{0,2}(?:Presenter|प्रेजेंटर|അവതാരകൻ)\s*:?\*{0,2}\s*:?\s*",
    flags=re.IGNORECASE,
)
_STAGE_DIRECTION_RE = re.compile(
    r"^\*?\((?:Visual|विजुअल|ദൃശ്യം)\s*:.*?\)\*?$",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Exceptions and data structures
# ---------------------------------------------------------------------------


class VideoGenerationError(Exception):
    """Base exception for errors in the video generation pipeline."""


class FFmpegNotFoundError(VideoGenerationError):
    """Raised when ffmpeg or ffprobe is not available on PATH."""


class MissingInputError(VideoGenerationError):
    """Raised when a required script file is missing or contains no usable text."""


class FFmpegExecutionError(VideoGenerationError):
    """Raised when an FFmpeg subprocess fails."""


@dataclass(frozen=True)
class ParsedScript:
    """Structured content extracted from a multilingual Reel script."""

    title: str
    paragraphs: list[str]
    source: str


@dataclass(frozen=True)
class CaptionSegment:
    """Timed caption chunk for ASS subtitle generation."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class RenderResult:
    """Outcome summary for rendering a single language Reel."""

    language: str
    success: bool
    output_path: Path | None
    duration: float
    used_voiceover: bool
    message: str


# ---------------------------------------------------------------------------
# FFmpeg / FFprobe helpers
# ---------------------------------------------------------------------------


def ensure_ffmpeg_available() -> tuple[str, str]:
    """Return paths to ``ffmpeg`` and ``ffprobe`` or raise a clear error."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")

    missing = [
        name
        for name, path in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin))
        if not path
    ]
    if missing:
        raise FFmpegNotFoundError(
            f"Required tool(s) not found on PATH: {', '.join(missing)}. "
            "Please install FFmpeg and ensure both ffmpeg and ffprobe are on PATH."
        )

    return ffmpeg_bin, ffprobe_bin  # type: ignore[return-value]


def probe_audio_duration(audio_path: Path, ffprobe_bin: str) -> tuple[float | None, str | None]:
    """Validate an audio file and return ``(duration_seconds, error_reason)``."""
    if not audio_path.exists():
        return None, f"Audio file does not exist: {audio_path}"

    if audio_path.stat().st_size == 0:
        return None, f"Audio file is empty (0 bytes): {audio_path}"

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        stderr_msg = proc.stderr.strip() or "unknown ffprobe error"
        return None, f"Audio file is unreadable ({stderr_msg}): {audio_path}"

    raw_duration = proc.stdout.strip()
    try:
        duration = float(raw_duration)
    except ValueError:
        return None, f"Could not parse audio duration '{raw_duration}' for: {audio_path}"

    if duration <= 0.1:
        return None, f"Audio duration is too short ({duration:.2f}s): {audio_path}"

    return duration, None


# ---------------------------------------------------------------------------
# Script parsing and caption preparation
# ---------------------------------------------------------------------------


def clean_display_text(text: str) -> str:
    """Remove markdown formatting and unsupported pictograph emojis."""
    cleaned = text.replace("**", "").replace("__", "").replace("`", "")
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def _line_has_marker(line: str, markers: tuple[str, ...]) -> bool:
    normalized = clean_display_text(line).upper()
    return any(marker.upper() in normalized for marker in markers)


def parse_script_file(script_path: Path) -> ParsedScript:
    """Extract title, spoken paragraphs, and source attribution from a script file."""
    if not script_path.exists():
        raise MissingInputError(f"Script file not found: {script_path}")

    raw_text = script_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise MissingInputError(f"Script file is empty: {script_path}")

    lines = [line.strip() for line in raw_text.splitlines()]

    title = ""
    source = ""
    paragraphs: list[str] = []

    in_title_block = False
    in_source_block = False
    found_title = False
    stopped_body = False

    for line in lines:
        if not line:
            continue

        # Detect TITLE header and grab the following line as the headline
        if not found_title and _line_has_marker(line, _TITLE_MARKERS):
            in_title_block = True
            # Handle single-line "TITLE: My Title" if present
            after_colon = line.split(":", 1)[1].strip(" *") if ":" in line else ""
            if after_colon and not after_colon.endswith(")"):
                title = clean_display_text(after_colon)
                found_title = True
                in_title_block = False
            continue

        if in_title_block:
            title = clean_display_text(line)
            found_title = True
            in_title_block = False
            continue

        # Detect SOURCE header (even after body stops)
        if _line_has_marker(line, _SOURCE_MARKERS):
            stopped_body = True
            in_source_block = True
            after_colon = line.split(":", 1)[1].strip(" *") if ":" in line else ""
            if after_colon:
                source = clean_display_text(after_colon)
                in_source_block = False
            continue

        if in_source_block:
            source = clean_display_text(line)
            in_source_block = False
            continue

        # Stop collecting spoken captions once metadata sections begin
        if not stopped_body and (
            line.startswith("---") or _line_has_marker(line, _STOP_MARKERS)
        ):
            stopped_body = True
            continue

        if stopped_body:
            continue

        # Skip any LLM preamble before the title section
        if not found_title:
            continue

        # Skip section label "SCRIPT:" and visual stage directions
        if clean_display_text(line).upper() == "SCRIPT:":
            continue
        if _STAGE_DIRECTION_RE.match(line):
            continue

        # Strip presenter labels and collect spoken text
        spoken = _SPEAKER_PREFIX_RE.sub("", line)
        spoken = clean_display_text(spoken)
        if spoken:
            paragraphs.append(spoken)

    if not title and paragraphs:
        title = paragraphs[0]
    if not paragraphs:
        raise MissingInputError(f"No spoken script lines found in: {script_path}")

    return ParsedScript(title=title, paragraphs=paragraphs, source=source)


def _wrap_caption_text(text: str, max_chars_per_line: int = 34, max_lines: int = 3) -> list[str]:
    """Split a long sentence or paragraph into balanced multi-line caption cards."""
    # Avoid splitting inside abbreviations like "U.S." or single-letter initials
    sentences = [
        part.strip()
        for part in re.split(r"(?<!\b[A-Z]\.)(?<!\bU\.S\.)(?<=[.!?।])\s+|(?<=—)", text)
        if part.strip()
    ]
    if not sentences:
        sentences = [text]

    chunks: list[str] = []
    max_chunk_chars = max_chars_per_line * max_lines

    for sentence in sentences:
        if len(sentence) <= max_chunk_chars:
            wrapped = textwrap.fill(sentence, width=max_chars_per_line)
            chunks.append(wrapped)
            continue

        # Split overly long sentences into smaller word-wrapped cards
        wrapped_lines = textwrap.wrap(sentence, width=max_chars_per_line)
        for i in range(0, len(wrapped_lines), max_lines):
            chunks.append("\n".join(wrapped_lines[i : i + max_lines]))

    return chunks


def split_into_caption_chunks(
    paragraphs: Sequence[str],
    max_chars_per_line: int = 34,
    max_lines: int = 3,
) -> list[str]:
    """Convert spoken paragraphs into readable caption chunks."""
    chunks: list[str] = []
    for paragraph in paragraphs:
        chunks.extend(_wrap_caption_text(paragraph, max_chars_per_line, max_lines))
    return chunks


def estimate_reading_duration(chunks: Sequence[str]) -> float:
    """Estimate a comfortable silent-mode duration (in seconds) from caption length."""
    total_chars = sum(len(chunk.replace("\n", "").replace(" ", "")) for chunk in chunks)
    estimated = total_chars / 16.0
    return round(max(20.0, min(60.0, estimated)), 2)


def build_caption_timeline(chunks: Sequence[str], total_duration: float) -> list[CaptionSegment]:
    """Distribute caption chunks proportionally across ``total_duration`` seconds."""
    if not chunks:
        return []

    weights = [max(10, len(chunk.replace("\n", "").replace(" ", ""))) for chunk in chunks]
    total_weight = sum(weights)

    timeline: list[CaptionSegment] = []
    cursor = 0.0
    for index, (chunk, weight) in enumerate(zip(chunks, weights)):
        if index == len(chunks) - 1:
            end = total_duration
        else:
            segment_duration = total_duration * (weight / total_weight)
            end = min(total_duration, cursor + segment_duration)
        timeline.append(CaptionSegment(text=chunk, start=cursor, end=end))
        cursor = end

    return timeline


# ---------------------------------------------------------------------------
# ASS subtitle generation & FFmpeg command assembly
# ---------------------------------------------------------------------------


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds as an ASS timestamp ``H:MM:SS.cs``."""
    centiseconds_total = max(0, round(seconds * 100))
    hours = centiseconds_total // 360000
    rem = centiseconds_total % 360000
    minutes = rem // 6000
    rem = rem % 6000
    secs = rem // 100
    cs = rem % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape ASS control characters while converting newlines to ``\\N``."""
    escaped = text.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")
    return escaped.replace("\n", r"\N")


def generate_ass_subtitles(
    parsed: ParsedScript,
    timeline: Sequence[CaptionSegment],
    language_label: str,
    total_duration: float,
    ass_path: Path,
) -> Path:
    """Write a styled ASS subtitle script with header, title, captions, source, and progress bar."""
    end_ts = format_ass_timestamp(total_duration)
    duration_ms = max(100, int(round(total_duration * 1000)))

    title_wrapped = textwrap.fill(parsed.title, width=30)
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
            f"Style: Header,{FONT_NAME},30,&H00A3E500,&H000000FF,&H00101010,"
            "&H00000000,1,0,0,0,100,100,2,0,1,0,0,8,60,60,86,1"
        ),
        (
            f"Style: Title,{FONT_NAME},46,&H00FFFFFF,&H000000FF,&H0008121B,"
            "&H80000000,1,0,0,0,100,100,0,0,1,2,0,8,90,90,175,1"
        ),
        (
            f"Style: Caption,{FONT_NAME},52,&H00FFFFFF,&H000000FF,&H0008121B,"
            "&HAA000000,1,0,0,0,100,100,0,0,1,2,1,5,105,95,0,1"
        ),
        (
            f"Style: Source,{FONT_NAME},26,&H00E2E8D0,&H000000FF,&H0008121B,"
            "&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,85,85,78,1"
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
    ]

    if source_wrapped:
        lines.append(
            f"Dialogue: 1,0:00:00.00,{end_ts},Source,,0,0,0,,{escape_ass_text(source_wrapped)}"
        )

    # Animated energy-green progress bar directly above the source attribution card
    lines.append(
        "Dialogue: 2,0:00:00.00,"
        f"{end_ts},Progress,,0,0,0,,"
        r"{\pos(0,0)\an7\p1\bord0\shad0\1c&H00A3E500&"
        r"\clip(60,1724,60,1730)"
        rf"\t(0,{duration_ms},\clip(60,1724,1020,1730))"
        r"}m 60 1724 l 1020 1724 1020 1730 60 1730{\p0}"
    )

    for seg in timeline:
        start_ts = format_ass_timestamp(seg.start)
        seg_end_ts = format_ass_timestamp(seg.end)
        lines.append(
            f"Dialogue: 2,{start_ts},{seg_end_ts},Caption,,0,0,0,,"
            r"{\fad(150,150)}" + escape_ass_text(seg.text)
        )

    ass_path.write_text("\n".join(lines), encoding="utf-8-sig")
    return ass_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside an FFmpeg filter argument."""
    posix = path.resolve().as_posix()
    return posix.replace(":", r"\:").replace("'", r"\'")


def build_video_filter(ass_path: Path) -> str:
    """Build the FFmpeg video filter chain for the 1080x1920 energy-tech Reel."""
    ass_escaped = _escape_ffmpeg_filter_path(ass_path)
    return ",".join(
        [
            f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=bilinear",
            THEME_GRID,
            # Top title card + emerald accent line
            "drawbox=x=60:y=140:w=960:h=5:c=#00E5A3@0.95:t=fill",
            "drawbox=x=60:y=145:w=960:h=310:c=#071828@0.80:t=fill",
            "drawbox=x=60:y=145:w=960:h=310:c=#1EC8A5@0.35:t=2",
            # Center caption card + left accent stripe
            "drawbox=x=60:y=680:w=960:h=540:c=#050E17@0.82:t=fill",
            "drawbox=x=60:y=680:w=960:h=540:c=#1EC8A5@0.40:t=2",
            "drawbox=x=60:y=680:w=8:h=540:c=#00E5A3@0.95:t=fill",
            # Bottom progress track + source attribution footer card
            "drawbox=x=60:y=1724:w=960:h=6:c=#1EC8A5@0.22:t=fill",
            "drawbox=x=60:y=1742:w=960:h=120:c=#050E17@0.88:t=fill",
            "drawbox=x=60:y=1742:w=960:h=120:c=#1EC8A5@0.30:t=2",
            # Burn in styled multilingual ASS text (with HarfBuzz complex shaping)
            f"ass='{ass_escaped}':shaping=1",
        ]
    )


def build_ffmpeg_command(
    ffmpeg_bin: str,
    ass_path: Path,
    output_path: Path,
    duration: float,
    audio_path: Path | None,
) -> list[str]:
    """Assemble the full FFmpeg CLI command to render an MP4 Reel."""
    video_input = f"{THEME_GRADIENT}:d={duration:.3f}"
    vf = build_video_filter(ass_path)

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
            "-vf",
            vf,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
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


# ---------------------------------------------------------------------------
# Rendering and orchestration
# ---------------------------------------------------------------------------


def render_language_reel(
    language: str,
    script_dir: Path = DEFAULT_SCRIPT_DIR,
    voiceover_dir: Path = DEFAULT_VOICEOVER_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> RenderResult:
    """Render a single vertical Reel MP4 for ``language``."""
    lang_key = language.lower().strip()
    if lang_key not in LANGUAGE_CONFIGS:
        supported = ", ".join(LANGUAGE_CONFIGS.keys())
        raise ValueError(f"Unsupported language '{language}'. Choose from: {supported}")

    cfg = LANGUAGE_CONFIGS[lang_key]
    script_path = script_dir / cfg["script_file"]
    voice_path = voiceover_dir / cfg["voice_file"]
    output_path = output_dir / cfg["output_file"]

    try:
        ffmpeg_bin, ffprobe_bin = ensure_ffmpeg_available()
        parsed = parse_script_file(script_path)
    except VideoGenerationError as exc:
        logger.error("[%s] Input check failed: %s", lang_key, exc)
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

    with tempfile.TemporaryDirectory(prefix=f"reel_{lang_key}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        ass_path = tmp_root / f"{lang_key}_captions.ass"
        temp_output_path = tmp_root / cfg["output_file"]
        generate_ass_subtitles(
            parsed=parsed,
            timeline=timeline,
            language_label=cfg["label"],
            total_duration=duration,
            ass_path=ass_path,
        )
        cmd = build_ffmpeg_command(
            ffmpeg_bin=ffmpeg_bin,
            ass_path=ass_path,
            output_path=temp_output_path,
            duration=duration,
            audio_path=selected_audio,
        )

        logger.info("[%s] Rendering %sx%s Reel to %s...", lang_key, VIDEO_WIDTH, VIDEO_HEIGHT, output_path)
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
            error_msg = f"Rendered video verification failed ({verify_issue})"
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

    if not output_path.exists() or output_path.stat().st_size == 0:
        error_msg = f"FFmpeg reported success but output file is missing or empty: {output_path}"
        logger.error("[%s] %s", lang_key, error_msg)
        return RenderResult(
            language=lang_key,
            success=False,
            output_path=None,
            duration=duration,
            used_voiceover=used_voiceover,
            message=error_msg,
        )

    status_note = "rendered with voiceover" if used_voiceover else "rendered with silent fallback audio"
    logger.info("[%s] SUCCESS (%s): %s", lang_key, status_note, output_path)
    return RenderResult(
        language=lang_key,
        success=True,
        output_path=output_path,
        duration=duration,
        used_voiceover=used_voiceover,
        message=status_note,
    )


def generate_all_reels(
    languages: Sequence[str] | None = None,
    script_dir: Path = DEFAULT_SCRIPT_DIR,
    voiceover_dir: Path = DEFAULT_VOICEOVER_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[RenderResult]:
    """Render Reels for all configured (or selected) languages."""
    targets = list(languages) if languages else list(LANGUAGE_CONFIGS.keys())
    results: list[RenderResult] = []
    for language in targets:
        results.append(
            render_language_reel(
                language=language,
                script_dir=script_dir,
                voiceover_dir=voiceover_dir,
                output_dir=output_dir,
            )
        )
    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 1080x1920 multilingual Instagram Reels using FFmpeg."
    )
    parser.add_argument(
        "--language",
        "-l",
        choices=list(LANGUAGE_CONFIGS.keys()),
        action="append",
        help="Render only the specified language (can be repeated). Defaults to all.",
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
        help=f"Directory to save rendered MP4 reels (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--presenter",
        action="store_true",
        help="Include the reusable AI presenter overlay (assets/avatar/presenter.png).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for rendering multilingual energy-technology Reels."""
    args = _parse_args(argv)
    print("\nMULTILINGUAL REEL VIDEO GENERATION")
    print("=" * 44)

    if args.presenter:
        from app.video.presenter import render_all_presenter_reels

        results = render_all_presenter_reels(
            languages=args.language,
            script_dir=args.script_dir,
            voiceover_dir=args.voiceover_dir,
            output_dir=args.output_dir,
        )
    else:
        results = generate_all_reels(
            languages=args.language,
            script_dir=args.script_dir,
            voiceover_dir=args.voiceover_dir,
            output_dir=args.output_dir,
        )

    succeeded = sum(1 for item in results if item.success)
    failed = len(results) - succeeded

    print("\nVIDEO GENERATION SUMMARY")
    print("=" * 44)
    for item in results:
        state = "OK" if item.success else "FAILED"
        target = str(item.output_path) if item.output_path else "-"
        print(f"- {item.language:10s} [{state}] ({item.duration:.1f}s) -> {target} | {item.message}")
    print(f"Total: {succeeded}/{len(results)} succeeded, {failed} failed.")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

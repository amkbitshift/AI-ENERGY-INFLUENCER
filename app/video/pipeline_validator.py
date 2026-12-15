"""End-to-end validation report for scripts, voiceovers, and rendered Reels."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

from app.ai.script_generator import count_words, extract_script_sections
from app.video.video_generator import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SCRIPT_DIR,
    DEFAULT_VOICEOVER_DIR,
    LANGUAGE_CONFIGS,
    ensure_ffmpeg_available,
    probe_audio_duration,
)

MIN_DURATION_SECONDS = 55.0
MAX_DURATION_SECONDS = 65.0
MAX_AUDIO_VIDEO_DRIFT_SECONDS = 1.0
MAX_CROSS_LANGUAGE_SPREAD_SECONDS = 10.0


@dataclass(frozen=True)
class LanguagePipelineReport:
    """Validation metrics for one language across script, audio, and video."""

    language: str
    script_spoken_words: int
    script_total_words: int
    audio_duration: float | None
    video_duration: float | None
    passed: bool
    issues: list[str]


def validate_language_outputs(
    language: str,
    script_dir: Path = DEFAULT_SCRIPT_DIR,
    voiceover_dir: Path = DEFAULT_VOICEOVER_DIR,
    reels_dir: Path = DEFAULT_OUTPUT_DIR,
    video_suffix: str = "_presenter_reel.mp4",
    min_seconds: float = MIN_DURATION_SECONDS,
    max_seconds: float = MAX_DURATION_SECONDS,
) -> LanguagePipelineReport:
    """Validate script word count, voiceover duration, and rendered video duration."""
    cfg = LANGUAGE_CONFIGS[language]
    script_path = script_dir / cfg["script_file"]
    audio_path = voiceover_dir / cfg["voice_file"]
    video_path = reels_dir / f"{language}{video_suffix}"

    issues: list[str] = []
    spoken_words = 0
    total_words = 0

    if not script_path.exists() or script_path.stat().st_size == 0:
        issues.append(f"Missing or empty script: {script_path}")
    else:
        raw = script_path.read_text(encoding="utf-8")
        _, body, _ = extract_script_sections(raw)
        spoken_words = count_words(body)
        total_words = count_words(raw)
        if spoken_words == 0:
            issues.append(f"No spoken body extracted from {script_path}")

    _, ffprobe_bin = ensure_ffmpeg_available()

    audio_duration, audio_err = probe_audio_duration(audio_path, ffprobe_bin)
    if audio_duration is None:
        issues.append(audio_err or f"Invalid audio: {audio_path}")
    elif not (min_seconds <= audio_duration <= max_seconds):
        issues.append(
            f"Audio duration {audio_duration:.2f}s outside {min_seconds:.0f}-{max_seconds:.0f}s target"
        )

    video_duration, video_err = probe_audio_duration(video_path, ffprobe_bin)
    if video_duration is None:
        issues.append(video_err or f"Invalid video: {video_path}")
    elif not (min_seconds <= video_duration <= max_seconds):
        issues.append(
            f"Video duration {video_duration:.2f}s outside {min_seconds:.0f}-{max_seconds:.0f}s target"
        )

    if audio_duration is not None and video_duration is not None:
        drift = abs(video_duration - audio_duration)
        if drift > MAX_AUDIO_VIDEO_DRIFT_SECONDS:
            issues.append(
                f"Video/audio duration mismatch: video={video_duration:.2f}s vs audio={audio_duration:.2f}s"
            )

    return LanguagePipelineReport(
        language=language,
        script_spoken_words=spoken_words,
        script_total_words=total_words,
        audio_duration=audio_duration,
        video_duration=video_duration,
        passed=len(issues) == 0,
        issues=issues,
    )


def validate_all_languages(
    languages: Sequence[str] | None = None,
    script_dir: Path = DEFAULT_SCRIPT_DIR,
    voiceover_dir: Path = DEFAULT_VOICEOVER_DIR,
    reels_dir: Path = DEFAULT_OUTPUT_DIR,
    video_suffix: str = "_presenter_reel.mp4",
    min_seconds: float = MIN_DURATION_SECONDS,
    max_seconds: float = MAX_DURATION_SECONDS,
) -> tuple[list[LanguagePipelineReport], bool]:
    """Validate all languages and check cross-language video duration parity."""
    targets = list(languages) if languages else list(LANGUAGE_CONFIGS.keys())
    reports = [
        validate_language_outputs(
            language=lang,
            script_dir=script_dir,
            voiceover_dir=voiceover_dir,
            reels_dir=reels_dir,
            video_suffix=video_suffix,
            min_seconds=min_seconds,
            max_seconds=max_seconds,
        )
        for lang in targets
    ]

    video_durations = [r.video_duration for r in reports if r.video_duration is not None]
    spread = (max(video_durations) - min(video_durations)) if len(video_durations) >= 2 else 0.0
    parity_ok = len(video_durations) == len(reports) and spread <= MAX_CROSS_LANGUAGE_SPREAD_SECONDS

    print("\nPIPELINE DURATION & WORD COUNT REPORT")
    print("=" * 72)
    for r in reports:
        audio_str = f"{r.audio_duration:.2f}s" if r.audio_duration is not None else "MISSING"
        video_str = f"{r.video_duration:.2f}s" if r.video_duration is not None else "MISSING"
        status = "PASS" if r.passed else "FAIL"
        print(
            f"- {r.language:10s} [{status}] | "
            f"SCRIPT words: {r.script_spoken_words:3d} (total {r.script_total_words:3d}) | "
            f"Audio: {audio_str:>7s} | Video: {video_str:>7s}"
        )
        for issue in r.issues:
            print(f"    -> {issue}")
    print("-" * 72)
    print(
        f"Cross-language video duration spread: {spread:.2f}s "
        f"(limit <= {MAX_CROSS_LANGUAGE_SPREAD_SECONDS:.1f}s -> {'PASS' if parity_ok else 'FAIL'})"
    )
    print("=" * 72)

    overall_ok = all(r.passed for r in reports) and parity_ok
    return reports, overall_ok


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate script words, audio durations, and Reel durations.")
    parser.add_argument("--script-dir", type=Path, default=DEFAULT_SCRIPT_DIR)
    parser.add_argument("--voiceover-dir", type=Path, default=DEFAULT_VOICEOVER_DIR)
    parser.add_argument("--reels-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--video-suffix", default="_presenter_reel.mp4")
    args = parser.parse_args(argv)

    _, overall_ok = validate_all_languages(
        script_dir=args.script_dir,
        voiceover_dir=args.voiceover_dir,
        reels_dir=args.reels_dir,
        video_suffix=args.video_suffix,
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())

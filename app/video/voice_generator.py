"""Multilingual Edge TTS voiceover generator for AI Energy Influencer."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import re
import sys
from typing import Sequence

import edge_tts

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCRIPT_DIR = PROJECT_ROOT / "output" / "multilingual"
OUTPUT_DIR = PROJECT_ROOT / "output" / "voiceovers"

LANGUAGES = {
    "english": "en-US-JennyNeural",
    "hindi": "hi-IN-SwaraNeural",
    "malayalam": "ml-IN-SobhanaNeural",
}

_STRUCTURAL_HEADER_RE = re.compile(
    r"^\s*(?:TITLE|SCRIPT|SOURCE|शीर्षक\s*\(TITLE\)|स्रोत\s*\(SOURCE\)|ശീർഷകം|സ്രോതസ്സ്)\s*:\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)


def clean_script(text: str) -> str:
    """Remove URLs, structural section labels, and formatting that should not be spoken."""
    text = _STRUCTURAL_HEADER_RE.sub("", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*#`]", "", text)
    # Clean leftover empty parentheses from removed URLs like "()"
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def generate_voice(
    language: str,
    voice: str,
    script_dir: Path = SCRIPT_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> bool:
    """Synthesize an MP3 voiceover for ``language`` from its multilingual script."""
    script_file = script_dir / f"{language}_script.txt"
    output_file = output_dir / f"{language}_voice.mp3"

    if not script_file.exists():
        print(f"SKIPPED: Script not found: {script_file}")
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_file = output_dir / f".{language}_voice.tmp.mp3"

    try:
        text = clean_script(script_file.read_text(encoding="utf-8"))

        if not text:
            print(f"SKIPPED: {language} script is empty")
            return False

        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate="+5%",
        )

        await communicate.save(str(temp_file))

        if not temp_file.exists() or temp_file.stat().st_size == 0:
            raise RuntimeError(f"TTS returned an empty audio file for {language} ({voice})")

        temp_file.replace(output_file)

        print(f"SUCCESS: {language} voice generated ({len(text.split())} spoken words)")
        print(f"Saved: {output_file}")
        return True

    except Exception as error:
        if temp_file.exists():
            temp_file.unlink(missing_ok=True)
        print(f"FAILED: {language}: {error}")
        return False


async def run_all(
    languages: Sequence[str] | None = None,
    script_dir: Path = SCRIPT_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> list[bool]:
    """Generate voiceovers for selected (or all) configured languages."""
    targets = list(languages) if languages else list(LANGUAGES.keys())
    print("\nMULTILINGUAL VOICE GENERATION")
    print("=" * 40)

    results: list[bool] = []
    for language in targets:
        if language not in LANGUAGES:
            print(f"SKIPPED: Unsupported language '{language}'")
            results.append(False)
            continue
        results.append(
            await generate_voice(
                language=language,
                voice=LANGUAGES[language],
                script_dir=script_dir,
                output_dir=output_dir,
            )
        )

    print("\nVOICE GENERATION SUMMARY")
    print("=" * 40)
    print(f"Successful: {sum(results)}/{len(results)}")
    print(f"Failed: {len(results) - sum(results)}/{len(results)}")
    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate multilingual Edge TTS voiceovers.")
    parser.add_argument(
        "--language",
        "-l",
        choices=list(LANGUAGES.keys()),
        action="append",
        help="Generate only the specified language (repeatable). Defaults to all.",
    )
    parser.add_argument("--script-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    results = await run_all(
        languages=args.language,
        script_dir=args.script_dir,
        output_dir=args.output_dir,
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

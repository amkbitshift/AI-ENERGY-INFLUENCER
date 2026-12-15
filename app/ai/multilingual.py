"""Multilingual Reel script generator tuned for equal 55-65s speaking duration.

Prepares a concise English Reel script (110-130 spoken words) and translates
it into natural, concise Hindi and Malayalam versions preserving all technical
facts, narrative beats (hook, explanation, relevance, closing), and source
attribution.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

from dotenv import load_dotenv

from app.ai.script_generator import (
    ScriptValidationResult,
    count_words,
    estimate_speaking_seconds,
    extract_script_sections,
    format_clean_script,
    get_genai_client,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MODEL = "gemini-3.5-flash-lite"

INPUT_FILE = Path("output/generated_script.txt")
OUTPUT_DIR = Path("output/multilingual")

MAX_RETRIES = 3
MAX_DURATION_SPREAD_SECONDS = 15.0

_URL_EXTRACT_RE = re.compile(r"https?://\S+?(?=[)\s]|$)")
_PREAMBLE_PATTERNS = (
    "यहाँ आपका",
    "here is your",
    "ഇതാ നിങ്ങളുടെ",
)


@dataclass(frozen=True)
class LanguageTarget:
    """Target word counts and speaking rate for each Reel language."""

    code: str
    display_name: str
    title_header: str
    source_header: str
    min_words: int
    max_words: int
    words_per_second: float


LANGUAGE_TARGETS: dict[str, LanguageTarget] = {
    "english": LanguageTarget(
        code="english",
        display_name="English",
        title_header="TITLE:",
        source_header="SOURCE:",
        min_words=110,
        max_words=135,
        words_per_second=2.44,
    ),
    "hindi": LanguageTarget(
        code="hindi",
        display_name="Hindi",
        title_header="शीर्षक (TITLE):",
        source_header="स्रोत (SOURCE):",
        min_words=105,
        max_words=120,
        words_per_second=2.13,
    ),
    "malayalam": LanguageTarget(
        code="malayalam",
        display_name="Malayalam",
        title_header="ശീർഷകം:",
        source_header="സ്രോതസ്സ്:",
        min_words=75,
        max_words=95,
        words_per_second=1.58,
    ),
}

LANGUAGES = {
    code: target.display_name
    for code, target in LANGUAGE_TARGETS.items()
    if code != "english"
}


def _extract_source_url(text: str) -> str | None:
    match = _URL_EXTRACT_RE.search(text)
    return match.group(0).rstrip(".,)") if match else None


def sanitize_multilingual_script(raw_text: str, language_code: str, fallback_source: str = "") -> str:
    """Normalize a generated/translated script to clean TITLE / SCRIPT / SOURCE sections."""
    title, body, source = extract_script_sections(raw_text)
    if not title or not body:
        return raw_text.strip()

    target = LANGUAGE_TARGETS[language_code]
    resolved_source = source or fallback_source
    return (
        f"{target.title_header}\n{title.strip()}\n\n"
        f"SCRIPT:\n{body.strip()}\n\n"
        f"{target.source_header}\n{resolved_source.strip()}\n"
    )


def _count_speakable_words(script_text: str) -> int:
    """Count words actually spoken by voice_generator (excluding structural headers)."""
    cleaned = re.sub(
        r"^\s*(?:TITLE|SCRIPT|SOURCE|शीर्षक\s*\(TITLE\)|स्रोत\s*\(SOURCE\)|ശീർഷകം|സ്രോതസ്സ്)\s*:\s*$",
        "",
        script_text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    return count_words(cleaned)


def validate_multilingual_script(
    script_text: str,
    language_code: str,
    expected_url: str | None = None,
) -> ScriptValidationResult:
    """Validate structure, cleanliness, word count, and speaking duration."""
    target = LANGUAGE_TARGETS[language_code]
    title, body, source = extract_script_sections(script_text)

    spoken_words = count_words(body)
    total_words = _count_speakable_words(script_text)
    est_seconds = round(total_words / target.words_per_second, 1)

    issues: list[str] = []
    if not title:
        issues.append("Missing title section.")
    if not body:
        issues.append("Missing spoken SCRIPT body.")
    if not source:
        issues.append("Missing source attribution.")
    if expected_url and expected_url not in script_text:
        issues.append(f"Missing original source URL: {expected_url}")

    lower_text = script_text.lower()
    if any(pattern.lower() in lower_text for pattern in _PREAMBLE_PATTERNS):
        issues.append("Contains conversational LLM preamble.")
    if re.search(r"\((?:Visual|विजुअल|ദൃശ്യം)\s*:", script_text, flags=re.IGNORECASE):
        issues.append("Contains non-spoken visual stage directions.")
    if "KEY FACTS:" in script_text.upper() or "UNVERIFIED OR MISSING INFORMATION:" in script_text.upper():
        issues.append("Contains non-spoken KEY FACTS / UNVERIFIED sections.")
    if language_code != "english" and re.search(r"[\u00C0-\u024F]", script_text):
        issues.append("Contains unexpected accented foreign-language characters.")

    if spoken_words < target.min_words or spoken_words > target.max_words:
        issues.append(
            f"{target.display_name} SCRIPT word count is {spoken_words} "
            f"(target: {target.min_words}-{target.max_words} words)."
        )
    if est_seconds < 52.0 or est_seconds > 66.0:
        issues.append(
            f"Estimated speaking duration is {est_seconds:.1f}s (target: 55-65s)."
        )

    return ScriptValidationResult(
        is_valid=len(issues) == 0,
        spoken_word_count=spoken_words,
        total_word_count=total_words,
        estimated_seconds=est_seconds,
        issues=issues,
    )


def _call_gemini_with_retry(client: Any, prompt: str, label: str) -> str:
    """Send a prompt to Gemini with exponential backoff on transient errors."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
            )
            if not getattr(response, "text", None):
                raise ValueError("Gemini returned an empty response.")
            return response.text.strip()
        except Exception as error:
            error_message = str(error)
            temporary_error = any(
                code in error_message
                for code in ("429", "500", "502", "503", "504")
            )
            if temporary_error and attempt < MAX_RETRIES - 1:
                wait_time = 20 * (attempt + 1)
                logger.warning(
                    "%s: Gemini temporarily unavailable. Retrying in %ds...",
                    label,
                    wait_time,
                )
                time.sleep(wait_time)
            else:
                raise
    raise RuntimeError(f"{label}: exhausted retries")


def build_english_condense_prompt(english_script: str, source_url: str | None) -> str:
    """Build prompt to tighten an overly long English script to 110-130 spoken words."""
    target = LANGUAGE_TARGETS["english"]
    url_line = f"Preserve this exact URL: {source_url}" if source_url else ""
    return f"""You are a professional energy technology presenter.

Tighten the following Instagram Reel script so it fits 55 to 65 seconds of spoken delivery.

STRICT RULES:
1. The spoken narration inside SCRIPT: MUST be between {target.min_words} and {target.max_words} words.
2. Keep complete sentences — NEVER truncate mid-sentence.
3. Preserve all key technical facts, numbers, the opening hook, technical explanation, real-world relevance, and closing line.
4. Remove all "(Visual: ...)" cues, "**Presenter:**" labels, bullet lists, and "KEY FACTS:" / "UNVERIFIED" sections.
5. Preserve exact source attribution. {url_line}

Return ONLY this format:
TITLE:
<Short title>

SCRIPT:
<{target.min_words}-{target.max_words} words of pure spoken narration>

SOURCE:
<Original source name and URL>

SOURCE SCRIPT:
{english_script}
"""


def prepare_english_script(raw_script: str, client: Any | None = None) -> str:
    """Clean ``output/generated_script.txt`` and condense via Gemini if over word budget."""
    title, body, source = extract_script_sections(raw_script)
    source_url = _extract_source_url(raw_script)

    if title and body:
        cleaned = format_clean_script(title, body, source)
    else:
        cleaned = raw_script.strip()

    validation = validate_multilingual_script(cleaned, "english", expected_url=source_url)
    if validation.is_valid:
        return cleaned

    if client is None:
        logger.warning(
            "English script needs adjustment (%s) and no Gemini client was provided.",
            "; ".join(validation.issues),
        )
        return cleaned

    prompt = build_english_condense_prompt(cleaned, source_url)
    best = cleaned
    for attempt in range(MAX_RETRIES):
        candidate_raw = _call_gemini_with_retry(client, prompt, "English condense")
        candidate = sanitize_multilingual_script(candidate_raw, "english", fallback_source=source)
        check = validate_multilingual_script(candidate, "english", expected_url=source_url)
        best = candidate
        if check.is_valid:
            return candidate
        if attempt < MAX_RETRIES - 1:
            issues_text = "\n".join(f"- {issue}" for issue in check.issues)
            prompt = (
                f"Revise the English Reel script to fix:\n{issues_text}\n\n"
                f"Target SCRIPT: {LANGUAGE_TARGETS['english'].min_words}-"
                f"{LANGUAGE_TARGETS['english'].max_words} words (currently {check.spoken_word_count}). "
                "Do not drop technical facts, hook, relevance, closing line, or SOURCE URL.\n\n"
                f"DRAFT:\n{candidate}"
            )
    return best


def build_translation_prompt(original_script: str, language: str) -> str:
    """Build a concise, duration-matched translation prompt for Hindi or Malayalam."""
    lang_key = language.lower().strip()
    target = LANGUAGE_TARGETS.get(lang_key)
    if target is None:
        raise ValueError(f"Unsupported translation language: {language}")

    return f"""You are a professional multilingual energy technology presenter.

Translate and adapt the following Instagram Reel script into natural, concise {target.display_name} designed for 55 to 65 seconds of spoken audio (matching the English Reel duration).

IMPORTANT INSTRUCTIONS:
1. Keep the spoken narration inside SCRIPT: strictly between {target.min_words} and {target.max_words} {target.display_name} words.
2. Use natural, crisp {target.display_name} phrasing — avoid wordy filler while NEVER truncating sentences or removing important technical facts, figures, or numbers.
3. Preserve all 4 narrative parts: opening hook, technical explanation, real-world relevance (why it matters), and engaging closing line, plus every key technical detail from the original script.
4. Never add new claims or facts.
5. Write all non-acronym words in natural {target.display_name} script (for example, transliterate organization names into {target.display_name} rather than using accented foreign words like 'Administración').
6. Preserve exact source attribution and the original URL.
7. Output ONLY the translated script in the exact structure below — NO introductory message, NO "(Visual: ...)" directions, NO "**Presenter:**" labels, NO "KEY FACTS:" or extra sections, NO markdown dividers.

REQUIRED OUTPUT FORMAT:
{target.title_header}
<Short translated title>

SCRIPT:
<{target.min_words}-{target.max_words} words of pure spoken {target.display_name} narration>

{target.source_header}
<Original source attribution and URL>

ORIGINAL ENGLISH SCRIPT:
{original_script}
"""


def translate_script(client: Any, original_script: str, language: str) -> str:
    """Translate ``original_script`` into ``language`` with length/structure validation."""
    lang_key = language.lower().strip()
    target = LANGUAGE_TARGETS[lang_key]
    _, _, english_source = extract_script_sections(original_script)
    source_url = _extract_source_url(original_script)

    prompt = build_translation_prompt(original_script, target.display_name)
    best_candidate = ""

    for attempt in range(MAX_RETRIES):
        print(f"Requesting {target.display_name} translation (attempt {attempt + 1}/{MAX_RETRIES})...")
        raw_translation = _call_gemini_with_retry(client, prompt, target.display_name)
        candidate = sanitize_multilingual_script(
            raw_translation,
            lang_key,
            fallback_source=english_source,
        )
        check = validate_multilingual_script(candidate, lang_key, expected_url=source_url)
        best_candidate = candidate

        if check.is_valid:
            return candidate

        logger.warning(
            "[%s] Validation issues: %s",
            lang_key,
            "; ".join(check.issues),
        )
        if attempt < MAX_RETRIES - 1:
            issues_text = "\n".join(f"- {issue}" for issue in check.issues)
            prompt = (
                f"Revise your {target.display_name} Reel script to fix every issue below:\n"
                f"{issues_text}\n\n"
                f"Target SCRIPT length: {target.min_words}-{target.max_words} {target.display_name} words "
                f"(currently {check.spoken_word_count} words, ~{check.estimated_seconds:.1f}s) so it speaks in 55-65 seconds.\n"
                "Keep all technical facts, hook, explanation, real-world relevance, closing line, and exact SOURCE URL.\n"
                f"Return ONLY {target.title_header}, SCRIPT:, and {target.source_header}.\n\n"
                f"DRAFT:\n{candidate}"
            )

    return best_candidate


def check_duration_parity(durations: dict[str, float]) -> tuple[bool, float]:
    """Check whether all available language scripts have similar speaking duration."""
    if len(durations) < 2:
        return True, 0.0
    spread = max(durations.values()) - min(durations.values())
    return spread <= MAX_DURATION_SPREAD_SECONDS, round(spread, 1)


def _print_script_metrics(lang_key: str, text: str, expected_url: str | None) -> ScriptValidationResult:
    metrics = validate_multilingual_script(text, lang_key, expected_url=expected_url)
    target = LANGUAGE_TARGETS[lang_key]
    status = "OK" if metrics.is_valid else "WARN"
    print(
        f"[{status}] {target.display_name:9s} | "
        f"SCRIPT: {metrics.spoken_word_count:3d} words (target {target.min_words}-{target.max_words}) | "
        f"Total spoken: {metrics.total_word_count:3d} words | "
        f"Est. duration: ~{metrics.estimated_seconds:.1f}s"
    )
    if metrics.issues:
        for issue in metrics.issues:
            print(f"       -> {issue}")
    return metrics


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate duration-matched English, Hindi, and Malayalam Reel scripts."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate all multilingual scripts even if valid ones already exist.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Audit existing multilingual scripts and print word counts without calling Gemini.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=INPUT_FILE,
        help=f"Source English script path (default: {INPUT_FILE}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory for multilingual scripts (default: {OUTPUT_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for multilingual Reel script generation and validation."""
    args = _parse_args(argv)
    input_file: Path = args.input_file
    output_dir: Path = args.output_dir

    print("\n===================================")
    print(" AI ENERGY INFLUENCER")
    print(" MULTILINGUAL SCRIPT GENERATOR")
    print("===================================\n")

    if args.check_only:
        durations: dict[str, float] = {}
        all_valid = True
        for code in ("english", "hindi", "malayalam"):
            file_path = output_dir / f"{code}_script.txt"
            if not file_path.exists() or file_path.stat().st_size == 0:
                print(f"[MISSING] {code.capitalize()} script not found: {file_path}")
                all_valid = False
                continue
            text = file_path.read_text(encoding="utf-8")
            metrics = _print_script_metrics(code, text, expected_url=_extract_source_url(text))
            durations[code] = metrics.estimated_seconds
            if not metrics.is_valid:
                all_valid = False

        parity_ok, spread = check_duration_parity(durations)
        print(f"\nDuration spread across languages: {spread:.1f}s ({'OK' if parity_ok else 'NEEDS REGENERATION'})")
        return 0 if (all_valid and parity_ok) else 1

    if not input_file.exists():
        raise FileNotFoundError(f"English source script not found: {input_file}")

    original_raw = input_file.read_text(encoding="utf-8")
    if not original_raw.strip():
        raise ValueError("Original English script is empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    source_url = _extract_source_url(original_raw)

    api_key = os.getenv("GEMINI_API_KEY")
    client: Any | None = None

    def _ensure_client() -> Any:
        nonlocal client
        if client is None:
            if not api_key:
                raise ValueError("GEMINI_API_KEY missing. Check your .env file.")
            client = get_genai_client(api_key)
        return client

    # 1. Prepare clean, 55-65s English Reel script
    english_file = output_dir / "english_script.txt"
    english_check_raw = prepare_english_script(original_raw, client=None)
    if not validate_multilingual_script(english_check_raw, "english", expected_url=source_url).is_valid:
        english_ready = prepare_english_script(original_raw, client=_ensure_client())
    else:
        english_ready = english_check_raw

    english_file.write_text(english_ready, encoding="utf-8")
    print("[SUCCESS] English script saved.")

    # 2. Generate or refresh translations that are missing or fail 55-65s validation
    for code, language in LANGUAGES.items():
        output_file = output_dir / f"{code}_script.txt"
        needs_generation = args.force or not output_file.exists() or output_file.stat().st_size == 0

        if not needs_generation:
            existing_text = output_file.read_text(encoding="utf-8")
            existing_check = validate_multilingual_script(
                existing_text,
                code,
                expected_url=source_url,
            )
            if existing_check.is_valid:
                print(f"[SKIPPED] {language} script already meets 55-65s target.")
                continue
            print(
                f"[REGENERATING] Existing {language} script failed duration/format check "
                f"({'; '.join(existing_check.issues)})"
            )

        print(f"\nGenerating {language} script...")
        try:
            translated_script = translate_script(_ensure_client(), english_ready, language)
            output_file.write_text(translated_script, encoding="utf-8")
            print(f"[SUCCESS] {language} saved to {output_file}")
        except Exception as error:
            logging.exception("Failed to generate %s translation: %s", language, error)

    # 3. Print word counts, durations, and cross-language parity summary
    print("\n===================================")
    print(" MULTILINGUAL GENERATION SUMMARY")
    print("===================================")

    durations = {}
    all_successful = True

    for code in ("english", "hindi", "malayalam"):
        output_file = output_dir / f"{code}_script.txt"
        if output_file.exists() and output_file.stat().st_size > 0:
            content = output_file.read_text(encoding="utf-8")
            metrics = _print_script_metrics(code, content, expected_url=source_url)
            durations[code] = metrics.estimated_seconds
        else:
            print(f"[MISSING] {code.capitalize()} script not generated.")
            all_successful = False

    parity_ok, spread = check_duration_parity(durations)
    print(
        f"\nDuration parity spread: {spread:.1f}s "
        f"(max allowed {MAX_DURATION_SPREAD_SECONDS:.1f}s -> {'OK' if parity_ok else 'WARNING'})"
    )
    print("===================================\n")

    return 0 if all_successful else 1


if __name__ == "__main__":
    sys.exit(main())

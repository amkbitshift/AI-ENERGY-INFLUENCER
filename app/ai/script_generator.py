"""English Instagram Reel script generator tuned for 55-65 second spoken delivery."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv

try:
    from google import genai
except ImportError:  # pragma: no cover - allows offline tests without google-genai
    genai = None  # type: ignore[assignment]

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = "gemini-3.5-flash-lite"

TARGET_MIN_WORDS = 110
TARGET_MAX_WORDS = 130
TARGET_MIN_SECONDS = 50.0
TARGET_MAX_SECONDS = 68.0
ENGLISH_WORDS_PER_SECOND = 2.25
MAX_GENERATION_ATTEMPTS = 3

_STAGE_DIRECTION_RE = re.compile(
    r"^\*?\((?:Visual|विजुअल|ദൃശ്യം)\s*:.*?\)\*?$",
    flags=re.IGNORECASE,
)
_SPEAKER_PREFIX_RE = re.compile(
    r"^\*{0,2}(?:Presenter|प्रेजेंटर|അവതാരകൻ)\s*:?\*{0,2}\s*:?\s*",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+")


@dataclass(frozen=True)
class ScriptValidationResult:
    """Validation result for a generated Reel script."""

    is_valid: bool
    spoken_word_count: int
    total_word_count: int
    estimated_seconds: float
    issues: list[str]


def get_genai_client(api_key: str | None = None) -> Any:
    """Create a Gemini client using the configured API key."""
    if genai is None:
        raise ImportError(
            "google-genai is not installed. Install dependencies from requirements.txt."
        )
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY is missing from .env")
    return genai.Client(api_key=resolved_key)


def clean_for_word_count(text: str) -> str:
    """Strip URLs and markdown symbols just like the voice generator does."""
    cleaned = _URL_RE.sub("", text)
    cleaned = re.sub(r"[*#`]", "", cleaned)
    return cleaned.strip()


def count_words(text: str) -> int:
    """Count spoken words after removing URLs and markdown characters."""
    cleaned = clean_for_word_count(text)
    if not cleaned:
        return 0
    return len(cleaned.split())


def extract_script_sections(script_text: str) -> tuple[str, str, str]:
    """Extract ``(title, spoken_body, source)`` from a structured Reel script."""
    lines = [line.strip() for line in script_text.splitlines()]

    title_lines: list[str] = []
    body_lines: list[str] = []
    source_lines: list[str] = []

    section: str | None = None
    for line in lines:
        if not line or line == "---":
            continue

        normalized = re.sub(r"[*#`]", "", line).strip()
        upper = normalized.upper()

        if "TITLE:" in upper or "शीर्षक" in normalized or "ശീർഷകം" in normalized:
            section = "title"
            after = normalized.split(":", 1)[1].strip() if ":" in normalized else ""
            if after and not after.endswith(")"):
                title_lines.append(after)
            continue

        if upper == "SCRIPT:" or upper.startswith("SCRIPT:"):
            section = "script"
            after = normalized.split(":", 1)[1].strip() if ":" in normalized else ""
            if after:
                body_lines.append(after)
            continue

        if (
            upper.startswith("KEY FACTS:")
            or upper.startswith("UNVERIFIED OR MISSING INFORMATION:")
        ):
            section = "metadata"
            continue

        if "SOURCE:" in upper or "स्रोत" in normalized or "സ്രോതസ്സ്" in normalized:
            section = "source"
            after = normalized.split(":", 1)[1].strip() if ":" in normalized else ""
            if after and not after.endswith(")"):
                source_lines.append(after)
            continue

        if section == "title":
            # Stop title block if presenter narration begins without SCRIPT: header
            if _STAGE_DIRECTION_RE.match(line) or _SPEAKER_PREFIX_RE.match(line):
                section = "script"
            else:
                title_lines.append(normalized)
                section = "script"
                continue

        if section == "source":
            source_lines.append(normalized)
            continue

        if section == "script":
            if _STAGE_DIRECTION_RE.match(line):
                continue
            spoken = _SPEAKER_PREFIX_RE.sub("", line)
            spoken = re.sub(r"[*#`]", "", spoken).strip()
            if spoken:
                body_lines.append(spoken)

    return (
        " ".join(title_lines).strip(),
        "\n\n".join(body_lines).strip(),
        " ".join(source_lines).strip(),
    )


def format_clean_script(title: str, body: str, source: str) -> str:
    """Format a concise broadcast-ready script without non-spoken bloat."""
    return f"TITLE:\n{title.strip()}\n\nSCRIPT:\n{body.strip()}\n\nSOURCE:\n{source.strip()}\n"


def estimate_speaking_seconds(script_text: str, words_per_second: float = ENGLISH_WORDS_PER_SECOND) -> float:
    """Estimate voiceover duration in seconds for the full speakable script."""
    total_words = count_words(script_text)
    if total_words == 0 or words_per_second <= 0:
        return 0.0
    return round(total_words / words_per_second, 1)


def validate_english_script(
    script_text: str,
    expected_link: str | None = None,
    min_words: int = TARGET_MIN_WORDS,
    max_words: int = TARGET_MAX_WORDS,
) -> ScriptValidationResult:
    """Validate structure, cleanliness, word count, and source attribution."""
    title, body, source = extract_script_sections(script_text)
    spoken_words = count_words(body)
    total_words = count_words(script_text)
    est_seconds = estimate_speaking_seconds(script_text, ENGLISH_WORDS_PER_SECOND)

    issues: list[str] = []
    if not title:
        issues.append("Missing TITLE section.")
    if not body:
        issues.append("Missing spoken SCRIPT body.")
    if not source:
        issues.append("Missing SOURCE attribution.")
    if expected_link and expected_link not in script_text:
        issues.append(f"Missing original source URL: {expected_link}")
    if re.search(r"\((?:Visual|विजुअल|ദൃശ്യം)\s*:", script_text, flags=re.IGNORECASE):
        issues.append("Contains non-spoken stage directions.")
    if "KEY FACTS:" in script_text.upper() or "UNVERIFIED OR MISSING INFORMATION:" in script_text.upper():
        issues.append("Contains extra metadata sections that inflate voiceover duration.")
    if spoken_words < min_words or spoken_words > max_words:
        issues.append(
            f"Spoken SCRIPT word count is {spoken_words} (target: {min_words}-{max_words} words)."
        )

    return ScriptValidationResult(
        is_valid=len(issues) == 0,
        spoken_word_count=spoken_words,
        total_word_count=total_words,
        estimated_seconds=est_seconds,
        issues=issues,
    )


def build_english_prompt(article: dict[str, Any]) -> str:
    """Build the Gemini prompt for a 55-65s (110-130 word) English Reel script."""
    return f"""You are a professional science and energy technology presenter.

Create a tight, engaging Instagram Reel script designed for 55 to 65 seconds of spoken audio.

ARTICLE TITLE:
{article['title']}

ARTICLE SUMMARY:
{article['summary']}

SOURCE:
{article['source']}

ORIGINAL LINK:
{article['link']}

STRICT REQUIREMENTS:
1. The spoken narration inside SCRIPT: MUST be between {TARGET_MIN_WORDS} and {TARGET_MAX_WORDS} words.
2. Structure SCRIPT: with 4 natural spoken parts in complete sentences:
   - Opening hook (1-2 punchy sentences)
   - Clear technical explanation using accurate facts from the summary
   - Real-world relevance explaining why this matters
   - Engaging closing line
3. Explain the technology simply and accurately. Do NOT invent facts, numbers, or quotes.
4. Distinguish confirmed facts from predictions or claims, and do not overstate what the article proves.
5. Output ONLY spoken narration under SCRIPT: — NO visual/camera stage directions like "(Visual: ...)", NO "**Presenter:**" speaker labels, NO bullet lists, NO "KEY FACTS:" or "UNVERIFIED" sections, and NO emojis.
6. Preserve exact source attribution and the original URL under SOURCE:.

Return strictly in this exact format:
TITLE:
<Short engaging title>

SCRIPT:
<{TARGET_MIN_WORDS}-{TARGET_MAX_WORDS} words of pure spoken narration>

SOURCE:
{article['source']} ({article['link']})
"""


def _build_refinement_prompt(
    draft_script: str,
    validation: ScriptValidationResult,
    article: dict[str, Any],
) -> str:
    issues_text = "\n".join(f"- {issue}" for issue in validation.issues)
    return f"""Revise the following Instagram Reel script so it passes every check below.

PROBLEMS TO FIX:
{issues_text}

REQUIREMENTS:
1. Keep the spoken SCRIPT: strictly between {TARGET_MIN_WORDS} and {TARGET_MAX_WORDS} words (currently {validation.spoken_word_count} words) so it lasts 55-65 seconds.
2. Preserve all key technical facts, numbers, opening hook, explanation, real-world relevance, and closing line in complete sentences (never truncate mid-sentence).
3. Remove any "(Visual: ...)" stage directions, "**Presenter:**" labels, bullet lists, or extra metadata sections.
4. Preserve SOURCE: {article['source']} ({article['link']}).
5. Return ONLY the revised TITLE:, SCRIPT:, and SOURCE: sections.

DRAFT SCRIPT:
{draft_script}
"""


def generate_script(article: dict[str, Any], client: Any | None = None) -> str:
    """Generate and validate a concise 55-65 second English Reel script."""
    active_client = client or get_genai_client()
    prompt = build_english_prompt(article)
    last_text = ""

    try:
        for attempt in range(MAX_GENERATION_ATTEMPTS):
            response = active_client.models.generate_content(
                model=MODEL,
                contents=prompt,
            )
            if not getattr(response, "text", None):
                raise ValueError("Gemini returned an empty response")

            raw_text = response.text.strip()
            title, body, source = extract_script_sections(raw_text)
            if title and body:
                resolved_source = source or f"{article['source']} ({article['link']})"
                candidate = format_clean_script(title, body, resolved_source)
            else:
                candidate = raw_text

            validation = validate_english_script(candidate, expected_link=article.get("link"))
            last_text = candidate

            if validation.is_valid:
                logger.info(
                    "Generated English script: %d spoken words (%d total, ~%.1fs).",
                    validation.spoken_word_count,
                    validation.total_word_count,
                    validation.estimated_seconds,
                )
                return candidate

            logger.warning(
                "Attempt %d/%d validation issues: %s",
                attempt + 1,
                MAX_GENERATION_ATTEMPTS,
                "; ".join(validation.issues),
            )
            if attempt < MAX_GENERATION_ATTEMPTS - 1:
                prompt = _build_refinement_prompt(candidate, validation, article)

        logger.warning(
            "Returning best English script after %d attempts (%d spoken words, ~%.1fs).",
            MAX_GENERATION_ATTEMPTS,
            validate_english_script(last_text, expected_link=article.get("link")).spoken_word_count,
            estimate_speaking_seconds(last_text, ENGLISH_WORDS_PER_SECOND),
        )
        return last_text

    except Exception:
        logger.exception("Gemini script generation failed")
        raise

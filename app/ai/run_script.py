"""CLI runner for generating the primary English energy-news Reel script."""

import json
import logging
from pathlib import Path

from app.ai.script_generator import (
    count_words,
    estimate_speaking_seconds,
    extract_script_sections,
    generate_script,
)

logging.basicConfig(level=logging.INFO)

NEWS_FILE = Path("output/news_articles.json")
OUTPUT_FILE = Path("output/generated_script.txt")


def main():
    if not NEWS_FILE.exists():
        raise FileNotFoundError("News articles not found. Run the news collector first.")

    with NEWS_FILE.open("r", encoding="utf-8") as file:
        articles = json.load(file)

    if not articles:
        raise ValueError("No news articles available.")

    # Prefer articles related to our four main topics.
    preferred = [
        article for article in articles
        if article["category"] != "General Energy Technology"
    ]

    selected = preferred[0] if preferred else articles[0]

    print("\nSELECTED NEWS:")
    print(selected["title"])
    print("Source:", selected["source"])
    print("Category:", selected["category"])

    print("\nGenerating AI script...")

    script = generate_script(selected)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(script, encoding="utf-8")

    _, body, _ = extract_script_sections(script)
    spoken_words = count_words(body)
    total_words = count_words(script)
    est_seconds = estimate_speaking_seconds(script)

    print("\nSCRIPT GENERATED SUCCESSFULLY!")
    print(script)
    print(
        f"Word count -> SCRIPT: {spoken_words} words | "
        f"Total spoken: {total_words} words (~{est_seconds:.1f}s)"
    )
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

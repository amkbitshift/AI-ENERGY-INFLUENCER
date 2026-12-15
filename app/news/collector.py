
import json
import logging
from pathlib import Path
from datetime import datetime, timezone

import feedparser

logger = logging.getLogger(__name__)

FEEDS = {
    "EIA Today in Energy": "https://www.eia.gov/rss/todayinenergy.xml",
    "US Department of Energy": "https://www.energy.gov/rss/newsroom.xml",
}

KEYWORDS = {
    "AI Seismic Imaging": [
        "seismic", "subsurface imaging", "geophysical", "seismic imaging"
    ],
    "Autonomous Drilling": [
        "autonomous drilling", "drilling automation", "robotic drilling"
    ],
    "Geothermal Mapping": [
        "geothermal", "geothermal mapping", "enhanced geothermal"
    ],
    "Grid-Scale Energy Storage": [
        "grid-scale storage", "energy storage", "battery storage",
        "grid storage"
    ],
}


def classify_article(title, summary):
    text = f"{title} {summary}".lower()

    for category, keywords in KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return category

    return "General Energy Technology"


def collect_news():
    articles = []
    seen_links = set()

    for source, feed_url in FEEDS.items():
        try:
            logger.info("Reading feed: %s", source)
            feed = feedparser.parse(feed_url)

            if feed.bozo and not feed.entries:
                logger.warning("Could not read feed: %s", source)
                continue

            for entry in feed.entries:
                link = entry.get("link", "").strip()

                if not link or link in seen_links:
                    continue

                seen_links.add(link)

                title = entry.get("title", "Untitled")
                summary = entry.get("summary", "")

                articles.append({
                    "title": title,
                    "summary": summary,
                    "link": link,
                    "source": source,
                    "published": entry.get("published", ""),
                    "category": classify_article(title, summary),
                    "collected_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                })

        except Exception:
            logger.exception("Error collecting from %s", source)

    return articles


def save_news(articles):
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "news_articles.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(articles, file, indent=4, ensure_ascii=False)

    logger.info("Saved %d articles to %s", len(articles), output_file)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    news = collect_news()
    save_news(news)

    print(f"\nCollected {len(news)} articles.")

    for article in news[:10]:
        print(f"\nTitle: {article['title']}")
        print(f"Source: {article['source']}")
        print(f"Category: {article['category']}")
        print(f"Link: {article['link']}")

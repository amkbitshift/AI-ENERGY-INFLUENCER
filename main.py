import logging
from config import PROJECT_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def main():
    logger.info("Starting %s", PROJECT_NAME)
    logger.info("AI Energy Influencer pipeline is ready!")


if __name__ == "__main__":
    main()
"""Generate Model Card, Dataset Documentation, and consolidated Evaluation Summary."""

from underwriting.reporting.model_card import generate_model_card_and_reports
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.generate_reports")


def main() -> None:
    """Execute Phase 11 report & Model Card generation."""
    result = generate_model_card_and_reports()
    for name, path in result["paths"].items():
        logger.info("Generated [%s]: %s", name, path)


if __name__ == "__main__":
    main()

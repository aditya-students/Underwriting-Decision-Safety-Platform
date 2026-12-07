"""Structured logging helpers for consistent platform observability."""

import logging
import os
import sys


def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """Create or retrieve a configured logger without duplicate handlers.

    Args:
        name: Module or component logger name.
        level: Optional log level override (e.g. "INFO", "DEBUG"). Defaults to
            the ``LOG_LEVEL`` environment variable or ``INFO``.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    resolved_level = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    numeric_level = getattr(logging, resolved_level, logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric_level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger

"""Verify or download the UCI Statlog German Credit dataset into data/raw/.

Never overwrites existing raw files unless ``--force`` is explicitly passed.
If automated download fails, prints clear manual download instructions.
"""

import argparse
import sys
from pathlib import Path

import httpx

from underwriting.data.loader import compute_file_sha256
from underwriting.utils.config import get_project_root, load_app_config
from underwriting.utils.logging import get_logger

logger = get_logger("scripts.download_data")

UCI_FILES: dict[str, str] = {
    "german.data": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    ),
    "german.doc": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.doc"
    ),
}

MANUAL_DOWNLOAD_INSTRUCTIONS = """
Manual Download Procedure:
1. Visit: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
2. Click 'Download' to retrieve the dataset archive.
3. Extract 'german.data' and 'german.doc'.
4. Place both files inside: {raw_dir}
5. Run: python scripts/validate_data.py
""".strip()


def ensure_raw_dataset(raw_dir: Path | None = None, force: bool = False) -> dict[str, Path]:
    """Ensure ``german.data`` and ``german.doc`` exist in ``data/raw/``."""
    cfg = load_app_config()
    target_dir = raw_dir or (get_project_root() / Path(cfg.paths.raw_data_file).parent)
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    for filename, url in UCI_FILES.items():
        dest = target_dir / filename
        if dest.exists() and not force:
            sha = compute_file_sha256(dest)
            logger.info("Preserving existing raw file %s (sha256=%s...)", dest, sha[:12])
            saved[filename] = dest
            continue

        logger.info("Downloading %s from %s", filename, url)
        try:
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.error("Failed to download %s: %s", filename, exc)
            print(MANUAL_DOWNLOAD_INSTRUCTIONS.format(raw_dir=target_dir), file=sys.stderr)
            raise SystemExit(1) from exc

        dest.write_bytes(response.content)
        logger.info("Downloaded %s (%d bytes)", dest, dest.stat().st_size)
        saved[filename] = dest

    return saved


def main() -> None:
    """CLI entrypoint for dataset verification/download."""
    parser = argparse.ArgumentParser(
        description="Verify or download the UCI Statlog German Credit dataset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist in data/raw/.",
    )
    args = parser.parse_args()
    ensure_raw_dataset(force=args.force)


if __name__ == "__main__":
    main()

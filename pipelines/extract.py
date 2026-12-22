"""EXTRACT stage of the MedTech Manufacturing ETL Pipeline.

Supports reading a single raw CSV dataset or multiple incremental CSV drops,
validating schema presence, and attaching source-file lineage metadata.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from utils.config import RAW_DATA_DIR, RAW_REQUIRED_COLUMNS

logger = logging.getLogger(__name__)


class ExtractionError(Exception):
    """Raised when raw data extraction fails or schema validation is violated."""


def validate_raw_schema(df: pd.DataFrame, source_name: str) -> None:
    """Ensure required raw manufacturing columns exist in the extracted file."""
    normalized_cols = {c.strip() for c in df.columns}
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in normalized_cols]
    if missing:
        raise ExtractionError(
            f"File '{source_name}' is missing required columns: {missing}"
        )


def extract_csv(file_path: Path | str) -> pd.DataFrame:
    """Extract records from a single raw CSV file with schema verification."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    try:
        # Read as strings initially so Transform stage handles mixed formats safely
        df = pd.read_csv(path, dtype=str, keep_default_na=True)
    except Exception as exc:
        raise ExtractionError(f"Failed to read CSV file '{path}': {exc}") from exc

    df.columns = [col.strip() for col in df.columns]
    validate_raw_schema(df, path.name)
    df["_source_file"] = path.name

    logger.info("Extracted %d raw rows from %s", len(df), path.name)
    return df


def extract_all_raw_files(
    file_paths: Optional[Iterable[Path | str]] = None,
    raw_dir: Optional[Path | str] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Extract and concatenate one or more raw CSV manufacturing files.

    If `file_paths` is not supplied, discovers all `*.csv` files inside `raw_dir`
    (defaulting to `data/raw/`), sorted alphabetically for reproducible ingestion.
    """
    if file_paths is not None:
        targets = [Path(p) for p in file_paths]
    else:
        directory = Path(raw_dir) if raw_dir else RAW_DATA_DIR
        if not directory.exists():
            raise FileNotFoundError(f"Raw data directory does not exist: {directory}")
        targets = sorted(directory.glob("*.csv"))

    if not targets:
        raise ExtractionError("No raw CSV files found to extract.")

    frames: list[pd.DataFrame] = []
    source_names: list[str] = []

    for path in targets:
        frame = extract_csv(path)
        frames.append(frame)
        source_names.append(path.name)

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        "Extraction complete: %d total rows across %d file(s): %s",
        len(combined),
        len(source_names),
        ", ".join(source_names),
    )
    return combined, source_names

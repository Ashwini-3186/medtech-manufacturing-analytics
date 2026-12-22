"""LOAD stage of the MedTech Manufacturing ETL Pipeline.

Persists cleaned manufacturing data incrementally into SQLite (avoiding duplicate
Production IDs) and writes an updated processed CSV snapshot for traceability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from database.database import MedTechDatabase
from utils.config import DEFAULT_CLEANED_CSV, ensure_directories

logger = logging.getLogger(__name__)


def load_to_database(
    cleaned_df: pd.DataFrame,
    db: MedTechDatabase,
    save_processed_csv: bool = True,
    processed_csv_path: Optional[Path] = None,
) -> dict[str, int | str]:
    """Load cleaned production records incrementally into SQLite.

    Args:
        cleaned_df: Validated and transformed manufacturing DataFrame.
        db: Initialized `MedTechDatabase` instance.
        save_processed_csv: When True, writes a CSV copy from the live DB table
            so `data/processed/` always reflects the deduplicated warehouse state.
        processed_csv_path: Optional override path for the processed CSV snapshot.

    Returns:
        Dictionary containing inserted/skipped counts and processed CSV path.
    """
    ensure_directories()
    inserted, skipped = db.insert_production_records_incremental(cleaned_df)

    csv_out = ""
    if save_processed_csv:
        out_path = Path(processed_csv_path) if processed_csv_path else DEFAULT_CLEANED_CSV
        out_path.parent.mkdir(parents=True, exist_ok=True)
        full_db_df = db.fetch_production_records()
        full_db_df.to_csv(out_path, index=False)
        csv_out = str(out_path)
        logger.info("Updated processed CSV snapshot (%d rows) at %s", len(full_db_df), out_path)

    return {
        "records_inserted": int(inserted),
        "records_skipped_existing": int(skipped),
        "processed_csv_path": csv_out,
    }

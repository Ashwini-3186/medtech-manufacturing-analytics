"""End-to-end ETL Pipeline Orchestrator for MedTech Manufacturing Analytics.

Coordinates:
1. Extract raw CSV file(s)
2. Pre-cleaning Data Quality validation (RAW stage)
3. Transform (clean, standardize, deduplicate, engineer KPIs)
4. Post-cleaning Data Quality validation (CLEANED stage)
5. Incremental Load into SQLite + processed CSV snapshot
6. Audit logging (`pipeline_runs` and `data_quality_reports` tables + JSON summary)
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from database.database import MedTechDatabase
from pipelines.extract import extract_all_raw_files
from pipelines.load import load_to_database
from pipelines.transform import transform_manufacturing_data
from utils.config import DEFAULT_DB_PATH, DEFAULT_DQ_REPORT_JSON, ensure_directories
from utils.data_validation import (
    format_quality_summary,
    run_data_quality_checks,
    save_validation_report,
)

logger = logging.getLogger(__name__)


def run_etl_pipeline(
    file_paths: Optional[Iterable[Path | str]] = None,
    raw_dir: Optional[Path | str] = None,
    db_path: Optional[Path | str] = None,
    save_processed_csv: bool = True,
    dq_report_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute the complete Extract -> Validate -> Transform -> Validate -> Load pipeline."""
    ensure_directories()
    start_time = time.perf_counter()
    run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    db = MedTechDatabase(db_path=db_path or DEFAULT_DB_PATH)

    source_files_str = ""
    try:
        # 1. EXTRACT
        raw_df, source_names = extract_all_raw_files(file_paths=file_paths, raw_dir=raw_dir)
        source_files_str = ", ".join(source_names)

        # 2. VALIDATE RAW DATA
        raw_dq_report = run_data_quality_checks(raw_df, stage="RAW")
        logger.info("\n%s", format_quality_summary(raw_dq_report))

        # 3. TRANSFORM
        cleaned_df, transform_metrics = transform_manufacturing_data(raw_df)

        # 4. VALIDATE CLEANED DATA
        cleaned_dq_report = run_data_quality_checks(cleaned_df, stage="CLEANED")
        logger.info("\n%s", format_quality_summary(cleaned_dq_report))

        # 5. LOAD (INCREMENTAL)
        load_metrics = load_to_database(
            cleaned_df=cleaned_df,
            db=db,
            save_processed_csv=save_processed_csv,
        )

        duration_seconds = round(time.perf_counter() - start_time, 3)

        run_stats = {
            "run_timestamp": run_timestamp,
            "source_files": source_files_str,
            "status": "SUCCESS",
            "records_extracted": transform_metrics["records_extracted"],
            "records_after_cleaning": transform_metrics["records_after_cleaning"],
            "duplicates_removed": transform_metrics["duplicates_removed"],
            "invalid_values_fixed": transform_metrics["invalid_values_fixed"],
            "missing_values_imputed": transform_metrics["missing_values_imputed"],
            "records_inserted": load_metrics["records_inserted"],
            "records_skipped_existing": load_metrics["records_skipped_existing"],
            "duration_seconds": duration_seconds,
            "notes": (
                f"Quality score improved from {raw_dq_report['quality_score_pct']:.2f}% "
                f"to {cleaned_dq_report['quality_score_pct']:.2f}%."
            ),
        }

        # 6. AUDIT LOGGING
        run_id = db.log_pipeline_run(run_stats)
        db.log_data_quality_report(raw_dq_report, run_id=run_id)
        db.log_data_quality_report(cleaned_dq_report, run_id=run_id)
        report_file = save_validation_report(
            raw_report=raw_dq_report,
            cleaned_report=cleaned_dq_report,
            output_path=dq_report_path or DEFAULT_DQ_REPORT_JSON,
        )

        logger.info(
            "ETL run #%d completed in %.2fs | Inserted=%d | Skipped=%d",
            run_id,
            duration_seconds,
            load_metrics["records_inserted"],
            load_metrics["records_skipped_existing"],
        )

        return {
            "run_id": run_id,
            "stats": run_stats,
            "raw_dq_report": raw_dq_report,
            "cleaned_dq_report": cleaned_dq_report,
            "processed_csv_path": load_metrics["processed_csv_path"],
            "dq_report_path": str(report_file),
        }

    except Exception as exc:
        duration_seconds = round(time.perf_counter() - start_time, 3)
        logger.exception("ETL pipeline failed after %.2fs: %s", duration_seconds, exc)
        db.log_pipeline_run(
            {
                "run_timestamp": run_timestamp,
                "source_files": source_files_str or "N/A",
                "status": "FAILED",
                "duration_seconds": duration_seconds,
                "notes": str(exc),
            }
        )
        raise

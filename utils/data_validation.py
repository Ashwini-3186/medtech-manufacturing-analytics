"""Automated Data Quality Validation Framework.

Performs rule-based quality checks on both raw and cleaned manufacturing
datasets and generates structured JSON & human-readable summary reports.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from utils.config import DEFAULT_DQ_REPORT_JSON, ensure_directories

logger = logging.getLogger(__name__)


def _to_numeric_series(series: pd.Series) -> pd.Series:
    """Safely parse potentially formatted numeric strings (e.g., '$1,200.50', '45 min')."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .str.replace(r"\b(min|mins|minutes|kg|usd)\b", "", case=False, regex=True)
        .str.strip()
    )
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "none": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Return the first matching column name from candidates."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def run_data_quality_checks(df: pd.DataFrame, stage: str = "RAW") -> dict[str, Any]:
    """Execute automated data quality checks on a raw or cleaned DataFrame.

    Checks performed:
    - Missing value detection (per column and total)
    - Duplicate record detection (exact duplicates and duplicate Production IDs)
    - Invalid production quantity detection (<= 0 or unparseable)
    - Negative downtime detection (< 0)
    - Incorrect defect quantity detection (< 0 or > units produced)
    - Negative production cost or raw material detection (< 0)

    Args:
        df: Manufacturing DataFrame (raw CSV schema or cleaned DB schema).
        stage: Label such as 'RAW' or 'CLEANED'.

    Returns:
        Structured dictionary report suitable for JSON persistence and UI display.
    """
    total_records = int(len(df))
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    if total_records == 0:
        return {
            "report_timestamp": timestamp,
            "stage": stage.upper(),
            "total_records": 0,
            "missing_values_count": 0,
            "missing_by_column": {},
            "duplicate_rows_count": 0,
            "duplicate_ids_count": 0,
            "duplicate_records_count": 0,
            "invalid_production_qty_count": 0,
            "negative_downtime_count": 0,
            "incorrect_defect_qty_count": 0,
            "negative_cost_or_material_count": 0,
            "total_issue_cells": 0,
            "quality_score_pct": 100.0,
            "checks_passed": True,
        }

    # Resolve schema column aliases (raw CSV vs cleaned DB)
    col_id = _resolve_column(df, ["Production ID", "production_id"])
    col_units = _resolve_column(df, ["Units Produced", "units_produced"])
    col_defects = _resolve_column(df, ["Defective Units", "defective_units"])
    col_downtime = _resolve_column(df, ["Machine Downtime", "machine_downtime_minutes"])
    col_material = _resolve_column(df, ["Raw Material Consumption", "raw_material_consumption_kg"])
    col_cost = _resolve_column(df, ["Production Cost", "production_cost_usd"])

    # 1. Missing value detection
    missing_by_column = {
        col: int(cnt) for col, cnt in df.isna().sum().to_dict().items() if int(cnt) > 0
    }
    missing_values_count = int(sum(missing_by_column.values()))

    # 2. Duplicate record detection
    duplicate_rows_count = int(df.duplicated().sum())
    if col_id:
        normalized_ids = df[col_id].astype(str).str.strip().str.upper()
        duplicate_ids_count = int(normalized_ids.duplicated().sum())
    else:
        duplicate_ids_count = duplicate_rows_count
    duplicate_records_count = max(duplicate_rows_count, duplicate_ids_count)

    # 3. Invalid production quantity detection (<= 0)
    units_num = _to_numeric_series(df[col_units]) if col_units else pd.Series(dtype=float)
    if col_units:
        invalid_production_qty_count = int((units_num.notna() & (units_num <= 0)).sum())
    else:
        invalid_production_qty_count = 0

    # 4. Negative downtime detection (< 0)
    if col_downtime:
        downtime_num = _to_numeric_series(df[col_downtime])
        negative_downtime_count = int((downtime_num.notna() & (downtime_num < 0)).sum())
    else:
        negative_downtime_count = 0

    # 5. Incorrect defect quantity detection (< 0 or > units produced)
    if col_defects:
        defects_num = _to_numeric_series(df[col_defects])
        neg_defects = defects_num.notna() & (defects_num < 0)
        if col_units:
            exceeds_units = (
                defects_num.notna()
                & units_num.notna()
                & (units_num > 0)
                & (defects_num > units_num)
            )
            incorrect_defect_qty_count = int((neg_defects | exceeds_units).sum())
        else:
            incorrect_defect_qty_count = int(neg_defects.sum())
    else:
        incorrect_defect_qty_count = 0

    # 6. Negative cost or raw material detection (< 0)
    neg_cost = 0
    neg_mat = 0
    if col_cost:
        cost_num = _to_numeric_series(df[col_cost])
        neg_cost = int((cost_num.notna() & (cost_num < 0)).sum())
    if col_material:
        mat_num = _to_numeric_series(df[col_material])
        neg_mat = int((mat_num.notna() & (mat_num < 0)).sum())
    negative_cost_or_material_count = neg_cost + neg_mat

    # Overall quality score (percentage of issue-free records relative to cells/rows)
    total_issue_events = (
        missing_values_count
        + duplicate_records_count
        + invalid_production_qty_count
        + negative_downtime_count
        + incorrect_defect_qty_count
        + negative_cost_or_material_count
    )
    quality_score_pct = round(
        max(0.0, 100.0 * (1.0 - (total_issue_events / max(total_records * 3.0, 1.0)))),
        2,
    )
    if total_issue_events == 0:
        quality_score_pct = 100.0

    report: dict[str, Any] = {
        "report_timestamp": timestamp,
        "stage": stage.upper(),
        "total_records": total_records,
        "missing_values_count": missing_values_count,
        "missing_by_column": missing_by_column,
        "duplicate_rows_count": duplicate_rows_count,
        "duplicate_ids_count": duplicate_ids_count,
        "duplicate_records_count": duplicate_records_count,
        "invalid_production_qty_count": invalid_production_qty_count,
        "negative_downtime_count": negative_downtime_count,
        "incorrect_defect_qty_count": incorrect_defect_qty_count,
        "negative_cost_or_material_count": negative_cost_or_material_count,
        "total_issue_events": total_issue_events,
        "quality_score_pct": quality_score_pct,
        "checks_passed": bool(
            duplicate_records_count == 0
            and invalid_production_qty_count == 0
            and negative_downtime_count == 0
            and incorrect_defect_qty_count == 0
            and negative_cost_or_material_count == 0
            and missing_values_count == 0
        ),
    }
    return report


def save_validation_report(
    raw_report: dict[str, Any],
    cleaned_report: dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    """Write combined before/after data quality validation report to JSON."""
    ensure_directories()
    out = Path(output_path) if output_path else DEFAULT_DQ_REPORT_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "raw_data_quality": raw_report,
        "cleaned_data_quality": cleaned_report,
        "improvement_summary": {
            "quality_score_before_pct": raw_report.get("quality_score_pct", 0.0),
            "quality_score_after_pct": cleaned_report.get("quality_score_pct", 0.0),
            "issues_before": raw_report.get("total_issue_events", 0),
            "issues_after": cleaned_report.get("total_issue_events", 0),
        },
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved data quality summary report to %s", out)
    return out


def format_quality_summary(report: dict[str, Any]) -> str:
    """Return a clean multi-line console summary of a validation report."""
    status_label = "PASS" if report.get("checks_passed") else "ISSUES DETECTED"
    lines = [
        f"--- Data Quality Report [{report.get('stage', 'UNKNOWN')}] ({status_label}) ---",
        f"  Total Records              : {report.get('total_records', 0):,}",
        f"  Missing Values             : {report.get('missing_values_count', 0):,}",
        f"  Duplicate Records / IDs    : {report.get('duplicate_records_count', 0):,}",
        f"  Invalid Production Qty     : {report.get('invalid_production_qty_count', 0):,}",
        f"  Negative Downtime          : {report.get('negative_downtime_count', 0):,}",
        f"  Incorrect Defect Qty       : {report.get('incorrect_defect_qty_count', 0):,}",
        f"  Negative Cost/Material     : {report.get('negative_cost_or_material_count', 0):,}",
        f"  Overall Quality Score      : {report.get('quality_score_pct', 0.0):.2f}%",
    ]
    return "\n".join(lines)

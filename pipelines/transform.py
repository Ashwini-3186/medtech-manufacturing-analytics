"""TRANSFORM stage of the MedTech Manufacturing ETL Pipeline.

Cleans raw manufacturing records, fixes inconsistent data types and formatting,
removes duplicates, imputes missing values, corrects invalid out-of-range
values, standardizes categorical labels, and engineers analytical KPIs.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from utils.config import (
    MANUFACTURING_UNITS,
    PRODUCT_CATALOG,
    SHIFT_DURATION_MINUTES,
    STATUS_NORMALIZATION_MAP,
)

logger = logging.getLogger(__name__)

# Lookup dictionaries for case-insensitive canonical standardization
_CANONICAL_PRODUCTS = {name.lower(): name for name in PRODUCT_CATALOG.keys()}
_CANONICAL_UNITS = {name.lower(): name for name in MANUFACTURING_UNITS.keys()}
_MACHINE_TO_UNIT = {
    machine: unit
    for unit, meta in MANUFACTURING_UNITS.items()
    for machine in meta["machines"]
}


def _parse_numeric_column(series: pd.Series) -> pd.Series:
    """Convert formatted numeric strings (currency, commas, units) into floats."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .str.replace(r"\b(min|mins|minutes|kg|usd)\b", "", case=False, regex=True)
        .str.strip()
    )
    cleaned = cleaned.replace(
        {"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "none": np.nan, "NULL": np.nan}
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed ISO (YYYY-MM-DD), slash (YYYY/MM/DD), and DD/MM/YYYY date strings."""
    raw = series.astype(str).str.strip()
    # Try ISO first (fastest & unambiguous)
    parsed = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")

    # Fallback for YYYY/MM/DD
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(raw.loc[mask], format="%Y/%m/%d", errors="coerce")

    # Fallback for DD/MM/YYYY
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(raw.loc[mask], format="%d/%m/%Y", errors="coerce")

    # General fallback for any remaining valid date format
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(raw.loc[mask], errors="coerce", dayfirst=True)

    return parsed


def _standardize_product_name(val: Any) -> str:
    """Normalize casing/spacing of Product Name against canonical catalog."""
    if pd.isna(val):
        return "Unknown Device"
    s = " ".join(str(val).strip().split())
    return _CANONICAL_PRODUCTS.get(s.lower(), s.title())


def _standardize_unit_name(val: Any) -> str:
    """Normalize casing/spacing of Manufacturing Unit."""
    if pd.isna(val):
        return "Unknown Site"
    s = " ".join(str(val).strip().split())
    return _CANONICAL_UNITS.get(s.lower(), s)


def _standardize_inspection_status(val: Any) -> str:
    """Normalize Quality Inspection Status values into canonical labels."""
    if pd.isna(val):
        return ""
    s = " ".join(str(val).strip().lower().split())
    return STATUS_NORMALIZATION_MAP.get(s, s.title())


def transform_manufacturing_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, standardize, validate, and enrich raw manufacturing data.

    Args:
        raw_df: Raw DataFrame produced by `extract.py`.

    Returns:
        Tuple of (cleaned_df matching SQLite schema, transformation_metrics dict).
    """
    if raw_df.empty:
        return pd.DataFrame(), {
            "records_extracted": 0,
            "duplicates_removed": 0,
            "invalid_values_fixed": 0,
            "missing_values_imputed": 0,
            "records_dropped_unrecoverable": 0,
            "records_after_cleaning": 0,
        }

    df = raw_df.copy()
    records_extracted = len(df)
    invalid_values_fixed = 0
    missing_values_imputed = 0

    # Ensure lineage column exists
    if "_source_file" not in df.columns:
        df["_source_file"] = "unknown_source.csv"

    # Rename columns to clean snake_case DB schema names
    rename_map = {
        "Production ID": "production_id",
        "Product Name": "product_name",
        "Production Date": "production_date",
        "Manufacturing Unit": "manufacturing_unit",
        "Machine ID": "machine_id",
        "Units Produced": "units_produced",
        "Defective Units": "defective_units",
        "Machine Downtime": "machine_downtime_minutes",
        "Raw Material Consumption": "raw_material_consumption_kg",
        "Quality Inspection Status": "quality_inspection_status",
        "Production Cost": "production_cost_usd",
        "_source_file": "source_file",
    }
    df = df.rename(columns=rename_map)

    # 1. Clean identifiers and drop rows lacking a Production ID
    df["production_id"] = df["production_id"].astype(str).str.strip().str.upper()
    df = df[df["production_id"].notna() & (~df["production_id"].isin(["", "NAN", "NONE"]))]
    records_dropped_unrecoverable = records_extracted - len(df)

    # 2. Standardize categorical columns
    df["product_name"] = df["product_name"].apply(_standardize_product_name)
    df["machine_id"] = df["machine_id"].astype(str).str.strip().str.upper()
    df["manufacturing_unit"] = df["manufacturing_unit"].apply(_standardize_unit_name)
    # Repair missing/unknown unit from known machine mapping
    unknown_unit_mask = df["manufacturing_unit"].isin(["", "Unknown Site", "Nan", "None"])
    if unknown_unit_mask.any():
        df.loc[unknown_unit_mask, "manufacturing_unit"] = (
            df.loc[unknown_unit_mask, "machine_id"].map(_MACHINE_TO_UNIT).fillna("Unknown Site")
        )
        missing_values_imputed += int(unknown_unit_mask.sum())

    df["product_category"] = df["product_name"].map(
        lambda name: PRODUCT_CATALOG.get(name, {}).get("category", "Other Medical Device")
    )
    df["quality_inspection_status"] = df["quality_inspection_status"].apply(_standardize_inspection_status)

    # 3. Parse and clean dates
    parsed_dates = _parse_mixed_dates(df["production_date"])
    bad_date_mask = parsed_dates.isna()
    if bad_date_mask.any():
        records_dropped_unrecoverable += int(bad_date_mask.sum())
        df = df.loc[~bad_date_mask].copy()
        parsed_dates = parsed_dates.loc[~bad_date_mask]
    df["production_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # 4. Remove duplicate records (exact duplicates first, then duplicate Production IDs)
    before_dedup = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["production_id"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # 5. Parse numeric columns safely
    numeric_cols = [
        "units_produced",
        "defective_units",
        "machine_downtime_minutes",
        "raw_material_consumption_kg",
        "production_cost_usd",
    ]
    for col in numeric_cols:
        df[col] = _parse_numeric_column(df[col])

    # 6. Handle invalid & out-of-range numeric values before imputation
    # Invalid Units Produced (<= 0)
    bad_units = df["units_produced"].notna() & (df["units_produced"] <= 0)
    if bad_units.any():
        invalid_values_fixed += int(bad_units.sum())
        df.loc[bad_units, "units_produced"] = np.nan

    # Negative Machine Downtime (< 0) -> clamp to abs or NaN (use NaN to impute median cleanly)
    bad_downtime = df["machine_downtime_minutes"].notna() & (df["machine_downtime_minutes"] < 0)
    if bad_downtime.any():
        invalid_values_fixed += int(bad_downtime.sum())
        df.loc[bad_downtime, "machine_downtime_minutes"] = np.nan

    # Negative Raw Material Consumption or Production Cost (< 0)
    bad_material = df["raw_material_consumption_kg"].notna() & (df["raw_material_consumption_kg"] < 0)
    if bad_material.any():
        invalid_values_fixed += int(bad_material.sum())
        df.loc[bad_material, "raw_material_consumption_kg"] = np.nan

    bad_cost = df["production_cost_usd"].notna() & (df["production_cost_usd"] < 0)
    if bad_cost.any():
        invalid_values_fixed += int(bad_cost.sum())
        df.loc[bad_cost, "production_cost_usd"] = np.nan

    # Negative Defective Units (< 0)
    bad_defects_neg = df["defective_units"].notna() & (df["defective_units"] < 0)
    if bad_defects_neg.any():
        invalid_values_fixed += int(bad_defects_neg.sum())
        df.loc[bad_defects_neg, "defective_units"] = np.nan

    # 7. Impute missing values using product-group medians (fallback to global median)
    for col in [
        "units_produced",
        "machine_downtime_minutes",
        "raw_material_consumption_kg",
        "production_cost_usd",
    ]:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            group_medians = df.groupby("product_name")[col].transform("median")
            df[col] = df[col].fillna(group_medians)
            global_median = df[col].median()
            if pd.isna(global_median):
                global_median = 100.0 if col == "units_produced" else 0.0
            df[col] = df[col].fillna(global_median)
            missing_values_imputed += missing_count

    # Enforce integer & positive constraint on units_produced
    df["units_produced"] = df["units_produced"].round().clip(lower=1).astype(int)

    # Cap defective_units > units_produced before imputing missing defects
    bad_defects_high = df["defective_units"].notna() & (df["defective_units"] > df["units_produced"])
    if bad_defects_high.any():
        invalid_values_fixed += int(bad_defects_high.sum())
        df.loc[bad_defects_high, "defective_units"] = np.nan

    missing_defects = int(df["defective_units"].isna().sum())
    if missing_defects > 0:
        valid_rate_df = df.dropna(subset=["defective_units"])
        if not valid_rate_df.empty:
            # Vectorized aggregation (compatible with all Pandas 2.x versions)
            grouped = valid_rate_df.groupby("product_name")[
                ["defective_units", "units_produced"]
            ].sum()
            product_rates = (
                grouped["defective_units"] / grouped["units_produced"].clip(lower=1)
            ).to_dict()
            global_rate = valid_rate_df["defective_units"].sum() / max(
                valid_rate_df["units_produced"].sum(), 1
            )
        else:
            product_rates = {}
            global_rate = 0.02

        est_defects = (
            df.loc[df["defective_units"].isna(), "product_name"]
            .map(lambda p: product_rates.get(p, global_rate))
            .fillna(global_rate)
            * df.loc[df["defective_units"].isna(), "units_produced"]
        )
        df.loc[df["defective_units"].isna(), "defective_units"] = est_defects.round()
        missing_values_imputed += missing_defects

    df["defective_units"] = np.clip(df["defective_units"].round(), 0, df["units_produced"]).astype(int)

    # Round continuous metrics cleanly
    df["machine_downtime_minutes"] = df["machine_downtime_minutes"].clip(lower=0.0).round(2)
    df["raw_material_consumption_kg"] = df["raw_material_consumption_kg"].clip(lower=0.0).round(2)
    df["production_cost_usd"] = df["production_cost_usd"].clip(lower=0.0).round(2)

    # 8. Feature Engineering (KPIs)
    df["good_units"] = (df["units_produced"] - df["defective_units"]).astype(int)
    df["defect_percentage"] = ((df["defective_units"] / df["units_produced"]) * 100.0).round(2)

    # OEE-inspired Production Efficiency = Availability × Quality Yield × 100
    availability = np.clip(
        (SHIFT_DURATION_MINUTES - np.minimum(df["machine_downtime_minutes"], SHIFT_DURATION_MINUTES))
        / SHIFT_DURATION_MINUTES,
        0.0,
        1.0,
    )
    quality_yield = np.clip(df["good_units"] / df["units_produced"], 0.0, 1.0)
    df["production_efficiency_pct"] = (availability * quality_yield * 100.0).round(2)

    df["cost_per_good_unit"] = np.where(
        df["good_units"] > 0,
        (df["production_cost_usd"] / df["good_units"]).round(2),
        df["production_cost_usd"].round(2),
    )

    # Impute missing/blank Quality Inspection Status based on defect rate rule
    blank_status = df["quality_inspection_status"].isin(["", "Nan", "None"])
    if blank_status.any():
        df.loc[blank_status, "quality_inspection_status"] = np.where(
            df.loc[blank_status, "defect_percentage"] >= 6.0,
            "Failed",
            np.where(df.loc[blank_status, "defect_percentage"] >= 3.0, "Rework", "Passed"),
        )
        missing_values_imputed += int(blank_status.sum())

    # Initialize ML columns (populated by ml/anomaly_detection.py)
    df["is_anomaly"] = 0
    df["anomaly_score"] = 0.0
    df["anomaly_reason"] = ""

    # Final column ordering matching database schema
    ordered_cols = [
        "production_id",
        "product_name",
        "product_category",
        "production_date",
        "manufacturing_unit",
        "machine_id",
        "units_produced",
        "defective_units",
        "good_units",
        "defect_percentage",
        "machine_downtime_minutes",
        "raw_material_consumption_kg",
        "quality_inspection_status",
        "production_cost_usd",
        "cost_per_good_unit",
        "production_efficiency_pct",
        "is_anomaly",
        "anomaly_score",
        "anomaly_reason",
        "source_file",
    ]
    cleaned_df = df[ordered_cols].sort_values(
        by=["production_date", "production_id"]
    ).reset_index(drop=True)

    metrics = {
        "records_extracted": int(records_extracted),
        "duplicates_removed": int(duplicates_removed),
        "invalid_values_fixed": int(invalid_values_fixed),
        "missing_values_imputed": int(missing_values_imputed),
        "records_dropped_unrecoverable": int(records_dropped_unrecoverable),
        "records_after_cleaning": int(len(cleaned_df)),
    }

    logger.info(
        "Transform complete: %d -> %d rows (%d dupes removed, %d invalid fixed, %d missing imputed).",
        records_extracted,
        len(cleaned_df),
        duplicates_removed,
        invalid_values_fixed,
        missing_values_imputed,
    )
    return cleaned_df, metrics

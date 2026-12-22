"""Synthetic MedTech manufacturing dataset generator.

Generates realistic production records inspired by global medical device
manufacturing operations (e.g., imaging systems, patient monitors, ventilators).
Intentionally injects a small controlled percentage of real-world data defects
(missing values, duplicate IDs, formatting inconsistencies, negative/invalid
numbers) so the ETL pipeline and Data Quality Framework can demonstrate genuine
cleaning and validation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from utils.config import (
    DEFAULT_INCREMENTAL_CSV,
    DEFAULT_RAW_CSV,
    MACHINE_WEAR_FACTORS,
    MANUFACTURING_UNITS,
    PRODUCT_CATALOG,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def _build_clean_records(
    num_records: int,
    start_id: int,
    start_date: str,
    end_date: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate baseline realistic manufacturing production records."""
    products = list(PRODUCT_CATALOG.keys())
    units = list(MANUFACTURING_UNITS.keys())

    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    total_days = max((end_dt - start_dt).days, 1)

    rows = []
    # Probability weights favoring high-volume monitoring & consumable lines
    product_weights = np.array([0.16, 0.08, 0.09, 0.14, 0.13, 0.10, 0.16, 0.14])
    product_weights /= product_weights.sum()

    unit_weights = np.array([0.27, 0.23, 0.26, 0.24])

    for i in range(num_records):
        prod_id = f"PRD-{start_id + i:06d}"
        product_name = str(rng.choice(products, p=product_weights))
        p_meta = PRODUCT_CATALOG[product_name]

        unit_name = str(rng.choice(units, p=unit_weights))
        u_meta = MANUFACTURING_UNITS[unit_name]
        machine_id = str(rng.choice(u_meta["machines"]))
        defect_wear, downtime_wear = MACHINE_WEAR_FACTORS[machine_id]

        # Random date with slight upward production volume seasonality in Q4
        day_offset = int(rng.integers(0, total_days + 1))
        prod_date = start_dt + timedelta(days=day_offset)
        month = prod_date.month
        seasonal_factor = 1.08 if month in (9, 10, 11, 12) else (0.94 if month in (1, 2) else 1.0)
        weekend_factor = 0.85 if prod_date.weekday() >= 5 else 1.0

        units_produced = int(
            max(
                5,
                round(
                    rng.normal(p_meta["avg_units"], p_meta["std_units"])
                    * seasonal_factor
                    * weekend_factor
                ),
            )
        )

        # Realistic defect rate with occasional spike events (~2.2% anomalies)
        is_injected_anomaly = rng.random() < 0.022
        if is_injected_anomaly:
            anomaly_type = str(rng.choice(["defect_spike", "downtime_spike", "combined", "volume_spike"]))
        else:
            anomaly_type = "none"

        defect_rate = max(
            0.0,
            rng.normal(
                p_meta["base_defect_rate"] * u_meta["defect_multiplier"] * defect_wear,
                0.008,
            ),
        )
        downtime_min = max(
            0.0,
            rng.gamma(shape=2.4, scale=(u_meta["downtime_base"] * downtime_wear) / 2.4),
        )

        if anomaly_type in ("defect_spike", "combined"):
            defect_rate = float(rng.uniform(0.085, 0.21))
        if anomaly_type in ("downtime_spike", "combined"):
            downtime_min = float(rng.uniform(95.0, 245.0))
        if anomaly_type == "volume_spike":
            multiplier = float(rng.choice([0.28, 2.35]))
            units_produced = max(5, int(round(units_produced * multiplier)))

        defective_units = int(np.clip(round(units_produced * defect_rate), 0, units_produced))
        actual_defect_pct = (defective_units / units_produced) * 100.0

        # Quality inspection outcome correlates realistically with defect rate
        if actual_defect_pct >= 6.5:
            status = str(rng.choice(["Failed", "Rework", "Pending Review"], p=[0.60, 0.30, 0.10]))
        elif actual_defect_pct >= 3.5:
            status = str(rng.choice(["Rework", "Passed", "Failed", "Pending Review"], p=[0.42, 0.33, 0.15, 0.10]))
        else:
            status = str(rng.choice(["Passed", "Rework", "Pending Review", "Failed"], p=[0.84, 0.08, 0.06, 0.02]))

        # Raw material scales with units produced + rework scrap + slight variance
        raw_material_kg = round(
            units_produced
            * p_meta["raw_material_kg_per_unit"]
            * (1.0 + 0.015 * actual_defect_pct)
            * rng.normal(1.0, 0.04),
            2,
        )
        raw_material_kg = max(0.5, raw_material_kg)

        # Production cost includes unit cost, site cost factor, downtime overhead & scrap impact
        base_cost = units_produced * p_meta["unit_cost"] * u_meta["cost_multiplier"]
        downtime_cost = downtime_min * 18.5
        scrap_cost = defective_units * p_meta["unit_cost"] * 0.35
        production_cost = round(max(100.0, (base_cost + downtime_cost + scrap_cost) * rng.normal(1.0, 0.03)), 2)

        rows.append(
            {
                "Production ID": prod_id,
                "Product Name": product_name,
                "Production Date": prod_date.strftime("%Y-%m-%d"),
                "Manufacturing Unit": unit_name,
                "Machine ID": machine_id,
                "Units Produced": units_produced,
                "Defective Units": defective_units,
                "Machine Downtime": round(downtime_min, 1),
                "Raw Material Consumption": raw_material_kg,
                "Quality Inspection Status": status,
                "Production Cost": production_cost,
            }
        )

    return pd.DataFrame(rows)


def _inject_data_quality_issues(df: pd.DataFrame, rng: np.random.Generator, duplicate_count: int = 85) -> pd.DataFrame:
    """Inject realistic raw-data defects to test the ETL cleaning & validation pipeline."""
    dirty = df.copy().astype(object)
    n = len(dirty)

    # 1. Missing values (~1.2% per nullable metric column)
    for col in [
        "Units Produced",
        "Defective Units",
        "Machine Downtime",
        "Raw Material Consumption",
        "Production Cost",
        "Quality Inspection Status",
    ]:
        missing_idx = rng.choice(n, size=max(5, int(n * 0.012)), replace=False)
        dirty.loc[missing_idx, col] = np.nan

    # 2. Inconsistent categorical casing & whitespace
    status_variants = {
        "Passed": [" passed ", "PASS", "ok", "Approved"],
        "Failed": ["failed", " FAIL ", "Rejected", "fail"],
        "Rework": ["rework ", "RE-WORK", "Rework Required"],
        "Pending Review": ["pending", "HOLD", "under review"],
    }
    cat_idx = rng.choice(n, size=max(10, int(n * 0.035)), replace=False)
    for idx in cat_idx:
        val = dirty.at[idx, "Quality Inspection Status"]
        if isinstance(val, str) and val in status_variants:
            dirty.at[idx, "Quality Inspection Status"] = str(rng.choice(status_variants[val]))

    unit_idx = rng.choice(n, size=max(8, int(n * 0.025)), replace=False)
    for idx in unit_idx:
        val = dirty.at[idx, "Manufacturing Unit"]
        if isinstance(val, str):
            dirty.at[idx, "Manufacturing Unit"] = (
                f"  {val.lower()}  " if rng.random() < 0.5 else val.upper()
            )

    prod_idx = rng.choice(n, size=max(8, int(n * 0.02)), replace=False)
    for idx in prod_idx:
        val = dirty.at[idx, "Product Name"]
        if isinstance(val, str):
            dirty.at[idx, "Product Name"] = f" {val} "

    # 3. Mixed date formats (DD/MM/YYYY and MM-DD-YYYY)
    date_idx = rng.choice(n, size=max(8, int(n * 0.02)), replace=False)
    for idx in date_idx:
        dt = datetime.strptime(str(dirty.at[idx, "Production Date"]), "%Y-%m-%d")
        dirty.at[idx, "Production Date"] = (
            dt.strftime("%d/%m/%Y") if rng.random() < 0.5 else dt.strftime("%Y/%m/%d")
        )

    # 4. String-formatted numerics (currency symbols, commas, units)
    cost_idx = rng.choice(n, size=max(6, int(n * 0.015)), replace=False)
    for idx in cost_idx:
        val = dirty.at[idx, "Production Cost"]
        if pd.notna(val):
            dirty.at[idx, "Production Cost"] = f"${float(val):,.2f}"

    dt_str_idx = rng.choice(n, size=max(6, int(n * 0.015)), replace=False)
    for idx in dt_str_idx:
        val = dirty.at[idx, "Machine Downtime"]
        if pd.notna(val):
            dirty.at[idx, "Machine Downtime"] = f"{float(val):.1f} min"

    # 5. Invalid out-of-range values
    neg_dt_idx = rng.choice(n, size=max(5, int(n * 0.008)), replace=False)
    for idx in neg_dt_idx:
        dirty.at[idx, "Machine Downtime"] = -round(float(rng.uniform(5.0, 45.0)), 1)

    bad_units_idx = rng.choice(n, size=max(5, int(n * 0.007)), replace=False)
    for idx in bad_units_idx:
        dirty.at[idx, "Units Produced"] = int(rng.choice([0, -10, -25, -5]))

    bad_defect_idx = rng.choice(n, size=max(5, int(n * 0.008)), replace=False)
    for idx in bad_defect_idx:
        u_val = dirty.at[idx, "Units Produced"]
        if rng.random() < 0.5:
            dirty.at[idx, "Defective Units"] = -int(rng.integers(1, 8))
        elif pd.notna(u_val):
            try:
                num_u = int(float(str(u_val).replace(",", "")))
                if num_u > 0:
                    dirty.at[idx, "Defective Units"] = num_u + int(rng.integers(5, 30))
            except ValueError:
                pass

    bad_cost_idx = rng.choice(n, size=max(4, int(n * 0.005)), replace=False)
    for idx in bad_cost_idx:
        dirty.at[idx, "Production Cost"] = -round(float(rng.uniform(100.0, 1500.0)), 2)

    bad_mat_idx = rng.choice(n, size=max(4, int(n * 0.005)), replace=False)
    for idx in bad_mat_idx:
        dirty.at[idx, "Raw Material Consumption"] = -round(float(rng.uniform(2.0, 40.0)), 2)

    # 6. Duplicate rows (exact duplicates)
    dup_sample = dirty.sample(n=min(duplicate_count, n), random_state=int(rng.integers(1, 10000)))
    combined = pd.concat([dirty, dup_sample], ignore_index=True)

    # Shuffle order deterministically
    combined = combined.sample(frac=1.0, random_state=int(rng.integers(1, 10000))).reset_index(drop=True)
    return combined


def generate_initial_dataset(
    num_records: int = 5500,
    output_path: Optional[Path] = None,
    seed: int = 42,
) -> Path:
    """Generate the primary raw MedTech manufacturing CSV dataset (>=5,000 records)."""
    ensure_directories()
    out = Path(output_path) if output_path else DEFAULT_RAW_CSV
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    clean_df = _build_clean_records(
        num_records=num_records,
        start_id=1,
        start_date="2025-07-01",
        end_date="2026-12-10",
        rng=rng,
    )
    raw_df = _inject_data_quality_issues(clean_df, rng=rng, duplicate_count=90)
    raw_df.to_csv(out, index=False)

    logger.info("Generated raw dataset with %d rows at %s", len(raw_df), out)
    return out


def generate_incremental_batch(
    num_new_records: int = 400,
    overlap_records: int = 40,
    start_id: int = 5501,
    output_path: Optional[Path] = None,
    base_csv_path: Optional[Path] = None,
    seed: int = 108,
) -> Path:
    """Generate a newer incremental production batch including overlapping IDs.

    This simulates real-world daily/weekly plant drops where a few previously
    ingested records may be resent and must be deduplicated safely on load.
    """
    ensure_directories()
    out = Path(output_path) if output_path else DEFAULT_INCREMENTAL_CSV
    out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    new_df = _build_clean_records(
        num_records=num_new_records,
        start_id=start_id,
        start_date="2026-12-11",
        end_date="2026-12-22",
        rng=rng,
    )
    dirty_new = _inject_data_quality_issues(new_df, rng=rng, duplicate_count=15)

    base_path = Path(base_csv_path) if base_csv_path else DEFAULT_RAW_CSV
    if overlap_records > 0 and base_path.exists():
        existing_sample = pd.read_csv(base_path).sample(
            n=min(overlap_records, 100), random_state=seed
        )
        dirty_new = pd.concat([dirty_new, existing_sample], ignore_index=True)

    dirty_new.to_csv(out, index=False)
    logger.info("Generated incremental batch with %d rows at %s", len(dirty_new), out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p1 = generate_initial_dataset()
    p2 = generate_incremental_batch(base_csv_path=p1)
    print(f"Created initial dataset: {p1}")
    print(f"Created incremental batch: {p2}")

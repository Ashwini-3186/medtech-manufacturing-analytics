"""Unit tests for ETL, data quality validation, database loading, analytics, and ML."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from analytics.production_metrics import (
    compute_overview_kpis,
    generate_rule_based_alerts,
)
from database.database import MedTechDatabase
from ml.anomaly_detection import detect_anomalies
from pipelines.etl_pipeline import run_etl_pipeline
from pipelines.transform import transform_manufacturing_data
from utils.data_validation import run_data_quality_checks


def _sample_dirty_raw_df() -> pd.DataFrame:
    """Create a compact raw dataset containing every common data quality defect."""
    return pd.DataFrame(
        [
            {
                "Production ID": "PRD-000001",
                "Product Name": " patient monitor mx800 ",
                "Production Date": "2026-10-01",
                "Manufacturing Unit": "  eindhoven plant (nl) ",
                "Machine ID": "mch-ein-01",
                "Units Produced": "100",
                "Defective Units": "2",
                "Machine Downtime": "15.5 min",
                "Raw Material Consumption": "480.0",
                "Quality Inspection Status": " pass ",
                "Production Cost": "$185,500.00",
                "_source_file": "test.csv",
            },
            # Exact duplicate of PRD-000001
            {
                "Production ID": "PRD-000001",
                "Product Name": " patient monitor mx800 ",
                "Production Date": "2026-10-01",
                "Manufacturing Unit": "  eindhoven plant (nl) ",
                "Machine ID": "mch-ein-01",
                "Units Produced": "100",
                "Defective Units": "2",
                "Machine Downtime": "15.5 min",
                "Raw Material Consumption": "480.0",
                "Quality Inspection Status": " pass ",
                "Production Cost": "$185,500.00",
                "_source_file": "test.csv",
            },
            # Negative downtime, mixed date DD/MM/YYYY, missing cost & status
            {
                "Production ID": "PRD-000002",
                "Product Name": "ICU Ventilator E360",
                "Production Date": "05/10/2026",
                "Manufacturing Unit": "PUNE MEDTECH HUB (IN)",
                "Machine ID": "MCH-PUN-02",
                "Units Produced": "50",
                "Defective Units": "5",
                "Machine Downtime": "-20.0",
                "Raw Material Consumption": "700.0",
                "Quality Inspection Status": None,
                "Production Cost": None,
                "_source_file": "test.csv",
            },
            # Invalid production quantity (0) and defect qty exceeding units
            {
                "Production ID": "PRD-000003",
                "Product Name": "ECG Lead Cable Set",
                "Production Date": "2026/10/06",
                "Manufacturing Unit": "Bothell Assembly Site (US)",
                "Machine ID": "MCH-BOT-01",
                "Units Produced": "0",
                "Defective Units": "999",
                "Machine Downtime": "75.0",
                "Raw Material Consumption": "-12.0",
                "Quality Inspection Status": "fail",
                "Production Cost": "-500.0",
                "_source_file": "test.csv",
            },
            # Clean normal row for median fallback
            {
                "Production ID": "PRD-000004",
                "Product Name": "ECG Lead Cable Set",
                "Production Date": "2026-10-07",
                "Manufacturing Unit": "Bothell Assembly Site (US)",
                "Machine ID": "MCH-BOT-01",
                "Units Produced": "200",
                "Defective Units": "4",
                "Machine Downtime": "12.0",
                "Raw Material Consumption": "90.0",
                "Quality Inspection Status": "Passed",
                "Production Cost": "17600.0",
                "_source_file": "test.csv",
            },
            # Valid units, defect qty exceeding units -> tests incorrect_defect_qty_count
            {
                "Production ID": "PRD-000005",
                "Product Name": "ECG Lead Cable Set",
                "Production Date": "2026-10-08",
                "Manufacturing Unit": "Bothell Assembly Site (US)",
                "Machine ID": "MCH-BOT-01",
                "Units Produced": "40",
                "Defective Units": "55",
                "Machine Downtime": "10.0",
                "Raw Material Consumption": "18.0",
                "Quality Inspection Status": "Failed",
                "Production Cost": "3520.0",
                "_source_file": "test.csv",
            },
        ]
    )


def test_data_validation_detects_all_raw_issues() -> None:
    raw_df = _sample_dirty_raw_df()
    report = run_data_quality_checks(raw_df, stage="RAW")

    assert report["total_records"] == 6
    assert report["duplicate_records_count"] >= 1
    assert report["missing_values_count"] >= 2
    assert report["invalid_production_qty_count"] == 1
    assert report["negative_downtime_count"] == 1
    assert report["incorrect_defect_qty_count"] == 1
    assert report["negative_cost_or_material_count"] == 2
    assert report["checks_passed"] is False


def test_transform_cleans_standardizes_and_deduplicates() -> None:
    raw_df = _sample_dirty_raw_df()
    cleaned_df, metrics = transform_manufacturing_data(raw_df)

    # Duplicate removed (6 -> 5 unique Production IDs)
    assert len(cleaned_df) == 5
    assert metrics["duplicates_removed"] == 1
    assert cleaned_df["production_id"].is_unique

    # Categorical standardization
    row1 = cleaned_df.loc[cleaned_df["production_id"] == "PRD-000001"].iloc[0]
    assert row1["product_name"] == "Patient Monitor MX800"
    assert row1["manufacturing_unit"] == "Eindhoven Plant (NL)"
    assert row1["quality_inspection_status"] == "Passed"
    assert row1["machine_id"] == "MCH-EIN-01"
    assert row1["machine_downtime_minutes"] == pytest.approx(15.5)
    assert row1["production_cost_usd"] == pytest.approx(185500.0)
    assert row1["defect_percentage"] == pytest.approx(2.0)

    # Mixed dates normalized to ISO YYYY-MM-DD
    assert cleaned_df.loc[cleaned_df["production_id"] == "PRD-000002", "production_date"].iloc[0] == "2026-10-05"
    assert cleaned_df.loc[cleaned_df["production_id"] == "PRD-000003", "production_date"].iloc[0] == "2026-10-06"

    # Post-cleaning DQ validation passes with 100% score
    clean_report = run_data_quality_checks(cleaned_df, stage="CLEANED")
    assert clean_report["checks_passed"] is True
    assert clean_report["quality_score_pct"] == 100.0


def test_incremental_database_loading_prevents_duplicates(tmp_path: Path) -> None:
    db_file = tmp_path / "test_medtech.db"
    db = MedTechDatabase(db_path=db_file)
    cleaned_df, _ = transform_manufacturing_data(_sample_dirty_raw_df())

    inserted_1, skipped_1 = db.insert_production_records_incremental(cleaned_df)
    assert inserted_1 == 5
    assert skipped_1 == 0

    # Reload same records -> all skipped, zero duplicates added
    inserted_2, skipped_2 = db.insert_production_records_incremental(cleaned_df)
    assert inserted_2 == 0
    assert skipped_2 == 5

    # Verify total stored rows
    fetched = db.fetch_production_records()
    assert len(fetched) == 5

    # Verify filtered SQL query
    filtered = db.fetch_production_records(units=["Eindhoven Plant (NL)"])
    assert len(filtered) == 1
    assert filtered.iloc[0]["production_id"] == "PRD-000001"


def test_full_etl_pipeline_execution_and_audit_logs(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw_drop.csv"
    db_file = tmp_path / "etl_test.db"
    dq_json = tmp_path / "dq_report.json"

    _sample_dirty_raw_df().drop(columns=["_source_file"]).to_csv(raw_csv, index=False)

    result = run_etl_pipeline(
        file_paths=[raw_csv],
        db_path=db_file,
        save_processed_csv=False,
        dq_report_path=dq_json,
    )

    assert result["stats"]["status"] == "SUCCESS"
    assert result["stats"]["records_inserted"] == 5
    assert dq_json.exists()

    # Re-running ETL should be idempotent
    result_2 = run_etl_pipeline(
        file_paths=[raw_csv],
        db_path=db_file,
        save_processed_csv=False,
        dq_report_path=dq_json,
    )
    assert result_2["stats"]["records_inserted"] == 0
    assert result_2["stats"]["records_skipped_existing"] == 5

    db = MedTechDatabase(db_path=db_file)
    assert len(db.fetch_pipeline_runs()) == 2
    assert len(db.fetch_data_quality_reports()) == 4  # RAW + CLEANED per run


def test_analytics_alerts_and_anomaly_detection() -> None:
    cleaned_df, _ = transform_manufacturing_data(_sample_dirty_raw_df())
    kpis = compute_overview_kpis(cleaned_df)
    assert kpis["total_batches"] == 5
    assert kpis["total_units_produced"] > 0
    assert 0.0 <= kpis["overall_defect_rate_pct"] <= 100.0

    # Alert rule triggers (PRD-000002 has 10% defect rate, PRD-000003 has 75 min downtime)
    alerts_df = generate_rule_based_alerts(
        cleaned_df,
        defect_rate_threshold_pct=5.0,
        downtime_threshold_min=60.0,
    )
    assert "High Priority Alert" in alerts_df["alert_type"].values
    assert "Downtime Alert" in alerts_df["alert_type"].values

    # Isolation Forest scoring works on cleaned DataFrame
    scored = detect_anomalies(cleaned_df, contamination=0.25, random_state=42)
    assert "is_anomaly" in scored.columns
    assert "anomaly_score" in scored.columns
    assert "anomaly_reason" in scored.columns
    assert int(scored["is_anomaly"].sum()) >= 1


def test_incremental_overlap_batch_end_to_end(tmp_path: Path) -> None:
    from pipelines.generate_data import generate_incremental_batch, generate_initial_dataset

    db_file = tmp_path / "overlap.db"
    raw_1 = tmp_path / "batch_01.csv"
    raw_2 = tmp_path / "batch_02.csv"
    dq_json = tmp_path / "dq.json"

    generate_initial_dataset(num_records=120, output_path=raw_1, seed=1)
    r1 = run_etl_pipeline(file_paths=[raw_1], db_path=db_file, save_processed_csv=False, dq_report_path=dq_json)
    assert r1["stats"]["records_inserted"] == 120

    generate_incremental_batch(
        num_new_records=40,
        overlap_records=15,
        start_id=121,
        output_path=raw_2,
        base_csv_path=raw_1,
        seed=2,
    )
    r2 = run_etl_pipeline(file_paths=[raw_2], db_path=db_file, save_processed_csv=False, dq_report_path=dq_json)
    assert r2["stats"]["records_inserted"] == 40
    assert r2["stats"]["records_skipped_existing"] > 0

    db = MedTechDatabase(db_path=db_file)
    all_rows = db.fetch_production_records()
    assert len(all_rows) == 160
    assert all_rows["production_id"].is_unique


def test_empty_inputs_and_threshold_reactivity() -> None:
    empty_df = pd.DataFrame()
    empty_kpis = compute_overview_kpis(empty_df)
    assert empty_kpis["total_batches"] == 0
    assert empty_kpis["overall_defect_rate_pct"] == 0.0
    assert generate_rule_based_alerts(empty_df).empty
    assert run_data_quality_checks(empty_df, stage="RAW")["checks_passed"] is True

    cleaned_df, _ = transform_manufacturing_data(_sample_dirty_raw_df())
    strict_alerts = generate_rule_based_alerts(cleaned_df, defect_rate_threshold_pct=1.0, downtime_threshold_min=10.0)
    relaxed_alerts = generate_rule_based_alerts(cleaned_df, defect_rate_threshold_pct=50.0, downtime_threshold_min=500.0)
    assert len(strict_alerts) > len(relaxed_alerts)


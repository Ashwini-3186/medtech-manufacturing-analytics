"""CLI Entrypoint for the MedTech Manufacturing Quality & Production Analytics Platform.

Usage examples:
    python main.py --all                  # Generate data (if missing), run ETL, run ML anomaly detection
    python main.py --generate             # Generate initial 5,500+ raw dataset
    python main.py --generate-batch       # Generate incremental batch CSV with overlapping IDs
    python main.py --etl                  # Run full ETL pipeline across data/raw/*.csv
    python main.py --anomalies            # Run Isolation Forest anomaly detection & persist scores
    python main.py --summary              # Print live database KPIs & DQ status summary
"""

from __future__ import annotations

import argparse
import logging
import sys

from analytics.production_metrics import compute_overview_kpis, generate_rule_based_alerts
from database.database import MedTechDatabase
from ml.anomaly_detection import run_and_persist_anomaly_detection
from pipelines.etl_pipeline import run_etl_pipeline
from pipelines.generate_data import generate_incremental_batch, generate_initial_dataset
from utils.config import DEFAULT_DB_PATH, DEFAULT_RAW_CSV, ensure_directories

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("medtech-platform")


def print_database_summary() -> None:
    """Print live warehouse KPIs and alert counts to stdout."""
    db = MedTechDatabase(DEFAULT_DB_PATH)
    df = db.fetch_production_records()
    kpis = compute_overview_kpis(df)
    alerts = generate_rule_based_alerts(df)
    counts = db.fetch_table_row_counts()

    print("\n" + "=" * 68)
    print("  MEDTECH MANUFACTURING QUALITY & PRODUCTION ANALYTICS PLATFORM")
    print("=" * 68)
    print(f"  Database Location          : {DEFAULT_DB_PATH}")
    print(f"  Production Batches Stored  : {counts['production_records']:,}")
    print(f"  ETL Pipeline Runs Logged   : {counts['pipeline_runs']:,}")
    print(f"  DQ Reports Logged          : {counts['data_quality_reports']:,}")
    print("-" * 68)
    print(f"  Total Units Produced       : {kpis['total_units_produced']:,}")
    print(f"  Total Defective Units      : {kpis['total_defective_units']:,}")
    print(f"  Overall Defect Rate        : {kpis['overall_defect_rate_pct']:.2f}%")
    print(f"  Avg Machine Downtime       : {kpis['avg_machine_downtime_min']:.2f} min/batch")
    print(f"  Avg Production Efficiency  : {kpis['avg_production_efficiency_pct']:.2f}%")
    print(f"  Quality Inspection Pass %  : {kpis['pass_rate_pct']:.2f}%")
    print(f"  Total Production Cost      : ${kpis['total_production_cost_usd']:,.2f}")
    print(f"  ML Anomalies Flagged       : {kpis['anomaly_count']:,} ({kpis['anomaly_rate_pct']:.2f}%)")
    print(f"  Active Rule-Based Alerts   : {len(alerts):,}")
    print("=" * 68 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedTech Manufacturing Quality & Production Analytics Platform CLI"
    )
    parser.add_argument("--all", action="store_true", help="Run full setup: generate data, ETL, and ML anomaly detection.")
    parser.add_argument("--generate", action="store_true", help="Generate initial synthetic raw dataset (5,500+ records).")
    parser.add_argument("--generate-batch", action="store_true", help="Generate incremental raw batch CSV.")
    parser.add_argument("--etl", action="store_true", help="Execute the ETL pipeline on data/raw/*.csv.")
    parser.add_argument("--anomalies", action="store_true", help="Run Isolation Forest anomaly detection on database records.")
    parser.add_argument("--contamination", type=float, default=0.03, help="Expected anomaly rate for Isolation Forest (default: 0.03).")
    parser.add_argument("--summary", action="store_true", help="Print live database summary and KPIs.")
    return parser.parse_args()


def main() -> int:
    ensure_directories()
    args = parse_args()

    # Default to --all when invoked with no flags
    if not any([args.all, args.generate, args.generate_batch, args.etl, args.anomalies, args.summary]):
        args.all = True

    try:
        if args.generate or (args.all and not DEFAULT_RAW_CSV.exists()):
            logger.info("Generating synthetic MedTech manufacturing dataset...")
            generate_initial_dataset(num_records=5500)

        if args.generate_batch:
            logger.info("Generating incremental manufacturing batch...")
            generate_incremental_batch()

        if args.etl or args.all:
            logger.info("Running ETL pipeline...")
            run_etl_pipeline()

        if args.anomalies or args.all:
            logger.info("Running Isolation Forest anomaly detection (contamination=%.3f)...", args.contamination)
            run_and_persist_anomaly_detection(contamination=args.contamination)

        if args.summary or args.all or args.etl or args.anomalies:
            print_database_summary()

        return 0

    except Exception as exc:
        logger.error("Execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

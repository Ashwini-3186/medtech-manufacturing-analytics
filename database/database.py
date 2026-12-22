"""SQLite database layer for the MedTech Manufacturing Analytics Platform.

Handles schema initialization, incremental idempotent loading (avoiding
duplicate Production IDs), ETL & data quality audit logging, anomaly score
persistence, and parameterized SQL analytical queries.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterable, Optional

import pandas as pd

from utils.config import DEFAULT_DB_PATH, ensure_directories

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class MedTechDatabase:
    """Encapsulates SQLite storage operations for manufacturing analytics."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        ensure_directories()
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a managed SQLite connection with foreign keys, WAL mode, and busy timeout."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create database tables and indexes if they do not already exist."""
        ddl_statements = [
            "PRAGMA journal_mode = WAL;",
            """
            CREATE TABLE IF NOT EXISTS production_records (
                production_id TEXT PRIMARY KEY,
                product_name TEXT NOT NULL,
                product_category TEXT NOT NULL,
                production_date TEXT NOT NULL,
                manufacturing_unit TEXT NOT NULL,
                machine_id TEXT NOT NULL,
                units_produced INTEGER NOT NULL CHECK(units_produced > 0),
                defective_units INTEGER NOT NULL CHECK(defective_units >= 0 AND defective_units <= units_produced),
                good_units INTEGER NOT NULL CHECK(good_units >= 0),
                defect_percentage REAL NOT NULL CHECK(defect_percentage >= 0 AND defect_percentage <= 100),
                machine_downtime_minutes REAL NOT NULL CHECK(machine_downtime_minutes >= 0),
                raw_material_consumption_kg REAL NOT NULL CHECK(raw_material_consumption_kg >= 0),
                quality_inspection_status TEXT NOT NULL,
                production_cost_usd REAL NOT NULL CHECK(production_cost_usd >= 0),
                cost_per_good_unit REAL NOT NULL CHECK(cost_per_good_unit >= 0),
                production_efficiency_pct REAL NOT NULL CHECK(production_efficiency_pct >= 0 AND production_efficiency_pct <= 100),
                is_anomaly INTEGER NOT NULL DEFAULT 0,
                anomaly_score REAL NOT NULL DEFAULT 0.0,
                anomaly_reason TEXT NOT NULL DEFAULT '',
                source_file TEXT NOT NULL DEFAULT '',
                loaded_at TEXT NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                source_files TEXT NOT NULL,
                status TEXT NOT NULL,
                records_extracted INTEGER NOT NULL DEFAULT 0,
                records_after_cleaning INTEGER NOT NULL DEFAULT 0,
                duplicates_removed INTEGER NOT NULL DEFAULT 0,
                invalid_values_fixed INTEGER NOT NULL DEFAULT 0,
                missing_values_imputed INTEGER NOT NULL DEFAULT 0,
                records_inserted INTEGER NOT NULL DEFAULT 0,
                records_skipped_existing INTEGER NOT NULL DEFAULT 0,
                duration_seconds REAL NOT NULL DEFAULT 0.0,
                notes TEXT NOT NULL DEFAULT ''
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS data_quality_reports (
                report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                report_timestamp TEXT NOT NULL,
                stage TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                missing_values_count INTEGER NOT NULL,
                duplicate_records_count INTEGER NOT NULL,
                invalid_production_qty_count INTEGER NOT NULL,
                negative_downtime_count INTEGER NOT NULL,
                incorrect_defect_qty_count INTEGER NOT NULL,
                negative_cost_or_material_count INTEGER NOT NULL,
                quality_score_pct REAL NOT NULL,
                summary_json TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES pipeline_runs(run_id)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS anomaly_runs (
                anomaly_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                contamination REAL NOT NULL,
                total_records_scored INTEGER NOT NULL,
                anomalies_detected INTEGER NOT NULL,
                anomaly_rate_pct REAL NOT NULL,
                features_used TEXT NOT NULL
            );
            """,
            "CREATE INDEX IF NOT EXISTS idx_prod_date ON production_records(production_date);",
            "CREATE INDEX IF NOT EXISTS idx_prod_name ON production_records(product_name);",
            "CREATE INDEX IF NOT EXISTS idx_prod_unit ON production_records(manufacturing_unit);",
            "CREATE INDEX IF NOT EXISTS idx_prod_machine ON production_records(machine_id);",
            "CREATE INDEX IF NOT EXISTS idx_prod_status ON production_records(quality_inspection_status);",
            "CREATE INDEX IF NOT EXISTS idx_prod_anomaly ON production_records(is_anomaly);",
        ]

        with self.get_connection() as conn:
            for stmt in ddl_statements:
                conn.execute(stmt)

        logger.debug("Database schema verified at %s", self.db_path)

    def get_existing_production_ids(self) -> set[str]:
        """Return the set of Production IDs already stored in production_records."""
        with self.get_connection() as conn:
            rows = conn.execute("SELECT production_id FROM production_records;").fetchall()
        return {row["production_id"] for row in rows}

    def insert_production_records_incremental(
        self,
        df: pd.DataFrame,
        source_file: str = "",
    ) -> tuple[int, int]:
        """Insert only new records whose production_id is not already present.

        Returns:
            Tuple of (records_inserted, records_skipped_existing).
        """
        if df.empty:
            return 0, 0

        existing_ids = self.get_existing_production_ids()
        loaded_at = _utc_now_iso()

        insert_cols = [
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
            "loaded_at",
        ]

        to_insert: list[tuple[Any, ...]] = []
        skipped = 0

        for record in df.to_dict(orient="records"):
            prod_id = str(record["production_id"])
            if prod_id in existing_ids:
                skipped += 1
                continue

            existing_ids.add(prod_id)
            row_tuple = (
                prod_id,
                str(record["product_name"]),
                str(record["product_category"]),
                str(record["production_date"]),
                str(record["manufacturing_unit"]),
                str(record["machine_id"]),
                int(record["units_produced"]),
                int(record["defective_units"]),
                int(record["good_units"]),
                float(record["defect_percentage"]),
                float(record["machine_downtime_minutes"]),
                float(record["raw_material_consumption_kg"]),
                str(record["quality_inspection_status"]),
                float(record["production_cost_usd"]),
                float(record["cost_per_good_unit"]),
                float(record["production_efficiency_pct"]),
                int(record.get("is_anomaly", 0)),
                float(record.get("anomaly_score", 0.0)),
                str(record.get("anomaly_reason", "")),
                str(record.get("source_file", source_file)),
                loaded_at,
            )
            to_insert.append(row_tuple)

        if to_insert:
            placeholders = ", ".join(["?"] * len(insert_cols))
            col_list = ", ".join(insert_cols)
            sql = f"INSERT OR IGNORE INTO production_records ({col_list}) VALUES ({placeholders});"
            with self.get_connection() as conn:
                conn.executemany(sql, to_insert)

        logger.info(
            "Incremental load complete: %d inserted, %d skipped (already existed).",
            len(to_insert),
            skipped,
        )
        return len(to_insert), skipped

    def log_pipeline_run(self, stats: dict[str, Any]) -> int:
        """Persist an ETL pipeline execution record and return its run_id."""
        sql = """
            INSERT INTO pipeline_runs (
                run_timestamp, source_files, status, records_extracted,
                records_after_cleaning, duplicates_removed, invalid_values_fixed,
                missing_values_imputed, records_inserted, records_skipped_existing,
                duration_seconds, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        with self.get_connection() as conn:
            cursor = conn.execute(
                sql,
                (
                    stats.get("run_timestamp", _utc_now_iso()),
                    str(stats.get("source_files", "")),
                    str(stats.get("status", "SUCCESS")),
                    int(stats.get("records_extracted", 0)),
                    int(stats.get("records_after_cleaning", 0)),
                    int(stats.get("duplicates_removed", 0)),
                    int(stats.get("invalid_values_fixed", 0)),
                    int(stats.get("missing_values_imputed", 0)),
                    int(stats.get("records_inserted", 0)),
                    int(stats.get("records_skipped_existing", 0)),
                    float(stats.get("duration_seconds", 0.0)),
                    str(stats.get("notes", "")),
                ),
            )
            return int(cursor.lastrowid)

    def log_data_quality_report(self, report: dict[str, Any], run_id: Optional[int] = None) -> int:
        """Persist a Data Quality validation report snapshot."""
        sql = """
            INSERT INTO data_quality_reports (
                run_id, report_timestamp, stage, total_records,
                missing_values_count, duplicate_records_count,
                invalid_production_qty_count, negative_downtime_count,
                incorrect_defect_qty_count, negative_cost_or_material_count,
                quality_score_pct, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        with self.get_connection() as conn:
            cursor = conn.execute(
                sql,
                (
                    run_id,
                    report.get("report_timestamp", _utc_now_iso()),
                    str(report.get("stage", "RAW")),
                    int(report.get("total_records", 0)),
                    int(report.get("missing_values_count", 0)),
                    int(report.get("duplicate_records_count", 0)),
                    int(report.get("invalid_production_qty_count", 0)),
                    int(report.get("negative_downtime_count", 0)),
                    int(report.get("incorrect_defect_qty_count", 0)),
                    int(report.get("negative_cost_or_material_count", 0)),
                    float(report.get("quality_score_pct", 100.0)),
                    json.dumps(report),
                ),
            )
            return int(cursor.lastrowid)

    def update_anomaly_results(
        self,
        scored_df: pd.DataFrame,
        contamination: float,
        features_used: Iterable[str],
    ) -> int:
        """Bulk-update ML anomaly flags, scores, and explanations in SQLite."""
        if scored_df.empty:
            return 0

        updates = [
            (
                int(row["is_anomaly"]),
                float(row["anomaly_score"]),
                str(row["anomaly_reason"]),
                str(row["production_id"]),
            )
            for row in scored_df[
                ["production_id", "is_anomaly", "anomaly_score", "anomaly_reason"]
            ].to_dict(orient="records")
        ]
        anomalies_count = int(scored_df["is_anomaly"].sum())
        total_count = len(scored_df)
        anomaly_rate = round((anomalies_count / total_count) * 100.0, 2) if total_count else 0.0

        with self.get_connection() as conn:
            conn.executemany(
                """
                UPDATE production_records
                SET is_anomaly = ?, anomaly_score = ?, anomaly_reason = ?
                WHERE production_id = ?;
                """,
                updates,
            )
            conn.execute(
                """
                INSERT INTO anomaly_runs (
                    run_timestamp, contamination, total_records_scored,
                    anomalies_detected, anomaly_rate_pct, features_used
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    _utc_now_iso(),
                    float(contamination),
                    total_count,
                    anomalies_count,
                    anomaly_rate,
                    ", ".join(features_used),
                ),
            )

        logger.info("Updated anomaly flags for %d records (%d flagged).", total_count, anomalies_count)
        return anomalies_count

    def fetch_production_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        products: Optional[list[str]] = None,
        units: Optional[list[str]] = None,
        machines: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Query production_records using parameterized SQL filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if start_date:
            clauses.append("production_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("production_date <= ?")
            params.append(end_date)
        if products:
            placeholders = ", ".join(["?"] * len(products))
            clauses.append(f"product_name IN ({placeholders})")
            params.extend(products)
        if units:
            placeholders = ", ".join(["?"] * len(units))
            clauses.append(f"manufacturing_unit IN ({placeholders})")
            params.extend(units)
        if machines:
            placeholders = ", ".join(["?"] * len(machines))
            clauses.append(f"machine_id IN ({placeholders})")
            params.extend(machines)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM production_records {where_sql} ORDER BY production_date ASC, production_id ASC;"

        with self.get_connection() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        return df

    def fetch_filter_options(self) -> dict[str, Any]:
        """Return distinct filter dropdown values and date bounds from the database."""
        with self.get_connection() as conn:
            bounds = conn.execute(
                "SELECT MIN(production_date) AS min_date, MAX(production_date) AS max_date, COUNT(*) AS row_count FROM production_records;"
            ).fetchone()
            products = [
                r["product_name"]
                for r in conn.execute("SELECT DISTINCT product_name FROM production_records ORDER BY product_name;").fetchall()
            ]
            units = [
                r["manufacturing_unit"]
                for r in conn.execute("SELECT DISTINCT manufacturing_unit FROM production_records ORDER BY manufacturing_unit;").fetchall()
            ]
            machines = [
                r["machine_id"]
                for r in conn.execute("SELECT DISTINCT machine_id FROM production_records ORDER BY machine_id;").fetchall()
            ]
        return {
            "min_date": bounds["min_date"],
            "max_date": bounds["max_date"],
            "row_count": bounds["row_count"],
            "products": products,
            "units": units,
            "machines": machines,
        }

    def fetch_pipeline_runs(self, limit: int = 20) -> pd.DataFrame:
        """Fetch recent ETL pipeline execution audit logs."""
        with self.get_connection() as conn:
            return pd.read_sql_query(
                "SELECT * FROM pipeline_runs ORDER BY run_id DESC LIMIT ?;",
                conn,
                params=[int(limit)],
            )

    def fetch_data_quality_reports(self, limit: int = 20) -> pd.DataFrame:
        """Fetch recent Data Quality validation audit reports."""
        with self.get_connection() as conn:
            return pd.read_sql_query(
                "SELECT * FROM data_quality_reports ORDER BY report_id DESC LIMIT ?;",
                conn,
                params=[int(limit)],
            )

    def fetch_anomaly_runs(self, limit: int = 10) -> pd.DataFrame:
        """Fetch recent Isolation Forest execution logs."""
        with self.get_connection() as conn:
            return pd.read_sql_query(
                "SELECT * FROM anomaly_runs ORDER BY anomaly_run_id DESC LIMIT ?;",
                conn,
                params=[int(limit)],
            )

    def fetch_table_row_counts(self) -> dict[str, int]:
        """Return row counts for core database tables (useful for health checks)."""
        tables = ["production_records", "pipeline_runs", "data_quality_reports", "anomaly_runs"]
        counts: dict[str, int] = {}
        with self.get_connection() as conn:
            for tbl in tables:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0])
        return counts

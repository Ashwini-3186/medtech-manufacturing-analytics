"""Production Analytics & Rule-Based Alert Engine.

Computes manufacturing KPIs, time-series trends, machine/product/site
breakdowns, inspection distributions, and configurable quality alerts strictly
from live SQLite records (zero hardcoded metrics).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils.config import (
    DEFAULT_DEFECT_RATE_THRESHOLD_PCT,
    DEFAULT_DOWNTIME_THRESHOLD_MIN,
    DEFAULT_EFFICIENCY_THRESHOLD_PCT,
)


def compute_overview_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level executive KPIs from filtered production records."""
    if df.empty:
        return {
            "total_batches": 0,
            "total_units_produced": 0,
            "total_good_units": 0,
            "total_defective_units": 0,
            "overall_defect_rate_pct": 0.0,
            "avg_machine_downtime_min": 0.0,
            "total_machine_downtime_hrs": 0.0,
            "avg_production_efficiency_pct": 0.0,
            "total_production_cost_usd": 0.0,
            "avg_cost_per_good_unit_usd": 0.0,
            "total_raw_material_kg": 0.0,
            "pass_rate_pct": 0.0,
            "anomaly_count": 0,
            "anomaly_rate_pct": 0.0,
        }

    total_units = int(df["units_produced"].sum())
    total_defects = int(df["defective_units"].sum())
    total_good = int(df["good_units"].sum())
    total_cost = float(df["production_cost_usd"].sum())
    total_downtime_min = float(df["machine_downtime_minutes"].sum())
    passed_batches = int((df["quality_inspection_status"] == "Passed").sum())
    anomalies = int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else 0

    return {
        "total_batches": int(len(df)),
        "total_units_produced": total_units,
        "total_good_units": total_good,
        "total_defective_units": total_defects,
        "overall_defect_rate_pct": round((total_defects / total_units) * 100.0, 2)
        if total_units > 0
        else 0.0,
        "avg_machine_downtime_min": round(float(df["machine_downtime_minutes"].mean()), 2),
        "total_machine_downtime_hrs": round(total_downtime_min / 60.0, 1),
        "avg_production_efficiency_pct": round(float(df["production_efficiency_pct"].mean()), 2),
        "total_production_cost_usd": round(total_cost, 2),
        "avg_cost_per_good_unit_usd": round(total_cost / total_good, 2) if total_good > 0 else 0.0,
        "total_raw_material_kg": round(float(df["raw_material_consumption_kg"].sum()), 1),
        "pass_rate_pct": round((passed_batches / len(df)) * 100.0, 2),
        "anomaly_count": anomalies,
        "anomaly_rate_pct": round((anomalies / len(df)) * 100.0, 2),
    }


def compute_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate production, defects, defect rate, downtime, and efficiency by day."""
    if df.empty:
        return pd.DataFrame()

    daily = (
        df.groupby("production_date", as_index=False)
        .agg(
            batches=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            defective_units=("defective_units", "sum"),
            good_units=("good_units", "sum"),
            avg_downtime_min=("machine_downtime_minutes", "mean"),
            avg_efficiency_pct=("production_efficiency_pct", "mean"),
            total_cost_usd=("production_cost_usd", "sum"),
        )
        .sort_values("production_date")
    )
    daily["defect_rate_pct"] = (
        (daily["defective_units"] / daily["units_produced"].clip(lower=1)) * 100.0
    ).round(2)
    daily["avg_downtime_min"] = daily["avg_downtime_min"].round(2)
    daily["avg_efficiency_pct"] = daily["avg_efficiency_pct"].round(2)
    daily["rolling_7d_units"] = daily["units_produced"].rolling(7, min_periods=1).mean().round(1)
    return daily


def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate production, defects, defect rate, downtime, cost, and efficiency by month."""
    if df.empty:
        return pd.DataFrame()

    temp = df.copy()
    temp["year_month"] = pd.to_datetime(temp["production_date"]).dt.strftime("%Y-%m")

    monthly = (
        temp.groupby("year_month", as_index=False)
        .agg(
            batches=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            defective_units=("defective_units", "sum"),
            good_units=("good_units", "sum"),
            avg_downtime_min=("machine_downtime_minutes", "mean"),
            avg_efficiency_pct=("production_efficiency_pct", "mean"),
            total_cost_usd=("production_cost_usd", "sum"),
            anomalies=("is_anomaly", "sum") if "is_anomaly" in temp.columns else ("production_id", lambda _: 0),
        )
        .sort_values("year_month")
    )
    monthly["defect_rate_pct"] = (
        (monthly["defective_units"] / monthly["units_produced"].clip(lower=1)) * 100.0
    ).round(2)
    monthly["avg_downtime_min"] = monthly["avg_downtime_min"].round(2)
    monthly["avg_efficiency_pct"] = monthly["avg_efficiency_pct"].round(2)
    return monthly


def compute_product_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute product-wise quality, volume, cost, and efficiency metrics."""
    if df.empty:
        return pd.DataFrame()

    prod = (
        df.groupby(["product_name", "product_category"], as_index=False)
        .agg(
            batches=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            defective_units=("defective_units", "sum"),
            avg_downtime_min=("machine_downtime_minutes", "mean"),
            avg_efficiency_pct=("production_efficiency_pct", "mean"),
            total_cost_usd=("production_cost_usd", "sum"),
            raw_material_kg=("raw_material_consumption_kg", "sum"),
        )
    )
    prod["defect_rate_pct"] = (
        (prod["defective_units"] / prod["units_produced"].clip(lower=1)) * 100.0
    ).round(2)
    prod["avg_downtime_min"] = prod["avg_downtime_min"].round(2)
    prod["avg_efficiency_pct"] = prod["avg_efficiency_pct"].round(2)
    prod["cost_per_unit_usd"] = (
        prod["total_cost_usd"] / prod["units_produced"].clip(lower=1)
    ).round(2)
    return prod.sort_values("defect_rate_pct", ascending=False).reset_index(drop=True)


def compute_machine_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute machine-wise output, defect rate, downtime, efficiency, and anomaly count."""
    if df.empty:
        return pd.DataFrame()

    mach = (
        df.groupby(["machine_id", "manufacturing_unit"], as_index=False)
        .agg(
            batches=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            defective_units=("defective_units", "sum"),
            total_downtime_min=("machine_downtime_minutes", "sum"),
            avg_downtime_min=("machine_downtime_minutes", "mean"),
            avg_efficiency_pct=("production_efficiency_pct", "mean"),
            anomalies=("is_anomaly", "sum") if "is_anomaly" in df.columns else ("production_id", lambda _: 0),
        )
    )
    mach["defect_rate_pct"] = (
        (mach["defective_units"] / mach["units_produced"].clip(lower=1)) * 100.0
    ).round(2)
    mach["total_downtime_hrs"] = (mach["total_downtime_min"] / 60.0).round(1)
    mach["avg_downtime_min"] = mach["avg_downtime_min"].round(2)
    mach["avg_efficiency_pct"] = mach["avg_efficiency_pct"].round(2)
    return mach.sort_values("avg_downtime_min", ascending=False).reset_index(drop=True)


def compute_unit_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute manufacturing site/unit performance rollup."""
    if df.empty:
        return pd.DataFrame()

    unit = (
        df.groupby("manufacturing_unit", as_index=False)
        .agg(
            batches=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            defective_units=("defective_units", "sum"),
            avg_downtime_min=("machine_downtime_minutes", "mean"),
            avg_efficiency_pct=("production_efficiency_pct", "mean"),
            total_cost_usd=("production_cost_usd", "sum"),
            anomalies=("is_anomaly", "sum") if "is_anomaly" in df.columns else ("production_id", lambda _: 0),
        )
    )
    unit["defect_rate_pct"] = (
        (unit["defective_units"] / unit["units_produced"].clip(lower=1)) * 100.0
    ).round(2)
    unit["avg_downtime_min"] = unit["avg_downtime_min"].round(2)
    unit["avg_efficiency_pct"] = unit["avg_efficiency_pct"].round(2)
    unit["good_yield_pct"] = (100.0 - unit["defect_rate_pct"]).round(2)
    return unit.sort_values("units_produced", ascending=False).reset_index(drop=True)


def compute_inspection_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Count batches and share percentage per Quality Inspection Status."""
    if df.empty:
        return pd.DataFrame()

    dist = (
        df.groupby("quality_inspection_status", as_index=False)
        .agg(
            batch_count=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            defective_units=("defective_units", "sum"),
        )
        .sort_values("batch_count", ascending=False)
    )
    dist["share_pct"] = ((dist["batch_count"] / len(df)) * 100.0).round(2)
    return dist


def generate_rule_based_alerts(
    df: pd.DataFrame,
    defect_rate_threshold_pct: float = DEFAULT_DEFECT_RATE_THRESHOLD_PCT,
    downtime_threshold_min: float = DEFAULT_DOWNTIME_THRESHOLD_MIN,
    efficiency_threshold_pct: float = DEFAULT_EFFICIENCY_THRESHOLD_PCT,
    include_efficiency_alerts: bool = False,
) -> pd.DataFrame:
    """Evaluate configurable manufacturing alert rules over database records.

    Rules:
    - Defect Rate > `defect_rate_threshold_pct` -> High Priority Alert
    - Machine Downtime > `downtime_threshold_min` -> Downtime Alert
    - ML `is_anomaly == 1` -> Anomaly Alert
    - Optional: Efficiency < `efficiency_threshold_pct` -> Efficiency Watch
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "production_id",
                "production_date",
                "manufacturing_unit",
                "machine_id",
                "product_name",
                "alert_type",
                "severity",
                "metric_value",
                "threshold",
                "message",
            ]
        )

    alerts: list[dict[str, Any]] = []

    # 1. Defect rate alerts
    high_defect = df[df["defect_percentage"] > defect_rate_threshold_pct]
    for row in high_defect.to_dict(orient="records"):
        severity = "CRITICAL" if row["defect_percentage"] >= defect_rate_threshold_pct * 2 else "HIGH"
        alerts.append(
            {
                "production_id": row["production_id"],
                "production_date": row["production_date"],
                "manufacturing_unit": row["manufacturing_unit"],
                "machine_id": row["machine_id"],
                "product_name": row["product_name"],
                "alert_type": "High Priority Alert",
                "severity": severity,
                "metric_value": f"{row['defect_percentage']:.2f}%",
                "threshold": f"> {defect_rate_threshold_pct:.1f}%",
                "message": (
                    f"Defect rate {row['defect_percentage']:.2f}% "
                    f"({row['defective_units']}/{row['units_produced']} units) exceeded threshold."
                ),
            }
        )

    # 2. Machine downtime alerts
    high_dt = df[df["machine_downtime_minutes"] > downtime_threshold_min]
    for row in high_dt.to_dict(orient="records"):
        severity = "CRITICAL" if row["machine_downtime_minutes"] >= downtime_threshold_min * 2 else "MEDIUM"
        alerts.append(
            {
                "production_id": row["production_id"],
                "production_date": row["production_date"],
                "manufacturing_unit": row["manufacturing_unit"],
                "machine_id": row["machine_id"],
                "product_name": row["product_name"],
                "alert_type": "Downtime Alert",
                "severity": severity,
                "metric_value": f"{row['machine_downtime_minutes']:.1f} min",
                "threshold": f"> {downtime_threshold_min:.0f} min",
                "message": (
                    f"Machine {row['machine_id']} experienced {row['machine_downtime_minutes']:.1f} min downtime."
                ),
            }
        )

    # 3. ML Anomaly alerts
    if "is_anomaly" in df.columns:
        anom_df = df[df["is_anomaly"] == 1]
        for row in anom_df.to_dict(orient="records"):
            reason = row.get("anomaly_reason") or "Unusual combination of defect, downtime, and volume."
            alerts.append(
                {
                    "production_id": row["production_id"],
                    "production_date": row["production_date"],
                    "manufacturing_unit": row["manufacturing_unit"],
                    "machine_id": row["machine_id"],
                    "product_name": row["product_name"],
                    "alert_type": "Anomaly Alert",
                    "severity": "HIGH",
                    "metric_value": f"Score {float(row.get('anomaly_score', 0.0)):.3f}",
                    "threshold": "Isolation Forest",
                    "message": reason,
                }
            )

    # 4. Optional Efficiency watch
    if include_efficiency_alerts:
        low_eff = df[df["production_efficiency_pct"] < efficiency_threshold_pct]
        for row in low_eff.to_dict(orient="records"):
            alerts.append(
                {
                    "production_id": row["production_id"],
                    "production_date": row["production_date"],
                    "manufacturing_unit": row["manufacturing_unit"],
                    "machine_id": row["machine_id"],
                    "product_name": row["product_name"],
                    "alert_type": "Efficiency Alert",
                    "severity": "MEDIUM",
                    "metric_value": f"{row['production_efficiency_pct']:.2f}%",
                    "threshold": f"< {efficiency_threshold_pct:.1f}%",
                    "message": f"Production efficiency dropped to {row['production_efficiency_pct']:.2f}%.",
                }
            )

    if not alerts:
        return pd.DataFrame(
            columns=[
                "production_id",
                "production_date",
                "manufacturing_unit",
                "machine_id",
                "product_name",
                "alert_type",
                "severity",
                "metric_value",
                "threshold",
                "message",
            ]
        )

    alerts_df = pd.DataFrame(alerts)
    severity_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    alerts_df["_rank"] = alerts_df["severity"].map(severity_rank).fillna(9)
    alerts_df = (
        alerts_df.sort_values(["_rank", "production_date"], ascending=[True, False])
        .drop(columns=["_rank"])
        .reset_index(drop=True)
    )
    return alerts_df

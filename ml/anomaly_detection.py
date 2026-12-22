"""Basic Machine Learning Anomaly Detection using Isolation Forest.

How it works (beginner-friendly overview):
-----------------------------------------
Isolation Forest is an unsupervised machine learning algorithm that detects
unusual records without needing pre-labeled examples of "bad" production runs.
It builds many random decision trees that split records across three metrics:
  1. `defect_percentage`
  2. `machine_downtime_minutes`
  3. `units_produced`

Normal batches sit close together in dense clusters and require many random
splits to isolate. Unusual batches (e.g., sudden defect spikes or severe
machine downtime) lie far away from normal clusters, so they get isolated in
very few splits and receive lower anomaly scores.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from database.database import MedTechDatabase
from utils.config import DEFAULT_DB_PATH

logger = logging.getLogger(__name__)

ANOMALY_FEATURES = [
    "defect_percentage",
    "machine_downtime_minutes",
    "units_produced",
]


def _explain_anomaly_row(
    row: pd.Series,
    feature_stats: dict[str, tuple[float, float]],
) -> str:
    """Create a plain-English reason describing why a batch looks unusual."""
    reasons: list[str] = []

    d_mean, d_std = feature_stats["defect_percentage"]
    t_mean, t_std = feature_stats["machine_downtime_minutes"]
    u_mean, u_std = feature_stats["units_produced"]

    if d_std > 0 and (row["defect_percentage"] - d_mean) / d_std >= 1.8:
        reasons.append(f"High defect rate ({row['defect_percentage']:.2f}%)")
    if t_std > 0 and (row["machine_downtime_minutes"] - t_mean) / t_std >= 1.8:
        reasons.append(f"Extended downtime ({row['machine_downtime_minutes']:.1f} min)")
    if u_std > 0:
        u_z = (row["units_produced"] - u_mean) / u_std
        if u_z >= 2.0:
            reasons.append(f"Unusually high output ({int(row['units_produced'])} units)")
        elif u_z <= -1.6:
            reasons.append(f"Unusually low output ({int(row['units_produced'])} units)")

    if not reasons:
        reasons.append("Unusual combination of defect rate, downtime, and output")
    return "; ".join(reasons)


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.03,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run Isolation Forest on production records and attach anomaly columns.

    Args:
        df: Cleaned production DataFrame containing `ANOMALY_FEATURES`.
        contamination: Expected proportion of anomalies (between 0.005 and 0.20).
        random_state: Fixed seed for reproducible results.

    Returns:
        Copy of DataFrame with `is_anomaly`, `anomaly_score`, and `anomaly_reason`.
    """
    if df.empty:
        return df.copy()

    missing_cols = [c for c in ANOMALY_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required ML feature columns: {missing_cols}")

    contamination = float(np.clip(contamination, 0.005, 0.20))
    result = df.copy()

    # Standardize features so units_produced (100s) doesn't dominate defect_percentage (1-20)
    X_raw = result[ANOMALY_FEATURES].astype(float).fillna(0.0).to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    preds = model.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
    # Higher positive anomaly_score indicates stronger anomaly (inverted decision_function)
    raw_scores = -model.decision_function(X_scaled)

    result["is_anomaly"] = (preds == -1).astype(int)
    result["anomaly_score"] = np.round(raw_scores, 4)

    # Precompute stats for plain-English explanations
    feature_stats = {
        col: (float(result[col].mean()), float(result[col].std(ddof=0)))
        for col in ANOMALY_FEATURES
    }

    reasons = []
    for is_anom, (_, row) in zip(result["is_anomaly"], result.iterrows()):
        if is_anom == 1:
            reasons.append(_explain_anomaly_row(row, feature_stats))
        else:
            reasons.append("")
    result["anomaly_reason"] = reasons

    n_anom = int(result["is_anomaly"].sum())
    logger.info(
        "Isolation Forest scored %d records -> detected %d anomalies (%.2f%%).",
        len(result),
        n_anom,
        (n_anom / len(result)) * 100.0,
    )
    return result


def run_and_persist_anomaly_detection(
    db_path: Optional[Path | str] = None,
    contamination: float = 0.03,
) -> dict[str, Any]:
    """Load database records, execute Isolation Forest, and persist results."""
    db = MedTechDatabase(db_path=db_path or DEFAULT_DB_PATH)
    df = db.fetch_production_records()

    if df.empty:
        return {
            "total_records_scored": 0,
            "anomalies_detected": 0,
            "anomaly_rate_pct": 0.0,
            "contamination": contamination,
        }

    scored_df = detect_anomalies(df, contamination=contamination)
    anomalies_count = db.update_anomaly_results(
        scored_df=scored_df,
        contamination=contamination,
        features_used=ANOMALY_FEATURES,
    )

    return {
        "total_records_scored": int(len(scored_df)),
        "anomalies_detected": int(anomalies_count),
        "anomaly_rate_pct": round((anomalies_count / len(scored_df)) * 100.0, 2),
        "contamination": float(contamination),
    }


MODEL_EXPLANATION_TEXT = """
**How Isolation Forest Works (Plain-English Guide)**

1. **No labels required**: Instead of training on manually tagged "bad" batches, Isolation Forest learns what a *typical* manufacturing batch looks like directly from the data.
2. **Three core signals**: Each batch is evaluated using **Defect Percentage (%)**, **Machine Downtime (minutes)**, and **Units Produced**. Values are first scaled with `StandardScaler` so no single unit dominates.
3. **Random isolation trees**: The algorithm builds 150 random trees that slice the data. Normal batches sit in crowded regions and take many splits to isolate. Unusual batches (e.g., sudden defect spikes or severe machine breakdowns) sit far from the crowd and are isolated in just a few splits.
4. **Actionable score & reason**: Every flagged `Production ID` receives an anomaly score (higher = more unusual) plus a plain-English reason comparing it to plant averages.
""".strip()

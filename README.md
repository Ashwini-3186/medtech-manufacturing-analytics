# MedTech Manufacturing Quality & Production Analytics Platform

An end-to-end **Data Engineering** platform simulating global medical device manufacturing operations (inspired by companies like Philips Healthcare). It generates realistic production telemetry, enforces automated data quality validation, executes an idempotent incremental **ETL pipeline** into a **SQLite** warehouse, runs beginner-friendly **Isolation Forest** anomaly detection, triggers configurable quality alerts, and serves live analytics via an interactive **Streamlit** dashboard.

---

## 1. Project Overview

Medical technology manufacturers operate high-precision assembly lines across global sites where even small defect spikes or unplanned machine downtime can impact patient safety, regulatory compliance, and supply reliability. This platform demonstrates how raw, messy plant CSV exports are transformed into clean, audited, analytics-ready insights.

**Key Capabilities**
- **5,500+ realistic synthetic MedTech records** (Patient Monitors, MRI Gradient Coils, CT X-Ray Tubes, Ultrasound Transducers, AEDs, ICU Ventilators, ECG Cables, Infusion Pumps) across 4 global plants and 12 machines, with controlled real-world data defects injected for ETL testing.
- **Automated Extract–Transform–Load (ETL) pipeline** supporting full and incremental CSV drops with zero duplicate insertions.
- **Automated Data Quality Framework** validating records *before* and *after* cleaning and persisting audit history in SQLite and JSON.
- **Live SQL-backed KPI Analytics** (zero hardcoded dashboard metrics) with weighted defect rates, OEE-inspired production efficiency, daily/monthly trends, and machine/product/site scorecards.
- **ML Anomaly Detection** using Scikit-learn `IsolationForest` with plain-English explanations per flagged `Production ID`.
- **Configurable Rule-Based Alert System** for defect rates, downtime thresholds, and ML anomalies.
- **Minimal Interactive Streamlit Dashboard** styled with an off-white, charcoal, and muted lavender theme and interactive Plotly charts.

---

## 2. Business Problem

Manufacturing quality and operations teams frequently struggle with:
1. **Fragmented, messy plant exports** containing missing entries, inconsistent casing, duplicate IDs, mixed date formats, and currency/unit strings.
2. **Delayed visibility into rising defect rates** across specific device lines, sites, or aging equipment.
3. **Unplanned machine downtime** eroding shift availability and inflating per-unit manufacturing costs.
4. **Manual exception review** where unusual combinations of defect rate, downtime, and output go unnoticed until post-batch audits.

This platform addresses these challenges by automating ingestion, validation, warehousing, anomaly detection, and alerting in one reproducible pipeline.

---

## 3. Project Architecture

```mermaid
flowchart LR
    A["Raw CSV Drops<br/>(data/raw/*.csv)"] --> B["EXTRACT<br/>(pipelines/extract.py)"]
    B --> C["DQ Validation [RAW]<br/>(utils/data_validation.py)"]
    C --> D["TRANSFORM<br/>(pipelines/transform.py)"]
    D --> E["DQ Validation [CLEANED]<br/>(utils/data_validation.py)"]
    E --> F["Incremental LOAD<br/>(pipelines/load.py)"]
    F --> G[("SQLite Warehouse<br/>medtech_manufacturing.db")]
    G --> H["ML Anomaly Detection<br/>(Isolation Forest)"]
    H --> G
    G --> I["Analytics & Alert Engine<br/>(analytics/production_metrics.py)"]
    I --> J["Interactive Streamlit Dashboard<br/>(dashboard/app.py)"]
```

### Folder Structure

```text
medtech-manufacturing-analytics/
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server configuration
├── data/
│   ├── raw/                        # Raw CSV datasets (initial + incremental batches)
│   └── processed/                  # Cleaned CSV snapshots & JSON DQ reports
├── database/
│   └── database.py                 # SQLite schema, incremental loader, audit logs & SQL queries
├── pipelines/
│   ├── generate_data.py            # Synthetic MedTech dataset & incremental batch generator
│   ├── extract.py                  # Schema-checked CSV extractor
│   ├── transform.py                # Cleaning, imputation, dedup, KPI feature engineering
│   ├── load.py                     # Idempotent SQLite loader & processed CSV snapshot writer
│   └── etl_pipeline.py             # End-to-end ETL orchestrator with audit logging
├── analytics/
│   └── production_metrics.py       # Weighted KPIs, trends, breakdowns & rule-based alerts
├── ml/
│   └── anomaly_detection.py        # Scikit-learn Isolation Forest & human-readable explanations
├── dashboard/
│   └── app.py                      # Interactive Streamlit dashboard (6 pages)
├── utils/
│   ├── config.py                   # Paths, product catalog, sites, default thresholds
│   └── data_validation.py          # Automated pre/post-clean DQ checks & reporting
├── tests/
│   └── test_pipeline.py            # Unit tests (cleaning, dedup, DQ, ETL, DB, ML, alerts)
├── .env.example                    # Optional environment variable overrides
├── requirements.txt
├── README.md
└── main.py                         # CLI entrypoint
```

---

## 4. Technologies Used

- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Database & Querying:** SQL, SQLite (`sqlite3` with WAL mode, CHECK constraints, foreign keys, indexes)
- **Visualization & UI:** Streamlit, Plotly
- **Machine Learning:** Scikit-learn (`IsolationForest`, `StandardScaler`)
- **Testing:** Pytest
- **Version Control:** Git

---

## 5. ETL Workflow

1. **Extract (`pipelines/extract.py`)**
   - Reads one or multiple CSV files from `data/raw/` as strings to prevent premature type coercion errors.
   - Verifies all 11 required columns exist and attaches `_source_file` lineage metadata.
2. **Pre-Clean Validation (`utils/data_validation.py`)**
   - Measures missing values, duplicate rows/IDs, invalid production quantities (`<= 0`), negative downtime, incorrect defect counts (`< 0` or `> units_produced`), and negative cost/material values.
3. **Transform (`pipelines/transform.py`)**
   - Standardizes `Product Name`, `Manufacturing Unit`, `Machine ID`, and `Quality Inspection Status` (e.g., `" pass "`, `"PASS"`, `"ok"` → `"Passed"`).
   - Parses mixed date formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `YYYY/MM/DD`) to ISO `YYYY-MM-DD`.
   - Parses formatted numbers (e.g., `"$185,500.00"`, `"15.5 min"`).
   - Removes exact duplicates and duplicate `Production ID`s.
   - Replaces invalid out-of-range numbers with `NaN` and imputes missing metrics using product-group medians (defect rates imputed from each product's weighted defect ratio).
   - Engineers derived KPIs:
     - `good_units = units_produced - defective_units`
     - `defect_percentage = (defective_units / units_produced) * 100`
     - `cost_per_good_unit = production_cost_usd / good_units`
     - `production_efficiency_pct = Availability × Quality Yield × 100` (based on an 8-hour / 480-minute shift)
4. **Post-Clean Validation**
   - Confirms the transformed dataset achieves a **100.00%** data quality score with zero rule violations.
5. **Incremental Load (`pipelines/load.py` & `database/database.py`)**
   - Queries existing `production_id` keys and inserts **only new records** (`INSERT OR IGNORE`), guaranteeing idempotency across repeated runs and overlapping batches.
   - Updates `data/processed/medtech_production_cleaned.csv`, `data/processed/data_quality_report_latest.json`, and SQLite audit tables (`pipeline_runs`, `data_quality_reports`).

---

## 6. Database Schema (SQLite)

| Table | Purpose | Key Columns |
| --- | --- | --- |
| `production_records` | Core cleaned fact table with CHECK constraints & indexes | `production_id` (PK), `product_name`, `product_category`, `production_date`, `manufacturing_unit`, `machine_id`, `units_produced`, `defective_units`, `good_units`, `defect_percentage`, `machine_downtime_minutes`, `raw_material_consumption_kg`, `quality_inspection_status`, `production_cost_usd`, `cost_per_good_unit`, `production_efficiency_pct`, `is_anomaly`, `anomaly_score`, `anomaly_reason`, `source_file`, `loaded_at` |
| `pipeline_runs` | ETL execution audit & lineage log | `run_id` (PK), `run_timestamp`, `source_files`, `status`, `records_extracted`, `duplicates_removed`, `invalid_values_fixed`, `missing_values_imputed`, `records_inserted`, `records_skipped_existing`, `duration_seconds` |
| `data_quality_reports` | Pre- and post-ETL validation snapshots | `report_id` (PK), `run_id` (FK), `stage` (`RAW`/`CLEANED`), individual issue counts, `quality_score_pct`, `summary_json` |
| `anomaly_runs` | Isolation Forest scoring history | `anomaly_run_id` (PK), `run_timestamp`, `contamination`, `total_records_scored`, `anomalies_detected`, `anomaly_rate_pct`, `features_used` |

Indexes are created on `production_date`, `product_name`, `manufacturing_unit`, `machine_id`, `quality_inspection_status`, and `is_anomaly`.

---

## 7. Data Quality Framework

Every ETL run executes 6 automated checks and outputs a console summary, a SQLite audit row, and a JSON diff report (`data/processed/data_quality_report_latest.json`):
1. Missing value detection (total and per column).
2. Duplicate record & duplicate `Production ID` detection.
3. Invalid production quantity detection (`<= 0`).
4. Negative machine downtime detection (`< 0`).
5. Incorrect defect quantity detection (`< 0` or `> units_produced`).
6. Negative raw material consumption or production cost detection (`< 0`).

---

## 8. Anomaly Detection Approach (Isolation Forest)

Implemented in `ml/anomaly_detection.py` using **Scikit-learn `IsolationForest`** — simple, interpretable, and unsupervised:
- **Features used:** `defect_percentage`, `machine_downtime_minutes`, `units_produced`
- **Scaling:** `StandardScaler` ensures batch volume doesn't overshadow defect % or downtime.
- **How it works:** Builds 150 random isolation trees. Normal batches lie in dense clusters and require many splits to isolate; unusual batches (defect spikes, severe breakdowns, abnormal volumes) lie far away and are isolated quickly.
- **Explainability:** Each flagged `Production ID` stores an inverted anomaly score (higher = more unusual) plus a plain-English `anomaly_reason` comparing its metrics against plant averages (e.g., `"High defect rate (14.20%); Extended downtime (162.5 min)"`).

---

## 9. Dashboard Modules & Alert System

The Streamlit dashboard (`dashboard/app.py`) reads all metrics live from SQLite across 6 pages:
1. **Executive Overview** — KPI cards (production, defects, defect rate, downtime, efficiency), monthly volume vs defect rate, quality inspection distribution, unit output, product defect comparison, and operational cost snapshot.
2. **Production Trends** — Daily production with 7-day moving average, monthly good vs defective units, efficiency vs downtime trends, and monthly summary table.
3. **Quality & Machine Analytics** — Machine downtime vs alert threshold, reliability scatter matrix, product defect rates, unit efficiency, and detailed data tables.
4. **Anomaly Detection (ML)** — Plain-English Isolation Forest guide, configurable `contamination` slider, scatter clusters, flagged `Production ID` table, CSV export, and model run history.
5. **Alert Center** — Configurable rule-based alerts (`Defect Rate > threshold` → High Priority Alert, `Downtime > threshold` → Downtime Alert, `ML flag = 1` → Anomaly Alert, optional Efficiency Watch), severity filters, chart, and CSV export.
6. **ETL & Data Quality** — Idempotent ETL trigger, incremental batch simulation, before-vs-after Data Quality chart, execution audit log, and sample warehouse records.

Global sidebar filters cover **Date Range**, **Product Name**, **Manufacturing Unit**, **Machine ID**, and **Alert Thresholds**.

---

## 10. Testing & Code Quality

Automated unit tests (`tests/test_pipeline.py`) verify:
- Raw data quality issue detection (all 6 validation rules).
- Cleaning, standardization, mixed-date parsing, and duplicate removal.
- Incremental database loading without duplicate insertions.
- Full end-to-end ETL execution and audit logging.
- Analytics KPIs, rule-based alert triggering, and Isolation Forest scoring.
- Overlapping incremental batch ingestion end-to-end.
- Empty input handling and dynamic alert threshold reactivity.

---

## 11. Configuration & Security

- **No sensitive credentials required:** All datasets are synthetically generated and stored locally in SQLite without paid APIs.
- **Optional environment overrides:** `MEDTECH_DB_PATH`, `MEDTECH_RAW_DATA_DIR`, and `MEDTECH_PROCESSED_DATA_DIR` (see `.env.example`).
- **Git hygiene:** `.gitignore` excludes local `.db`, generated CSV/JSON outputs, `.env`, `.env.local`, and `.streamlit/secrets.toml`.

---

## 12. Future Improvements

- Migrate storage backend from SQLite to **PostgreSQL** with SQLAlchemy ORM & connection pooling.
- Schedule automated daily ETL ingestion with **Apache Airflow** or **Prefect**.
- Add **Great Expectations** or **dbt** data transformation models and lineage docs.
- Add **Docker** & `docker-compose.yml` for containerized execution.
- Extend alerting with email/Slack notifications for `CRITICAL` severity quality events.
- Incorporate predictive maintenance modeling once historical sensor/vibration telemetry is available.

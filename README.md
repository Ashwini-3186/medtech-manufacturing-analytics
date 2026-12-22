# MedTech Manufacturing Quality & Production Analytics Platform

An end-to-end **Data Engineering** platform simulating global medical device manufacturing operations (inspired by companies like Philips Healthcare). It generates realistic production telemetry, enforces automated data quality validation, executes an idempotent incremental **ETL pipeline** into a **SQLite** warehouse, runs beginner-friendly **Isolation Forest** anomaly detection, triggers configurable quality alerts, and serves live executive analytics via an interactive **Streamlit** dashboard.

---

## 1. Project Overview

Medical technology manufacturers operate high-precision assembly lines across global sites where even small defect spikes or unplanned machine downtime can impact patient safety, regulatory compliance, and supply reliability. This platform demonstrates how a production-minded Data Engineering workflow turns messy raw plant CSV exports into clean, audited, analytics-ready insights.

**Key Capabilities**
- **5,500+ realistic synthetic MedTech records** (Patient Monitors, MRI Gradient Coils, CT X-Ray Tubes, Ultrasound Transducers, AEDs, ICU Ventilators, ECG Cables, Infusion Pumps) across 4 global plants and 12 machines, with controlled real-world data defects injected for ETL testing.
- **Automated Extract–Transform–Load (ETL) pipeline** supporting full and incremental CSV drops with zero duplicate insertions.
- **Automated Data Quality Framework** validating records *before* and *after* cleaning and persisting audit history in SQLite and JSON.
- **Live SQL-backed KPI Analytics** (zero hardcoded dashboard metrics) with weighted defect rates, OEE-inspired production efficiency, daily/monthly trends, and machine/product/site scorecards.
- **Beginner-Friendly ML Anomaly Detection** using Scikit-learn `IsolationForest` with plain-English explanations per flagged `Production ID`.
- **Configurable Rule-Based Alert System** for defect rates, downtime thresholds, and ML anomalies.
- **Minimal Editorial Streamlit Dashboard** with an understated off-white, charcoal, and muted lavender theme and interactive Plotly visualizations.

---

## 2. Business Problem

Manufacturing quality and operations teams frequently struggle with:
1. **Fragmented, messy plant exports** containing missing entries, inconsistent casing, duplicate IDs, mixed date formats, and currency/unit strings.
2. **Delayed visibility into rising defect rates** across specific device lines, sites, or aging equipment.
3. **Unplanned machine downtime** eroding shift availability and inflating per-unit manufacturing costs.
4. **Manual exception review** where unusual combinations of defect rate, downtime, and output go unnoticed until post-batch audits.

This platform solves those challenges by automating ingestion, validation, warehousing, anomaly detection, and alerting in one reproducible pipeline.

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
│   └── app.py                      # Minimal off-white, charcoal & muted lavender Streamlit dashboard
├── utils/
│   ├── config.py                   # Paths, product catalog, sites, default thresholds
│   └── data_validation.py          # Automated pre/post-clean DQ checks & reporting
├── tests/
│   └── test_pipeline.py            # Unit tests (cleaning, dedup, DQ, ETL, DB, ML, alerts)
├── requirements.txt
├── README.md
└── main.py                         # CLI entrypoint
```

---

## 4. Technologies Used

- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Database & Querying:** SQL, SQLite (`sqlite3` with indexes, constraints, foreign keys)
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

Every ETL run executes 6 automated checks and outputs both a console log, a SQLite row, and a JSON diff report (`data/processed/data_quality_report_latest.json`):
1. Missing value detection (total and per column).
2. Duplicate record & duplicate `Production ID` detection.
3. Invalid production quantity detection (`<= 0`).
4. Negative machine downtime detection (`< 0`).
5. Incorrect defect quantity detection (`< 0` or `> units_produced`).
6. Negative raw material consumption or production cost detection (`< 0`).

---

## 8. Anomaly Detection Approach (Isolation Forest)

Implemented in `ml/anomaly_detection.py` using **Scikit-learn `IsolationForest`** — intentionally simple, interpretable, and unsupervised:
- **Features used:** `defect_percentage`, `machine_downtime_minutes`, `units_produced`
- **Scaling:** `StandardScaler` ensures batch volume doesn't overshadow defect % or downtime.
- **How it works:** Builds 150 random isolation trees. Normal batches lie in dense clusters and require many splits to isolate; unusual batches (defect spikes, severe breakdowns, abnormal volumes) lie far away and are isolated quickly.
- **Explainability:** Each flagged `Production ID` stores an inverted anomaly score (higher = more unusual) plus a plain-English `anomaly_reason` comparing its metrics against fleet averages (e.g., `"High defect rate (14.20%); Extended downtime (162.5 min)"`).

---

## 9. Installation Instructions

```bash
# 1. Navigate to the project folder
cd medtech-manufacturing-analytics

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 10. How to Run the Project

### Step 1: Run Data Generation, ETL Pipeline & Anomaly Detection
```bash
python main.py --all
```

Optional CLI commands:
```bash
python main.py --generate           # Regenerate 5,500+ raw CSV records
python main.py --generate-batch     # Generate incremental batch CSV with overlapping IDs
python main.py --etl                # Re-run ETL (idempotent incremental load)
python main.py --anomalies          # Re-run Isolation Forest scoring
python main.py --summary            # Print live SQLite warehouse KPIs
```

### Step 2: Launch the Interactive Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

### Step 3: Run Unit Tests
```bash
pytest -v
```

---

## 11. Configuration & Security

- **No sensitive credentials required:** All datasets are generated synthetically and stored locally in SQLite without paid APIs.
- **Optional environment overrides:** See [`.env.example`](.env.example) for optional path variables (`MEDTECH_DB_PATH`, `MEDTECH_RAW_DATA_DIR`, `MEDTECH_PROCESSED_DATA_DIR`).
- **Streamlit config:** [`.streamlit/config.toml`](.streamlit/config.toml) configures the minimal off-white, charcoal, and muted lavender theme, headless cloud mode, XSRF protection, and disabled telemetry.
- **Git hygiene:** `.gitignore` excludes local `.db`, generated CSV/JSON outputs, `.env`, `.env.local`, and `.streamlit/secrets.toml` so no local data or credentials are ever committed.

---

## 12. GitHub Upload & Streamlit Community Cloud Deployment Guide

### Part A — Push to GitHub

```bash
cd medtech-manufacturing-analytics

# Confirm only clean source files are staged (no .db, .csv, or secrets)
git status

# Stage and commit all project files
git add .
git commit -m "Initial commit: MedTech Manufacturing Quality & Production Analytics Platform"

# Create a new empty repository on GitHub (e.g., medtech-manufacturing-analytics), then:
git branch -M main
git remote add origin https://github.com/<your-username>/medtech-manufacturing-analytics.git
git push -u origin main
```

### Part B — Deploy on Streamlit Community Cloud

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with your **GitHub** account.
2. Click **Create app** (or **New app**).
3. Select:
   - **Repository:** `<your-username>/medtech-manufacturing-analytics`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
4. *(Optional)* Under **Advanced settings**, choose **Python 3.11** (or 3.10–3.13) and add any optional path overrides from `.env.example` if desired. No secrets are required.
5. Click **Deploy!**. Streamlit Cloud installs `requirements.txt` automatically and launches the dashboard.
6. **Automatic first-launch initialization:** Even when `.db` and `.csv` files do not exist on a brand-new cloud container, `dashboard/app.py` automatically creates the SQLite schema, generates 5,500+ synthetic records, runs the full ETL & Data Quality pipeline, persists the warehouse to SQLite for the lifetime of the container, scores anomalies with Isolation Forest, and opens straight into the live Executive Overview.

> **Production Note on Storage:** SQLite persists across all sessions and reruns while the container is running. Streamlit Community Cloud uses ephemeral container disks across cold restarts/redeployments — if a container restarts fresh, the app automatically re-initializes the synthetic warehouse on first load. For permanent cross-restart persistence, connect a managed **PostgreSQL** database in `database/database.py`.

---

## 13. Screenshots

> Add screenshots of your running dashboard below when publishing to GitHub:

- `docs/screenshots/executive_overview.png` — Executive Overview KPI cards & monthly trends
- `docs/screenshots/quality_machine_analytics.png` — Machine downtime & product defect comparisons
- `docs/screenshots/anomaly_detection.png` — Isolation Forest clusters & flagged Production IDs
- `docs/screenshots/etl_data_quality.png` — Before vs After ETL Data Quality validation report

---

## 14. Future Improvements

- Migrate storage backend from SQLite to **PostgreSQL** with SQLAlchemy ORM & connection pooling.
- Schedule automated daily ETL ingestion with **Apache Airflow** or **Prefect**.
- Add **Great Expectations** or **dbt** data transformation models & lineage docs.
- Add **Docker** & `docker-compose.yml` for one-command deployment.
- Extend alerting with email/Slack notifications for `CRITICAL` severity quality events.
- Incorporate predictive maintenance modeling once historical sensor/vibration telemetry is available.
#   m e d t e c h - m a n u f a c t u r i n g - a n a l y t i c s  
 
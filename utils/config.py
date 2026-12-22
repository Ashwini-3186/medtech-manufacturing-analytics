"""Centralized configuration for the MedTech Manufacturing Analytics Platform.

Supports optional environment-variable overrides (no credentials required) so the
same codebase runs seamlessly on local machines, Docker, CI, and Streamlit
Community Cloud.
"""

import os
from pathlib import Path

# Directory layout
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = Path(os.getenv("MEDTECH_RAW_DATA_DIR", str(DATA_DIR / "raw")))
PROCESSED_DATA_DIR = Path(os.getenv("MEDTECH_PROCESSED_DATA_DIR", str(DATA_DIR / "processed")))
DATABASE_DIR = BASE_DIR / "database"

# Default file paths (overridable via environment variables)
DEFAULT_DB_PATH = Path(
    os.getenv("MEDTECH_DB_PATH", str(DATABASE_DIR / "medtech_manufacturing.db"))
)
DEFAULT_RAW_CSV = RAW_DATA_DIR / "medtech_production_raw.csv"
DEFAULT_INCREMENTAL_CSV = RAW_DATA_DIR / "medtech_production_batch_02.csv"
DEFAULT_CLEANED_CSV = PROCESSED_DATA_DIR / "medtech_production_cleaned.csv"
DEFAULT_DQ_REPORT_JSON = PROCESSED_DATA_DIR / "data_quality_report_latest.json"

# Operational constants
SHIFT_DURATION_MINUTES = 480.0  # Standard 8-hour manufacturing shift

# Default configurable alert thresholds
DEFAULT_DEFECT_RATE_THRESHOLD_PCT = 5.0
DEFAULT_DOWNTIME_THRESHOLD_MIN = 60.0
DEFAULT_EFFICIENCY_THRESHOLD_PCT = 82.0

# Canonical product catalog (inspired by global MedTech operations)
PRODUCT_CATALOG = {
    "Patient Monitor MX800": {
        "category": "Patient Monitoring",
        "avg_units": 140,
        "std_units": 28,
        "unit_cost": 1850.0,
        "raw_material_kg_per_unit": 4.8,
        "base_defect_rate": 0.018,
    },
    "MRI Gradient Coil 3T": {
        "category": "Diagnostic Imaging",
        "avg_units": 18,
        "std_units": 5,
        "unit_cost": 14200.0,
        "raw_material_kg_per_unit": 62.0,
        "base_defect_rate": 0.025,
    },
    "CT X-Ray Tube Assembly": {
        "category": "Diagnostic Imaging",
        "avg_units": 32,
        "std_units": 8,
        "unit_cost": 8400.0,
        "raw_material_kg_per_unit": 19.5,
        "base_defect_rate": 0.022,
    },
    "Ultrasound Transducer C5-1": {
        "category": "Ultrasound",
        "avg_units": 165,
        "std_units": 32,
        "unit_cost": 920.0,
        "raw_material_kg_per_unit": 1.4,
        "base_defect_rate": 0.019,
    },
    "Portable Defibrillator AED-4": {
        "category": "Emergency Care",
        "avg_units": 120,
        "std_units": 24,
        "unit_cost": 1150.0,
        "raw_material_kg_per_unit": 3.2,
        "base_defect_rate": 0.014,
    },
    "ICU Ventilator E360": {
        "category": "Respiratory Care",
        "avg_units": 55,
        "std_units": 12,
        "unit_cost": 4600.0,
        "raw_material_kg_per_unit": 14.0,
        "base_defect_rate": 0.021,
    },
    "ECG Lead Cable Set": {
        "category": "Patient Monitoring",
        "avg_units": 340,
        "std_units": 65,
        "unit_cost": 88.0,
        "raw_material_kg_per_unit": 0.45,
        "base_defect_rate": 0.016,
    },
    "Infusion Pump SmartFlow": {
        "category": "Therapeutic Devices",
        "avg_units": 180,
        "std_units": 34,
        "unit_cost": 640.0,
        "raw_material_kg_per_unit": 2.3,
        "base_defect_rate": 0.020,
    },
}

# Manufacturing units and their assigned machines (with realistic drift profiles)
MANUFACTURING_UNITS = {
    "Eindhoven Plant (NL)": {
        "machines": ["MCH-EIN-01", "MCH-EIN-02", "MCH-EIN-03"],
        "defect_multiplier": 0.90,
        "downtime_base": 18.0,
        "cost_multiplier": 1.06,
    },
    "Best Imaging Facility (NL)": {
        "machines": ["MCH-BST-01", "MCH-BST-02", "MCH-BST-03"],
        "defect_multiplier": 0.96,
        "downtime_base": 21.0,
        "cost_multiplier": 1.04,
    },
    "Pune MedTech Hub (IN)": {
        "machines": ["MCH-PUN-01", "MCH-PUN-02", "MCH-PUN-03"],
        "defect_multiplier": 1.18,
        "downtime_base": 28.0,
        "cost_multiplier": 0.84,
    },
    "Bothell Assembly Site (US)": {
        "machines": ["MCH-BOT-01", "MCH-BOT-02", "MCH-BOT-03"],
        "defect_multiplier": 1.02,
        "downtime_base": 22.0,
        "cost_multiplier": 1.02,
    },
}

# Machine-specific wear factors (e.g., aging line needing maintenance)
MACHINE_WEAR_FACTORS = {
    "MCH-EIN-01": (0.85, 0.85),
    "MCH-EIN-02": (0.95, 1.00),
    "MCH-EIN-03": (1.05, 1.10),
    "MCH-BST-01": (0.90, 0.90),
    "MCH-BST-02": (1.00, 1.05),
    "MCH-BST-03": (1.15, 1.25),
    "MCH-PUN-01": (1.00, 0.95),
    "MCH-PUN-02": (1.55, 1.65),  # High-wear machine for realistic insights & alerts
    "MCH-PUN-03": (0.95, 1.00),
    "MCH-BOT-01": (0.88, 0.90),
    "MCH-BOT-02": (1.28, 1.35),  # Secondary maintenance watch machine
    "MCH-BOT-03": (0.96, 1.00),
}

# Canonical quality inspection statuses
CANONICAL_INSPECTION_STATUSES = [
    "Passed",
    "Failed",
    "Rework",
    "Pending Review",
]

# Raw-to-canonical mapping for standardization in ETL
STATUS_NORMALIZATION_MAP = {
    "pass": "Passed",
    "passed": "Passed",
    "ok": "Passed",
    "approved": "Passed",
    "fail": "Failed",
    "failed": "Failed",
    "reject": "Failed",
    "rejected": "Failed",
    "rework": "Rework",
    "re-work": "Rework",
    "rework required": "Rework",
    "pending": "Pending Review",
    "pending review": "Pending Review",
    "under review": "Pending Review",
    "hold": "Pending Review",
}

# Required raw CSV column names
RAW_REQUIRED_COLUMNS = [
    "Production ID",
    "Product Name",
    "Production Date",
    "Manufacturing Unit",
    "Machine ID",
    "Units Produced",
    "Defective Units",
    "Machine Downtime",
    "Raw Material Consumption",
    "Quality Inspection Status",
    "Production Cost",
]


def ensure_directories() -> None:
    """Create required project data and database directories if missing."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

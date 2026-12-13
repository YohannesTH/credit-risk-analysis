
from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# SQLite database path
DB_PATH = PROCESSED_DIR / "credit_risk.db"

# Report directories
REPORTS_DIR = ROOT_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"

# Model directory
MODELS_DIR = ROOT_DIR / "models"

# Raw dataset path
RAW_PATH = RAW_DIR / "default of credit card clients.xls"

# Target variable
TARGET = "default_payment_next_month"

# Repayment status columns
PAY_COLUMNS = [
    "pay_0", "pay_2", "pay_3",
    "pay_4", "pay_5", "pay_6",
]

# Monthly bill columns
BILL_COLUMNS = [
    "bill_amt1", "bill_amt2", "bill_amt3",
    "bill_amt4", "bill_amt5", "bill_amt6",
]

# Monthly payment columns
PAY_AMT_COLUMNS = [
    "pay_amt1", "pay_amt2", "pay_amt3",
    "pay_amt4", "pay_amt5", "pay_amt6",
]

# Categorical variables
CATEGORICAL_COLUMNS = [
    "sex", "education", "marriage",
]

# Numeric variables
NUMERIC_COLUMNS = [
    "limit_bal",
    "age",
    *PAY_COLUMNS,
    *BILL_COLUMNS,
    *PAY_AMT_COLUMNS,
]

# Category mappings
SEX_MAP = {
    1: "Male",
    2: "Female",
}

EDUCATION_MAP = {
    0: "Unspecified",
    1: "Graduate school",
    2: "University",
    3: "High school",
    4: "Others",
    5: "Unknown",
    6: "Unknown",
}

MARRIAGE_MAP = {
    0: "Unspecified",
    1: "Married",
    2: "Single",
    3: "Others",
}



import pandas as pd

from src.config import RAW_PATH, TARGET


def standardize_columns(df):
    """
    Convert column names to lowercase snake_case.
    """

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    return df


def load_data(path=RAW_PATH):
    """
    Load the raw Excel dataset.
    """

    df = pd.read_excel(path, header=1)

    df = standardize_columns(df)

    return df


def validate_data(df):
    """
    Validate the dataset structure and target variable.
    """

    expected_columns = [
        "id", "limit_bal", "sex", "education", "marriage", "age",
        "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
        "bill_amt1", "bill_amt2", "bill_amt3",
        "bill_amt4", "bill_amt5", "bill_amt6",
        "pay_amt1", "pay_amt2", "pay_amt3",
        "pay_amt4", "pay_amt5", "pay_amt6",
        TARGET,
    ]

    missing_columns = set(expected_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }

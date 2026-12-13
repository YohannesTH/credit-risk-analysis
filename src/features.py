
import pandas as pd

from src.config import (
    PAY_COLUMNS,
    BILL_COLUMNS,
    PAY_AMT_COLUMNS,
    SEX_MAP,
    EDUCATION_MAP,
    MARRIAGE_MAP,
)


def create_features(df):
    """
    Create additional features for credit risk analysis.
    """

    df = df.copy()

    # Convert categorical codes into readable labels
    df["sex_label"] = df["sex"].map(SEX_MAP)

    df["education_label"] = df["education"].map(
        EDUCATION_MAP
    )

    df["marriage_label"] = df["marriage"].map(
        MARRIAGE_MAP
    )

    # Average monthly bill amount
    df["avg_bill_amt"] = df[BILL_COLUMNS].mean(axis=1)

    # Average monthly payment amount
    df["avg_pay_amt"] = df[PAY_AMT_COLUMNS].mean(axis=1)

    # Highest positive repayment-status code
    df["max_payment_delay"] = (
        df[PAY_COLUMNS]
        .clip(lower=0)
        .max(axis=1)
    )

    # Number of months with positive repayment-status codes
    df["num_delayed_months"] = (
        df[PAY_COLUMNS]
        .gt(0)
        .sum(axis=1)
    )

    return df

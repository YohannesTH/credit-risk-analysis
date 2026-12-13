
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    TARGET,
    FIGURES_DIR,
    TABLES_DIR,
    BILL_COLUMNS,
    PAY_AMT_COLUMNS,
    PAY_COLUMNS,
)


def save_default_distribution(df):
    """
    Plot the distribution of the target variable.
    """

    counts = df[TARGET].value_counts().sort_index()

    labels = ["No Default", "Default"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(labels, counts.values)

    ax.bar_label(bars, padding=4)

    ax.set_title("Distribution of Credit Card Default")
    ax.set_xlabel("Customer Status")
    ax.set_ylabel("Number of Customers")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "default_distribution.png",
        dpi=300
    )
    plt.close(fig)


def save_numeric_distributions(df):
    """
    Plot distributions of important numerical variables.
    """

    columns = [
        "limit_bal",
        "age",
        "avg_bill_amt",
        "avg_pay_amt",
    ]

    for column in columns:

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=column,
            kde=True,
            ax=ax
        )

        ax.set_title(f"Distribution of {column}")

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"{column}_distribution.png",
            dpi=300
        )

        plt.close(fig)


def save_default_rate_by_category(df, column):
    """
    Calculate and plot default rates by category.
    """

    result = (
        df.groupby(column, observed=True)[TARGET]
        .mean()
        .mul(100)
        .reset_index(name="default_rate")
    )

    result.to_csv(
        TABLES_DIR / f"default_rate_by_{column}.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=result,
        x=column,
        y="default_rate",
        ax=ax
    )

    ax.set_title(f"Default Rate by {column}")
    ax.set_ylabel("Default Rate (%)")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"default_rate_by_{column}.png",
        dpi=300
    )

    plt.close(fig)


def save_default_rate_by_repayment_status(df):
    """
    Calculate default rates for each repayment status variable.
    """

    for column in PAY_COLUMNS:

        result = (
            df.groupby(column, observed=True)[TARGET]
            .mean()
            .mul(100)
            .reset_index(name="default_rate")
        )

        result.to_csv(
            TABLES_DIR / f"default_rate_by_{column}.csv",
            index=False
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.barplot(
            data=result,
            x=column,
            y="default_rate",
            ax=ax
        )

        ax.set_title(f"Default Rate by {column}")
        ax.set_xlabel("Repayment Status")
        ax.set_ylabel("Default Rate (%)")

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / f"default_rate_by_{column}.png",
            dpi=300
        )

        plt.close(fig)


def save_correlation_heatmap(df):
    """
    Generate a correlation heatmap for numerical variables.
    """

    columns = [
        "limit_bal",
        "age",
        *PAY_COLUMNS,
        *BILL_COLUMNS,
        *PAY_AMT_COLUMNS,
        TARGET,
    ]

    correlation = df[columns].corr()

    fig, ax = plt.subplots(figsize=(16, 12))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=False,
        ax=ax
    )

    ax.set_title("Correlation Heatmap")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close(fig)


def generate_summary_tables(df):
    """
    Generate descriptive summary tables.
    """

    # Overall default rate
    overall_summary = pd.DataFrame({
        "metric": [
            "total_customers",
            "defaulted_customers",
            "non_defaulted_customers",
            "default_rate",
        ],
        "value": [
            len(df),
            (df[TARGET] == 1).sum(),
            (df[TARGET] == 0).sum(),
            df[TARGET].mean() * 100,
        ],
    })

    overall_summary.to_csv(
        TABLES_DIR / "overall_summary.csv",
        index=False
    )

    # Default rate by customer characteristics
    for column in [
        "sex_label",
        "education_label",
        "marriage_label",
    ]:
        save_default_rate_by_category(df, column)

    # Default rate by credit limit
    df = df.copy()

    df["credit_limit_band"] = pd.cut(
        df["limit_bal"],
        bins=[0, 50000, 100000, 200000, 500000, float("inf")],
        labels=[
            "0-50K",
            "50K-100K",
            "100K-200K",
            "200K-500K",
            "500K+",
        ],
    )

    credit_limit_summary = (
        df.groupby("credit_limit_band", observed=True)[TARGET]
        .agg(["count", "mean"])
        .reset_index()
    )

    credit_limit_summary["default_rate"] = (
        credit_limit_summary["mean"] * 100
    )

    credit_limit_summary.to_csv(
        TABLES_DIR / "default_by_credit_limit_band.csv",
        index=False
    )

    # Average bills and payments
    bill_payment_summary = df[
        BILL_COLUMNS + PAY_AMT_COLUMNS
    ].describe()

    bill_payment_summary.to_csv(
        TABLES_DIR / "bill_payment_summary.csv"
    )


def run_eda(df):
    """
    Run the complete exploratory data analysis.
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    generate_summary_tables(df)

    save_default_distribution(df)

    save_numeric_distributions(df)

    save_default_rate_by_repayment_status(df)

    save_correlation_heatmap(df)

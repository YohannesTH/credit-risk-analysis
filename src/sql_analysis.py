
import sqlite3
import pandas as pd

from src.config import DB_PATH, TABLES_DIR


def export_sql_results():
    # Create the output directory if it doesn't exist.
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    queries = {
        "overall_default_rate": """
            SELECT
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                COUNT(*) - SUM(default_payment_next_month) AS non_defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients;
        """,

        "default_by_gender": """
            SELECT
                CASE sex
                    WHEN 1 THEN 'Male'
                    WHEN 2 THEN 'Female'
                    ELSE 'Unknown'
                END AS gender,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY sex
            ORDER BY default_rate_pct DESC;
        """,

        "default_by_education": """
            SELECT
                CASE education
                    WHEN 0 THEN 'Unspecified'
                    WHEN 1 THEN 'Graduate School'
                    WHEN 2 THEN 'University'
                    WHEN 3 THEN 'High School'
                    WHEN 4 THEN 'Others'
                    WHEN 5 THEN 'Unknown'
                    WHEN 6 THEN 'Unknown'
                    ELSE 'Other'
                END AS education_level,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY education
            ORDER BY default_rate_pct DESC;
        """,

        "default_by_marital_status": """
            SELECT
                CASE marriage
                    WHEN 0 THEN 'Unspecified'
                    WHEN 1 THEN 'Married'
                    WHEN 2 THEN 'Single'
                    WHEN 3 THEN 'Others'
                    ELSE 'Other'
                END AS marital_status,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY marriage
            ORDER BY default_rate_pct DESC;
        """,

        "default_by_repayment_status": """
            SELECT
                pay_0 AS repayment_status,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY pay_0
            ORDER BY pay_0;
        """,

        "default_by_credit_limit": """
            SELECT
                CASE
                    WHEN limit_bal <= 50000 THEN '<=50K'
                    WHEN limit_bal <= 100000 THEN '50K-100K'
                    WHEN limit_bal <= 200000 THEN '100K-200K'
                    WHEN limit_bal <= 300000 THEN '200K-300K'
                    WHEN limit_bal <= 500000 THEN '300K-500K'
                    ELSE '>500K'
                END AS credit_limit_band,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY credit_limit_band
            ORDER BY MIN(limit_bal);
        """,

        "default_by_delayed_months": """
            SELECT
                num_delayed_months,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY num_delayed_months
            ORDER BY num_delayed_months;
        """,

        "default_by_max_payment_delay": """
            SELECT
                max_payment_delay,
                COUNT(*) AS total_customers,
                SUM(default_payment_next_month) AS defaulted_customers,
                ROUND(AVG(default_payment_next_month) * 100, 2) AS default_rate_pct
            FROM credit_card_clients
            GROUP BY max_payment_delay
            ORDER BY max_payment_delay;
        """,

        "bill_payment_summary_by_default": """
            SELECT
                CASE
                    WHEN default_payment_next_month = 1 THEN 'Defaulted'
                    ELSE 'Did Not Default'
                END AS customer_group,
                COUNT(*) AS total_customers,
                ROUND(AVG(avg_bill_amt), 2) AS average_bill_amount,
                ROUND(AVG(avg_pay_amt), 2) AS average_payment_amount
            FROM credit_card_clients
            GROUP BY default_payment_next_month
            ORDER BY default_payment_next_month;
        """,

        "credit_limit_summary_by_default": """
            SELECT
                CASE
                    WHEN default_payment_next_month = 1 THEN 'Defaulted'
                    ELSE 'Did Not Default'
                END AS customer_group,
                COUNT(*) AS total_customers,
                ROUND(AVG(limit_bal), 2) AS average_credit_limit,
                MIN(limit_bal) AS minimum_credit_limit,
                MAX(limit_bal) AS maximum_credit_limit
            FROM credit_card_clients
            GROUP BY default_payment_next_month
            ORDER BY default_payment_next_month;
        """
    }

    with sqlite3.connect(DB_PATH) as connection:
        for name, query in queries.items():
            result = pd.read_sql_query(query, connection)

            output_path = TABLES_DIR / f"{name}.csv"
            result.to_csv(output_path, index=False)

            print(f"Exported: {output_path.name}")

    print("\nAll SQL analysis results exported successfully!")


if __name__ == "__main__":
    export_sql_results()

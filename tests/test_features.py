
import pandas as pd

from src.features import (
    add_readable_labels,
    add_engineered_features
)


def test_readable_labels():

    df = pd.DataFrame({
        "sex": [1],
        "education": [0],
        "marriage": [2]
    })

    result = add_readable_labels(df)

    assert result.loc[0, "sex_label"] == "male"
    assert result.loc[0, "education_label"] == "unspecificed"
    assert result.loc[0, "marriage_label"] == "single"

    # Original codes must remain unchanged
    assert result.loc[0, "sex"] == 1


def test_engineered_features():

    df = pd.DataFrame({
        "pay_0": [2],
        "pay_2": [1],
        "pay_3": [0],
        "pay_4": [-1],
        "pay_5": [0],
        "pay_6": [0],

        **{f"bill_amt{i}": [100] for i in range(1, 7)},
        **{f"pay_amt{i}": [10] for i in range(1, 7)}
    })

    result = add_engineered_features(df)

    assert result.loc[0, "max_payment_delayed"] == 2
    assert result.loc[0, "num_delayed_months"] == 2

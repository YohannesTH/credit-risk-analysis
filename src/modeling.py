
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.config import (
    TARGET,
    MODELS_DIR,
    TABLES_DIR
)


CAT = ["SEX", "EDUCATION", "MARRIAGE"]

NUM = [
    "LIMIT_BAL", "AGE",
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]


def make_preprocessor():

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric, NUM),
        ("cat", categorical, CAT)
    ])


def train_models(df):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    X = df[NUM + CAT]

    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    }

    rows = []
    details = {}
    fitted_models = {}

    for name, estimator in candidates.items():

        pipeline = Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "pr_auc": average_precision_score(y_test, probabilities)
        })

        details[name] = {
            "confusion_matrix": confusion_matrix(
                y_test, predictions
            ).tolist(),

            "classification_report": classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )
        }

        fitted_models[name] = pipeline

    comparison = pd.DataFrame(rows).sort_values(
        "pr_auc",
        ascending=False
    )

    comparison.to_csv(
        TABLES_DIR / "model_comparison.csv",
        index=False
    )

    with open(TABLES_DIR / "model_details.json", "w") as f:
        json.dump(details, f, indent=2)

    best_name = comparison.iloc[0]["model"]

    joblib.dump(
        fitted_models[best_name],
        MODELS_DIR / "best_baseline_model.joblib"
    )

    return comparison

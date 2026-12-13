
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

from src.config import TARGET, MODELS_DIR
from src.data import load_data
from src.features import create_features


# ============================================================
# 1. FEATURE DEFINITIONS
# ============================================================

CATEGORICAL_FEATURES = [
    "sex",
    "education",
    "marriage"
]

NUMERIC_FEATURES = [
    "limit_bal",
    "age",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
    "avg_bill_amt",
    "avg_pay_amt",
    "max_payment_delay",
    "num_delayed_months"
]


# ============================================================
# 2. DATA PREPARATION
# ============================================================

def prepare_modeling_data():
    """
    Load the dataset, engineer features, and separate
    predictors from the target.
    """

    df = load_data()
    df = create_features(df)

    columns_to_drop = [
        "id",
        "sex_label",
        "education_label",
        "marriage_label"
    ]

    df = df.drop(columns=columns_to_drop)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return X, y


# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_data(X, y):
    """
    Split the dataset into:
    70% training
    15% validation
    15% testing
    """

    # First separate 15% for final testing
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42,
        stratify=y
    )

    # Split the remaining 85% into training and validation
    # 15 / 85 = approximately 17.65% of the remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.17647,
        random_state=42,
        stratify=y_train_val
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 4. MODEL PREPROCESSING
# ============================================================

def build_preprocessor(scale_numeric=False):
    """
    Build preprocessing for numerical and categorical features.

    Logistic Regression uses scaling.
    Tree-based models do not require scaling.
    """

    numeric_transformer = (
        StandardScaler()
        if scale_numeric
        else "passthrough"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


# ============================================================
# 5. MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    model_name,
    threshold=0.5
):
    """
    Evaluate a classification model.
    """

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n{model_name.upper()} EVALUATION")
    print("=" * 55)

    print(f"Threshold: {threshold:.4f}")

    print(f"Accuracy:  {accuracy_score(y, y_pred):.4f}")

    print(
        f"Precision: "
        f"{precision_score(y, y_pred, zero_division=0):.4f}"
    )

    print(
        f"Recall:    "
        f"{recall_score(y, y_pred, zero_division=0):.4f}"
    )

    print(
        f"F1-score:  "
        f"{f1_score(y, y_pred, zero_division=0):.4f}"
    )

    print(f"ROC-AUC:   {roc_auc_score(y, y_prob):.4f}")

    print(
        f"PR-AUC:    "
        f"{average_precision_score(y, y_prob):.4f}"
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            y_pred,
            zero_division=0
        )
    )

    return {
        "model": model_name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(
            y, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, y_prob),
        "pr_auc": average_precision_score(y, y_prob)
    }


# ============================================================
# 6. BASELINE MODEL
# ============================================================

def train_baseline(X_train, y_train):
    """
    Train a majority-class baseline.
    """

    model = DummyClassifier(
        strategy="most_frequent"
    )

    model.fit(X_train, y_train)

    return model


# ============================================================
# 7. LOGISTIC REGRESSION
# ============================================================

def build_logistic_regression_model():
    """
    Build Logistic Regression pipeline.
    """

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(scale_numeric=True)
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42
                )
            )
        ]
    )

    return model


# ============================================================
# 8. DECISION TREE
# ============================================================

def build_decision_tree_model():
    """
    Build Decision Tree pipeline.
    """

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "classifier",
                DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=5,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    random_state=42
                )
            )
        ]
    )

    return model


# ============================================================
# 9. RANDOM FOREST
# ============================================================

def build_random_forest_model():
    """
    Build Random Forest pipeline.
    """

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor()
            ),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    return model


# ============================================================
# 10. CROSS-VALIDATION AND HYPERPARAMETER TUNING
# ============================================================

def tune_random_forest(X_train, y_train):
    """
    Tune Random Forest using stratified five-fold
    cross-validation and average precision (PR-AUC).
    """

    model = build_random_forest_model()

    parameter_grid = {
        "classifier__n_estimators": [
            200,
            300,
            500
        ],

        "classifier__max_depth": [
            5,
            8,
            10,
            15,
            None
        ],

        "classifier__min_samples_split": [
            10,
            20,
            30
        ],

        "classifier__min_samples_leaf": [
            5,
            10,
            20
        ],

        "classifier__max_features": [
            "sqrt",
            "log2"
        ]
    }

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_grid,
        n_iter=15,
        scoring="average_precision",
        cv=cross_validation,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    print("\nRANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 60)

    print("Starting five-fold cross-validation...")

    search.fit(X_train, y_train)

    print("\nBEST RANDOM FOREST PARAMETERS")
    print("=" * 60)

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print(
        "\nBest cross-validation PR-AUC:",
        round(search.best_score_, 4)
    )

    results = pd.DataFrame(search.cv_results_)

    results = results[
        [
            "mean_train_score",
            "mean_test_score",
            "std_test_score",
            "rank_test_score"
        ]
    ].sort_values("rank_test_score")

    print("\nTOP CROSS-VALIDATION RESULTS")
    print("=" * 60)

    print(results.head(10).round(4).to_string(index=False))

    return search.best_estimator_, search


# ============================================================
# 11. CLASSIFICATION THRESHOLD SELECTION
# ============================================================

def select_classification_threshold(model, X_val, y_val):
    """
    Select a classification threshold using validation data.

    The threshold is selected by maximizing F1-score.
    """

    probabilities = model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        probabilities
    )

    # The final precision and recall values have no
    # corresponding threshold, so exclude them.
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1] + recall[:-1] + 1e-10
        )
    )

    best_index = f1_scores.argmax()

    best_threshold = thresholds[best_index]

    print("\nCLASSIFICATION THRESHOLD SELECTION")
    print("=" * 55)

    print(f"Selected threshold: {best_threshold:.4f}")
    print(f"Validation F1-score: {f1_scores[best_index]:.4f}")

    return best_threshold


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

def compare_models(results):
    """
    Compare models using validation performance.
    """

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="pr_auc",
        ascending=False
    )

    print("\nVALIDATION MODEL COMPARISON")
    print("=" * 75)

    print(
        results_df.round(4).to_string(index=False)
    )

    return results_df


# ============================================================
# 13. SAVE MODEL
# ============================================================

def save_model(model, filename="selected_credit_risk_model.joblib"):
    """
    Save the selected model pipeline.
    """

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / filename

    joblib.dump(model, model_path)

    print(f"\nModel saved successfully: {model_path}")


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    # --------------------------------------------------------
    # Prepare dataset
    # --------------------------------------------------------

    X, y = prepare_modeling_data()

    print("\nMODELLING DATASET")
    print("=" * 55)

    print("Predictors:", X.shape)
    print("Target:", y.shape)

    # --------------------------------------------------------
    # Split dataset
    # --------------------------------------------------------

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data(X, y)

    print("\nDATASET SPLIT")
    print("=" * 55)

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # --------------------------------------------------------
    # 1. BASELINE
    # --------------------------------------------------------

    baseline = train_baseline(
        X_train,
        y_train
    )

    baseline_results = evaluate_model(
        baseline,
        X_val,
        y_val,
        "Baseline",
        threshold=0.5
    )

    # --------------------------------------------------------
    # 2. LOGISTIC REGRESSION
    # --------------------------------------------------------

    print("\nTRAINING LOGISTIC REGRESSION")

    logistic_model = build_logistic_regression_model()

    logistic_model.fit(X_train, y_train)

    logistic_results = evaluate_model(
        logistic_model,
        X_val,
        y_val,
        "Logistic Regression"
    )

    # --------------------------------------------------------
    # 3. DECISION TREE
    # --------------------------------------------------------

    print("\nTRAINING DECISION TREE")

    decision_tree_model = build_decision_tree_model()

    decision_tree_model.fit(X_train, y_train)

    decision_tree_results = evaluate_model(
        decision_tree_model,
        X_val,
        y_val,
        "Decision Tree"
    )

    # --------------------------------------------------------
    # 4. RANDOM FOREST TUNING
    # --------------------------------------------------------

    random_forest_model, search = tune_random_forest(
        X_train,
        y_train
    )

    random_forest_results = evaluate_model(
        random_forest_model,
        X_val,
        y_val,
        "Tuned Random Forest"
    )

    # --------------------------------------------------------
    # 5. VALIDATION MODEL COMPARISON
    # --------------------------------------------------------

    validation_results = compare_models([
        baseline_results,
        logistic_results,
        decision_tree_results,
        random_forest_results
    ])

    # --------------------------------------------------------
    # 6. SELECT BEST MODEL
    # --------------------------------------------------------

    model_lookup = {
        "Baseline": baseline,
        "Logistic Regression": logistic_model,
        "Decision Tree": decision_tree_model,
        "Tuned Random Forest": random_forest_model
    }

    best_model_name = validation_results.iloc[0]["model"]

    best_model = model_lookup[best_model_name]

    print("\nSELECTED MODEL")
    print("=" * 55)
    print(best_model_name)

    # --------------------------------------------------------
    # 7. SELECT THRESHOLD USING VALIDATION DATA
    # --------------------------------------------------------

    best_threshold = select_classification_threshold(
        best_model,
        X_val,
        y_val
    )

    # --------------------------------------------------------
    # 8. FINAL TEST EVALUATION
    # --------------------------------------------------------

    print("\nFINAL TEST SET EVALUATION")

    evaluate_model(
        best_model,
        X_test,
        y_test,
        f"{best_model_name} - Final Test",
        threshold=best_threshold
    )

    # --------------------------------------------------------
    # 9. SAVE SELECTED MODEL
    # --------------------------------------------------------

    save_model(best_model)


if __name__ == "__main__":
    main()

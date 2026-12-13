
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

from src.config import (
    MODELS_DIR,
    TABLES_DIR,
    FIGURES_DIR,
)

from src.modeling import (
    prepare_modeling_data,
    split_data,
)


THRESHOLD = 0.2785


def analyze_errors():

    print("\nMODEL ERROR ANALYSIS")
    print("=" * 55)

    # --------------------------------------------------
    # 1. Recreate the test dataset
    # --------------------------------------------------

    X, y = prepare_modeling_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_data(X, y)

    print(f"\nTest dataset: {X_test.shape}")

    # --------------------------------------------------
    # 2. Load the selected model
    # --------------------------------------------------

    model_path = MODELS_DIR / "selected_credit_risk_model.joblib"
    model = joblib.load(model_path)

    # --------------------------------------------------
    # 3. Generate predictions
    # --------------------------------------------------

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # --------------------------------------------------
    # 4. Create prediction results dataframe
    # --------------------------------------------------

    results = X_test.copy()

    results["actual"] = y_test.to_numpy()
    results["predicted"] = predictions
    results["default_probability"] = probabilities

    def classify_prediction(row):

        if row["actual"] == 0 and row["predicted"] == 0:
            return "True Negative"

        elif row["actual"] == 0 and row["predicted"] == 1:
            return "False Positive"

        elif row["actual"] == 1 and row["predicted"] == 0:
            return "False Negative"

        else:
            return "True Positive"

    results["prediction_outcome"] = results.apply(
        classify_prediction,
        axis=1,
    )

    # --------------------------------------------------
    # 5. Calculate confusion matrix
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nCONFUSION MATRIX")
    print("=" * 55)
    print(cm)

    print("\nPREDICTION COUNTS")
    print("=" * 55)
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    # --------------------------------------------------
    # 6. Summarize prediction outcomes
    # --------------------------------------------------

    outcome_summary = (
        results.groupby("prediction_outcome")
        .agg(
            customer_count=("actual", "size"),
            mean_default_probability=(
                "default_probability", "mean"
            ),
            actual_default_rate=("actual", "mean"),
        )
        .reset_index()
    )

    outcome_summary.to_csv(
        TABLES_DIR / "error_analysis_by_type.csv",
        index=False,
    )

    # --------------------------------------------------
    # 7. Save all predictions and misclassified cases
    # --------------------------------------------------

    results.to_csv(
        TABLES_DIR / "test_predictions.csv",
        index=False,
    )

    misclassified = results[
        results["actual"] != results["predicted"]
    ].copy()

    misclassified.to_csv(
        TABLES_DIR / "misclassified_customers.csv",
        index=False,
    )

    print(f"\nTotal test customers: {len(results)}")
    print(f"Misclassified customers: {len(misclassified)}")

    # --------------------------------------------------
    # 8. Compare features across error types
    # --------------------------------------------------

    selected_features = [
        "pay_0",
        "max_payment_delay",
        "num_delayed_months",
        "limit_bal",
        "avg_pay_amt",
        "age",
    ]

    feature_comparison = (
        results.groupby("prediction_outcome")[selected_features]
        .mean()
        .round(2)
    )

    feature_comparison.to_csv(
        TABLES_DIR / "error_feature_comparison.csv"
    )

    print("\nAVERAGE FEATURE VALUES BY OUTCOME")
    print("=" * 55)
    print(feature_comparison)

    # --------------------------------------------------
    # 9. Create confusion matrix visualization
    # --------------------------------------------------

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))

    plt.imshow(cm, interpolation="nearest")

    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.xticks([0, 1], ["No Default", "Default"])
    plt.yticks([0, 1], ["No Default", "Default"])

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=13,
            )

    plt.colorbar()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------
    # 10. Visualize probability distributions
    # --------------------------------------------------

    plt.figure(figsize=(9, 6))

    for outcome in [
        "True Negative",
        "False Positive",
        "False Negative",
        "True Positive",
    ]:

        subset = results.loc[
            results["prediction_outcome"] == outcome,
            "default_probability",
        ]

        if len(subset) > 0:
            plt.hist(
                subset,
                bins=25,
                alpha=0.45,
                label=outcome,
            )

    plt.axvline(
        THRESHOLD,
        linestyle="--",
        label=f"Threshold = {THRESHOLD}",
    )

    plt.xlabel("Predicted Default Probability")
    plt.ylabel("Number of Customers")
    plt.title("Predicted Probabilities by Prediction Outcome")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "error_probability_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------
    # 11. Completion
    # --------------------------------------------------

    print("\nSAVED FILES")
    print("=" * 55)

    print("Tables:")
    print("- error_analysis_by_type.csv")
    print("- test_predictions.csv")
    print("- misclassified_customers.csv")
    print("- error_feature_comparison.csv")

    print("\nFigures:")
    print("- confusion_matrix.png")
    print("- error_probability_distribution.png")

    print("\nError analysis completed!")


if __name__ == "__main__":
    analyze_errors()

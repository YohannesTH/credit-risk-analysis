
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

from src.config import MODELS_DIR, FIGURES_DIR, TABLES_DIR
from src.modeling import prepare_modeling_data, split_data


def evaluate_calibration():
    print("\nMODEL CALIBRATION ANALYSIS")
    print("=" * 50)

    # 1. Recreate the validation dataset
    X, y = prepare_modeling_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_data(X, y)

    print(f"\nValidation dataset: {X_val.shape}")

    # 2. Load the selected model
    model_path = MODELS_DIR / "selected_credit_risk_model.joblib"
    model = joblib.load(model_path)

    # 3. Generate default probabilities
    probabilities = model.predict_proba(X_val)[:, 1]

    # 4. Calculate calibration metrics
    brier = brier_score_loss(y_val, probabilities)
    logloss = log_loss(y_val, probabilities)

    print("\nCALIBRATION METRICS")
    print("=" * 50)
    print(f"Brier Score: {brier:.4f}")
    print(f"Log Loss:    {logloss:.4f}")

    # 5. Calculate calibration curve
    actual_rates, predicted_rates = calibration_curve(
        y_val,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )

    # 6. Save calibration metrics
    metrics = pd.DataFrame({
        "metric": ["Brier Score", "Log Loss"],
        "value": [brier, logloss],
    })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(
        TABLES_DIR / "calibration_metrics.csv",
        index=False,
    )

    # 7. Plot calibration curve
    plt.figure(figsize=(8, 6))

    plt.plot(
        predicted_rates,
        actual_rates,
        marker="o",
        linewidth=2,
        label="Random Forest",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration",
    )

    plt.xlabel("Mean Predicted Default Probability")
    plt.ylabel("Observed Default Rate")
    plt.title("Credit Risk Model Calibration Curve")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "calibration_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nSaved:")
    print("- reports/tables/calibration_metrics.csv")
    print("- reports/figures/calibration_curve.png")

    print("\nCalibration analysis completed!")


if __name__ == "__main__":
    evaluate_calibration()

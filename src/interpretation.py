
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

from src.config import (
    MODELS_DIR,
    TABLES_DIR,
    FIGURES_DIR
)

from src.modeling import (
    prepare_modeling_data,
    split_data
)


# ============================================================
# 1. LOAD MODEL AND DATA
# ============================================================

def load_model():
    """
    Load the previously saved credit risk model.
    """

    model_path = (
        MODELS_DIR / "selected_credit_risk_model.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run python -m src.modeling first."
        )

    return joblib.load(model_path)


def prepare_validation_data():
    """
    Recreate the validation dataset using the same split
    as the modeling pipeline.
    """

    X, y = prepare_modeling_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data(X, y)

    return X_val, y_val


# ============================================================
# 2. PERMUTATION FEATURE IMPORTANCE
# ============================================================

def calculate_permutation_importance(model, X_val, y_val):
    """
    Calculate permutation importance using PR-AUC.
    """

    print("\nCALCULATING PERMUTATION FEATURE IMPORTANCE")
    print("=" * 60)

    results = permutation_importance(
        estimator=model,
        X=X_val,
        y=y_val,
        scoring="average_precision",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": results.importances_mean,
        "importance_std": results.importances_std
    })

    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False
    ).reset_index(drop=True)

    return importance_df


def save_permutation_importance(importance_df):
    """
    Save permutation importance results.
    """

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        TABLES_DIR / "permutation_feature_importance.csv"
    )

    importance_df.to_csv(output_path, index=False)

    print(f"\nSaved permutation results: {output_path}")


def plot_permutation_importance(importance_df, top_n=15):
    """
    Plot the most important features.
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_df = importance_df.head(top_n).copy()

    plot_df = plot_df.sort_values(
        by="importance_mean",
        ascending=True
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        capsize=3
    )

    plt.axvline(
        x=0,
        linestyle="--",
        linewidth=1
    )

    plt.title("Permutation Feature Importance")

    plt.xlabel("Decrease in Validation PR-AUC")

    plt.ylabel("Feature")

    plt.tight_layout()

    output_path = (
        FIGURES_DIR / "permutation_feature_importance.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved permutation chart: {output_path}")


# ============================================================
# 3. PREPARE DATA FOR SHAP
# ============================================================

def prepare_shap_data(model, X_val, sample_size=1000):
    """
    Transform validation data using the fitted preprocessing
    pipeline and retrieve the transformed feature names.

    A sample is used to keep SHAP computation manageable.
    """

    print("\nPREPARING DATA FOR SHAP")
    print("=" * 60)

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    # Reproducible sample
    X_sample = X_val.sample(
        n=min(sample_size, len(X_val)),
        random_state=42
    )

    # Apply the fitted preprocessing transformations
    X_transformed = preprocessor.transform(X_sample)

    # Retrieve feature names after one-hot encoding
    feature_names = preprocessor.get_feature_names_out()

    # Convert transformed data into a DataFrame
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names,
        index=X_sample.index
    )

    print("Original features:", X_sample.shape[1])
    print("Transformed features:", X_transformed.shape[1])
    print("SHAP sample size:", len(X_transformed))

    return classifier, X_transformed


# ============================================================
# 4. CALCULATE SHAP VALUES
# ============================================================

def calculate_shap_values(classifier, X_transformed):
    """
    Calculate SHAP values for the positive class (default).

    Random Forest is explained using TreeExplainer.
    """

    print("\nCALCULATING SHAP VALUES")
    print("=" * 60)

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(X_transformed)

    # Handle different SHAP output formats across versions.
    if isinstance(shap_values, list):

        # Older SHAP versions return one array per class.
        shap_values = shap_values[1]

    elif hasattr(shap_values, "values"):

        shap_values = shap_values.values

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

    elif getattr(shap_values, "ndim", None) == 3:

        # Newer SHAP versions can return:
        # samples x features x classes
        shap_values = shap_values[:, :, 1]

    print("SHAP values shape:", shap_values.shape)

    return explainer, shap_values


# ============================================================
# 5. SHAP FEATURE IMPORTANCE TABLE
# ============================================================

def create_shap_importance_table(shap_values, X_transformed):
    """
    Calculate mean absolute SHAP value for each feature.
    """

    importance_df = pd.DataFrame({
        "feature": X_transformed.columns,
        "mean_abs_shap": abs(shap_values).mean(axis=0)
    })

    importance_df = importance_df.sort_values(
        by="mean_abs_shap",
        ascending=False
    ).reset_index(drop=True)

    return importance_df


def save_shap_importance(importance_df):
    """
    Save SHAP feature importance results.
    """

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        TABLES_DIR / "shap_feature_importance.csv"
    )

    importance_df.to_csv(output_path, index=False)

    print(f"\nSaved SHAP importance: {output_path}")


# ============================================================
# 6. SHAP SUMMARY PLOT
# ============================================================

def plot_shap_summary(shap_values, X_transformed):
    """
    Create a SHAP beeswarm summary plot.

    Shows:
    - Overall feature importance
    - Direction of influence
    - Distribution of feature effects
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("\nGENERATING SHAP SUMMARY PLOT")

    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        X_transformed,
        show=False,
        max_display=20
    )

    plt.title(
        "SHAP Summary Plot - Credit Default Prediction",
        pad=15
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR / "shap_summary_plot.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved SHAP summary plot: {output_path}")


# ============================================================
# 7. SHAP BAR PLOT
# ============================================================

def plot_shap_importance(importance_df, top_n=15):
    """
    Plot the top features ranked by mean absolute SHAP value.
    """

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_df = importance_df.head(top_n).copy()

    plot_df = plot_df.sort_values(
        by="mean_abs_shap",
        ascending=True
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        plot_df["feature"],
        plot_df["mean_abs_shap"]
    )

    plt.title("SHAP Feature Importance")

    plt.xlabel("Mean Absolute SHAP Value")

    plt.ylabel("Feature")

    plt.tight_layout()

    output_path = (
        FIGURES_DIR / "shap_feature_importance.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved SHAP bar plot: {output_path}")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\nCREDIT RISK MODEL INTERPRETATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load model and validation data
    # --------------------------------------------------------

    model = load_model()

    X_val, y_val = prepare_validation_data()

    print("\nValidation dataset:", X_val.shape)

    # --------------------------------------------------------
    # Permutation Feature Importance
    # --------------------------------------------------------

    permutation_df = calculate_permutation_importance(
        model,
        X_val,
        y_val
    )

    print("\nPERMUTATION FEATURE IMPORTANCE")
    print("=" * 60)

    print(permutation_df.round(5).to_string(index=False))

    save_permutation_importance(permutation_df)

    plot_permutation_importance(permutation_df)

    # --------------------------------------------------------
    # SHAP Analysis
    # --------------------------------------------------------

    classifier, X_transformed = prepare_shap_data(
        model,
        X_val,
        sample_size=1000
    )

    explainer, shap_values = calculate_shap_values(
        classifier,
        X_transformed
    )

    # --------------------------------------------------------
    # SHAP Importance Table
    # --------------------------------------------------------

    shap_importance_df = create_shap_importance_table(
        shap_values,
        X_transformed
    )

    print("\nSHAP FEATURE IMPORTANCE")
    print("=" * 60)

    print(
        shap_importance_df.head(20).round(5).to_string(
            index=False
        )
    )

    save_shap_importance(shap_importance_df)

    # --------------------------------------------------------
    # SHAP Visualizations
    # --------------------------------------------------------

    plot_shap_summary(
        shap_values,
        X_transformed
    )

    plot_shap_importance(
        shap_importance_df,
        top_n=15
    )

    print("\nINTERPRETATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()


from src.data import load_data, validate_data
from src.features import prepare_data
from src.analysis import run_analysis
from src.modeling import train_models

from src.config import PROCESSED_DIR


def main():

    print("Loading UCI dataset...")

    raw = load_data()

    print("\nValidating dataset...")

    validation = validate_data(raw)

    for key, value in validation.items():
        print(f"{key}: {value}")

    if validation["missing_cells"] > 0:
        print("WARNING: Missing values detected.")

    if validation["duplicate_rows"] > 0:
        print("WARNING: Duplicate rows detected.")

    print("\nPreparing analytical dataset...")

    df = prepare_data(raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        PROCESSED_DIR / "credit_card_default_processed.csv",
        index=False
    )

    print("\nGenerating analysis tables and figures...")

    run_analysis(df)

    print("\nTraining machine learning models...")

    comparison = train_models(df)

    print("\nMODEL COMPARISON")

    print(comparison.round(4).to_string(index=False))

    print("\nProject pipeline completed successfully.")


if __name__ == "__main__":
    main()

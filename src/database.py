
import sqlite3

from src.config import DB_PATH, PROCESSED_DIR
from src.data import load_data
from src.features import create_features


def create_database():

    # Create the directory if it doesn't exist
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Load and prepare the dataset
    df = load_data()
    df = create_features(df)

    # Connect to SQLite
    connection = sqlite3.connect(DB_PATH)

    try:
        # Export DataFrame to SQLite
        df.to_sql(
            name="credit_card_clients",
            con=connection,
            if_exists="replace",
            index=False
        )

        print("Database created successfully!")
        print(f"Database location: {DB_PATH}")
        print(f"Rows inserted: {len(df)}")
        print(f"Columns inserted: {len(df.columns)}")

    finally:
        connection.close()


if __name__ == "__main__":
    create_database()

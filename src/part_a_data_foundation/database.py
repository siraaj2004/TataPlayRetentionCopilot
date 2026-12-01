
import sqlite3
import pandas as pd
from pathlib import Path


def create_database():

    clean = Path("data/clean")
    db_path = "data/tataplay.db"

    tables = {
        "subscribers": pd.read_csv(clean / "subscribers.csv"),
        "recharges": pd.read_csv(clean / "recharges.csv"),
        "plans": pd.read_csv(clean / "plans.csv")
    }

    Path("data").mkdir(exist_ok=True)

    with sqlite3.connect(db_path) as conn:

        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)

        existing = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

        for name, df in tables.items():

            assert name in existing, f"{name} table missing"

            actual_count = conn.execute(
                f'SELECT COUNT(*) FROM "{name}"'
            ).fetchone()[0]

            assert actual_count == len(df), (
                f"{name} row count mismatch"
            )

            actual_columns = {
                row[1] for row in conn.execute(
                    f'PRAGMA table_info("{name}")'
                )
            }

            assert set(df.columns).issubset(actual_columns)

            print(
                f"PASS: {name} | Rows: {actual_count} | "
                "Columns verified"
            )

    # Reopen and query
    with sqlite3.connect(db_path) as conn:
        for name in tables:
            conn.execute(
                f'SELECT * FROM "{name}" LIMIT 1'
            ).fetchall()

    print("Database integrity verified.")

    return db_path

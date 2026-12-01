import pandas as pd
from pathlib import Path


def audit_data(tables):

    reports = []

    for name, df in tables.items():
        for col in df.columns:

            missing = df[col].isna().sum()

            reports.append({
                "table_name": name,
                "column_name": col,
                "data_type": str(df[col].dtype),
                "missing_count": missing,
                "missing_percentage": round(
                    missing / len(df) * 100, 2
                ) if len(df) else 0,
                "unique_count": df[col].nunique()
            })

        print(f"\n{name} duplicates: {df.duplicated().sum()}")

    report = pd.DataFrame(reports)

    Path("outputs").mkdir(exist_ok=True)
    report.to_csv("outputs/audit_report.csv", index=False)

    print("\nAudit saved successfully.")
    return report

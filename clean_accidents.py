from pathlib import Path

import pandas as pd


def standardize_column_name(name: str) -> str:
    normalized = name.strip().lower()
    for old, new in {
        " ": "_",
        "-": "_",
        "/": "_",
        "(": "",
        ")": "",
        "?": "",
    }.items():
        normalized = normalized.replace(old, new)

    while "__" in normalized:
        normalized = normalized.replace("__", "_")

    return normalized.strip("_")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "archive (7)" / "AccidentsBig.csv"
    output_path = base_dir / "cleaned_accidents.csv"

    df = pd.read_csv(input_path, low_memory=False)
    original_rows = len(df)

    df.columns = [standardize_column_name(col) for col in df.columns]

    if "accident_severity" in df.columns:
        df["accident_severity"] = df["accident_severity"].astype("string").fillna("unknown")

    for coord_col in ("latitude", "longitude"):
        df[coord_col] = pd.to_numeric(df[coord_col], errors="coerce")

    valid_coordinates = (
        df["latitude"].notna()
        & df["longitude"].notna()
        & (df["latitude"] != 0)
        & (df["longitude"] != 0)
    )
    df = df.loc[valid_coordinates].copy()

    if "accident_severity" in df.columns:
        df["accident_severity"] = df["accident_severity"].replace({"<NA>": "unknown"})

    date_columns = [col for col in df.columns if "date" in col]
    for col in date_columns:
        df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True)

    time_columns = [col for col in df.columns if "time" in col]
    for col in time_columns:
        df[col] = pd.to_datetime(df[col], errors="coerce", format="%H:%M")

    df = df.drop_duplicates()

    kept_rows = len(df)
    dropped_rows = original_rows - kept_rows

    df.to_csv(output_path, index=False)

    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Rows kept: {kept_rows}")
    print(f"Rows dropped: {dropped_rows}")
    print(f"Final shape: {df.shape}")


if __name__ == "__main__":
    main()

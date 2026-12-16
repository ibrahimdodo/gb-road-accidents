"""Clean accident_data.csv: fix the problems found when profiling it.

Run:          python3 clean.py
In notebook:  df = pd.read_parquet("../archive/accident_data_clean.parquet")
"""
from pathlib import Path

import pandas as pd

ARCHIVE = Path(__file__).resolve().parent.parent / "archive"
SRC = ARCHIVE / "accident_data.csv"
OUT = ARCHIVE / "accident_data_clean.parquet"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # A unique key; row_id is also the row's position in the original CSV.
    df.insert(0, "row_id", range(len(df)))
    # A spreadsheet turned 36% of the IDs into "2.01E+12"; the real digits are gone.
    df.loc[df["Index"].str.contains("E+", regex=False), "Index"] = pd.NA

    # The IDs show the 2019-2022 rows are really 2007-2010, moved forward 12 years.
    date = pd.to_datetime(df["Accident Date"], format="%d-%m-%Y")
    df["Accident Date"] = date
    df["original_date"] = date.mask(date.dt.year <= 2022, date - pd.DateOffset(years=12))

    # 10,000 rows, ~2% of the yearly volume, evenly spread, different ID format.
    df["suspect_2023_2025"] = date.dt.year >= 2023

    # Missing-value codes become real missing values.
    df["Urban_or_Rural_Area"] = df["Urban_or_Rural_Area"].replace("Unallocated", pd.NA)
    df["Vehicle_Type"] = df["Vehicle_Type"].replace("Data missing or out of range", pd.NA)
    return df


def check(df: pd.DataFrame) -> None:
    assert df["row_id"].is_unique
    ids = df.dropna(subset=["Index"])
    assert ids["Index"].is_unique
    # Independent proof of the date fix: a surviving ID starts with the accident's real year.
    assert (ids["Index"].str[:4].astype(int) == ids["original_date"].dt.year).all()


if __name__ == "__main__":
    df = clean(pd.read_csv(SRC))
    check(df)
    df.to_parquet(OUT, index=False)
    print(f"Wrote {len(df):,} rows to {OUT}")
    print(f"IDs blanked: {df['Index'].isna().sum():,}   suspect 2023-25 rows: {df['suspect_2023_2025'].sum():,}")

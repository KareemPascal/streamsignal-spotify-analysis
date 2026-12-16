"""Load the raw CSV into correctly typed, de-duplicated rows."""

import pandas as pd

# The data was collected in mid-June 2024; its newest release is 14 June.
SNAPSHOT = pd.Timestamp("2024-06-15")

TEXT = ["Track", "Album Name", "Artist", "Release Date", "ISRC"]


def load(path) -> pd.DataFrame:
    return clean(pd.read_csv(path, encoding="latin1", dtype=str))


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse numbers and dates and drop repeated recordings.

    Missing counts stay missing. A blank TikTok count means "unknown", and
    filling it with the average would invent a viral hit, because a few huge
    songs pull the average far above the typical one.
    """
    df = raw.copy()
    for column in df.columns.difference(TEXT):
        # errors="raise": an unexpected format should fail loudly, not become NaN.
        df[column] = pd.to_numeric(df[column].str.replace(",", ""), errors="raise")
    df["Release Date"] = pd.to_datetime(df["Release Date"], format="%m/%d/%Y")
    df = df.dropna(axis="columns", how="all")
    # An ISRC identifies one recording.
    df = df.drop_duplicates("ISRC").reset_index(drop=True)
    df["Age"] = (SNAPSHOT - df["Release Date"]).dt.days / 365.25
    return df

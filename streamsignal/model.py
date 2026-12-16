"""How much do TikTok and YouTube say about Spotify streams?

Counts span seven orders of magnitude, so everything is on a log scale. A
coefficient is then an elasticity: 0.3 means that songs with 10% more views
have about 3% more streams, with the other columns held fixed.
"""

import numpy as np
import pandas as pd

TARGET = "Spotify Streams"
COUNTS = ["YouTube Views", "TikTok Views"]


def complete_cases(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=[TARGET, *COUNTS]).reset_index(drop=True)


def design(df: pd.DataFrame, counts=COUNTS) -> np.ndarray:
    """Intercept, age (with curvature), explicit flag, then the log counts."""
    age = np.log(df["Age"].to_numpy() + 0.1)
    columns = [np.ones(len(df)), age, age**2, df["Explicit Track"].to_numpy(float)]
    columns += [np.log10(df[c].to_numpy(float)) for c in counts]
    return np.column_stack(columns)


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(x, y, rcond=None)[0]


def elasticities(df: pd.DataFrame, draws: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Estimates with 95% intervals.

    Whole artists are resampled, not songs: one artist's songs resemble each
    other, and treating them as independent makes intervals too narrow.
    """
    x, y = design(df), np.log10(df[TARGET].to_numpy(float))
    groups = list(df.groupby(df["Artist"].fillna("?")).indices.values())
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        samples.append(fit(x[rows], y[rows])[-len(COUNTS):])
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({"estimate": fit(x, y)[-len(COUNTS):], "low": low, "high": high}, index=COUNTS)


def cv_r2(df: pd.DataFrame, counts, folds: int = 10, seed: int = 0) -> float:
    """R² on songs by artists the model has not seen."""
    x, y = design(df, counts), np.log10(df[TARGET].to_numpy(float))
    artist = pd.factorize(df["Artist"].fillna("?"))[0]
    fold = np.random.default_rng(seed).integers(folds, size=artist.max() + 1)[artist]
    predicted = np.empty(len(y))
    for k in range(folds):
        predicted[fold == k] = x[fold == k] @ fit(x[fold != k], y[fold != k])
    return 1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum()

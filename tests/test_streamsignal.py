import numpy as np
import pandas as pd
import pytest

from streamsignal.clean import clean
from streamsignal.model import COUNTS, TARGET, complete_cases, cv_r2, elasticities


def raw(**overrides):
    row = {"Track": "A", "Album Name": "A", "Artist": "X", "Release Date": "4/26/2024", "ISRC": "1",
           "Spotify Streams": "390,470,936", "TikTok Views": None, "TIDAL Popularity": None} | overrides
    return row


def test_counts_with_commas_become_numbers():
    df = clean(pd.DataFrame([raw()], dtype=object))
    assert df.loc[0, "Spotify Streams"] == 390_470_936


def test_missing_counts_stay_missing_and_empty_columns_go():
    df = clean(pd.DataFrame([raw(), raw(ISRC="2", **{"TikTok Views": "1,000"})]))
    assert pd.isna(df.loc[0, "TikTok Views"])
    assert "TIDAL Popularity" not in df


def test_a_recording_is_counted_once():
    assert len(clean(pd.DataFrame([raw(), raw(), raw(ISRC="2")]))) == 2


def test_unexpected_number_format_fails_loudly():
    with pytest.raises(ValueError):
        clean(pd.DataFrame([raw(**{"Spotify Streams": "12M"})]))


def synthetic(n=3000, seed=1):
    """Songs whose streams follow known elasticities of 0.4 and 0.1."""
    rng = np.random.default_rng(seed)
    youtube, tiktok = rng.normal(8, 0.8, n), rng.normal(8, 1, n)
    artist_effect = rng.normal(0, 0.2, 300)
    artist = rng.integers(300, size=n)
    age = rng.uniform(0, 10, n)
    streams = 3 + 0.4 * youtube + 0.1 * tiktok + 0.5 * np.log(age + 0.1) + artist_effect[artist] + rng.normal(0, 0.2, n)
    return pd.DataFrame({TARGET: 10**streams, "YouTube Views": 10**youtube, "TikTok Views": 10**tiktok, "Age": age,
                         "Explicit Track": rng.integers(2, size=n), "Artist": [f"a{i}" for i in artist]})


def test_known_elasticities_are_recovered():
    result = elasticities(synthetic(), draws=200)
    assert result["estimate"].tolist() == pytest.approx([0.4, 0.1], abs=0.03)
    assert (result["low"] < result["estimate"]).all() and (result["estimate"] < result["high"]).all()


def test_cross_validation_rewards_signal_but_not_noise():
    df = synthetic()
    base, full = cv_r2(df, []), cv_r2(df, COUNTS)
    assert full > base + 0.1
    df[COUNTS] = df[COUNTS].sample(frac=1, random_state=0).to_numpy()
    assert cv_r2(df, COUNTS) < base + 0.01


def test_rows_without_a_count_are_not_modelled():
    df = synthetic(10)
    df.loc[0, "TikTok Views"] = np.nan
    assert len(complete_cases(df)) == 9

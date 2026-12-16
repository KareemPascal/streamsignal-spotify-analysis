# StreamSignal: Do TikTok and YouTube Go With Spotify Streams?

An analysis of 4,598 recordings from the *Most Streamed Spotify Songs 2024*
dataset. **Short answer: yes, but less than you might think.**

![Elasticities and explained variation](results/streams.png)

- Among songs of the same age, 10% more YouTube views go with about **3%** more
  Spotify streams, and 10% more TikTok views with about **1%** more.
- Age and the explicit flag alone explain 29% of the variation in streams.
  Adding both platforms raises that to 40%. The other 60% is something else.

These are associations, not effects. A hit is popular everywhere, so nothing
here shows that going viral on TikTok *causes* streams.

## What the first version got wrong

| First version | Problem | Now |
|---|---|---|
| "Songs from Q4 2002 get the most streams" | That quarter has **one song** in the data | Song counts are reported next to averages |
| Filled gaps with column averages | Counts were still text, so most columns were skipped. Had it worked, each blank TikTok count would have become 1.16 billion views; the median is 0.27 billion | Missing stays missing |
| Ranked platforms by adding up streams, views and playlist counts | Different units | Each platform is compared with Spotify on a log scale |
| "2018 beat 2024 on every platform" | 2018 songs had six more years to collect plays | Age is in the model |

## Method

Log-log linear regression with age (and its square) and the explicit flag as
controls, fitted with NumPy. Intervals come from 2,000 bootstrap samples that
draw whole **artists**, because songs by one artist are not independent.
R² is measured by 10-fold cross-validation on artists the model has not seen.

## Limits

- The dataset only holds popular songs. Relationships among hits can differ
  from those among all songs, and older songs are only the ones that lasted.
- 3,517 recordings have all three counts. The gaps are not random: 73% of 2024
  releases have no TikTok count, against 21% overall, so the result says
  little about brand-new songs.
- The snapshot date is not documented. The newest release is 14 June 2024, so
  ages are measured from 15 June.

## Run it

Download the CSV from
[Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/most-streamed-spotify-songs-2024)
and save it as `data/songs.csv`. It is not included here.

```bash
pip install -r requirements.txt
python -m pytest -q
python -m streamsignal data/songs.csv     # writes results/results.json and results/streams.png
```

The tests check the cleaning rules and that the model recovers known
elasticities from synthetic songs.

## Licence

Code © Kareem Pascal, All Rights Reserved (see [LICENSE](LICENSE)). The dataset
belongs to its publisher.

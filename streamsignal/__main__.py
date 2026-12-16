"""Run the whole analysis: python -m streamsignal data/songs.csv"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .clean import load
from .model import COUNTS, TARGET, complete_cases, cv_r2, elasticities

INK, MUTED, GRID, BLUE, SURFACE = "#1a1a19", "#6b6a64", "#e4e3dd", "#2a78d6", "#fcfcfb"


def analyse(df) -> dict:
    songs = complete_cases(df)
    steps = {"Age and explicit flag": [], "+ TikTok views": ["TikTok Views"],
             "+ YouTube views": ["YouTube Views"], "+ both": COUNTS}
    quarters = df.dropna(subset=[TARGET]).groupby(df["Release Date"].dt.to_period("Q"))[TARGET].agg(["mean", "count"])
    top = quarters["mean"].idxmax()
    recent = df[df["Release Date"].dt.year == 2024]
    return {
        "recordings": len(df),
        "modelled": len(songs),
        "elasticity": elasticities(songs).round(3).to_dict("index"),
        "cv_r2": {name: round(cv_r2(songs, counts), 3) for name, counts in steps.items()},
        "top_quarter": {"quarter": str(top), "songs": int(quarters.loc[top, "count"])},
        "tiktok_views": {"mean": round(df["TikTok Views"].mean()), "median": round(df["TikTok Views"].median()),
                         "missing_share": round(df["TikTok Views"].isna().mean(), 3),
                         "missing_share_2024_releases": round(recent["TikTok Views"].isna().mean(), 3)},
    }


def plot(result: dict, path: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE, layout="constrained")

    for y, name in enumerate(COUNTS[::-1]):
        e = result["elasticity"][name]
        left.plot([e["low"], e["high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        left.plot(e["estimate"], y, "o", color=BLUE, ms=9, mec=SURFACE, mew=2)
        left.annotate(f'{e["estimate"]:.2f}', (e["estimate"], y), (0, 10), textcoords="offset points", ha="center")
    left.set(yticks=range(len(COUNTS)), yticklabels=COUNTS[::-1], ylim=(-0.6, 1.6), xlim=(0, 0.45),
             xlabel="Elasticity of Spotify streams, 95% interval")
    left.set_title("10% more views go with 1 to 3% more streams", loc="left", fontsize=11, fontweight="bold")

    names = list(result["cv_r2"])[::-1]
    values = [result["cv_r2"][n] for n in names]
    right.barh(names, values, height=0.5, color=BLUE)
    for y, value in enumerate(values):
        right.annotate(f"{value:.2f}", (value, y), (5, 0), textcoords="offset points", va="center")
    right.set(xlim=(0, 1), xlabel="Share of variation explained, unseen artists (R²)")
    right.set_title("Most of the variation stays unexplained", loc="left", fontsize=11, fontweight="bold")

    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)


def main() -> None:
    out = Path("results")
    out.mkdir(exist_ok=True)
    result = analyse(load(sys.argv[1] if len(sys.argv) > 1 else "data/songs.csv"))
    text = json.dumps(result, indent=2)
    (out / "results.json").write_text(text + "\n", encoding="utf-8")
    plot(result, out / "streams.png")
    print(text)


if __name__ == "__main__":
    main()

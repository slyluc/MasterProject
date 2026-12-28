"""Redraw the report's cycle-rule grid with the low-gamma cells taken from the paired-arrival runs.

python -m analysis.low_gamma_grid [--report analysis/Meeting_review.html]
Saves grid_low_gamma_pairs.png beside the runs. With --report, also updates that section of the
report: its figure, the opening counts and a note on the replaced cells.
"""
import argparse
from base64 import b64encode
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from analysis.results import meeting_dir
from tools.run_campaign import GRID_GAMMA, GRID_P
from tools.run_low_gamma_pairs import GAMMA, P, RULES

HEADING = "<h2>Where does excluding short cycles change diversity?</h2>"


def grids(grid_csv, pair_dir):
    """Late means by rule (0 all cycles, 6 reject 2-6), before and after replacement."""
    old = {rule: np.full((len(GRID_P), len(GRID_GAMMA)), np.nan) for rule in RULES}
    top = 0
    with open(grid_csv, encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            top = max(top, float(r["mean_species"]))
            if r["seed"] == "grid_s1" and r["end_M"] == "100":
                rule = 0 if r["cycles"] == "all" else 6
                old[rule][GRID_P.index(float(r["p"])), GRID_GAMMA.index(float(r["gamma"]))] = float(r["mean_species"])
    means = {}
    for path in (pair_dir / "runs").glob("*.npz"):
        with np.load(path) as z:
            t = z["tracked_timesteps"]
            if t[-1] != 100_000_000 or z["low_s"] != 10 or z["batch"] != 2:
                raise ValueError(f"Unexpected settings in {path.name}")
            key = int(z["max_forbidden_cycle_length"]), float(z["p"]), float(z["gamma"])
            means.setdefault(key, []).append(z["diversity_history"][t >= 50_000_000].mean())
    counts = {len(v) for v in means.values()}
    if len(means) != len(P)*len(GAMMA)*len(RULES) or len(counts) != 1:
        raise ValueError("The settings do not all have the same number of runs")
    new = {rule: grid.copy() for rule, grid in old.items()}
    for (rule, p, g), values in means.items():
        new[rule][GRID_P.index(p), GRID_GAMMA.index(g)] = np.mean(values)
    return old, new, counts.pop(), top


def draw(new, top, path):
    top = max(top, *(np.nanmax(g) for g in new.values()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, rule, title in zip(axes, (0, 6), ("All cycles", "Reject cycles of length 2–6")):
        image = ax.imshow(new[rule], aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=top)
        ax.set_title(title)
        ax.set_xticks(range(len(GRID_GAMMA)), [f"{g:g}" for g in GRID_GAMMA], rotation=45)
        ax.set_yticks(range(len(GRID_P)), [f"{p:g}" for p in GRID_P])
        ax.set_xlabel("Interaction probability γ")
        columns, rows = [GRID_GAMMA.index(g) for g in GAMMA], [GRID_P.index(p) for p in P]
        ax.add_patch(Rectangle((min(columns)-.46, min(rows)-.46), len(columns)-.08, len(rows)-.08,
                               fill=False, edgecolor="#ff7043", linewidth=2.2))
    axes[0].set_ylabel("Blocked-site probability p")
    fig.colorbar(image, ax=axes, label="Mean species count")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def update(report, png, new, runs):
    diff = new[6] - new[0]
    image = b64encode(png.read_bytes()).decode()
    section = (
        f"{HEADING}<p>Excluding short cycles reduced mean diversity at <b>{(diff < 0).sum()} of "
        f"{np.isfinite(diff).sum()}</b> matched settings. The median difference was "
        f"{np.nanmedian(diff):+.1f} species over 50–100M steps.</p>"
        f"<img src='data:image/png;base64,{image}' alt='Mean species over 50 to 100 million steps, "
        "with the low-gamma cells rerun using paired arrivals'>"
        f"<p class='small'>Outlined cells (p ≤ 0.05, γ ≤ 0.03) average {runs} new seeds each. There, two "
        "species arrive together whenever at most 10 are living, which keeps the low state near 12 species. "
        "Every other cell is one run from the first grid with single arrivals.</p>")
    text = report.read_bytes().decode("utf-8")
    pattern = re.escape(HEADING) + r"\s*<p>.*?</p>\s*<img [^>]*>(\s*<p class='small'>Outlined cells.*?</p>)?"
    text, found = re.subn(pattern, lambda _: section, text, flags=re.S)
    if found != 1:
        raise ValueError(f"Found the section {found} times in {report}")
    text = text.replace("<p>Over 22.5–45M steps, both seeds", "<p>In the original grid over 22.5–45M steps, both seeds")
    report.write_bytes(text.encode("utf-8"))


def main():
    source = meeting_dir()  # bundled data/ folder if present, else D:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, default=source / "meeting/grid.csv")
    parser.add_argument("--pairs", type=Path, default=source.parent / "low_gamma_pairs")
    parser.add_argument("--report", type=Path)
    opt = parser.parse_args()
    old, new, runs, top = grids(opt.grid, opt.pairs)
    png = opt.pairs / "grid_low_gamma_pairs.png"
    draw(new, top, png)
    for label, g in (("Original", old), ("Updated", new)):
        diff = g[6] - g[0]
        print(f"{label}: lower at {(diff < 0).sum()} of {np.isfinite(diff).sum()}, median {np.nanmedian(diff):+.1f}")
    if opt.report:
        update(opt.report, png, new, runs)
    print(png)


if __name__ == "__main__":
    main()

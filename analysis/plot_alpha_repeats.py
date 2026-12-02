"""Plot diversity curves of an alpha-repeat batch, one panel per alpha.

All curves are cut at the shortest job's last tracked timestep so every repeat
covers the same window. Reads each job's analysis.npz directly, so it works on
a downloaded copy whose batch_plan.json paths point to the server.

Usage: python analysis/plot_alpha_repeats.py checkpoints/alpha_p20_g003_fresh_rep3-5_200M
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPEAT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def load(root):
    plan = json.loads((root / "batch_plan.json").read_text(encoding="utf-8"))
    runs = defaultdict(list)
    for job in plan["jobs"]:
        with np.load(root / Path(job["checkpoint_dir"]).name / "analysis.npz") as a:
            t, d = a["tracked_timesteps"].copy(), a["diversity_history"].copy()
        runs[job["config"]["alpha"]].append((job["repeat_index"], t, d))
    return dict(sorted(runs.items()))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mark", type=float, default=1e8,
                        help="draw a dashed line at this timestep (old end); 0 to skip")
    args = parser.parse_args(argv)

    runs = load(args.root)
    cut = min(t[-1] for reps in runs.values() for _, t, _ in reps)
    ymax = max(d[t <= cut].max() for reps in runs.values() for _, t, d in reps)
    n = len(runs)
    cols = 4
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (alpha, reps) in zip(axes.flat, runs.items()):
        for rep, t, d in sorted(reps, key=lambda r: r[0]):
            keep = t <= cut
            ax.plot(t[keep] / 1e6, d[keep], lw=1, color=REPEAT_COLORS[rep % len(REPEAT_COLORS)],
                    label=f"repeat {rep + 1}")
        if args.mark:
            ax.axvline(args.mark / 1e6, color=MUTED, lw=0.8, ls="--")
        ax.set_title(f"α = {alpha:g}", color=TEXT, fontsize=10, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    ax0 = axes.flat[0]
    ax0.set_ylim(0, ymax * 1.05)
    for ax in axes[-1]:
        ax.set_xlabel("timestep (millions)", color=MUTED, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("diversity", color=MUTED, fontsize=9)
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(f"{args.root.name}: diversity, cut at {cut / 1e6:.2f}M steps"
                 + (f" (dashed: {args.mark / 1e6:g}M)" if args.mark else ""),
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = args.out or args.root / "diversity_curves.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

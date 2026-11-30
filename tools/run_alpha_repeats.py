"""Fresh repeats of the alpha test (p = 0.2, gamma = 0.03, cycles 2-6 rejected).

Same 12 alphas and settings as the notebook's alpha test, but every run starts
from one species at t = 0 instead of branching from the grid run at 50M.

Preview: python tools/run_alpha_repeats.py --output-root OUT --dry-run
Run:     python tools/run_alpha_repeats.py --output-root OUT
Resume:  python tools/run_alpha_repeats.py --resume OUT
"""

import argparse
import json
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import sim_modules as MS  # noqa: E402
from tools.run_gamma_sweep import positive_int, write_json  # noqa: E402

P, GAMMA = 0.20, 0.03
ALPHAS = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006,
          0.007, 0.008, 0.009, 0.010, 0.011, 0.012]
# The notebook used 6767-6770; a new root gives independent seeds.
DEFAULT_BASE_SEED = 6771


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--timesteps", type=positive_int, default=100_000_000)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--workers", type=positive_int,
                        help="concurrent CPU processes (default: one per job)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (args.resume is None) == (args.output_root is None):
        parser.error("give exactly one of --output-root (new batch) or --resume")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.resume is not None:
        root = args.resume.expanduser().resolve()
        jobs = len(json.loads((root / "batch_plan.json").read_text(encoding="utf-8"))["jobs"])
        workers = args.workers or jobs
        print(f"Resuming {jobs} jobs in {root} with up to {workers} CPU workers.", flush=True)
        if args.dry_run:
            return 0
        results = MS.resume_simulations(root, max_workers=workers)
    else:
        configs = [MS.SimulationConfig(
            L_col=200, L_row=200, D=1,
            gamma=GAMMA, alpha=alpha, T=args.timesteps,
            p=P, largest_cluster_only=True,
            max_forbidden_cycle_length=6,
            track_every=10_000, populate_first_100=False, progress=False,
        ) for alpha in ALPHAS]
        root = args.output_root.expanduser().resolve()
        jobs = len(configs) * args.repeats
        workers = args.workers or jobs
        print(f"{len(ALPHAS)} alphas x {args.repeats} repeats = {jobs} fresh runs "
              f"(p = {P:g}, gamma = {GAMMA:g}), {args.timesteps:,} steps each, "
              f"base seed {args.base_seed}, up to {workers} of {os.cpu_count()} CPUs.\n"
              f"Output: {root}", flush=True)
        if args.dry_run:
            print("Dry run: no simulations started and no files written.")
            return 0
        results = MS.run_simulations(configs, kind="percolation", repeats=args.repeats,
                                     base_seed=args.base_seed, max_workers=workers,
                                     checkpoint_root=root)
    write_json(root / "alpha_repeat_results.json", [{
        "alpha": result["batch_metadata"]["config"]["alpha"],
        "repeat": result["batch_metadata"]["repeat_index"] + 1,
        "seed": result["batch_metadata"]["seed"],
        "checkpoint_dir": result["batch_metadata"]["checkpoint_dir"],
        "timestep": int(result["timestep"]),
        "final_diversity": int(result["diversity"]),
    } for result in results])
    print(f"Done: {len(results)} runs. Results: {root}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Checkpoints are kept; rerun with --resume <output folder>.", flush=True)
        raise SystemExit(130)

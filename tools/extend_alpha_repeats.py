"""Extend every run of a finished saved batch to a later end time.

resume_simulations only finishes interrupted jobs up to the end time stored in
batch_plan.json. This continues each job from its newest checkpoint, in its own
folder, with the saved RNG and history, so the result is identical to one long
run. Rerunning the same command picks up an interrupted extension. Only the
newest snapshot is kept, next to the analysis record, which is all a resume
needs. When every job has arrived, the plan's T and retention are updated so
--resume works on the folder again; the previous plan is kept as
batch_plan_T<old T>.json.

Preview: python tools/extend_alpha_repeats.py ROOT --until 200000000 --dry-run
Run:     python tools/extend_alpha_repeats.py ROOT --until 200000000
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import sim_modules as MS  # noqa: E402
from tools.run_gamma_sweep import positive_int, write_json  # noqa: E402

RETENTION = MS.RetentionPolicy(newest_only=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="batch folder holding batch_plan.json")
    parser.add_argument("--until", type=positive_int, required=True,
                        help="absolute end timestep for every job")
    parser.add_argument("--workers", type=positive_int,
                        help="concurrent CPU processes (default: one per job)")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def newest_checkpoint(directory):
    candidates = sorted(directory.glob("checkpoint_*.npz"), key=MS._checkpoint_timestep)
    if not candidates:
        raise FileNotFoundError(f"no checkpoint in {directory}")
    return candidates[-1]


def extend_job(job, until):
    """Run one job from its newest checkpoint to ``until``, in place."""
    config = MS.SimulationConfig(**job["config"])
    directory = Path(job["checkpoint_dir"])
    with MS._simulation_job_lock(config):
        state = MS.load_checkpoint(newest_checkpoint(directory))
        if state["rng_state"] is None:
            raise ValueError(f"{directory}: newest checkpoint has no saved RNG state")
        if state["timestep"] < until:
            result = MS.simulation_from_state(
                state, gamma=config.gamma, alpha=config.alpha,
                T=until - state["timestep"], track_every=config.track_every,
                seed=config.seed, progress=False,
                populate_first_100=config.populate_first_100,
                checkpoint_dir=directory, retention=RETENTION,
                target_timestep=until, continue_history=True,
                max_forbidden_cycle_length=config.max_forbidden_cycle_length,
                max_cycle_rejection_attempts=config.max_cycle_rejection_attempts,
            )
            state = {"timestep": result["timestep"], "diversity": result["diversity"]}
        else:
            state = {"timestep": state["timestep"],
                     "diversity": int(state["diversity_history"][-1])}
    return {
        "alpha": config.alpha,
        "repeat": job["repeat_index"] + 1,
        "seed": job["seed"],
        "checkpoint_dir": str(directory),
        "timestep": int(state["timestep"]),
        "final_diversity": int(state["diversity"]),
    }


def main(argv=None):
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    plan_path = root / "batch_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("initial_state") is not None:
        raise SystemExit("branched batches are not supported")
    jobs = plan["jobs"]
    old_T = jobs[0]["config"]["T"]
    if args.until < old_T:
        raise SystemExit(f"--until {args.until:,} is before the batch's end time {old_T:,}")
    starts = [MS._checkpoint_timestep(newest_checkpoint(Path(job["checkpoint_dir"])))
              for job in jobs]
    workers = args.workers or len(jobs)
    print(f"Extending {len(jobs)} jobs in {root} to {args.until:,} steps "
          f"(newest checkpoints at {min(starts):,}-{max(starts):,}), "
          f"up to {workers} of {os.cpu_count()} CPUs.", flush=True)
    if args.dry_run:
        print("Dry run: no simulations started and no files written.")
        return 0

    results = [None] * len(jobs)
    executor = ProcessPoolExecutor(max_workers=workers)
    try:
        futures = {executor.submit(extend_job, job, args.until): index
                   for index, job in enumerate(jobs)}
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()
            print(f"job {index} done: diversity {results[index]['final_diversity']}", flush=True)
    except BaseException:
        MS._stop_simulation_executor(executor)
        raise
    executor.shutdown(wait=True)

    if args.until != old_T:
        backup = root / f"batch_plan_T{old_T}.json"
        if not backup.exists():
            write_json(backup, plan)
        for job in jobs:
            job["config"]["T"] = args.until
            job["config"]["retention"] = asdict(RETENTION)
        write_json(plan_path, plan)
    write_json(root / "alpha_repeat_results.json", results)
    print(f"Done: {len(results)} runs at {args.until:,} steps. Results: {root}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Checkpoints are kept; rerun the same command to continue.", flush=True)
        raise SystemExit(130)

"""Quick progress summary of campaigns, using only the standard library.

run_campaign.py --status imports the simulator (numpy, numba), which is slow to load from a busy
network disk. This reads the same files - each campaign's plan and status, and the checkpoint
names in each run folder (never their contents) - and starts at once. Runs on the system Python
(3.9 or newer).

Usage: python3 tools/campaign_progress.py [ROOT ...] [--runs]
With no ROOT, every folder in $OUT (or the default checkpoints folder) holding a
campaign_plan.json is shown. --runs also lists every run.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

DEFAULT_PARENT = "/nbi/user-scratch/j/jqs943/checkpoints"
PLAN, STATUS = "campaign_plan.json", "campaign_status.json"
OPEN_ENDED = 1_000_000_000  # targets this large are never meant to be reached
STALE_MINUTES = 15  # the scheduler rewrites its status every 5 minutes


def run_folder(root, run):
    return Path(run["folder"]) if "folder" in run else Path(root) / run["id"]


def newest_timestep(folder, mode):
    """Newest checkpoint time from file names alone, as run_campaign.newest_timestep."""
    try:
        if mode != "continue":
            jobs = [entry.path for entry in os.scandir(folder)
                    if entry.is_dir() and entry.name.startswith("job_")]
            if not jobs:
                return None
            folder = jobs[0]
        newest = None
        for entry in os.scandir(folder):
            name = entry.name
            if name.startswith("checkpoint_") and name.endswith(".npz"):
                try:
                    value = int(name[len("checkpoint_"):-len(".npz")])
                except ValueError:
                    continue
                if newest is None or value > newest:
                    newest = value
        return newest
    except (FileNotFoundError, NotADirectoryError):
        return None


def read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def summarize(root, list_runs):
    plan = read_json(root / PLAN)
    if plan is None:
        print(f"{root.name}: no readable {PLAN}")
        return
    status = read_json(root / STATUS) or {}
    rows = {row["id"]: row for row in status.get("runs", [])}
    states, times, fractions, rates, remaining = {}, [], [], [], 0
    open_ended = all(run["T"] >= OPEN_ENDED for run in plan["runs"])
    lines = []
    for run in plan["runs"]:
        row = rows.get(run["id"], {})
        newest = newest_timestep(run_folder(root, run), run["mode"])
        t = run["start_timestep"] if newest is None else newest
        state = "done" if t >= run["target_timestep"] else row.get("state", "pending")
        states[state] = states.get(state, 0) + 1
        times.append(t)
        fractions.append((t - run["start_timestep"]) / run["T"])
        remaining += run["target_timestep"] - t
        if state == "running" and row.get("steps_per_hour"):
            rates.append(row["steps_per_hour"])
        lines.append(f"    {run['id']:<52} {state:<8} t = {t / 1e6:8.2f}M"
                     + (f"  {row['steps_per_hour'] / 1e6:.2f}M/h"
                        if state == "running" and row.get("steps_per_hour") else ""))

    counts = ", ".join(f"{count} {state}" for state, count in sorted(states.items()))
    parts = [f"{len(times)} runs: {counts}"]
    if not open_ended:
        parts.append(f"{100 * sum(fractions) / len(fractions):.1f}% done")
    parts.append(f"t {min(times) / 1e6:.1f}-{max(times) / 1e6:.1f}M "
                 f"(mean {sum(times) / len(times) / 1e6:.1f}M)")
    if rates:
        rate = sum(rates) / len(rates)
        parts.append(f"{rate / 1e6:.2f}M/h per run")
        slots = status.get("slots") or len(rates)
        if not open_ended and remaining > 0:
            parts.append(f"~{remaining / (rate * slots):.0f} h left")
    print(f"{root.name}\n    " + " | ".join(parts))

    updated = status.get("updated")
    unfinished = states.get("done", 0) < len(times)
    if updated:
        age = (datetime.now() - datetime.fromisoformat(updated)).total_seconds() / 60
        warning = (f"  <-- STALE: the scheduler has stopped; kinit and --resume on its node"
                   if age > STALE_MINUTES and unfinished else "")
        print(f"    scheduler last wrote {age:.0f} min ago{warning}")
    elif unfinished:
        print("    no status yet (scheduler never ran, or just started)")
    if list_runs:
        print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", type=Path)
    parser.add_argument("--runs", action="store_true", help="list every run")
    args = parser.parse_args()
    roots = args.roots
    if not roots:
        parent = Path(os.environ.get("OUT") or DEFAULT_PARENT)
        roots = sorted(path for path in parent.iterdir() if (path / PLAN).is_file())
    for root in roots:
        summarize(root.expanduser(), args.runs)


if __name__ == "__main__":
    main()

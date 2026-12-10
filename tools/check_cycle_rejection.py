"""Check saved snapshots for runs whose short-cycle rule was not applied as configured.

Numba's compiled-code cache is not safe when many processes compile different versions of one
function at once (2026-12 on cell2: runs with and without a cycle limit, ~126 processes, one cache
folder on a network disk). A run can then load code built for the other rule and run silently
without (or with) rejection. This reads each checkpoint's Gamma with numpy only - no numba, so it
cannot be fooled the same way - and finds its shortest directed cycle up to length 6 by following
walks step by step: there is a cycle of length k through species u exactly when u can reach itself
in k steps (there are no self-links).

  * runs with a limit (max_forbidden_cycle_length = L): any snapshot with a cycle of length <= L
    proves rejection was off -> BROKEN.
  * runs with all cycles allowed: if none of at least 5 snapshots holds a cycle of length <= 6
    although the expected number of 2- and 3-cycles summed over them is large, rejection may have
    been on -> SUSPECT. This is weak evidence: the survivors hold far fewer short cycles than a
    random Gamma (in the 2026-11 all-cycles runs about a quarter of snapshots held none), so runs
    with fewer snapshots (the grid keeps only the newest) are reported as "unsure", not flagged.

By default only --sample snapshots per run are read, spread evenly over time, plus the newest.
That is enough: without rejection a snapshot holds about S^2 g^2 / 2 two-cycles (around 10 or more
here), so every stretch of a run that ran with the wrong rule shows them. Use --sample 0 to read
every snapshot. Progress goes to stderr, so it still shows when stdout is piped into tail.

Usage: python tools/check_cycle_rejection.py ROOT [ROOT ...]   (each searched recursively)
Exit status 1 when any run is BROKEN or SUSPECT.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import numpy as np

MAX_LENGTH = 6
SUSPECT_EXPECTED = 20.0  # expected short cycles summed over snapshots, before "none seen" is odd
SUSPECT_MIN_SNAPSHOTS = 5
DEFAULT_SAMPLE = 20
PROGRESS_SECONDS = 5.0


def shortest_cycle(Gamma, longest=MAX_LENGTH):
    """Length of the shortest directed cycle up to ``longest``, or None.

    ``walks[u]`` is a bitset of the species u reaches in exactly ``length`` steps. One more step
    ORs together the bitsets of u's direct targets, which costs one pass over the links instead of
    a dense matrix product.
    """
    adjacency = np.array(Gamma, dtype=bool)
    count = adjacency.shape[0]
    if count < 2:
        return None
    np.fill_diagonal(adjacency, False)
    sources, targets = np.nonzero(adjacency)  # row-major, so sources come sorted
    if sources.size == 0:
        return None
    out_degree = np.bincount(sources, minlength=count)
    has_links = out_degree > 0
    segment_starts = (np.cumsum(out_degree) - out_degree)[has_links]
    species = np.arange(count)
    byte, shift = species >> 3, (7 - (species & 7)).astype(np.uint8)
    walks = np.packbits(adjacency, axis=1)
    for length in range(2, longest + 1):
        stepped = np.zeros_like(walks)
        stepped[has_links] = np.bitwise_or.reduceat(walks[targets], segment_starts, axis=0)
        walks = stepped
        if ((walks[species, byte] >> shift) & 1).any():
            return length
    return None


def checkpoint_timestep(path):
    try:
        return int(path.stem.removeprefix("checkpoint_"))
    except ValueError:
        return -1


def pick_snapshots(paths, sample):
    """About ``sample`` paths spread evenly over time, always with the newest; all when 0."""
    paths = sorted(paths, key=checkpoint_timestep)
    if sample <= 0 or len(paths) <= sample:
        return paths
    times = np.array([checkpoint_timestep(path) for path in paths])
    wanted = np.linspace(times[0], times[-1], sample)
    chosen = set(np.clip(np.searchsorted(times, wanted), 0, len(paths) - 1).tolist())
    chosen.add(len(paths) - 1)
    return [paths[index] for index in sorted(chosen)]


def read_snapshot(path):
    with np.load(path, allow_pickle=False) as saved:
        if "Gamma" not in saved.files:
            return None
        limit = saved["max_forbidden_cycle_length"].item() if (
            "max_forbidden_cycle_length" in saved.files) else None
        return {"timestep": int(saved["timestep"]), "Gamma": saved["Gamma"],
                "limit": int(limit) if limit else 0, "gamma": float(saved["gamma"])}


def campaign_label(root, folder):
    """The campaign a run folder belongs to: the root itself, or its first sub-folder."""
    if (root / "campaign_plan.json").exists():
        return root.name
    parts = folder.relative_to(root).parts
    return parts[0] if len(parts) > 1 else root.name


def progress(message):
    print(message, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--all", action="store_true", help="also list runs that look fine")
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, metavar="N",
                        help=f"snapshots read per run, spread over time (default {DEFAULT_SAMPLE};"
                             " 0 reads all)")
    args = parser.parse_args()

    runs = defaultdict(list)
    labels = {}
    for root in args.roots:
        root = root.expanduser()
        progress(f"listing snapshots under {root} ...")
        for path in root.rglob("checkpoint_*.npz"):
            runs[path.parent].append(path)
            labels.setdefault(path.parent, campaign_label(root, path.parent))
    total = sum(len(paths) for paths in runs.values())
    picked = {folder: pick_snapshots(paths, args.sample) for folder, paths in runs.items()}
    reading = sum(len(paths) for paths in picked.values())
    progress(f"{total:,} snapshots in {len(runs)} run folders; reading {reading:,} of them")

    flagged = done = 0
    tally = Counter()
    last_report = time.monotonic()
    for folder, paths in sorted(picked.items()):
        snapshots = []
        for path in paths:
            try:
                snapshot = read_snapshot(path)
            except Exception as error:  # a damaged file should not stop the survey
                print(f"UNREADABLE {path}: {error}", flush=True)
                continue
            if snapshot is not None:
                snapshots.append(snapshot)
        done += 1
        if snapshots:
            limit, gamma = snapshots[0]["limit"], snapshots[0]["gamma"]
            found = [(s["timestep"], shortest_cycle(s["Gamma"]), s["Gamma"].shape[0])
                     for s in snapshots]
            if limit:
                bad = [(t, length) for t, length, _ in found
                       if length is not None and length <= limit]
                verdict = "BROKEN" if bad else "ok"
                detail = (f"{len(bad)}/{len(found)} snapshots hold a cycle <= {limit}, first at "
                          f"t = {bad[0][0]:,} (length {bad[0][1]})" if bad else
                          f"{len(found)} snapshots, none with a cycle <= {limit}")
            else:
                seen = sum(length is not None for _, length, _ in found)
                # Without rejection: about S^2 g^2 / 2 two-cycles and S^3 g^3 / 3 three-cycles.
                expected = sum(n * n * gamma ** 2 / 2 + n ** 3 * gamma ** 3 / 3
                               for _, _, n in found)
                if seen or expected <= SUSPECT_EXPECTED:
                    verdict = "ok"
                else:
                    verdict = "SUSPECT" if len(found) >= SUSPECT_MIN_SNAPSHOTS else "unsure"
                detail = (f"{seen}/{len(found)} snapshots hold a cycle <= {MAX_LENGTH} "
                          f"(about {expected:.0f} expected in all without rejection)")
            rule = f"limit {limit}" if limit else "all cycles"
            tally[labels[folder], rule, verdict] += 1
            flagged += verdict in ("BROKEN", "SUSPECT")
            if verdict in ("BROKEN", "SUSPECT") or args.all:
                print(f"{verdict:<8} {rule:<11} gamma {gamma:g}  {folder}\n         {detail}",
                      flush=True)
        if time.monotonic() - last_report >= PROGRESS_SECONDS:
            progress(f"  {done}/{len(picked)} runs checked, {flagged} flagged so far")
            last_report = time.monotonic()
    print("\nruns per campaign, rule and verdict:")
    for (label, rule, verdict), count in sorted(tally.items()):
        print(f"  {label:<32} {rule:<11} {verdict:<8} {count:>5}")
    print(f"\n{len(runs)} run folders checked, {flagged} flagged.")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())

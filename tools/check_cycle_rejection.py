"""Check saved snapshots for runs whose short-cycle rule was not applied as configured.

Numba's compiled-code cache is not safe when many processes compile different versions of one
function at once (2026-12 on cell2: runs with and without a cycle limit, ~126 processes, one cache
folder on a network disk). A run can then load code built for the other rule and run silently
without (or with) rejection. This reads each checkpoint's Gamma with numpy only - no numba, so it
cannot be fooled the same way - and finds its shortest directed cycle up to length 6 from closed
walks: Gamma has a cycle of length <= k exactly when some power Gamma^j, 2 <= j <= k, has a
non-zero diagonal (there are no self-links).

  * runs with a limit (max_forbidden_cycle_length = L): any snapshot with a cycle of length <= L
    proves rejection was off -> BROKEN.
  * runs with all cycles allowed: if no snapshot ever holds a cycle of length <= 6 although the
    expected number of 2- and 3-cycles summed over snapshots is large, rejection may have been on
    -> SUSPECT.

Usage: python tools/check_cycle_rejection.py ROOT [ROOT ...]   (each searched recursively)
Exit status 1 when any run is BROKEN or SUSPECT.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

MAX_LENGTH = 6
SUSPECT_EXPECTED = 20.0  # expected short cycles summed over snapshots, before "none seen" is odd


def shortest_cycle(Gamma, longest=MAX_LENGTH):
    """Length of the shortest directed cycle up to ``longest``, or None."""
    adjacency = (np.asarray(Gamma) != 0).astype(np.int64)
    np.fill_diagonal(adjacency, 0)
    if adjacency.shape[0] < 2:
        return None
    power = adjacency
    for length in range(2, longest + 1):
        power = np.minimum(power @ adjacency, 1)  # walks exist or not; keeps numbers small
        if np.trace(power) > 0:
            return length
    return None


def read_snapshot(path):
    with np.load(path, allow_pickle=False) as saved:
        if "Gamma" not in saved.files:
            return None
        limit = saved["max_forbidden_cycle_length"].item() if (
            "max_forbidden_cycle_length" in saved.files) else None
        return {"timestep": int(saved["timestep"]), "Gamma": saved["Gamma"],
                "limit": int(limit) if limit else 0, "gamma": float(saved["gamma"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--all", action="store_true", help="also list runs that look fine")
    args = parser.parse_args()

    runs = defaultdict(list)
    for root in args.roots:
        for path in sorted(root.expanduser().rglob("checkpoint_*.npz")):
            runs[path.parent].append(path)

    flagged = 0
    for folder, paths in sorted(runs.items()):
        snapshots = []
        for path in paths:
            try:
                snapshot = read_snapshot(path)
            except Exception as error:  # a damaged file should not stop the survey
                print(f"UNREADABLE {path}: {error}")
                continue
            if snapshot is not None:
                snapshots.append(snapshot)
        if not snapshots:
            continue
        limit, gamma = snapshots[0]["limit"], snapshots[0]["gamma"]
        found = [(s["timestep"], shortest_cycle(s["Gamma"]), s["Gamma"].shape[0])
                 for s in snapshots]
        if limit:
            bad = [(t, length) for t, length, _ in found if length is not None and length <= limit]
            verdict = "BROKEN" if bad else "ok"
            detail = (f"{len(bad)}/{len(found)} snapshots hold a cycle <= {limit}, first at "
                      f"t = {bad[0][0]:,} (length {bad[0][1]})" if bad else
                      f"{len(found)} snapshots, none with a cycle <= {limit}")
        else:
            seen = sum(length is not None for _, length, _ in found)
            # Without rejection: about S^2 g^2 / 2 two-cycles and S^3 g^3 / 3 three-cycles.
            expected = sum(n * n * gamma ** 2 / 2 + n ** 3 * gamma ** 3 / 3 for _, _, n in found)
            verdict = "SUSPECT" if seen == 0 and expected > SUSPECT_EXPECTED else "ok"
            detail = (f"{seen}/{len(found)} snapshots hold a cycle <= {MAX_LENGTH} "
                      f"(about {expected:.0f} expected in all without rejection)")
        flagged += verdict != "ok"
        if verdict != "ok" or args.all:
            rule = f"limit {limit}" if limit else "all cycles"
            print(f"{verdict:<8} {rule:<11} gamma {gamma:g}  {folder}\n         {detail}")
    print(f"\n{len(runs)} run folders checked, {flagged} flagged.")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())

"""Locate the portable data and check the tables shared by the December notebooks."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path

from analysis import measure_model as M
from analysis import relay_model as R

PROJECT = Path(__file__).resolve().parents[1]
SNAPSHOT = "meeting_20261220_222251"
REFERENCE = (.30, .03)


def meeting_dir():
    """An explicit location takes precedence over a bundled copy and the original PC."""
    if os.environ.get("MEETING_DIR"):
        return Path(os.environ["MEETING_DIR"]).expanduser().resolve()
    bundled = PROJECT / "data" / SNAPSHOT
    return bundled if bundled.is_dir() else Path("D:/MasterProject") / SNAPSHOT


def baseline_dir():
    bundled = PROJECT / "data/dec17/measure_20261202"
    return bundled if bundled.is_dir() else Path("D:/MasterProject/checkpoints/measure_20261202")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def measurements(root):
    """Use only the audited active runs, matching the status, seed and history length."""
    folder = Path(os.environ.get("MEASURE_DIR", root / "measure_20261202"))
    split = folder.with_name(folder.name + "_part2")
    audit = folder.parent / "meeting/runs.csv"
    dates = {}
    for path in (folder, split):
        status = path / "campaign_status.json"
        if status.exists():
            dates[path.name] = json.loads(status.read_bytes())["updated"]
    if not audit.exists():
        previous = dates == {"measure_20261202": "2026-12-17T08:13:20",
                             "measure_20261202_part2": "2026-12-17T08:15:09"}
        return M.load_export(folder, verified_split=previous)
    approved = {(r["campaign"], r["job"]): r for r in rows(audit)
                if r["campaign"] in dates and r["accepted"] == "True"}
    fit, test, counts = M.load_export(folder, verified_split=True)
    for r in fit + test:
        row = approved.pop((r["campaign"], r["id"]), None)
        if (row is None or int(row["seed"]) != r["base_seed"]
                or float(row["end_M"]) != r["record"]["timestep"] / 1e6
                or row["short_cycles"] != "0" or row["status_date"] != dates[r["campaign"]]):
            raise ValueError(f"History differs from run audit at {r['id']}. Rebuild the meeting report.")
    if approved:
        raise ValueError("An audited measurement is missing. Check the offline download.")
    return fit, test, counts


def replay_tables(directory):
    """Check that the report covers exactly the published base and extension tasks.

    Regenerate from the raw arrays with python -m analysis.relay_model DIRECTORY.
    Use the compact tables in the notebooks to avoid loading millions of events twice.
    """
    folder = Path(directory)
    report = folder / "report"
    plan = json.loads((folder / "plan.json").read_bytes())
    audit = list(rows(report / "audit.csv"))
    expected = {i: (start, replica) for i, _, start, replica in R.task_files(folder, plan, partial=False)}
    ids, streams = set(), set()
    for row in audit:
        stream = tuple(int(row[k]) for k in ("seed", "t", "replica"))
        task = int(row["task"])
        if stream in streams or task in ids:
            raise ValueError("Repeated replay stream or task in audit.csv")
        if task not in expected:
            raise ValueError("Unexpected task in audit.csv")
        start, replica = expected[task]
        source = plan["starts"][start]
        if (stream != (source["seed"], source["t"], replica)
                or int(row["replayed"]) != int(replica == 0 and plan["mode"] != "quasi")):
            raise ValueError("Replay audit disagrees with the source plan")
        ids.add(task)
        streams.add(stream)
    if not ids or ids != expected.keys():
        raise ValueError("Task list changed. Rebuild the replay report before using the notebooks.")
    counts = {k: sum(int(r[k]) for r in audit) for k in ("episodes", "sweeps", "censored", "replayed")}
    counts.update(tasks=len(ids), starts=len(plan["starts"]), parents=len({t[0] for t in streams}),
                  extra=len(ids) - len(plan["starts"])*plan["replicas"])
    curves = [{k: (v if k == "arm" else float(v)) for k, v in r.items()}
              for r in rows(report / "curves.csv")]
    for field in ("episodes", "sweeps"):
        if sum(r[field] for r in curves) != counts[field]:
            raise ValueError(f"Mismatch between audit and curves for {field}")
    errors = [r for r in rows(report / "errors.csv") if r["arm"] == "single" and r["scope"] == "all"]
    return counts, curves, errors


def matched_pairs(report):
    """Pair controls on the same initial lattice. Outcomes are per burst."""
    counts = defaultdict(lambda: [0, 0, 0, set()])
    for r in rows(report / "paired.csv"):
        key = (float(r["p"]), float(r["gamma"]))
        for setting in (key, None):
            c = counts[setting, r["arm"]]
            c[0] += 1
            c[1] += int(r["one_S"]) > 0
            c[2] += int(r["many_S"]) > 0
            c[3].add(r["seed"])
    return {k: (n, one, two, len(seeds)) for k, (n, one, two, seeds) in counts.items()}


def prey_comparison(report, setting=REFERENCE):
    """Pool within prey patch count and sweep role before evaluating q**k."""
    counts = defaultdict(lambda: [0, 0., 0.])
    for r in rows(report / "prey.csv"):
        if (float(r["p"]), float(r["gamma"])) != setting or r["arm"] != "single":
            continue
        v = counts[r["role"], int(r["k"])]
        n = int(float(r["sweeps"]))
        v[0] += n
        v[1] += n*float(r["q"])
        v[2] += n*float(r["r"])
    return {(role, k): (n, (hits/n)**k, deaths/n)
            for (role, k), (n, hits, deaths) in counts.items()}

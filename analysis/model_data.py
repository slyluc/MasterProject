"""Read the new campaigns and measure changes within individual lattice trajectories."""

from collections import Counter
import json
from pathlib import Path, PureWindowsPath

import numpy as np

from analysis import campaign_runs as C
import sim_modules as MS

MEASURE = {"reference", "p_ladder", "gamma_ladder"}
GRID = {"grid_s1", "grid_s2"}


def boundary_series(folder, record):
    """Return frozen length and active bond count at the recorded times.

    Restarts can repeat rows. Only the single-species initial state has known
    counts without a CSV entry. Keep every other unmatched sample as missing.
    """
    bonds = MS.load_boundaries(folder)
    if bonds is None:
        return None, None
    t = record["tracked_timesteps"]
    frozen, active = np.full((2, t.size), np.nan)
    if t[0] == 0 and record["diversity_history"][0] == 1:
        frozen[0] = active[0] = 0
    _, dest, src = np.intersect1d(t, bonds["timestep"], return_indices=True)
    if np.any(bonds["frozen"][src] + bonds["active"][src] != bonds["contact"][src]):
        raise ValueError(f"Inconsistent boundary counts in {folder}")
    frozen[dest] = bonds["frozen"][src] / (2 * np.prod(record["lattice_shape"]))
    active[dest] = bonds["active"][src]
    return frozen, active


def frozen_length(folder, record):
    return boundary_series(folder, record)[0]


def server_runs(groups, root=C.CHECKPOINTS, *, offline=(), verified_redos=(), campaigns=None):
    """Read fresh grid or measure campaigns. Return records and a count by disposition.

    Only name an immutable local copy in offline to include unfinished measurements.
    The 10 Dec audit excludes cell2, including folders left inside the original
    measure tree after --split. Readmitted names must be independently checked reruns.
    """
    runs, counts, seen = [], Counter(), set()
    for path in sorted(Path(root).glob("*/campaign_plan.json")):
        folder = path.parent
        if campaigns is not None and folder.name not in campaigns:
            continue
        plan = C.plan(folder)
        jobs = [job for job in plan["runs"] if job["group"] in groups]
        if not jobs:
            continue
        status = folder / "campaign_status.json"
        states = {row["id"]: row["state"] for row in
                  json.loads(status.read_bytes())["runs"]} if status.exists() else {}
        for job in jobs:
            # A pre-split copy of the original 86-run plan cannot distinguish cell2's 46.
            suspect = (job["group"] == "grid_s2" or "split_from" in plan
                       or "part2" in folder.name or "folder" in job
                       or (plan["seed_root"] == 6775 and len(plan["runs"]) > 40))
            if suspect and folder.name not in verified_redos:
                counts["awaiting verified rerun"] += 1
                continue
            done = states.get(job["id"]) == "done"
            if not done and folder.name not in offline:
                counts["unfinished"] += 1
                continue
            # Rebase paths from the server onto the local download. Never scan reset_*.
            origin = PureWindowsPath(plan.get("split_from", folder.name)).name
            base = folder.parent / origin / job["id"]
            files = list(base.glob("job_*/analysis.npz"))
            if not files:
                counts["missing record"] += 1
                continue
            if len(files) != 1 or job["base_seed"] in seen:
                raise ValueError(f"Duplicate job or seed at {base}")
            run = read_record(job, files[0], folder.name, done=done)
            if run is None:
                counts["no intervals"] += 1
                continue
            complete = run["record"]["timestep"] == job["target_timestep"]
            if job["group"] in GRID and not complete:
                counts["unfinished"] += 1
                continue
            seen.add(job["base_seed"])
            runs.append(run)
            counts["complete" if complete else "offline partial"] += 1
    return runs, counts


def read_record(job, path, campaign, *, done):
    """Check a single active plan entry against its history after provenance checks.

    The caller controls which plans, seeds and observation windows are eligible.
    """
    record = MS.load_analysis(path)
    config = job["config"]
    t = record["tracked_timesteps"]
    complete = t[-1] == job["target_timestep"]
    expected = 6 if job["group"] in MEASURE else config["max_forbidden_cycle_length"]
    if (job["mode"] != "fresh" or t[0] != 0 or record["timestep"] != t[-1]
            or (done and not complete) or t[-1] > job["target_timestep"]
            or not np.all(np.diff(t) == record["track_every"])
            or record["track_every"] != config["track_every"]
            or not record["largest_cluster_only"] or record["populate_first_100"]
            or tuple(record["lattice_shape"]) != (200, 200)
            or C.pool_of(record) != C.pool_of(config) or record["alpha"] != config["alpha"]
            or record["max_forbidden_cycle_length"] != expected):
        raise ValueError(f"Record and campaign design disagree at {path}")
    if t.size < 2:
        return None
    frozen, active = boundary_series(path.parent, record)
    return {**job, "record": record, "p": record["p"], "gamma": record["gamma"],
            "alpha": record["alpha"], "rule": expected, "campaign": campaign,
            "frozen": frozen, "active": active}


def coordinates(run):
    """Expected arrival time, S and F. Missing patch counts (-1) stay missing."""
    record = run["record"]
    n = record["tracked_timesteps"] * (run["alpha"] * run["gamma"])
    S, P = record["diversity_history"], record["patch_history"]
    F = np.divide(P, S, out=np.full(S.size, np.nan), where=(P >= S) & (S > 0))
    return n, S, F


def boundary_states(runs):
    """Use one matched pool's frozen length. With no resolved pair, leave states unknown."""
    if not runs or any(r["frozen"] is None or not np.isfinite(r["frozen"]).all() for r in runs):
        return None, "incomplete boundary series"
    # 0.0005 length bins (40 bonds on this lattice) for the count-based mode smoother.
    modes, _, _ = C.find_modes(np.rint(np.concatenate([r["frozen"] for r in runs]) * 2000))
    m = modes[-1]["location"] / 2000
    if len(modes) < 2 or modes[0]["location"] / 2000 >= C.EXIT * m:
        return None, "no separated boundary modes"
    return (C.EXIT * m, C.ENTER * m), "frozen"


def states(run, lines, measure):
    """Classify a regular time series using the archive's 0.2M smoothing width."""
    lo, hi = lines
    signal = run["frozen"] if measure == "frozen" else run["record"]["diversity_history"]
    smooth = MS._gaussian_smooth(signal, 200_000 / run["record"]["track_every"])
    return smooth, C._regimes(smooth, signal[0] >= (lo + hi) / 2, hi, lo)


def spells(runs, lines, measure):
    """Post-entry spells (high?, duration, ended?, transit into this state) in expected arrivals.

    Exclude the initial wait from a fresh start. The last spell is right-censored.
    Transit starts at the last visit to the opposite threshold before a crossing.
    """
    rows = []
    lo, hi = lines
    for run in runs:
        n, _, _ = coordinates(run)
        smooth, high = states(run, lines, measure)
        switches = np.flatnonzero(high[1:] != high[:-1]) + 1
        previous = 0
        for i, start in enumerate(switches):
            ended = i + 1 < len(switches)
            stop = switches[i + 1] if ended else len(n) - 1
            before = smooth[previous:start]
            last = np.flatnonzero(before <= lo if high[start] else before >= hi)
            transit = n[start] - n[previous + last[-1]] if last.size else np.nan
            rows.append((high[start], n[stop] - n[start], ended, transit))
            previous = start
    return np.array(rows, dtype=[("high", bool), ("duration", float),
                                 ("ended", bool), ("transit", float)])


def moments(runs, s_edges, f_edges, lag=1):
    """Binned finite-lag drift and covariance rates in (S, F, P-S), with support.

    Pool equal-length intervals, never crossing a run boundary. Condition on raw
    left endpoints. The covariance is the within-bin sample covariance / elapsed n.
    """
    if not runs or len({(r["gamma"], r["alpha"], r["p"], r["rule"]) for r in runs}) != 1:
        raise ValueError("Select one nonempty pool with matching gamma, alpha, p and cycle rule")
    shape = (len(s_edges) - 1, len(f_edges) - 1)
    count = np.zeros(shape, int)
    seeds = np.zeros(shape, int)
    total = np.zeros((*shape, 3))
    outer = np.zeros((*shape, 3, 3))
    dt = None
    for run in runs:
        n, S, F = coordinates(run)
        if lag < 1 or len(n) <= lag:
            raise ValueError("Lag must be positive and shorter than each trajectory")
        if dt is None:
            dt = n[lag] - n[0]
        if dt <= 0 or not np.allclose(n[lag:] - n[:-lag], dt):
            raise ValueError("Use one sampling interval and arrival rate per map")
        X = np.column_stack((S, F, run["record"]["patch_history"] - S))
        delta = X[lag:] - X[:-lag]
        i = np.searchsorted(s_edges, S[:-lag], side="right") - 1
        j = np.searchsorted(f_edges, F[:-lag], side="right") - 1
        ok = (np.isfinite(delta).all(axis=1) & (i >= 0) & (i < shape[0])
              & (j >= 0) & (j < shape[1]))
        idx, dx = (i[ok], j[ok]), delta[ok]
        visited = np.zeros(shape, bool)
        visited[idx] = True
        seeds += visited
        np.add.at(count, idx, 1)
        np.add.at(total, idx, dx)
        np.add.at(outer, idx, dx[:, :, None] * dx[:, None, :])
    mean = total / np.where(count, count, np.nan)[..., None]
    centered = outer - total[..., :, None] * mean[..., None, :]
    cov = centered / np.where(count > 1, count - 1, np.nan)[..., None, None]
    return count, seeds, mean / dt, cov / dt

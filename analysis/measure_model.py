"""Estimate changes over one recording interval from the December measure campaign.

S counts species, I = P - S counts extra patches, F = P / S. A is the number
of active bonds at the start of the interval. Fits use raw, unsmoothed states.
See sim_manual_analysis.ipynb for the equations, units and model checks.
"""

import csv
import json
from pathlib import Path

import numpy as np

from analysis import model_data


# Half-open species bands. Narrow at small S where the ratio P/S changes fastest.
EDGES = np.array([1, 5, 10, 20, 30, 40, 60, 80, 90, 110, 130, 160, np.inf])
MIN_ROWS, MIN_SEEDS = 100, 3


def load_export(folder, *, verified_split=False):
    """Read an offline download. Always reserve the split campaign for validation."""
    folder = Path(folder)
    if not (folder / "campaign_plan.json").is_file():
        raise FileNotFoundError(f"Set MEASURE_DIR to the offline campaign folder. Missing plan in {folder}")
    other = folder.with_name(folder.name + "_part2")
    plans = {folder.name, other.name}
    verified = {other.name} if verified_split else set()
    runs, counts = model_data.server_runs(model_data.MEASURE, root=folder.parent, campaigns=plans,
                                          offline=plans, verified_redos=verified)
    train = [r for r in runs if r["campaign"] == folder.name]
    test = [r for r in runs if r["campaign"] == other.name]
    if not train:
        raise ValueError("No eligible primary measurements. Check the active campaign plan.")
    for r in runs:
        a = r["record"]
        if (a["diversity_history"][0] != 1 or a["track_every"] != 10_000
                or r["alpha"] != .0125):
            raise ValueError(f"Unexpected start, interval or arrival rate in {r['id']}")
        if r["campaign"] == other.name:
            batch = Path(a["analysis_path"]).parent.parent / "batch_plan.json"
            if json.loads(batch.read_bytes())["base_seed"] != r["base_seed"]:
                raise ValueError(f"Split seed mismatch at {batch}")
    return train, test, counts


def intervals(runs, lag=1):
    """Align the predictor and both responses within each run. Keep missing A as NaN."""
    if not runs or len({(r["p"], r["gamma"], r["alpha"], r["rule"],
                         r["record"]["track_every"]) for r in runs}) != 1:
        raise ValueError("Choose one setting and recording interval")
    if not isinstance(lag, int) or lag < 1:
        raise ValueError("lag must be a positive number of recording intervals")
    parts = []
    for r in runs:
        n, S, F = model_data.coordinates(r)
        if lag >= len(n) or not np.allclose(np.diff(n), np.diff(n)[0]) or n[1] <= n[0]:
            raise ValueError("Check the record length and sampling times")
        I = r["record"]["patch_history"].astype(float) - S
        A = r.get("active")
        if A is None:
            A = np.full(S.size, np.nan)
        dn = n[lag:] - n[:-lag]
        valid = np.isfinite(F[:-lag]) & np.isfinite(F[lag:])
        values = [np.full(dn.size, r["base_seed"]), S[:-lag], F[:-lag], A[:-lag],
                  (S[lag:].astype(float) - S[:-lag]) / dn, (I[lag:] - I[:-lag]) / dn]
        parts.append(np.rec.fromarrays([v[valid] for v in values], names="seed,S,F,A,dS,dI"))
    return np.concatenate(parts).view(np.recarray)


def band(x, lo, hi):
    return (x.S >= lo) & (x.S < hi)


def design(F, A=None):
    """One smooth dependence on F per band. Activity adds a jump and a slope."""
    F = np.asarray(F)
    columns = [np.ones_like(F), F - 10]
    if A is not None:
        columns.extend([A > 0, A / 100])
    return np.column_stack(columns)


def responses(x):
    return np.column_stack((x.dS, x.dI))


def fit(x, active=False):
    """Least squares in each S band. Store the sampled range for interpretation."""
    rows = []
    if active:
        x = x[np.isfinite(x.A)]
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        z = x[band(x, lo, hi)]
        seeds = len(np.unique(z.seed))
        if len(z) < MIN_ROWS or seeds < MIN_SEEDS:
            continue
        X = design(z.F, z.A if active else None)
        coef, _, rank, _ = np.linalg.lstsq(X, responses(z), rcond=None)
        if rank != X.shape[1]:
            continue
        rows.append(dict(lo=int(lo), hi=hi, n=len(z), seeds=seeds,
                         f05=np.quantile(z.F, .05), f95=np.quantile(z.F, .95),
                         a95=np.nanquantile(z.A, .95) if active else np.nan, coef=coef))
    return rows


def predict(rows, S, F, A=None):
    """Mean (ΔS, ΔI) per expected arrival. Unsupported bands stay blank.

    For scoring, evaluate all F and A within supported S bands, including tails.
    Use f05 and f95 for the range drawn in the manual.
    """
    S, F = np.broadcast_arrays(S, F)
    if A is not None:
        S, F, A = np.broadcast_arrays(S, F, A)
    out = np.full(S.shape + (2,), np.nan)
    for row in rows:
        mask = (S >= row["lo"]) & (S < row["hi"]) & (F >= 1)
        if A is not None:
            mask &= np.isfinite(A) & (A >= 0)
        if mask.any():
            out[mask] = design(F[mask], None if A is None else A[mask]) @ row["coef"]
    return out


# The two rates share a basis. For species, the F slope scales with S.
# For extra patches, the activity slope is constant across S.
TERMS = ("base", "z", "z2", "f", "z_f", "any_active", "a", "z_a")
TABLE = Path(__file__).with_name("measure_fits.csv")
DEC17 = TABLE.with_name("measure_fits_20261217.csv")


def smooth_design(S, F, A):
    z, f, a = S / 100, F - 10, A / 100
    return np.stack((np.ones_like(z), z, z*z, f, z*f, A > 0, a, z*a), axis=-1)


def smooth_fit(x):
    """Fit the compact response functions on all intervals with measured activity."""
    x = x[np.isfinite(x.A)]
    X = smooth_design(x.S, x.F, x.A)
    coef = np.zeros((len(TERMS), 2))
    for k, omit in enumerate(("f", "z_a")):
        keep = np.array(TERMS) != omit
        values, _, rank, _ = np.linalg.lstsq(X[:, keep], responses(x)[:, k], rcond=None)
        if rank < keep.sum():
            raise ValueError("Too little variation to identify the smooth rates")
        coef[keep, k] = values
    return coef


def smooth_rates(coef, S, I, A):
    """Return mean (ΔS, ΔI) per expected arrival at a measured state.

    Input I counts extra patches. Use within the sampled range only. These
    local fits do not enforce population bounds or predict the next A.
    """
    S, I, A = np.broadcast_arrays(np.asarray(S, float), np.asarray(I, float), np.asarray(A, float))
    valid = (S >= 1) & (I >= 0) & (A >= 0) & np.isfinite(S + I + A)
    F = 1 + np.divide(I, S, where=valid, out=np.zeros_like(S))
    return np.where(valid[..., None], smooth_design(S, F, A) @ coef, np.nan)


def export_fits(path, fits):
    """Save just the compact fits, one pair of rows per experimental setting."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["p", "gamma", "rate", *TERMS])
        for (p, gamma), models in sorted(fits.items()):
            for name, column in zip(("S", "I"), models["smooth"].T):
                writer.writerow([p, gamma, name, *(f"{v:.12g}" for v in column)])


def coefficients(p=.30, gamma=.03, path=TABLE):
    """Read the calibrated coefficients without the server archive."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = {r["rate"]: [float(r[t]) for t in TERMS] for r in csv.DictReader(handle)
                if (float(r["p"]), float(r["gamma"])) == (p, gamma)}
    if set(rows) != {"S", "I"}:
        raise ValueError(f"No calibration for p={p}, gamma={gamma}")
    return np.column_stack((rows["S"], rows["I"]))


def independent_predictions(x, fits):
    """Apply the primary fits to a second set of trajectories without refitting."""
    return {"S, F": predict(fits["SF"], x.S, x.F),
            "S, F, A": predict(fits["SFA"], x.S, x.F, x.A),
            "smooth": smooth_rates(fits["smooth"], x.S, x.S*(x.F-1), x.A)}


def cross_validate(x):
    """Predict every seed from the others. All models see the same training rows."""
    estimates = {name: np.full((len(x), 2), np.nan) for name in ("F", "S, F", "S, F, A", "smooth")}
    for seed in np.unique(x.seed):
        test = (x.seed == seed) & np.isfinite(x.A)
        train = x[(x.seed != seed) & np.isfinite(x.A)]
        if len(np.unique(train.seed)) < MIN_SEEDS or not test.any():
            continue
        z = x[test]
        coef = np.linalg.lstsq(design(train.F), responses(train), rcond=None)[0]
        estimates["F"][test] = design(z.F) @ coef
        for key, active in [("S, F", False), ("S, F, A", True)]:
            estimates[key][test] = predict(fit(train, active), z.S, z.F, z.A if active else None)
        estimates["smooth"][test] = smooth_rates(smooth_fit(train), z.S, z.S*(z.F-1), z.A)
    return estimates


def skill(x, estimates):
    """Percentage reduction of squared error relative to predicting zero change."""
    use = np.logical_and.reduce([np.isfinite(v).all(axis=1) for v in estimates.values()])
    y = responses(x)[use]
    if not len(y):
        raise ValueError("No common test intervals")
    return use, {k: 100 * (1 - np.sum((v[use] - y)**2, axis=0) / np.sum(y*y, axis=0))
                 for k, v in estimates.items()}


def patch_mix(lattice):
    """Distribution of patches per species, plus the weights seen by a random arrival."""
    from analysis.switch_features import patch_labels

    occupied = lattice > 0
    _, species, sites = np.unique(lattice[occupied], return_inverse=True, return_counts=True)
    labels = patch_labels(lattice)[occupied]
    # Each patch has a unique root site, even when it wraps around an edge.
    _, first = np.unique(labels, return_index=True)
    counts = np.bincount(species[first], minlength=len(sites))
    return counts, sites / sites.sum()


def snapshot_mix(runs, samples=20):
    """Last regularly spaced million-step checkpoints, avoiding switch-triggered samples."""
    for r in runs:
        record = r["record"]
        folder = Path(record["analysis_path"]).parent
        last = record["timestep"] // 1_000_000
        for million in range(max(1, last - samples + 1), last + 1):
            t = million * 1_000_000
            path = folder / f"checkpoint_{t:012d}.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                counts, weights = patch_mix(z["lattice"])
                i = t // record["track_every"]
                if (int(z["timestep"]) != t or record["tracked_timesteps"][i] != t
                        or len(counts) != record["diversity_history"][i]
                        or counts.sum() != record["patch_history"][i]):
                    raise ValueError(f"Snapshot disagrees with time series at {path}")
                yield r["base_seed"], t, counts, weights

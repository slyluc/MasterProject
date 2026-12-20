"""Aggregate completed replay tasks by starting state and original independent seed.

python -m analysis.relay_model PATH_TO_REPLAY
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analysis import relay_events as E


S_BINS = np.array([1, 5, 11, 20, 40, 60, 80, 110, 140])
F_BINS = np.array([1, 2, 4, 6, 8, 10, 12, 16, 20, 30, 50])
KEYS = ["p", "gamma", "arm", "S_min", "F_min"]
COUNTS = ["episodes", "arrivals", "sweeps", "opportunities", "reached", "cleared", "extinctions",
          "breaks", "pieces", "erased", "exposed", "third", "children", "root_children",
          "contested", "dS", "dI", "sum_S", "sum_F", "positive_dS", "new_ground", "joined"]


def bin_start(edges, values):
    return edges[np.searchsorted(edges, values, side="right")-1]


def totals(ep, sw):
    """One row per closed episode. A batch has several roots in one shared cascade."""
    if ep["sweeps"].sum() != len(sw):
        raise ValueError("Missing or repeated sweep records")
    if not len(ep):
        return np.empty((0, len(COUNTS)))
    starts = np.cumsum(ep["sweeps"]) - ep["sweeps"]
    root = sw[:, E.PARENT] < 0
    increments = np.column_stack((
        sw[:, E.PATCHES], sw[:, E.REACHED], sw[:, E.CLEARED], sw[:, E.EXTINCT],
        sw[:, E.PIECES] > 0, sw[:, E.PIECES], sw[:, E.ERASED], sw[:, E.EXPOSED],
        sw[:, E.THIRD], sw[:, E.CHILDREN], sw[:, E.CHILDREN]*root, sw[:, E.CONTESTED]))
    sums = np.add.reduceat(increments, starts, axis=0)
    return np.column_stack((np.ones(len(ep)), ep["arrivals"], ep["sweeps"], sums,
                            ep["dS"], ep["dI"], ep["S"], ep["P"]/ep["S"], ep["dS"] > 0,
                            ep["new_ground"], ep["joined"]))


def rates(v, gamma):
    """Ratios of pooled counts. b is undefined when no sweep left a split."""
    d = dict(zip(COUNTS, v))
    n, w, a = d["episodes"], d["sweeps"], d["arrivals"]
    pieces = d["pieces"]
    # One erased patch per extinct species is already charged to species loss.
    erosion = d["erased"] - d["extinctions"]
    transfer = d["new_ground"] - d["joined"]
    if (w-a != d["children"] or a-d["extinctions"] != d["dS"] or erosion < 0
            or d["dI"] != pieces-erosion+transfer):
        raise ValueError("Inconsistent episode accounting")
    return dict(S=d["sum_S"]/n, F=d["sum_F"]/n,
                q=d["reached"]/d["opportunities"], q_clear=d["cleared"]/d["opportunities"],
                q_other=(d["reached"]-w)/(d["opportunities"]-w) if d["opportunities"]>w else np.nan,
                r=d["extinctions"]/w, s=d["breaks"]/w,
                b=pieces/d["breaks"] if d["breaks"] else np.nan,
                j=d["exposed"]/w, j_third=d["third"]/w, m=d["children"]/w,
                m_root=d["root_children"]/a,
                m_relay=(d["children"]-d["root_children"])/(w-a) if w>a else np.nan,
                cascade=w/a, gain=pieces/w, erosion=erosion/w,
                growth=d["new_ground"]/w, merges=d["joined"]/w, positive=d["positive_dS"]/n,
                observed_S=d["dS"]/a, observed_I=d["dI"]/a,
                model_S=1-d["extinctions"]/a, model_I=(pieces-erosion+transfer)/a,
                gamma_j_I=(pieces-gamma*d["exposed"])/a)


def predict(row, *, use_gamma_j=False):
    """Expected drift per newcomer in this bin. Evaluate against separate parents."""
    if not 0 <= row["m"] < 1:
        raise ValueError("No finite observed cascade")
    C = 1/(1-row["m"])
    gain = row["s"]*row["b"] if row["s"] else 0.
    net = gain - row["gamma"]*row["j"] if use_gamma_j else (
        gain - row["erosion"] + row["growth"] - row["merges"])
    return np.array([1-C*row["r"], C*net])


def lookup(curves, S, F, *, p=.30, gamma=.03, arm="single", minimum=30, parents=3):
    """Return one supported state-bin calibration. Never borrow another protocol."""
    if S < 1 or F < 1 or not np.isfinite(S+F):
        raise ValueError("S and F must both be finite and at least one")
    key = (p, gamma, arm, int(bin_start(S_BINS, S)), int(bin_start(F_BINS, F)))
    for row in curves:
        if tuple(row[k] for k in KEYS) == key and row["episodes"] >= minimum and row["parents"] >= parents:
            return row
    raise ValueError(f"No supported calibration for {key}")


def original(S, F, p, gamma):
    """The manual's original uncalibrated instantaneous rates within its domain."""
    if S >= 3.3/gamma or F > 10:
        return np.nan, np.nan
    C = 1/(1-gamma*S/3.3)
    q = .97*(1-p/.41)*(1-(F-1)/19)
    s = 1/(1+np.exp(-5*(F-4*(1-p/.41))))
    return 1-C*q**F, C*(1.1*s-gamma*7*(F-1))


def extra_tasks(directory, plan):
    """Map new replica-major IDs to the original starts without reusing IDs."""
    starts = len(plan["starts"])
    for path in sorted((Path(directory) / "extra").glob("*.npz")):
        task = int(path.stem)
        if task < starts*plan["replicas"] or path.name != f"{task:07d}.npz":
            raise ValueError(f"Unexpected extension task at {path}")
        replica, start = divmod(task, starts)
        yield task, path, start, replica


def task_files(directory, plan, partial):
    expected = len(plan["starts"])*plan["replicas"]
    for i in range(expected):
        path = directory/"results"/f"{i:07d}.npz"
        if not path.exists():
            if partial:
                continue
            raise ValueError(f"Missing task {i}. Finish all nodes or specify --partial.")
        start, replica = divmod(i, plan["replicas"])
        yield i, path, start, replica
    yield from extra_tasks(directory, plan)


def collect(directory, partial=False):
    """Stream per-task sufficient statistics. Replicas of a parent never become new seeds."""
    directory = Path(directory)
    raw = (directory/"plan.json").read_bytes()
    plan = json.loads(raw)
    digest = sha256(raw).hexdigest()
    groups = defaultdict(lambda: defaultdict(lambda: np.zeros(len(COUNTS))))
    prey = defaultdict(lambda: np.zeros(7))
    audits, pairs, censored = [], [], []
    for i, path, start, replica in task_files(directory, plan, partial):
        source = plan["starts"][start]
        p, gamma, seed = source["p"], source["gamma"], source["seed"]
        with np.load(path, allow_pickle=False) as data:
            if str(data["plan"]) != digest or int(data["task"]) != i:
                raise ValueError(f"Unexpected result at {path}")
            ep, sw, cuts = data["episodes"], data["sweeps"], data["censored"]
            archive = json.loads(str(data["archive"]))
            if replica >= plan["replicas"] and (
                    int(data["start"]) != start or int(data["replica"]) != replica or archive
                    or np.isin(ep["arm"], ["archive", "overlap"]).any()):
                raise ValueError(f"Unexpected extension metadata or repeated archive at {path}")
        meta = dict(task=i, seed=seed, t=source["t"], replica=replica, p=p, gamma=gamma)
        audits.append(dict(**meta, episodes=len(ep), sweeps=len(sw), censored=len(cuts),
                           replayed=int(bool(archive)), **archive))
        for arm, step, S, P in cuts:
            censored.append(dict(**meta, arm=arm, step=step, S=S, P=P))
        vectors = totals(ep, sw)
        by_arm = {}
        for arm, s0, f0, v in zip(ep["arm"], bin_start(S_BINS, ep["S"]),
                                  bin_start(F_BINS, ep["P"]/ep["S"]), vectors):
            groups[p, gamma, str(arm), int(s0), int(f0)][seed] += v
        for arm in ("control", "batch", "founder_one", "founder_batch"):
            by_arm[arm] = {r["step"]: r for r in ep[ep["arm"] == arm]}
        for single, batch in [("control", "batch"), ("founder_one", "founder_batch")]:
            for step in sorted(by_arm[single].keys() & by_arm[batch].keys()):
                c, b = by_arm[single][step], by_arm[batch][step]
                pairs.append(dict(**meta, arm=batch, step=step, S=c["S"], F=c["P"]/c["S"],
                                  arrivals=b["arrivals"], one_S=c["dS"], many_S=b["dS"],
                                  one_I=c["dI"], many_I=b["dI"]))
        # Test q^k against the actual prey count k, separating first and later sweeps.
        for arm, row in zip(np.repeat(ep["arm"], ep["sweeps"]), sw):
            k = int(row[E.PATCHES])
            key = p, gamma, str(arm), "root" if row[E.PARENT] < 0 else "relay", k, seed
            prey[key] += (1, row[E.REACHED], row[E.CLEARED], row[E.EXTINCT],
                          row[E.PIECES] > 0, row[E.PIECES], row[E.CHILDREN])
    if not audits:
        raise ValueError("No completed tasks")
    return groups, audits, pairs, censored, prey


def summarize(groups):
    by_seed, curves = [], []
    for key, seeds in sorted(groups.items()):
        meta = dict(zip(KEYS, key))
        total = sum(seeds.values())
        row = dict(**meta, parents=len(seeds), **dict(zip(COUNTS, total)), **rates(total, key[1]))
        for seed, v in seeds.items():
            by_seed.append(dict(**meta, seed=seed, **dict(zip(COUNTS, v)), **rates(v, key[1])))
        # Sensitivity to leaving one original trajectory out, including every descendant.
        loo = [rates(total-v, key[1]) for v in seeds.values()] if len(seeds) > 1 else []
        for field in ("q", "r", "s", "b", "j", "m"):
            values = [x[field] for x in loo if np.isfinite(x[field])]
            row[field+"_lo"] = min(values, default=np.nan)
            row[field+"_hi"] = max(values, default=np.nan)
        curves.append(row)
    return by_seed, curves


def validation(groups, minimum=30):
    """Leave a whole parent out. Compare predictions with that parent's mean changes."""
    for key, seeds in sorted(groups.items()):
        if len(seeds) < 3:
            continue
        total = sum(seeds.values())
        for seed, test in seeds.items():
            train = total-test
            if train[0] < minimum:
                continue
            row = dict(gamma=key[1], **rates(train, key[1]))
            observed = rates(test, key[1])
            ds, di = predict(row)
            old_s, old_i = original(observed["S"], observed["F"], key[0], key[1])
            yield dict(zip(KEYS, key), seed=seed, test_arrivals=int(test[1]),
                       observed_S=observed["observed_S"], observed_I=observed["observed_I"],
                       model_S=ds, model_I=di, gamma_j_I=predict(row, use_gamma_j=True)[1],
                       old_at_mean_S=old_s, old_at_mean_I=old_i)


def errors(records):
    """Mean absolute error in held-out parent-bin means, weighted by test introductions."""
    sets = defaultdict(list)
    for r in records:
        sets[r["p"], r["gamma"], r["arm"]].append(r)
    for (p, gamma, arm), rows in sorted(sets.items()):
        for restricted in (False, True):
            use = [r for r in rows if not restricted or np.isfinite(r["old_at_mean_S"])]
            if not use:
                continue
            weights = [r["test_arrivals"] for r in use]
            row = dict(p=p, gamma=gamma, arm=arm, scope="old_at_mean" if restricted else "all",
                       arrivals=sum(weights), parents=len({r["seed"] for r in use}), bins=len(use))
            for name in ("model_S", "model_I", "gamma_j_I", "old_at_mean_S", "old_at_mean_I"):
                row[name] = np.average([abs(r[name]-r["observed_"+name[-1]]) for r in use],
                                       weights=weights) if restricted or not name.startswith("old") else np.nan
            yield row


def prey_table(prey):
    for (p, g, arm, role, k, seed), v in sorted(prey.items()):
        n, hits, clear, deaths, breaks, pieces, children = v
        q = hits / (k*n)
        yield dict(p=p, gamma=g, arm=arm, role=role, k=k, seed=seed, sweeps=n, q=q,
                   q_clear=clear/(k*n), q_power=q**k, r=deaths/n, s=breaks/n,
                   b=pieces/breaks if breaks else np.nan, m=children/n)


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def plot(rows, p=.30, gamma=.03, arm="single", minimum=30, parents=3):
    """Show comparable bins only. Points are pooled rates, spans omit one parent."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5), layout="constrained")
    selection = [r for r in rows if r["p"] == p and r["gamma"] == gamma and r["arm"] == arm
                 and r["episodes"] >= minimum and r["parents"] >= parents]
    if not selection:
        plt.close(fig)
        return None
    names = ("Patches reached", "Prey extinction", "Persistent split",
             "Pieces added per split", "Other patches exposed", "Child sweeps")
    for ax, field, title in zip(axes.flat, "qrsbjm", names):
        for i, lo in enumerate(S_BINS):
            hi = S_BINS[i+1] if i+1<len(S_BINS) else np.inf
            series = sorted((r for r in selection if r["S_min"] == lo), key=lambda r:r["F"])
            if not series:
                continue
            x = [r["F"] for r in series]
            color = ["#8064ad", "#a48732", "#5a9bbe", "#098078", "#75509d",
                     "#2861a6", "#c25536", "#a84676", "#506e38"][i]
            label = f"{lo}–{hi-1:g}" if np.isfinite(hi) else f"≥{lo}"
            y = [r[field] if field != "b" or r["breaks"] >= 5 else np.nan for r in series]
            ax.plot(x, y, "o", color=color, ms=4, label=label)
            for t in range(1, len(series)):
                a, b = [np.searchsorted(F_BINS, r["F_min"]) for r in series[t-1:t+1]]
                if b-a == 1:
                    ax.plot(x[t-1:t+1], y[t-1:t+1], color=color, lw=1.2)
            for u, v, r in zip(x, y, series):
                if np.isfinite(v):
                    ax.vlines(u, r[field+"_lo"], r[field+"_hi"], color=color, alpha=.3, lw=3)
        ax.set(title=f"{field}   {title}", xlabel="Starting patches per species F")
        ax.grid(alpha=.22)
        if field in "qrsm":
            ax.set_ylim(-.03, 1.03)
    fig.suptitle(f"{arm}   ·   p = {p:g}, γ = {gamma:g}   ·   starting S by colour", fontsize=13)
    axes[0, 0].legend(fontsize=8, ncol=2, frameon=False)
    return fig


def report(directory, partial=False, minimum=30):
    import matplotlib.pyplot as plt
    groups, audits, pairs, censored, prey = collect(directory, partial)
    by_seed, curves = summarize(groups)
    folder = Path(directory)/("preview" if partial else "report")
    folder.mkdir(exist_ok=True)
    tests = list(validation(groups, minimum))
    for name, rows in [("curves", curves), ("seeds", by_seed), ("audit", audits),
                       ("censored", censored), ("paired", pairs), ("prey", prey_table(prey)),
                       ("validation", tests), ("errors", errors(tests))]:
        write_csv(folder/f"{name}.csv", rows)
    for p, g, arm in sorted({k[:3] for k in groups}):
        fig = plot(curves, p, g, arm, minimum)
        if fig is not None:
            fig.savefig(folder/f"{arm}_p{p:g}_g{g:g}.png", dpi=150)
            plt.close(fig)
    print(f"{len(audits)} tasks · {sum(r['episodes'] for r in audits):,} episodes · "
          f"{len(pairs):,} matched pairs · {len(censored)} capped relaxations · {folder}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--minimum", type=int, default=30)
    args = cli.parse_args()
    report(args.directory, args.partial, args.minimum)

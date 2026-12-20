"""Audit one offline December download and report grid, drift and replay separately."""
import argparse
from base64 import b64encode
from collections import Counter, defaultdict
import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis import campaign_runs as C, measure_model as M, model_data as data, relay_model as R
from analysis import results as results_data
from tools.check_cycle_rejection import shortest_cycle
from tools.meeting_results import CAMPAIGNS
from tools.run_campaign import GRID_GAMMA, GRID_P


REFERENCE = (.3, .03)
FIX = datetime.fromisoformat("2026-12-10T15:37:33+01:00").timestamp()
BLUE, TEAL, ORANGE = "#244f80", "#00786c", "#b74721"


def audit_run(base, job, info, state, campaign):
    if state == "failed":
        raise ValueError("runs marked as failed by the scheduler")
    if info.get("changed"):
        raise ValueError("history changed during download")
    if info.get("predates_batch"):
        raise ValueError("snapshot predates batch")
    suspect = job["group"] == "grid_s2" or campaign.endswith("_part2")
    if suspect and info.get("batch_time", 0) <= FIX:
        raise ValueError("no evidence of restart after cycle fix")
    batch = json.loads((base / "batch_plan.json").read_bytes())
    if batch["base_seed"] != job["base_seed"] or len(batch["jobs"]) != 1:
        raise ValueError("wrong batch seed or job count")
    files = list(base.glob("job_*/analysis.npz"))
    if len(files) != 1 or files[0].parent.name != "job_00000_seed_" + str(batch["jobs"][0]["seed"]):
        raise ValueError("missing, duplicate or wrong seed history")
    run = data.read_record(job, files[0], campaign, done=state == "done")
    if run is None or run["record"]["diversity_history"][0] != 1:
        raise ValueError("no intervals or unexpected initial diversity")
    if run["alpha"] != .0125 or run["record"]["track_every"] != 10_000:
        raise ValueError("unexpected time scale")
    directory = files[0].parent
    networks = sorted(directory.glob("checkpoint_*.*"))
    if not networks or len(networks) != info["networks"]:
        raise ValueError("missing interaction networks")
    short = 0
    for path in networks:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                matrix = z["Gamma"]
                if int(z["timestep"]) != int(path.stem[11:]):
                    raise ValueError("snapshot timestamp mismatch")
        else:
            matrix = np.load(path, allow_pickle=False)
        if shortest_cycle(matrix) is not None:
            short += 1
            if run["rule"] == 6:
                raise ValueError(f"forbidden short cycle at {path.name}")
    # The simulation writes the checkpoint before counting patches and publishing
    # analysis.npz. A stopped job can have one newer, uncounted lattice.
    rec = run["record"]
    ahead = int(networks[-1].stem[11:]) - rec["timestep"]
    if ahead:
        if ahead != rec["track_every"] or state == "done":
            raise ValueError("latest snapshot and history end at different times")
        with np.load(networks[-1], allow_pickle=False) as latest:
            if any(not np.array_equal(latest[key][:-1], rec[key])
                   for key in ("tracked_timesteps", "diversity_history", "patch_history")):
                raise ValueError("checkpoint and recorded prefix disagree")
    run["newer_lattice"] = bool(ahead)
    return run, short


def audit(root, manifest):
    records, checks, seeds = [], [], set()
    for name in CAMPAIGNS:
        folder = root / name
        if not (folder / "campaign_plan.json").exists():
            continue
        jobs, updated = C.campaign(folder)
        print(f"Checking {name} ({len(jobs)} planned)", flush=True)
        for job in jobs.values():
            key = name.removesuffix("_part2") + "/" + job["id"]
            info = manifest["runs"][key]
            row = dict(campaign=name, job=job["id"], seed=job["base_seed"], status=job["state"],
                       status_date=updated, networks=info["networks"], accepted=False,
                       reason="", end_M=None, short_cycles=None)
            checks.append(row)
            if info["campaign"] != name or job["base_seed"] in seeds:
                raise ValueError(f"Overlapping plans at {key}")
            seeds.add(job["base_seed"])
            try:
                run, n = audit_run(root / key, job, info, job["state"], name)
            except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile) as exc:
                row.update(reason=str(exc))
                continue
            row.update(accepted=True, end_M=run["record"]["timestep"]/1e6, short_cycles=n,
                       newer_lattice=run["newer_lattice"])
            records.append(run)
        print(Counter(r["reason"] or "accepted" for r in checks if r["campaign"] == name), flush=True)
    return records, checks


def table(head, rows):
    def cells(tag, row):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in row) + "</tr>"
    return ("<div class='scroll'><table><thead>" + cells("th", head) + "</thead><tbody>"
            + "".join(cells("td", row) for row in rows) + "</tbody></table></div>")


def inventory(checks):
    rows = []
    for name in CAMPAIGNS:
        group = [r for r in checks if r["campaign"] == name]
        ends = [r["end_M"] for r in group if r["accepted"]]
        span = f"{min(ends):.1f}–{max(ends):.1f}" if ends else "—"
        rows.append((name, len(group) if group else "absent", len(ends),
                     sum(r["status"] == "failed" for r in group), span,
                     sum(r["networks"] for r in group if r["accepted"])))
    reasons = Counter(r["reason"] for r in checks if not r["accepted"])
    newer = sum(r.get("newer_lattice", False) for r in checks)
    omitted = ", ".join(f"{n} {escape(reason)}" for reason, n in reasons.items())
    return ("<h2>Which histories passed the checks?</h2>"
            + table(["Plan", "Planned", "Used", "Failed", "End in M steps", "Networks"], rows)
            + (f"<p>We excluded {omitted}.</p>" if omitted else "")
            + (f"<p>For {newer} runs the latest lattice is one sample ahead of the history. "
               "All overlapping counts agree. Only fully recorded intervals enter the analysis.</p>"
               if newer else "")
            + "<p>Each retained run starts at one species. The seed, time series and saved interaction "
              "networks were checked against the active plan. The second grid and split measurements "
              "also require a new batch after the 10 December cycle fix. A single saved network can "
              "reveal a forbidden cycle but cannot establish the rule at every earlier step. "
              "<a href='runs.csv'>Run audit and exclusions</a></p>")


def grid(records, out):
    rows, values = [], {}
    for run in records:
        if run["group"] not in data.GRID:
            continue
        rec = run["record"]
        for end in (45, 100):
            if rec["timestep"] < end * 1_000_000:
                continue
            mean = C.summarise(rec, 0, end * 1_000_000)["mean"]
            key = (end, run["group"], run["p"], run["gamma"], run["rule"])
            if key in values:
                raise ValueError(f"Duplicate grid cell {key}")
            values[key] = mean
            rows.append(dict(start_M=end/2, end_M=end, seed=run["group"], p=run["p"],
                             gamma=run["gamma"], cycles="all" if run["rule"] is None else "reject 2-6",
                             mean_species=mean))
    if not rows:
        return "<h2>Parameter grid</h2><p>No eligible 45M grid records.</p>"
    R.write_csv(out / "grid.csv", rows)
    def lookup(end, seed, rule):
        return np.array([[values.get((end, seed, p, g, rule), np.nan) for g in GRID_GAMMA] for p in GRID_P])
    def delta(end, seed):
        return lookup(end, seed, 6) - lookup(end, seed, None)
    all_cycles, filtered = (lookup(100, "grid_s1", rule) for rule in (None, 6))
    diff = filtered - all_cycles
    a, b = [delta(45, seed) for seed in ("grid_s1", "grid_s2")]
    common = np.isfinite(a+b)
    comparable = common & (a != 0) & (b != 0)
    vmax = max(1, max(values.values()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, arr, name in zip(axes, (all_cycles, filtered), ("All cycles", "Reject cycles of length 2–6")):
        image = ax.imshow(arr, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(name)
        ax.set_xticks(range(len(GRID_GAMMA)), [f"{g:g}" for g in GRID_GAMMA], rotation=45)
        ax.set_yticks(range(len(GRID_P)), [f"{p:g}" for p in GRID_P])
        ax.set_xlabel("Interaction probability γ")
        ax.grid(False)
    axes[0].set_ylabel("Blocked-site probability p")
    fig.colorbar(image, ax=axes, label="Mean species count")
    fig.savefig(out / "grid.png", dpi=150)
    plt.close(fig)
    content = "<h2>Where does excluding short cycles change diversity?</h2>"
    if np.isfinite(diff).any():
        content += (f"<p>In the first grid, excluding short cycles reduced mean diversity at "
                    f"<b>{(diff < 0).sum()} of {np.isfinite(diff).sum()}</b> matched settings. "
                    f"The median difference was {np.nanmedian(diff):+.1f} species over 50–100M steps.</p>"
                    "<img src='grid.png' alt='Mean species over 50 to 100 million steps in grid one'>")
        i, j = GRID_P.index(REFERENCE[0]), GRID_GAMMA.index(REFERENCE[1])
        if np.isfinite(diff[i, j]):
            content += (f"<p>At p = 0.30 and γ = 0.03 the late mean fell from {all_cycles[i,j]:.1f} "
                        f"with all cycles to {filtered[i,j]:.1f} with short cycles excluded.</p>"
                        if diff[i, j] < 0 else "")
    if common.any():
        content += (f"<p>Over 22.5–45M steps, both seeds supplied both rules at {common.sum()} settings. "
                    f"The sign of the difference agreed in {((a*b) > 0).sum()} of {comparable.sum()} "
                    f"non-tied comparisons. Median differences were {np.median(a[common]):+.1f} "
                    f"and {np.median(b[common]):+.1f} species. The split second grid counts as one seed. "
                    "Two seeds cannot establish the equilibrium phase boundary.</p>")
    return content + "<a href='grid.csv'>Matched windows and means</a>"


def groups(records):
    pools = defaultdict(list)
    for r in records:
        pools[r["p"], r["gamma"]].append(r)
    return pools


def bands(samples, label):
    rows = []
    for lo, hi in zip(M.EDGES[:-1], M.EDGES[1:]):
        z = samples[M.band(samples, lo, hi) & (samples.F >= 8) & (samples.F < 10)]
        if len(z) == 0:
            continue
        means = [z.dI[z.seed == seed].mean() for seed in np.unique(z.seed)]
        rows.append(dict(group=label, S_min=lo, S_stop=hi, S=z.S.mean(), n=len(z), parents=len(means),
                         positive=sum(m > 0 for m in means), negative=sum(m < 0 for m in means),
                         dI=z.dI.mean(), dS=z.dS.mean(), low=min(means), high=max(means),
                         q25=np.quantile(means, .25), q75=np.quantile(means, .75)))
    return rows


def matched_drift(x):
    """Standardise both S groups to the same eight narrow fragmentation bands."""
    means = []
    for lo, hi in ((10, 20), (90, 110)):
        z = x[M.band(x, lo, hi)]
        parts = [z[(z.F >= start) & (z.F < start + .25)] for start in np.arange(8, 10, .25)]
        if any(len(part) < 20 or len(np.unique(part.seed)) < 3 for part in parts):
            return None
        means.append(np.mean([part.dI.mean() for part in parts]))
    return means


def reference(primary, reserved, out):
    if not primary:
        return "<p>The reference setting has no eligible primary runs.</p>"
    s, f = np.concatenate([np.column_stack(data.coordinates(r)[1:]) for r in primary]).T
    valid = np.isfinite(f)
    above, pole = f[valid] > 10, s[valid] >= 110
    x = M.intervals(primary)
    rows = bands(x, "Primary")
    if reserved:
        rows.extend(bands(M.intervals(reserved), "Reserved"))
    R.write_csv(out / "drift.csv", rows)
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    ax = axes[0]
    visible = valid & (f <= 40)
    h = ax.hexbin(s[visible], f[visible], gridsize=50, bins="log", cmap="viridis", mincnt=1)
    ax.axhline(10, color=ORANGE, ls="--")
    ax.axvline(110, color=ORANGE, ls="--")
    ax.set(xlabel="Species S", ylabel="Patches per species F", title="Recorded states and old limits")
    fig.colorbar(h, ax=ax, label="Number of states")
    ax = axes[1]
    ax.axhline(0, color="#888", lw=.9)
    for label, colour in [("Primary", BLUE), ("Reserved", ORANGE)]:
        pts = [r for r in rows if r["group"] == label and r["parents"] >= 3 and r["n"] >= 100]
        if pts:
            pos = [r["S"] for r in pts]
            ax.vlines(pos, [r["q25"] for r in pts], [r["q75"] for r in pts], color=colour, lw=3, alpha=.5)
            ax.plot(pos, [r["dI"] for r in pts], "o-", color=colour, label=label)
    ax.set(xlabel="Species S", ylabel="ΔI per expected introduction", title="At 8 ≤ F < 10")
    ax.legend()
    fig.savefig(out / "drift.png", dpi=150)
    plt.close(fig)
    sample = []
    for row in rows:
        if row["S_min"] in (10, 30, 60, 90):
            sample.append((row["group"], f"{int(row['S_min'])}–{int(row['S_stop'])-1}",
                           f"{row['n']:,}", f"{row['dS']:+.3f}", f"{row['dI']:+.2f}",
                           f"{row['positive']}/{row['parents']}"))
    text = (f"<h2>Why does the original model miss so many states?</h2>"
            f"<p>At p = 0.30 and γ = 0.03, <b>{(above|pole).mean():.1%}</b> of {valid.sum():,} primary "
            f"states with patch counts fall outside the old range. F exceeds 10 in {above.mean():.2%}, "
            f"S reaches the pole at 110 or beyond in {pole.mean():.2%}, and {np.mean(above & pole):.2%} "
            f"meet both conditions. The F cutoff is a chosen range. The pole comes from the assumed "
            f"cascade size 1/(1 − γS/3.3). The old linear q becomes negative above F = 20, "
            f"affecting {(f[valid] > 20).mean():.2%} of recorded states.</p>"
            "<img src='drift.png' alt='Observed states and extra patch drift by species count'>"
            f"<p class='small'>The left panel shows {visible.sum()/valid.sum():.2%} of states (F ≤ 40). "
            "Vertical bars on the right span the middle half of seed means. Dots pool intervals in bands with "
            "at least 100 intervals from three seeds. Successive observations are correlated.</p>"
            "<h2>Can fragmentation alone determine whether patches accumulate?</h2>"
            "<p>Compare states with 8 ≤ F &lt; 10. I = P − S counts extra patches. Each 10,000-step interval "
            "contains 3.75 expected introductions here. Positive ΔI means the community gains extra patches.</p>"
            + table(["Runs", "Starting S", "Intervals", "ΔS", "ΔI", "Seeds with ΔI > 0"], sample))
    matched = matched_drift(x)
    if matched is not None:
        low, high = matched
        text += (f"<p>Giving equal weight to eight narrow F bands of width 0.25, the primary runs "
                 f"give <b>{low:+.2f}</b> at 10–19 species and <b>{high:+.2f}</b> at 90–109. "
                 "This checks whether differences in the mix of F values explain the result.</p>")
    sub = x[M.band(x, 60, 80) & (x.F >= 8) & (x.F < 10)]
    quiet, busy = sub[sub.A == 0], sub[(sub.A >= 100) & (sub.A < 200)]
    if len(quiet) and len(busy):
        text += (f"<p>At 60–79 species in this same F band, mean ΔI was {quiet.dI.mean():+.2f} "
                 f"with no active bonds ({len(quiet):,} intervals) and {busy.dI.mean():+.2f} with "
                 f"100–199 active bonds ({len(busy):,} intervals). Activity measures ongoing invasions. "
                 "These associations do not isolate a causal effect.</p>")
    return text + "<a href='drift.csv'>All species bands and seed ranges</a>"


def measurements(records, out):
    fit = groups([r for r in records if r["campaign"] == "measure_20261202"])
    test = groups([r for r in records if r["campaign"] == "measure_20261202_part2"])
    text = reference(fit[REFERENCE], test[REFERENCE], out)
    rows, models, summary = [], {}, []
    for setting, pool in sorted(fit.items()):
        if not pool:
            continue
        p, gamma = setting
        x = M.intervals(pool)
        controls = test[setting]
        y = M.intervals(controls) if controls else None
        row = dict(p=p, gamma=gamma, primary=len(pool), reserved=len(controls),
                   train_intervals=len(x), test_intervals=len(y) if controls else 0,
                   missing_activity=int(np.isnan(x.A).sum()))
        rows.append(row)
        if len(pool) < 3 or not np.isfinite(x.A).any():
            continue
        clean = x[np.isfinite(x.A)]
        try:
            models[setting] = {"SF": M.fit(clean), "SFA": M.fit(clean, active=True),
                               "smooth": M.smooth_fit(clean)}
            if y is None:
                continue
            use, scores = M.skill(y, M.independent_predictions(y, models[setting]))
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["issue"] = str(exc)
            continue
        row["scored"] = use.sum()
        for name, result in scores.items():
            row[name + " species"], row[name + " patches"] = result
        summary.append((f"{p:g}", f"{gamma:g}", f"{len(pool)} / {len(controls)}",
                        f"{use.sum():,}", *(f"{scores[k][1]:.1f}%" for k in ("S, F", "S, F, A")),
                        f"{scores['smooth'][0]:.1f}%", f"{scores['smooth'][1]:.1f}%"))
    R.write_csv(out / "validation.csv", rows)
    if models:
        M.export_fits(out / "measure_fits.csv", models)
    text += ("<h2>Does starting activity help on separate runs?</h2>"
             f"<p>The fit uses {sum(r['train_intervals'] for r in rows):,} intervals. "
             f"The reserved runs supply {sum(r['test_intervals'] for r in rows):,} intervals. "
            "The table gives the reduction in squared error against predicting zero change, evaluated on "
             "the same supported test intervals in each row. Higher is better. A is the starting number "
             "of active bonds. The last two columns use a smooth fit to S, F and A.</p>"
             + table(["p", "γ", "Fit / test seeds", "Scored", "I with S,F", "I with S,F,A",
                      "Smooth S", "Smooth I"], summary))
    if summary:
        better = sum(r["S, F, A patches"] > r["S, F patches"] for r in rows if "scored" in r)
        text += (f"<p>Adding activity improved extra-patch prediction at {better} of {len(summary)} "
                 "settings. Rows with one reserved seed provide a limited test. The smooth coefficients "
                 "describe one recording interval. A long-term model "
                 "also needs a rule for how activity evolves.</p>")
    text += "<a href='validation.csv'>All validation scores</a>"
    if models:
        text += " · <a href='measure_fits.csv'>New coefficients for this snapshot</a>"
    return text


def replay(root, out):
    path = root / "campaign"
    pilot = not any((path / "results").glob("[0-9]*.npz"))
    if pilot:
        path = C.CHECKPOINTS / "replay_check_20261218"
    if not (path / "plan.json").exists():
        return "<h2>Event replay</h2><p>No published event records were available.</p>"
    plan = json.loads((path / "plan.json").read_bytes())
    total = len(plan["starts"]) * plan["replicas"]
    n = sum((path / "results" / f"{i:07d}.npz").is_file() for i in range(total))
    if not n:
        return "<h2>Event replay</h2><p>No completed replay tasks.</p>"
    if pilot:
        # Keep the older pilot immutable and clearly separate from this download.
        from shutil import copyfile
        copied = out / "pilot"
        (copied / "results").mkdir(parents=True, exist_ok=True)
        copyfile(path / "plan.json", copied / "plan.json")
        for task in (path / "results").glob("[0-9]*.npz"):
            copyfile(task, copied / "results" / task.name)
        path = copied
    R.report(path, partial=n < total)
    sub = "preview" if n < total else "report"
    folder = path / sub
    rel = "pilot/" + sub if pilot else "../campaign/" + sub
    def read(name):
        with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    audits = read("audit")
    pairs = results_data.matched_pairs(folder)
    label = ("December 18 pilot only. No server replay results were in this download." if pilot else
             "Partial server replay. Tasks that finished first may be unrepresentative." if n < total
             else "Completed server replay.")
    added = len(audits) - n
    extra = f" plus {added:,} additional quasistatic tasks" if added else ""
    text = (f"<h2>What happens when two species arrive together?</h2><p><b>{label}</b> "
            f"{n:,} of {total:,} original tasks{extra} supplied {sum(int(r['episodes']) for r in audits):,} completed "
            f"episodes and {sum(int(r['sweeps']) for r in audits):,} sweeps. "
            f"{sum(int(r['censored']) for r in audits):,} capped relaxations were set aside.</p>")
    if added:
        text += (f"<p>The additional trials use fresh random draws on the same saved lattices. "
                 f"The combined comparison still has {len({r['seed'] for r in audits})} parent runs "
                 f"and {sum(int(r['replayed']) for r in audits):,} archived windows. "
                 "Trials from the same parent stay together during validation.</p>")
    results = []
    for arm, start in [("founder_batch", "Reset to one species"), ("batch", f"Evolving, S ≤ {plan['low_s']}")]:
        if (REFERENCE, arm) in pairs:
            count, one, two, parents = pairs[REFERENCE, arm]
            results.append((start, parents, f"{count:,}", f"{one:,} ({one/count:.1%})",
                            f"{two:,} ({two/count:.1%})"))
    if results:
        text += ("<p>At p = 0.30 and γ = 0.03, each matched pair starts on the same lattice. Counts show "
                 "how often S rose per burst. Two arrivals also mean twice as many newcomers.</p>"
                 + table(["Starting state", "Parent runs", "Pairs", "One arrival", "Two arrivals"], results))
    if (folder / "single_p0.3_g0.03.png").exists():
        text += (f"<h2>Which mechanisms vary with fragmentation?</h2>"
                 f"<img src='{rel}/single_p0.3_g0.03.png' alt='Six sweep measurements by fragmentation'>"
                 "<p>Each point uses at least 30 episodes and three parents. For b it also needs five "
                 "split-producing sweeps. The light spans show how the result changes when one parent is "
                 "left out. These single introductions start above the low-diversity cutoff.</p>")
    curves = [r for r in read("curves") if (float(r["p"]), float(r["gamma"])) == REFERENCE
              and r["arm"] == "single" and int(r["S_min"]) == 80 and int(r["F_min"]) in (6, 8, 10, 12)
              and int(r["parents"]) >= 3 and float(r["episodes"]) >= 30 and float(r["breaks"]) >= 5]
    if curves:
        text += ("<p>For 80–109 species, compare the same starting diversity band as fragmentation rises. "
                 "q measures coverage, r extinction, s lasting splits, b pieces per split, j neighbouring "
                 "patches exposed and m child sweeps per sweep.</p>"
                 + table(["Mean F", "Episodes", "q", "r", "s", "b", "j", "m"],
                         [(f"{float(c['F']):.2f}", f"{int(float(c['episodes'])):,}",
                           *(f"{float(c[field]):.3f}" for field in "qrsbjm")) for c in curves]))
    errors = [r for r in read("errors") if r["arm"] == "single" and r["scope"] == "all"]
    for r in errors:
        if (float(r["p"]), float(r["gamma"])) == REFERENCE and r["arm"] == "single" and r["scope"] == "all":
            text += (f"<p>Across {int(r['arrivals']):,} held-out single introductions from {r['parents']} "
                     f"parents, mean absolute error in average ΔI was <b>{float(r['gamma_j_I']):.3f}</b> "
                     f"using γj and <b>{float(r['model_I']):.3f}</b> using observed erasures, new patches and "
                     "mergers. This tests prediction on other parents after relaxation. It cannot establish "
                     "the same rates in the ongoing simulations.</p>")
    if errors:
        wins = sum(float(r["model_I"]) < float(r["gamma_j_I"]) for r in errors)
        text += (f"<p>The expanded balance gave a smaller error at {wins} of {len(errors)} settings "
                 "for completed single introductions. These are errors of parent averages within "
                 "state bands. Individual events vary more widely.</p>")
    return (text + f"<a href='{rel}/curves.csv'>Six rates and counts</a> · "
            f"<a href='{rel}/paired.csv'>Matched introductions</a> · "
            f"<a href='{rel}/errors.csv'>Held-out errors</a>")


def extension(records, baseline, out):
    """Test the archived coefficients on later intervals from the same primary seeds."""
    status = baseline / "campaign_status.json"
    if not status.exists() or json.loads(status.read_bytes()).get("updated") != "2026-12-17T08:13:20":
        return ""
    old, _, _ = M.load_export(baseline)
    old = {r["base_seed"]: r for r in old}
    later = defaultdict(list)
    rejected = []
    for r in records:
        if r["campaign"] != "measure_20261202" or r["base_seed"] not in old:
            continue
        prev = old[r["base_seed"]]
        n = len(prev["record"]["tracked_timesteps"])
        if any(not np.array_equal(prev["record"][k], r["record"][k][:n])
               for k in ("tracked_timesteps", "diversity_history", "patch_history")):
            rejected.append(r["id"])
            continue
        if n == len(r["record"]["tracked_timesteps"]):
            continue
        # Include the first new interval, whose start is the last archived state.
        short = dict(r, record=dict(r["record"]))
        for key in ("tracked_timesteps", "diversity_history", "patch_history"):
            short["record"][key] = r["record"][key][n-1:]
        if r["active"] is not None:
            short["active"] = r["active"][n-1:]
        later[r["p"], r["gamma"]].append(short)
    rows = []
    for (p, g), cohort in sorted(later.items()):
        x = M.intervals(cohort)
        y = M.smooth_rates(M.coefficients(p, g, M.DEC17), x.S, x.S*(x.F-1), x.A)
        if not np.isfinite(y).all(axis=1).any():
            continue
        mask, score = M.skill(x, {"archived": y})
        ds, di = score["archived"]
        rows.append(dict(p=p, gamma=g, runs=len(cohort), intervals=int(mask.sum()), species=ds, patches=di))
    if not rows:
        return ""
    R.write_csv(out / "later_intervals.csv", rows)
    text = ("<h2>Did the December 17 fit hold up on later observations?</h2>"
            f"<p>The archived coefficients were applied unchanged to {sum(r['intervals'] for r in rows):,} "
            f"later intervals from {sum(r['runs'] for r in rows)} primary histories. The earlier species "
            "and patch counts had to match exactly. This tests a later period on the same seeds.</p>")
    if rejected:
        text += f"<p>Earlier records differed for {escape(', '.join(rejected))}. They were left out of this check.</p>"
    for r in rows:
        if (r["p"], r["gamma"]) == REFERENCE:
            text += (f"<p>At the reference setting, squared error fell by <b>{r['species']:.1f}%</b> "
                     f"for S and <b>{r['patches']:.1f}%</b> for I relative to predicting zero change "
                     f"({r['intervals']:,} intervals).</p>")
    return text + "<a href='later_intervals.csv'>Later observations at all settings</a>"


def switching(records):
    ref = [r for r in records if r["campaign"] == "measure_20261202"
           and (r["p"], r["gamma"]) == REFERENCE]
    if not ref:
        return ""
    lines, measure = data.boundary_states(ref)
    title = "<h2>Can we estimate how long a state lasts?</h2>"
    if lines is None:
        return (title + f"<p>The check returned “{escape(measure)}”. Under the manual’s criteria, "
                "residence times remain unresolved. The drift analysis still uses the available samples.</p>")
    spells = data.spells(ref, lines, measure)
    rows = []
    for high in (False, True):
        group = spells[spells["high"] == high]
        ended = group[group["ended"]]
        rows.append(("High" if high else "Low", len(ended), len(group)-len(ended),
                     f"{np.median(group['transit']):.1f}" if len(group) else "—"))
    return (title + "<p>Use frozen boundary length with 0.2M smoothing and thresholds at 10% and 50% "
            "of the high mode. The table excludes the initial wait. The last spell in each run may "
            "still be in progress. Transit is the time to cross between thresholds in expected arrivals.</p>"
            + table(["State entered", "Completed spells", "Still open", "Median transit"], rows))


STYLE = """
body{margin:0 auto;padding:32px 5%;max-width:970px;font:17px/1.53 'Segoe UI',sans-serif;color:#21364c}
h1,h2{line-height:1.16;letter-spacing:-.025em}h1{font-size:2.3em}h2{font-size:1.45em;margin-top:1.7em}
header{border-top:5px solid #00786c;padding-top:12px}aside{background:#edf6f5;padding:12px 22px}
header,.small{font-size:.87em;color:#456273}a{color:#006d65}img{width:100%;margin:12px auto}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.88em;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px;border-bottom:1px solid #ccd7df}th{background:#f1f5f7}
th:first-child,td:first-child{text-align:left}h2,img,table{break-inside:avoid}h2{break-after:avoid}
@media print{body{font-size:11pt;padding:0}a{display:none}.scroll{overflow:visible}}
"""


def takeaway(records):
    pool = [r for r in records if r["campaign"] == "measure_20261202"
            and (r["p"], r["gamma"]) == REFERENCE]
    if not pool:
        return ""
    x = M.intervals(pool)
    sample = x[(x.F >= 8) & (x.F < 10)]
    small = sample[M.band(sample, 10, 20)]
    large = sample[M.band(sample, 90, 110)]
    if any(len(z) < 100 or len(np.unique(z.seed)) < 3 for z in (small, large)):
        return ""
    return (f"<p>At the same level of fragmentation (8 ≤ F &lt; 10), the average change in extra "
            f"patches per expected introduction was <b>{small.dI.mean():+.2f}</b> for 10–19 species "
            f"and <b>{large.dI.mean():+.2f}</b> for 90–109. This is the key comparison for the patch "
            "equation at p = 0.30 and γ = 0.03.</p>")


def build(root, baseline):
    manifest = json.loads((root / "snapshot.json").read_bytes())
    out = root / "meeting"
    out.mkdir(exist_ok=True)
    records, checks = audit(root, manifest)
    R.write_csv(out / "runs.csv", checks)
    sections = [inventory(checks), grid(records, out), extension(records, baseline, out),
                measurements(records, out), switching(records), replay(root, out)]
    html = ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>Diversity and fragmentation | December simulations</title>"
            f"<style>{STYLE}</style><body><header>SIMULATION REVIEW &nbsp; / &nbsp; "
            f"{escape(manifest['started'][:10])}</header>"
            "<h1>What controls diversity and fragmentation?</h1>"
            + takeaway(records)
            + "<aside><b>How to read the evidence</b><br>The grid compares interaction rules. The long "
            "simulations measure net change while invasions continue. The replay separates individual "
            "events after the system has time to settle. S counts species and P counts spatial patches. "
            "F = P/S measures fragmentation. I = P − S counts extra patches.</aside>"
            + "".join(sections)
            + "<h2>What should change in the model?</h2>"
              "<p>Use an activity-dependent drift for S and I at the simulation’s recording interval. "
              "At fixed F the old patch equation can only rescale the same balance below the pole. "
              "A sign reversal requires the balance of creation and loss itself to change with S or "
              "with a state variable such as activity.</p>"
              "<p>For the quasistatic model, use measured extinction r and the observed cascade size "
              "C = 1/(1 − m). The revised rates are ΔS = 1 − Cr and ΔI = C(bs − e + u − v). "
              "Here e counts additional erased patches per sweep, u new patches and v mergers. "
              "Keep single and double introductions separate. Long-term stability still requires "
              "a test of whole trajectories.</p></body></html>")
    page = out / "index.html"
    page.write_text(html, encoding="utf-8")
    # The portable copy contains the figures and no links to files on this PC.
    def embed(match):
        blob = (out / match[1]).read_bytes()
        return "src='data:image/png;base64," + b64encode(blob).decode("ascii") + "'"
    portable = re.sub(r"<a href='[^']+'>[^<]+</a>( · )?", "", html)
    portable = re.sub(r"src='([^']+\.png)'", embed, portable)
    (root / "Meeting_review.html").write_text(portable, encoding="utf-8")
    print("Meeting report:", page)
    return page


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--baseline", type=Path, default=results_data.baseline_dir())
    args = cli.parse_args()
    build(args.root.resolve(), args.baseline)

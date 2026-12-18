"""Stage the measure snapshots once, then run one disjoint shard per node.

See REPLAY.md. Only a frozen offline download may be passed to prepare.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

# Each worker owns a single CPU. Set these before importing scientific packages.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import sim_modules as MS
from analysis import relay_events as E
from tools.check_cycle_rejection import shortest_cycle


def signature():
    return sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in (
        Path(__file__), ROOT / "sim_modules.py", ROOT / "analysis/relay_events.py",
        ROOT / "analysis/switch_features.py"))).hexdigest()


def read_plan(out):
    return json.loads((out / "plan.json").read_bytes())


def prepare(opt):
    source, out = opt.source.resolve(), opt.out.resolve()
    if source == out or source in out.parents:
        raise ValueError("Keep the replay workspace outside the source campaign")
    plan = json.loads((source / "campaign_plan.json").read_bytes())
    if ("split_from" in plan or len(plan["runs"]) > 40 or plan["seed_root"] != 6775
            or any("folder" in r for r in plan["runs"])):
        raise ValueError("Use the primary, post-split December measure plan")
    settings = {k: getattr(opt, k) for k in ("seed", "bursts", "replicas", "low_s", "batch",
                                             "cap", "replay_cap", "nodes", "mode", "founders")}
    if opt.founders < 0:
        raise ValueError("--founders must be nonnegative")
    settings.update(version=1, code=signature(), campaign=source.name, starts=[])
    if opt.batch < 2:
        raise ValueError("Low-S batches must introduce at least two species")
    if opt.mode == "archive":
        settings["replicas"] = 1
    if not opt.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "plan.json").exists():
            raise FileExistsError("Plan already staged. Use run to resume or choose a new output folder.")
        (out / "starts").mkdir(exist_ok=True)
        (out / "results").mkdir(exist_ok=True)
    seen = set()
    for r in plan["runs"]:
        if opt.group and opt.group != r["group"]:
            continue
        if (r["group"] not in {"reference", "p_ladder", "gamma_ladder"} or r["mode"] != "fresh"
                or r["base_seed"] in seen):
            raise ValueError(f"Unexpected job or repeated seed {r['id']}")
        seen.add(r["base_seed"])
        jobs = list((source / r["id"]).glob("job_*/analysis.npz"))
        if len(jobs) != 1:
            raise ValueError(f"Expected one history for {r['id']}")
        job = jobs[0].parent
        history = MS.load_analysis(job)
        times = history["tracked_timesteps"]
        if (not np.array_equal(times, np.arange(len(times))*10_000)
                or history["diversity_history"][0] != 1
                or json.loads((job.parent / "batch_plan.json").read_bytes())["base_seed"] != r["base_seed"]):
            raise ValueError(f"Inconsistent series or seed at {job}")
        last = (int(times[-1])-10_000) // 1_000_000
        for million in range(last-opt.starts+1, last+1):
            t = million * 1_000_000
            src = job / f"checkpoint_{t:012d}.npz"
            if million <= 0 or not src.is_file():
                raise FileNotFoundError(f"Need consecutive whole-million starts. Reduce --starts. Missing {src}")
            i = t // 10_000
            k = len(settings["starts"])
            rec = dict(job=r["id"], seed=r["base_seed"], t=t, gamma=r["config"]["gamma"],
                       p=r["config"]["p"], S=int(history["diversity_history"][i]),
                       P=int(history["patch_history"][i]), next_S=int(history["diversity_history"][i+1]),
                       next_P=int(history["patch_history"][i+1]))
            if not opt.dry_run:
                data = src.read_bytes()
                dest = out / "starts" / f"{k:05d}.npz"
                dest.write_bytes(data)
                rec["sha256"] = sha256(data).hexdigest()
                state = MS.load_checkpoint(dest)
                if (state["timestep"] != t or state["gamma"] != rec["gamma"] or state["p"] != rec["p"]
                        or state["alpha"] != .0125 or state["max_forbidden_cycle_length"] != 6
                        or state["lattice"].shape != (200, 200) or not state["largest_cluster_only"]
                        or state["populate_first_100"] or shortest_cycle(state["Gamma"]) is not None
                        or state["diversity"] != rec["S"] or MS.count_patches(state["lattice"]) != rec["P"]):
                    raise ValueError(f"Invalid source snapshot {src}")
            settings["starts"].append(rec)
    if not seen:
        raise ValueError("No matching measure jobs")
    if not opt.dry_run:
        payload = json.dumps(settings, indent=2)
        (out / "plan.tmp").write_text(payload, encoding="utf-8")
        os.replace(out / "plan.tmp", out / "plan.json")
    print(f"{len(seen)} parent seeds, {len(settings['starts'])} starts, "
          f"{len(settings['starts'])*settings['replicas']} independent tasks on {opt.nodes} nodes")


def record(episodes, sweeps, arm, step, grid, trace):
    table, after, new_ground, joined = E.score(grid, trace)
    s = int(grid.max())
    p = MS.count_patches(grid)
    arrivals = int(np.sum(trace[:, 1] < 0))
    ds = arrivals - int(table[:, E.EXTINCT].sum())
    di = MS.count_patches(after) - p - ds
    predicted = (table[:, E.PIECES].sum() - table[:, E.ERASED].sum()
                 + table[:, E.EXTINCT].sum() + new_ground - joined)
    if di != predicted:
        raise RuntimeError(f"Patch accounting failed: {di} vs {predicted}")
    episodes.append((arm, step, s, p, arrivals, len(trace), ds, di,
                     int(trace[0, 0]), int(trace[-1, 0]), len(table), new_ground, joined))
    sweeps.append(table)


def simulate(state, rec, plan, replica):
    """One deterministic work unit. Controls never replace the continuing state."""
    episodes, sweeps, censored = [], [], []
    replay = {}
    if plan["mode"] != "quasi" and replica == 0:
        log = np.empty((plan["replay_cap"]+1, 3), dtype=np.int64)
        end, complete, replay = E.archive_replay(state, 10_000, log)
        if (end["diversity"], MS.count_patches(end["lattice"])) != (rec["next_S"], rec["next_P"]):
            raise RuntimeError(f"Archived endpoint mismatch for {rec['job']} at {rec['t']}")
        for i, (before, events) in enumerate(complete):
            record(episodes, sweeps, "overlap" if np.sum(events[:, 1]<0)>1 else "archive", i, before, events)
        del complete, log
    if plan["mode"] != "archive":
        seed = [plan["seed"], rec["seed"], rec["t"], replica]
        cap, batch = plan["cap"], plan["batch"]
        limit = state["max_cycle_rejection_attempts"]
        buf = np.empty((cap+batch, 3), np.int64)
        # A separate intervention at S=1 on exactly the archived habitat.
        founder = np.where(state["lattice"] > 0, 1, -1).astype(np.int32)
        for i in range(plan["founders"]):
            for arm, n in [("founder_one", 1), ("founder_batch", batch)]:
                trial = E.burst(founder, np.zeros((1, 1), np.uint8), rec["gamma"],
                                np.random.default_rng(seed+[0, i+1]), n, buf, cap, limit)
                if trial is None:
                    censored.append((arm, i, 1, 1))
                else:
                    record(episodes, sweeps, arm, i, founder, trial[1])
        initial = E.settle(*E.local_state(state), np.random.default_rng(seed+[0]), buf, cap)
        if initial is None:
            censored.append(("settle", -1, rec["S"], rec["P"]))
        else:
            grid, G = initial
            for i in range(plan["bursts"]):
                low = len(G) <= plan["low_s"]
                branches = [("control", 1), ("batch", batch)] if low else [("single", 1)]
                for arm, n in branches:
                    trial = E.burst(grid, G, rec["gamma"], np.random.default_rng(seed+[i+1]),
                                    n, buf, cap, limit)
                    if trial is None:
                        censored.append((arm, i, len(G), MS.count_patches(grid)))
                        if arm != "control":
                            break
                        continue
                    (next_grid, next_G), events = trial
                    record(episodes, sweeps, arm, i, grid, events)
                    if arm != "control":
                        grid, G = next_grid, next_G
                if censored and censored[-1][1] == i and censored[-1][0] != "control":
                    break
    return dict(episodes=np.asarray(episodes, dtype=E.EPISODE_DTYPE),
                sweeps=np.vstack(sweeps) if sweeps else np.empty((0, len(E.FIELDS)), np.int64),
                censored=np.asarray(censored, dtype=E.CENSOR_DTYPE), archive=json.dumps(replay))


def run_one(out, idx, fingerprint):
    plan_path = out / "plan.json"
    payload = plan_path.read_bytes()
    if sha256(payload).hexdigest() != fingerprint:
        raise ValueError("Campaign plan changed while running")
    plan = json.loads(payload)
    start, replica = divmod(idx, plan["replicas"])
    rec = plan["starts"][start]
    src = out / "starts" / f"{start:05d}.npz"
    if sha256(src.read_bytes()).hexdigest() != rec["sha256"]:
        raise ValueError(f"Staged input changed at {src}")
    result = simulate(MS.load_checkpoint(src), rec, plan, replica)
    dest = out / "results" / f"{idx:07d}.npz"
    with dest.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, plan=fingerprint, task=idx, **result)
    os.replace(dest.with_suffix(".tmp"), dest)
    return len(result["episodes"]), len(result["censored"])


def warmup(state):
    """Compile the two kernels and the accounting code once before the pool starts."""
    grid = np.ones((5, 5), np.int32)
    G = np.zeros((1, 1), np.uint8)
    buf = np.empty((1000, 3), np.int64)
    trial = E.burst(grid, G, .03, np.random.default_rng(42), 2, buf, 900, 1000)
    E.score(grid, trial[1])
    MS.count_patches(grid)
    E.archive_replay(state, 1, np.empty((100_000, 3), np.int64))


def run(opt):
    out = opt.out.resolve()
    plan = read_plan(out)
    if plan["code"] != signature():
        raise ValueError("Use the same simulation and replay code as at prepare time")
    nodes = plan["nodes"]
    if not 1 <= opt.node <= nodes:
        raise ValueError(f"Choose a node from 1 to {nodes}")
    total = len(plan["starts"])*plan["replicas"]
    fingerprint = sha256((out/"plan.json").read_bytes()).hexdigest()
    with MS._simulation_directory_lock(out, filename=f".node-{opt.node}.lock"):
        ids = list(range(opt.node-1, total, nodes))
        todo = [i for i in ids if not (out/"results"/f"{i:07d}.npz").is_file()]
        print(f"Node {opt.node}/{nodes} · {len(todo)} remaining of {len(ids)}", flush=True)
        if not todo:
            return
        if opt.limit:
            todo = todo[:opt.limit]
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        workers = min(opt.workers, len(todo), available)
        if os.name == "nt":
            workers = min(61, workers)
        warmup(MS.load_checkpoint(out / "starts/00000.npz"))
        print(f"Dispatching {len(todo)} tasks to {workers} processes", flush=True)
        start = time.monotonic()
        failures = ns = nc = 0
        # A warmed, single-threaded Linux parent shares compiled code read-only.
        context = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            jobs = {pool.submit(run_one, out, i, fingerprint): i for i in todo}
            for done, future in enumerate(as_completed(jobs), start=1):
                try:
                    scored, dropped = future.result()
                    ns += scored
                    nc += dropped
                except Exception as exc:
                    failures += 1
                    print(f"FAILED task {jobs[future]}: {exc!r}", file=sys.stderr, flush=True)
                if done == len(todo) or done % 10 == 0:
                    print(f"{done}/{len(todo)} · {ns:,} episodes · {nc} censored · "
                          f"{failures} errors · {time.monotonic()-start:.0f}s", flush=True)
        if failures:
            raise SystemExit("Failed tasks have no result file. Correct the cause and resume this shard.")


def positive(arg):
    value = int(arg)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--group", choices=["reference", "p_ladder", "gamma_ladder"])
    prep.add_argument("--mode", choices=["both", "quasi", "archive"], default="both")
    prep.add_argument("--dry-run", action="store_true")
    prep.add_argument("--founders", type=int, default=4, help="additional one-species pairs per task")
    for option, default in [("nodes", 3), ("starts", 20), ("replicas", 2), ("bursts", 512),
                            ("seed", 6776), ("low-s", 10), ("batch", 2),
                            ("cap", 1_000_000), ("replay-cap", 2_000_000)]:
        prep.add_argument("--"+option, type=positive, default=default)
    worker = commands.add_parser("run")
    worker.add_argument("--node", type=positive, required=True)
    worker.add_argument("--workers", type=positive, default=124)
    worker.add_argument("--limit", type=positive)
    status = commands.add_parser("status")
    for cmd in (prep, worker, status):
        cmd.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.action == "prepare":
        prepare(opt)
    elif opt.action == "run":
        run(opt)
    else:
        plan = read_plan(opt.out)
        for node in range(plan["nodes"]):
            ids = range(node, len(plan["starts"])*plan["replicas"], plan["nodes"])
            done = sum((opt.out/"results"/f"{i:07d}.npz").is_file() for i in ids)
            print(f"Node {node+1} · {done}/{len(ids)} tasks complete")


if __name__ == "__main__":
    main()

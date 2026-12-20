"""Add timed quasistatic replicas to an existing replay without changing its plan.

From replay_server on cell2:
    python -u tools/extend_replay.py --minutes 30 --workers 124
    python tools/extend_replay.py --status

Each invocation has a fresh wall-clock budget. A task already running when
dispatch stops finishes normally. Only published files count on the next run.
"""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def order(plan, replica):
    """Cover settings in rotation, then different parents, then different starts."""
    rng = random.Random(f"{plan['seed']}/{replica}")
    pools = defaultdict(lambda: defaultdict(list))
    for index, rec in enumerate(plan["starts"]):
        pools[rec["p"], rec["gamma"]][rec["seed"]].append(index)
    queues = []
    for parents in pools.values():
        groups = list(parents.values())
        for starts in groups:
            rng.shuffle(starts)
        rng.shuffle(groups)
        queues.append([group[i] for i in range(max(map(len, groups)))
                       for group in groups if i < len(group)])
    for i in range(max(map(len, queues))):
        rng.shuffle(queues)
        for queue in queues:
            if i < len(queue):
                yield queue[i]


def pending(plan, done):
    """Extra task IDs use replica * number of starts + start, after the base IDs."""
    replica = plan["replicas"]
    while True:
        for index in order(plan, replica):
            task = replica * len(plan["starts"]) + index
            if task not in done:
                yield task
        replica += 1


def initialize(out, raw):
    global campaign, plan, digest
    campaign, plan, digest = out, json.loads(raw), sha256(raw).hexdigest()


def simulate_extra(task):
    from tools import run_replay as runner
    replica, index = divmod(task, len(plan["starts"]))
    if replica < plan["replicas"]:
        raise ValueError("An extension cannot reuse an original stream")
    rec = plan["starts"][index]
    path = campaign / "starts" / f"{index:05d}.npz"
    if sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
        raise ValueError(f"Staged input changed at {path}")
    # Original streams are keyed by (seed root, parent seed, time, replica).
    # simulate runs the archived interval only for replica zero.
    result = runner.simulate(runner.MS.load_checkpoint(path), rec, plan, replica)
    dest = campaign / "extra" / f"{task:07d}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        runner.np.savez_compressed(handle, plan=digest, task=task, start=index, replica=replica, **result)
    os.replace(tmp, dest)
    return len(result["episodes"]), len(result["censored"])


def dispatch(pool, tasks, workers, deadline, limit=None):
    """Keep at most one submitted task per worker, then drain without censoring."""
    running = {}
    finished = episodes = caps = 0
    last = time.monotonic()
    while True:
        while (len(running) < workers and (limit is None or finished + len(running) < limit)
               and time.monotonic() < deadline):
            task = next(tasks)
            running[pool.submit(simulate_extra, task)] = task
        if not running:
            break
        ready, _ = wait(running, return_when=FIRST_COMPLETED)
        for future in ready:
            task = running.pop(future)
            try:
                n, c = future.result()
            except Exception as exc:
                raise RuntimeError(f"Task {task} failed. Saved tasks will be skipped on restart.") from exc
            finished += 1
            episodes += n
            caps += c
        now = time.monotonic()
        if now-last >= 30:
            print(f"{finished:,} saved, {episodes:,} episodes, {caps:,} capped, "
                  f"{len(running)} in flight, {max(0, deadline-now):.0f}s left to start tasks", flush=True)
            last = now
    return finished, episodes, caps


def run(args, started):
    from tools import run_replay as runner
    out = args.out.resolve()
    raw = (out / "plan.json").read_bytes()
    settings = json.loads(raw)
    if settings["mode"] not in ("quasi", "both") or settings["code"] != runner.signature():
        raise ValueError("Use the original staged quasistatic replay and matching simulation code")
    sources = settings["starts"]
    if not sources or len({(r["seed"], r["t"]) for r in sources}) != len(sources):
        raise ValueError("Expected distinct parent and time pairs")
    total = len(sources)*settings["replicas"]
    with runner.MS._simulation_directory_lock(out, filename=".extra.lock"):
        present = {p.name for p in (out / "results").glob("*.npz")}
        if any(f"{i:07d}.npz" not in present for i in range(total)):
            raise ValueError("Finish the original replay before extending it")
        extra = out / "extra"
        extra.mkdir(exist_ok=True)
        done = {int(p.stem) for p in extra.glob("*.npz")}
        if any(i < total for i in done):
            raise ValueError("Extension contains an original task number")
        # Overhead, including compilation, is charged to the requested budget.
        deadline = started + 60 * args.minutes
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        workers = min(args.workers, available, args.limit or args.workers)
        if os.name == "nt":
            workers = min(61, workers)
        print(f"{total} original tasks and {len(done)} extra already saved. "
              f"Starting {workers} workers for about {args.minutes:g} minutes.", flush=True)
        runner.warmup(runner.MS.load_checkpoint(out / "starts/00000.npz"))
        context = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=initialize,
                                 initargs=(out, raw)) as pool:
            n, episodes, caps = dispatch(pool, pending(settings, done), workers, deadline, args.limit)
        print(f"Finished in {time.monotonic()-started:.1f}s. Added {n:,} tasks, {episodes:,} episodes "
              f"and {caps:,} capped trials. {total+len(done)+n:,} tasks in total.", flush=True)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("campaign"))
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--workers", type=int, default=124)
    parser.add_argument("--limit", type=int, help="Optional maximum number of new tasks")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        settings = json.loads((args.out / "plan.json").read_bytes())
        total = len(settings["starts"])*settings["replicas"]
        original = sum(1 for _ in (args.out / "results").glob("[0-9]*.npz"))
        extra = sum(1 for _ in (args.out / "extra").glob("[0-9]*.npz"))
        print(f"Original {original}/{total} | extra {extra:,} | total {original+extra:,}")
        return
    if (not math.isfinite(args.minutes) or args.minutes <= 0 or args.workers < 1
            or (args.limit is not None and args.limit < 1)):
        parser.error("Use positive minutes, workers and task limit")
    with tempfile.TemporaryDirectory(prefix="replay-extra-") as scratch:
        os.environ["NUMBA_CACHE_DIR"] = str(Path(scratch) / "numba")
        os.environ["MPLCONFIGDIR"] = str(Path(scratch) / "mpl")
        os.environ["MPLBACKEND"] = "Agg"
        run(args, started)


if __name__ == "__main__":
    main()

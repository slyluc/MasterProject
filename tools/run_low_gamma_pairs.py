"""Many-seed rerun of the low-gamma grid cells with paired arrivals at low diversity.

Settings: p = 0, 0.05 x gamma = 0.02, 0.025, 0.03, each with cycles of lengths 2-6 rejected and
with all cycles allowed. As in the December grid: 200 x 200, alpha = 0.0125, one initial species,
100M steps, S and patches every 10,000 steps, means over the second half.

Changed rule: an arrival that finds S <= --low-s living species (default 10) places two newcomers
at distinct random sites, the second drawing links with the first. Above that it places one.
Arrival times keep the rate alpha * gamma, so the low state receives twice as many newcomers.

The kernel jumps from one successful invasion or arrival to the next. The waiting times are drawn
from their exact distribution, so time means the same as in sim_modules, without the null attempts.

On each node, from the project root (same --out if the disk is shared):
    nohup python -u tools/run_low_gamma_pairs.py run --out OUT --node 1 > pairs1.log 2>&1 &
    nohup python -u tools/run_low_gamma_pairs.py run --out OUT --node 2 > pairs2.log 2>&1 &
Repeat a command to resume: finished runs are skipped. A larger --repeats adds seeds.
Afterwards, once:
    python tools/run_low_gamma_pairs.py report --out OUT
"""
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

# Each worker owns one CPU. Set these before importing scientific packages.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
if __name__ == "__main__":
    # A private local cache: nodes must never share one on the network disk (see 2026-12-10).
    _cache = tempfile.mkdtemp(prefix="pairs-numba-")
    os.environ["NUMBA_CACHE_DIR"] = _cache
    _owner = os.getpid()
    atexit.register(lambda: os.getpid() == _owner and shutil.rmtree(_cache, ignore_errors=True))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from numba import njit  # noqa: E402
import numpy as np  # noqa: E402
import sim_modules as MS  # noqa: E402

P = (0.0, 0.05)
GAMMA = (0.02, 0.025, 0.03)
RULES = (6, 0)  # longest rejected cycle; 0 allows all cycles
SETTINGS = [(p, g, rule) for p in P for g in GAMMA for rule in RULES]
L, ALPHA, ATTEMPTS = 200, 0.0125, 10_000_000
SEED_ROOT = 6777


@njit(cache=True)
def _refresh(site, flat, Gamma, nn, bag, position, size):
    """Update the bag of (site, direction) codes whose invasion would succeed, around one site."""
    a = flat[site]
    for d in range(4):
        other = nn[site, d]
        b = flat[other]
        if b < 0:
            continue
        for code, live in ((4*site + d, a != b and Gamma[a, b] != 0),
                           (4*other + (d ^ 2), a != b and Gamma[b, a] != 0)):
            at = position[code]
            if live and at < 0:
                bag[size] = code
                position[code] = size
                size += 1
            elif at >= 0 and not live:
                size -= 1
                moved = bag[size]
                bag[at] = moved
                position[moved] = at
                position[code] = -1
    return size


@njit(cache=True)
def _invade(now, stop, flat, nn, rng, Gamma, active, ids, counts, where, free, live, nfree,
            bag, position, size):
    """Carry out every invasion up to and including attempt ``stop``, or until none is possible.

    Attempts until the next success are geometric. Stopping early and redrawing later is exact
    because the geometric distribution has no memory.
    """
    trials = 4 * flat.size
    flips = 0
    while size:
        wait = np.ceil(rng.standard_exponential() / -np.log1p(-size / trials))
        if wait > stop - now:
            break
        now += max(1, int(wait))
        code = bag[min(size-1, int(rng.random() * size))]
        target = nn[code >> 2, code & 3]
        a, b = flat[code >> 2], flat[target]
        flat[target] = a
        counts[a] += 1
        counts[b] -= 1
        flips += 1
        if counts[b] == 0:
            live -= 1
            last = active[live]
            active[where[b]] = last
            where[last] = where[b]
            where[b], ids[b] = -1, -1
            free[nfree] = b
            nfree += 1
        size = _refresh(target, flat, Gamma, nn, bag, position, size)
    return live, nfree, size, flips


@njit(cache=True)
def simulate(flat, shape, nn, rng, gamma, rate, steps, every, max_cycle, low_s, batch, max_tries):
    """Run from one species (slot 0). ``flat`` holds slots, or -2 where blocked; edited in place.

    ``rate`` is the arrival probability per attempt. One step is flat.size attempts, and each
    attempt is an invasion trial followed by an arrival trial, as in MS._run_compiled_simulation.
    """
    n = flat.size
    usable = np.flatnonzero(flat >= 0)
    Gamma = np.zeros((64, 64), np.uint8)
    active = np.empty(64, np.int32)
    ids = np.full(64, -1, np.int64)
    counts = np.zeros(64, np.int64)
    where = np.full(64, -1, np.int32)
    free = np.empty(64, np.int32)
    active[0], ids[0], counts[0], where[0] = 0, 1, usable.size, 0
    live, unused, nfree, newest = 1, 1, 0, 1

    bag = np.empty(4*n, np.int32)
    position = np.full(4*n, -1, np.int32)
    size = 0
    samples = steps // every
    S = np.empty(samples, np.int32)
    patches = np.empty(samples, np.int32)
    k = 0
    now = flips = arrivals = pairs = 0
    arrival_scale = -np.log1p(-rate)
    arrival = max(1, int(np.ceil(rng.standard_exponential() / arrival_scale)))

    while k < samples:
        # An attempt's invasion precedes its arrival, and a sample follows both.
        sample = (k+1) * every * n
        stop = min(arrival, sample)
        live, nfree, size, done = _invade(now, stop, flat, nn, rng, Gamma, active, ids, counts,
                                          where, free, live, nfree, bag, position, size)
        now = stop
        flips += done
        if arrival == now:
            newcomers = batch if live <= low_s else 1
            pairs += newcomers > 1
            arrivals += 1
            first = -1
            for i in range(newcomers):
                site = usable[rng.integers(0, usable.size)]
                while site == first:
                    site = usable[rng.integers(0, usable.size)]
                first = site
                old = flat[site]
                if nfree:
                    nfree -= 1
                    new = free[nfree]
                else:
                    if unused == len(Gamma):
                        Gamma, active, ids, counts, where, free = MS._grow_species_storage(
                            Gamma, active, ids, counts, where, free)
                    new = unused
                    unused += 1
                tries = 0
                while True:
                    for j in range(live):
                        Gamma[new, active[j]] = rng.random() < gamma
                        Gamma[active[j], new] = rng.random() < gamma
                    Gamma[new, new] = 0
                    Gamma[new, old] = 1
                    if not max_cycle or not MS._new_species_closes_forbidden_cycle(
                            Gamma, active, live, new, max_cycle):
                        break
                    tries += 1
                    if tries >= max_tries:
                        raise RuntimeError("Too many rejected link proposals")
                newest += 1
                ids[new] = newest
                active[live], where[new] = new, live
                live += 1
                counts[new] = 1
                counts[old] -= 1
                flat[site] = new
                if counts[old] == 0:
                    live -= 1
                    last = active[live]
                    active[where[old]] = last
                    where[last] = where[old]
                    where[old], ids[old] = -1, -1
                    free[nfree] = old
                    nfree += 1
                size = _refresh(site, flat, Gamma, nn, bag, position, size)
            arrival = now + max(1, int(np.ceil(rng.standard_exponential() / arrival_scale)))
        if sample == now:
            S[k] = live
            patches[k] = MS._count_lattice_patches((flat + 1).reshape(shape))
            k += 1
    return S, patches, Gamma, active[:live].copy(), size, flips, arrivals, pairs


def start_lattice(p, side, rng):
    """One species on the largest cluster, as in MS.percolation_simulation."""
    usable = MS._largest_usable_cluster_mask(rng.random((side, side)) >= p)
    return np.where(usable, 0, -2).astype(np.int32).ravel()


def neighbours(side):
    # Opposite directions differ by two, which _refresh relies on.
    grid = np.arange(side*side, dtype=np.int32).reshape(side, side)
    return np.column_stack([np.roll(grid, shift, axis).ravel()
                            for shift, axis in ((1, 0), (-1, 1), (-1, 0), (1, 1))])


def run_one(p, gamma, rule, seed, steps, every=10_000, low_s=10, batch=2, side=L, alpha=ALPHA):
    rng = np.random.default_rng(seed)
    flat = start_lattice(p, side, rng)
    usable = int((flat >= 0).sum())
    S, patches, Gamma, active, size, flips, arrivals, pairs = simulate(
        flat, (side, side), neighbours(side), rng, float(gamma), alpha*gamma/flat.size, int(steps),
        int(every), int(rule), int(low_s), int(batch), ATTEMPTS)
    # Same names as analysis.npz, so existing notebook cells can read these files.
    lattice = np.where(flat >= 0, np.searchsorted(np.sort(active), flat) + 1, -1)
    order = np.sort(active)
    return dict(tracked_timesteps=np.arange(len(S)+1, dtype=np.int64)*every,
                diversity_history=np.r_[1, S], patch_history=np.r_[1, patches], p=p, gamma=gamma,
                alpha=alpha, max_forbidden_cycle_length=rule, usable_sites=usable, low_s=low_s,
                batch=batch, seed=np.asarray(seed), invasions=flips, arrival_events=arrivals,
                paired_events=pairs, open_invasions=size, lattice=lattice.astype(np.int16),
                Gamma=Gamma[np.ix_(order, order)])


def name(p, gamma, rule, repeat):
    return f"{'noshort' if rule else 'all'}_g{gamma:g}_p{p:g}_r{repeat:04d}.npz"


def job(out, setting, repeat, steps, low_s):
    p, gamma, rule = setting
    began = time.monotonic()
    # Seeds depend on the setting itself, so they do not move if the lists above change.
    seed = [SEED_ROOT, round(p*10_000), round(gamma*100_000), rule, repeat]
    result = run_one(p, gamma, rule, seed, steps, low_s=low_s)
    seconds = time.monotonic() - began
    path = out / "runs" / name(*setting, repeat)
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, seconds=seconds, **result)
    os.replace(path.with_suffix(".tmp"), path)
    half = len(result["diversity_history"]) // 2
    return seconds, float(result["diversity_history"][half:].mean())


def settings_file(out, opt):
    """Both nodes write the same settings. Any later run must use them too."""
    code = b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in (Path(__file__), ROOT/"sim_modules.py"))
    mine = dict(steps=opt.steps, low_s=opt.low_s, seed_root=SEED_ROOT, code=sha256(code).hexdigest())
    path = out / "settings.json"
    if not path.exists():
        temporary = out / f"settings.{opt.node}.tmp"
        temporary.write_text(json.dumps(mine, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    if json.loads(path.read_text(encoding="utf-8")) != mine:
        raise SystemExit(f"{path} has other settings or code. Choose a new --out.")


def run(opt):
    if not 1 <= opt.node <= opt.nodes:
        raise SystemExit(f"Choose --node from 1 to {opt.nodes}")
    out = opt.out.resolve()
    # Whole repeats go to one node, so every node covers all settings.
    todo = [(s, r) for r in range(opt.node-1, opt.repeats, opt.nodes) for s in SETTINGS
            if not (out / "runs" / name(*s, r)).exists()]
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers = min(opt.workers, available, max(1, len(todo)), 61 if os.name == "nt" else 10**6)
    print(f"Node {opt.node}/{opt.nodes}: {len(todo)} runs left, {workers} workers", flush=True)
    if opt.dry_run or not todo:
        return
    (out / "runs").mkdir(parents=True, exist_ok=True)
    settings_file(out, opt)
    with MS._simulation_directory_lock(out, filename=f".node-{opt.node}.lock"):
        run_one(0.05, 0.03, 6, 1, 20, every=10, side=20, alpha=5.0)  # compile before forking
        context = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        began, failures = time.monotonic(), 0
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            jobs = {pool.submit(job, out, s, r, opt.steps, opt.low_s): name(*s, r) for s, r in todo}
            for done, future in enumerate(as_completed(jobs), start=1):
                try:
                    seconds, mean = future.result()
                    text = f"{jobs[future]} mean S {mean:.1f} in {seconds:.0f}s"
                except Exception as error:
                    failures += 1
                    text = f"FAILED {jobs[future]}: {error!r}"
                print(f"{done}/{len(todo)} · {time.monotonic()-began:.0f}s · {text}", flush=True)
    if failures:
        raise SystemExit(f"{failures} runs failed. Repeat the command to retry them.")


def report(opt):
    out, rows = opt.out.resolve(), []
    print("p      gamma  cycles      runs  mean S     s.e.   median  runs>50  time>50")
    for setting in SETTINGS:
        p, gamma, rule = setting
        means, high = [], []
        for path in sorted((out / "runs").glob(name(*setting, 0).replace("r0000", "r*"))):
            with np.load(path) as z:
                late = z["diversity_history"][z["tracked_timesteps"] >= z["tracked_timesteps"][-1] / 2]
            means.append(late.mean())
            high.append((late > 50).mean())
        if not means:
            continue
        rows.append(dict(p=p, gamma=gamma, cycles="reject 2-6" if rule else "all", runs=len(means),
                         mean_species=np.mean(means),
                         standard_error=np.std(means, ddof=1)/len(means)**.5 if len(means) > 1 else np.nan,
                         median_run=np.median(means), runs_above_50=np.mean(np.array(means) > 50),
                         time_above_50=np.mean(high)))
        print("{p:<6g} {gamma:<6g} {cycles:<10} {runs:>5} {mean_species:>7.1f} {standard_error:>8.2f} "
              "{median_run:>8.1f} {runs_above_50:>8.0%} {time_above_50:>8.0%}".format(**rows[-1]))
    if not rows:
        raise SystemExit("No finished runs")
    if len({r["runs"] for r in rows}) > 1 or len(rows) < len(SETTINGS):
        print("Unequal run counts. Diverse runs are slower, so unfinished settings are biased low.")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(out / "summary.csv")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    work = commands.add_parser("run")
    work.add_argument("--node", type=positive, required=True)
    work.add_argument("--nodes", type=positive, default=2)
    work.add_argument("--workers", type=positive, default=124)
    work.add_argument("--repeats", type=positive, default=100, help="seeds per setting, over all nodes")
    work.add_argument("--steps", type=positive, default=100_000_000)
    work.add_argument("--low-s", type=int, default=10, help="0 gives ordinary single arrivals")
    work.add_argument("--dry-run", action="store_true")
    table = commands.add_parser("report")
    for command in (work, table):
        command.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.action == "run" and opt.steps % 10_000:
        parser.error("--steps must be a multiple of 10,000")
    run(opt) if opt.action == "run" else report(opt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

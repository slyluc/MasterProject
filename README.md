# Simulation framework

**Using the full project ZIP on another PC?** Follow [Start here](START_HERE.md).
The [meeting report](analysis/Meeting_review.html) opens offline. The notebooks include their executed figures.

## Research notebooks

- [Diversity switches](analysis/meta_analysis.ipynb) connects the original sweeps and switch capture with the December grid, measurements and extended replay. Start here for [Q1–Q8](RESEARCH_QUESTIONS.md).
- [Mathematical model](analysis/sim_manual_analysis.ipynb) follows the December measurements from a sign reversal in patch growth to fitted equations and a test on separate seeds. The earlier equations and phase portrait remain editable.
- [Event replay and quasistatic trials](REPLAY.md) measures q, r, s, b, j and m. Section 7 of the manual uses 11,660 tasks from 40 parents. The extended balance improved the held-out patch predictions at all eight settings.

For the default three-node replay at 124 workers per node, allow roughly **8–20 minutes**
after allocation, including reporting. Expect **60–90 MB of new results**. Reserve 2 GB
of shared space including the ZIP and unpacked inputs. The [research log](RESEARCH_LOG.md)
records the benchmark and assumptions.

Open either notebook from the project root or `analysis/`. Run all cells with the project
environment. Both notebooks use the December export under `data/meeting_20261220_222251`
or the original PC's copy. The synthesis also reads the historical archive and
switch capture under `checkpoints/`. Neither notebook launches simulation jobs.

### Using the fitted model

The [20 December coefficient table](analysis/measure_fits.csv) works without the server archive.
The [17 December fit](analysis/measure_fits_20261217.csv) stays fixed for the later-interval test.
For example, start with 70 species, 560 extra patches (nine patches per species)
and 150 active bonds. From the project root, run

```python
from analysis import measure_model as M

coef = M.coefficients(p=.30, gamma=.03)
rates = M.smooth_rates(coef, S=70, I=560, A=150)
print(10_000 * .0125 * .03 * rates)  # expected changes in species and extra patches
```

Each row multiplies the columns 1, z, z², f, zf, 1[A > 0], a and za, where
z = S/100, f = 1 + I/S − 10 and a = A/100. These local fits apply to one 10,000-step
interval at the eight sampled settings. They require a measured starting activity.
Use the notebook's two-variable fit when that count is missing.

### December meeting report

On the server, run `progress` on cell1. Leave the simulations stopped during
the copy. The five plans share one checkpoints directory. No staging archive
or restart is needed on any node.

From PowerShell in this project, run

```powershell
.\MSvenv\Scripts\python.exe tools\meeting_results.py
```

Approve SSH as usual. This creates a new dated folder in `D:\MasterProject`
and prints the path to `meeting\index.html`. The download includes histories,
boundaries, active plans, all saved interaction matrices, each latest lattice
and up to 21 recent whole-million reference lattices. Use `--all-snapshots`
for all saved lattices. This export is intended for analysis. Keep the
originals on the server for restarting jobs.

Use `--download-only` to defer analysis. To rerun offline, supply the printed
folder containing `snapshot.json` to `tools\meeting_results.py --offline FOLDER`.
Open `Meeting_review.html` in that folder for a portable report with embedded
figures. The version in `meeting\index.html` also links to the data tables.
The report keeps the two seeds separate, compares matched time windows,
tests the December 17 coefficients on any new primary intervals and saves
new fits alongside the report. The reserved runs never enter the fit.

The [quasistatic replay](REPLAY.md) has its own status command. For a custom
location, append `--replay /absolute/path/to/campaign` to the download command.
If there are no published server tasks, the report labels the December 18
pilot separately. It never submits jobs.

After running the replay, use `tools\meeting_results.py --fetch-replay FOLDER`
with the same Python interpreter and local meeting folder. This fetches only
the replay plan and published results, then regenerates the combined report.

### Updating the notebooks

After importing another snapshot, set `MEETING_DIR` to the folder containing
`snapshot.json` and regenerate the analysis before restarting the kernel. Keep
the split plans beside the original campaign. The importer checks seeds, histories,
restart dates and saved interaction matrices. It excludes failed jobs. The manual
checks the audit against the active jobs and uses the split runs for testing only.
The [December audit](RESEARCH_LOG.md#2026-12-10-runs-on-cell2-ran-without-cycle-rejection-cause-and-fix-session-2026-12-10)
explains why the original cell2 runs were discarded.

The synthesis compares the first grid over 50–100M steps and the two seeds over
a common 22.5–45M window. The manual needs the last 20 whole-million reference
snapshots to recount patches. It leaves residence times unresolved when frozen
boundaries are incomplete or the two modes fail the separation rule. Use the
saved tables in `meeting/` for the measurement and grid results, and
`campaign/report/` for the sweep counts and errors.

## Setup

```powershell
pip install -r requirements.txt
```

## Configuration

```python
import sim_modules as MS

config = MS.SimulationConfig(
    L_col=200,
    L_row=200,
    D=1,
    gamma=0.1,
    alpha=0.01,
    T=10_000_000,
    track_every=10_000,
    seed=235235,
    progress=True,
    p=0.6,
    populate_first_100=True,
    checkpoint_dir="checkpoints/base_run",
)
```

| Option | Meaning |
|---|---|
| `L_col`, `L_row` | Lattice width and height. |
| `D` | Number of initial species. |
| `gamma` | Probability of a directed invasion link. Existing Gamma links do not change. |
| `alpha` | Species-introduction rate control; introductions average `alpha * gamma` per time unit. |
| `T` | Time units to run. When starting from a state, these are additional time units. |
| `track_every` | Interval for diversity records and checkpoints. |
| `seed` | Random seed; `None` gives a new random run. |
| `progress` | Show a progress bar. |
| `p` | Blocked-site probability for a new percolation lattice. |
| `largest_cluster_only` | Keep only the largest periodic four-neighbour usable cluster at initialization; defaults to `True` for percolation. |
| `max_forbidden_cycle_length` | Reject directed cycles of lengths 2 through this inclusive bound; `None` keeps ordinary introductions. Use `6` for the new experiment. |
| `max_cycle_rejection_attempts` | Maximum proposals per introduction or initial Gamma; defaults to 1,000,000. Exhaustion raises an error without accepting an invalid proposal. |
| `populate_first_100` | Force one introduction during each of the first 100 time units. |
| `checkpoint_dir` | Snapshot folder; `None` disables checkpointing. |
| `retention` | Which snapshots survive; `None` uses the default policy. |

Configuration values can be changed directly between runs.

## Run

```python
results = config.run_main()
results_percolation = config.run_percolation()
```

Percolation first draws the blocked mask using `p`, then permanently blocks
usable regions outside the largest connected component. Connectivity includes
empty sites and follows the simulation's periodic boundaries; equal-sized
clusters are resolved by their first row-major site. This happens only before
the run begins. Every model time unit still contains `L_row * L_col` attempts.
Results, checkpoints and analysis records include `effective_p`,
`original_usable_sites`, `usable_sites` and `removed_cluster_sites`.
Set `largest_cluster_only=False` to reproduce the earlier removal rule. Such a
run also counts the species that live in the cut-off pockets, and every pocket,
even a single site, keeps one of its own. The September runs that had pockets
were removed on 2026-11-05 (see `RESEARCH_LOG.md`).

When starting from a checkpoint, its existing blocked mask is retained and
`p` is not drawn again. Smaller usable components are removed if needed.
Changing the geometry starts a new history and requires a separate checkpoint
folder. `MS.keep_largest_cluster(state_or_path)` explicitly prepares a copied
state with a fresh history, without consuming randomness or editing its source.
Species absent after pruning are removed from Gamma in the original order.
An explicitly prepared checkpoint must also use a new output folder, since
preparation resets its history even when its usable mask is already connected.

## Parallel runs and parameter sweeps

Run independent repetitions on separate CPU processes, including from the
notebook on Windows:

```python
results = config.run_many(
    repeats=10,
    kind="main",                 # Or "percolation"
    base_seed=67,
    max_workers=4,               # None chooses available CPUs, capped by jobs
    checkpoint_root="checkpoints/replicates_01",
)
seeds = [result["batch_metadata"]["seed"] for result in results]
```

Each run remains sequential internally. Only independent simulations run in
parallel. `max_workers=1` runs the same jobs sequentially with the same seeds;
change the worker count to suit the machine's CPU, RAM and disk throughput.
Numba's initial compilation and process startup add overhead, so parallel
execution is most useful for long runs. Each worker holds its own lattice
and Gamma matrix, whose memory grows with the square of diversity.

For different settings, copy the configuration rather than mutating it during
the batch:

```python
from dataclasses import replace

gammas = [0.071, 0.0725, 0.075, 0.08, 0.10]
configs = [replace(config, gamma=gamma, progress=False) for gamma in gammas]
results = MS.run_simulations(
    configs,
    kind="percolation",
    repeats=2,
    base_seed=67,
    max_workers=4,
    checkpoint_root="checkpoints/gamma_sweep_01",
)
# Results follow config order, with that config's repetitions together.
results_by_gamma = {
    gamma: results[2 * index:2 * index + 2]
    for index, gamma in enumerate(gammas)
}
```

Seeds are generated with NumPy `SeedSequence.spawn`, giving every job its own
child stream even when configurations have identical `seed` values. An
explicit `base_seed` supplies the shared root. Without it, each config's
`seed` supplies its root; `seed=None` uses fresh system entropy. An individual
job can be reproduced with `replace(config, seed=seeds[index]).run_main()`
(or `.run_percolation()`). The original config objects are left unchanged.

With `checkpoint_root`, each job gets its own subfolder, and
`batch_plan.json` records the seeds, settings and destinations before work
starts. Without a root, a config's `checkpoint_dir`, when set, serves as the
parent for separate job subfolders. Existing batch plans and job
folders are rejected to avoid overwriting previous work; choose a fresh root
for a new batch. Results include each job's settings in `batch_metadata`.

Use `initial_state=checkpoint_or_result` to start all jobs from one state.
**Batch branches deliberately replace its saved RNG with independent child
streams.** The lattice, existing Gamma and elapsed time are retained, while
each branch starts its own history. Ordinary `run_main`, `run_percolation`
and `resume` still restore the saved RNG exactly, even if `config.seed` changes.
To reproduce one batch branch directly, remove `rng_state` from a copy of
the source state and pass the recorded child seed.

In a standalone Python script, put the batch call under
`if __name__ == "__main__":` so Windows workers can import the script safely.
Notebook calls do not need this guard; workers are defined in `sim_modules`.

### Prepared 200x200 percolation gamma sweep

The requested list, including `0.12`, has **12 gamma values**, so two repeats
give **24 independent simulations**:

```python
gammas = [0.069, 0.07, 0.071, 0.072, 0.073,
          0.09, 0.092, 0.094, 0.096, 0.098, 0.1, 0.12]
```

The ready-to-run script uses
`checkpoints/gamma_07_alpha_0125_perc_05/checkpoint_000020000000.npz`,
which contains a 200x200 lattice at timestep 20,000,000 and `alpha=0.0125`.
It first retains the largest four-neighbour connected region of usable sites,
including periodic edge connections, and permanently blocks all other regions.
Every job starts from this same prepared lattice and existing Gamma matrix.
Changing gamma affects links for subsequent species introductions.

The nominal `p` remains `0.05`; the checkpoint's existing blocked mask is
retained, rather than removing another random 5% of sites. The script prints
the effective blocked fraction after removing disconnected regions. In this
particular checkpoint all 37,972 usable sites already belong to one connected
component, so no additional sites are removed: its 2,028 blocked sites give an
effective fraction of **5.07%**. Its default `T=50_000_000` means **50M additional
model time units**, ending at timestep 70,000,000. Each model time unit still
contains 40,000 sequential attempts.

From the project directory, inspect the settings first, then launch:

```powershell
.\MSvenv\Scripts\python.exe tools/run_gamma_sweep.py --dry-run
.\MSvenv\Scripts\python.exe tools/run_gamma_sweep.py
```

The dry run reads the checkpoint and reports the setup without starting jobs
or writing files. Defaults use up to **six CPU processes** (fewer on machines
with fewer available CPUs), `repeats=2`, `base_seed=67` and
`track_every=10_000`. The process pool uses CPU cores; GPU core counts do not
control these workers. Each process has its own lattice and Gamma allocation;
the latter grows with species diversity. On a 32 GB machine, six workers are a
reasonable starting configuration for this 200x200 checkpoint. Use
`--workers 4` to reduce simultaneous CPU and memory use.

Every launch selects a fresh batch folder under `checkpoints/`; an explicit
`--output-root` must also name a new folder. Each job has separate checkpoint,
diversity and patch histories, beginning at the prepared state at timestep
20M. The source run's histories and RNG stream are not carried into the jobs.
All 24 jobs receive different reproducible child seeds, recorded before
simulation starts in `batch_plan.json`. Repeating the batch with `base_seed=67`
reproduces its trajectories; use `--base-seed 68` for another independent batch.
`sweep_setup.json` records the source and pruning details, and
`sweep_results.json` indexes completed jobs by gamma, repeat, seed and folder.

To choose a destination or adjust the same setup:

```powershell
.\MSvenv\Scripts\python.exe tools/run_gamma_sweep.py --workers 6 --output-root checkpoints/my_gamma_sweep_01
```

### Stop and resume a sweep

Press **Ctrl+C** in the terminal running the sweep to stop it. The command
stops its worker processes and prints the resume command. After a PC crash,
use the same command with the existing sweep folder:

```powershell
.\MSvenv\Scripts\python.exe tools/run_gamma_sweep.py --resume checkpoints/my_gamma_sweep_01
```

Replace that folder with the batch folder printed when your sweep started.
You can inspect its saved progress or change the number of simultaneous runs:

```powershell
.\MSvenv\Scripts\python.exe tools/run_gamma_sweep.py --resume checkpoints/my_gamma_sweep_01 --dry-run
.\MSvenv\Scripts\python.exe tools/run_gamma_sweep.py --resume checkpoints/my_gamma_sweep_01 --workers 4
```

Resume keeps the saved gamma values, targets, seeds and output folders.
Finished runs are skipped; unfinished runs restore their latest checkpoint's
lattice, Gamma, RNG and histories. Runs that had not saved a checkpoint start
with their original child seeds and the sweep's locally saved starting state.
It does not add another 50M timesteps. With `track_every=10_000`, a stopped run
repeats only its unfinished checkpoint interval, up to 10,000 timesteps,
following exactly the same random sequence. Reducing the tracking interval
before starting a new sweep reduces this amount at the cost of more disk work.

New sweeps keep a copy of their prepared starting state under `initial_state/`,
so pending runs can restart even if the original source checkpoint is moved.
Sweeps created before this command use the original source checkpoint when
pending runs need it. Atomic checkpoint and analysis writes protect completed
saves; interrupted temporary files are ignored. Resume also finishes an
analysis write interrupted after the final checkpoint, without further model
updates. File locks prevent a second command from overlapping active workers.

The general notebook API is `MS.resume_simulations(checkpoint_root,
max_workers=4, initial_state=original_shared_state)`. The starting state is
needed only for branched jobs without a checkpoint; the sweep command supplies
it automatically.

### Queue a campaign of different runs

`tools/run_campaign.py` runs many unrelated runs (fresh starts, branches of
different parents, continuations) on a fixed number of CPU slots. Each run is
one child process:

- a **one-job batch**, with its own `batch_plan.json`, seed and job folder,
  started by `run_simulations` and continued by `resume_simulations`;
- or, for mode `continue`, an **exact continuation** of an earlier run into a
  new folder. The saved random state is restored and the source's history is
  carried, so the new folder holds the source run's own trajectory.

The scheduler keeps `--slots` children running in the plan's order, so a slot
freed by a finished run goes straight to the next one. On this PC (16 cores,
32 threads) about 16 runs at once give the most steps per hour; 24 make every
run slower without more in total. A child that stops with an error is started
again from its newest checkpoint, up to `--max-attempts` times. That is exact,
and repeats at most one tracking interval. Children run at below-normal
priority, so the machine stays responsive.

```powershell
.\MSvenv\Scripts\python.exe tools/run_campaign.py --dry-run
.\MSvenv\Scripts\python.exe tools/run_campaign.py --detach
.\MSvenv\Scripts\python.exe tools/run_campaign.py --status E:/MasterProject/checkpoints/CAMPAIGN
.\MSvenv\Scripts\python.exe tools/run_campaign.py --stop E:/MasterProject/checkpoints/CAMPAIGN
.\MSvenv\Scripts\python.exe tools/run_campaign.py --resume E:/MasterProject/checkpoints/CAMPAIGN --detach
```

The default campaign is the one started on 2026-11-09. The December designs
use `--campaign grid_s1`, `--campaign grid_s2` or `--campaign measure`.
Measurement runs keep a snapshot per million steps and the newest one.
The dry run checks every starting state
against the fingerprint its earlier batches recorded. `--detach` starts the
scheduler through WMI, outside the terminal's process tree, so it keeps
running when the terminal or editor closes. Without it the scheduler runs in
the foreground, and Ctrl+C stops it and its runs. `--stop` asks a detached
scheduler to stop its runs within a poll (20 s). Writing a number to
`CAMPAIGN/SLOTS` changes the slot count of a running scheduler.

| Output | Contents |
|---|---|
| `campaign_plan.json` | Questions, sources (path, copy, fingerprint) and every run's settings, seed root, start and target. |
| `campaign_status.json` | Each run's state, attempts, newest checkpoint and speed, updated every 5 minutes. |
| `campaign.log`, `logs/` | The scheduler's log, and one log per run. |
| `initial_states/` | Copies of the starting checkpoints, used if the originals are gone. |
| `<group>/<label>/` | One run: a one-job batch folder, or a continuation's run folder. |

Status reads only file names. **Do not open a running run's files** (for
example its `analysis.npz` in a notebook). Windows cannot replace or delete a
file that another process holds open, so the run stops with an error. The
scheduler then restarts it, but that costs one of its attempts. Read a run's
files once it is done.

For the archived runs, high and low states come from the modes of alike runs, after Uekermann,
Mathiesen & Mitarai, Phys. Rev. E 95, 032409 (2017), §III B
(`articles/PhysRevE.95.032409.md`). `analysis/campaign_runs.py` gathers the 45
completed November jobs and the earlier archived series. `state_lines` pools
runs with the same γ, p and cycle rule, over α, seed and parent, and finds the
modes of their living-species distribution. A pool whose high mode M1 lies
more than ten times above its low mode gets the paper's lines: a run enters the
high state above 0.5·M1 and leaves it below 0.1·M1. Other pools borrow the
lines of the nearest such pool with the same cycle rule (same p, else same γ).
A pool with no such neighbour is "low only" if all its modes lie below every
exit line, and "unresolved" otherwise.

## Percolation without short directed cycles

Set `max_forbidden_cycle_length=6` to exclude directed cycles of lengths
**2 through 6 inclusive**. When a new species arrives, the simulation draws
all its outgoing links and then all its incoming links with the requested
gamma, and applies the model's forced outgoing link to the replaced species.
If those links create a forbidden cycle, the entire new row and column are
drawn again. The introduction keeps its site and existing species connections;
the lattice is updated only after accepting a valid proposal.

The check uses a bounded breadth-first search over living species. A new
outgoing link, an old path of at most four edges, and a new incoming link
would close a cycle of at most six edges. Empty paths detect reciprocal
two-species cycles. Dead/reused matrix slots do not participate. Extinctions
and microscopic updates retain the ordinary sequential order. With the option
disabled, the original seeded trajectories and RNG states are preserved.

Fresh initial Gamma matrices also obey the restriction. Existing states with
forbidden cycles are rejected rather than silently editing their interactions.
Cycle settings are saved in checkpoints, analysis records and batch plans;
resuming a batch restores the same rule and random stream. Generic continuation
inherits the saved restriction and rejection limit when they are omitted.

Use the standalone runner for the 24 fresh starts at p = 0.05, α = 0.0125
and 12 values of γ. Its dry run shows the settings and destination.

```powershell
.\MSvenv\Scripts\python.exe tools/run_no_short_cycles_sweep.py --workers 24 --dry-run
.\MSvenv\Scripts\python.exe tools/run_no_short_cycles_sweep.py --workers 24
.\MSvenv\Scripts\python.exe tools/run_no_short_cycles_sweep.py --resume checkpoints/YOUR_SWEEP_FOLDER --workers 24
```

This restriction still permits cycles of length **7 and above**. It therefore
does not remove every possible cycle or guarantee pure noise. Gamma is the
**proposal** link probability: conditioning on the absence of short cycles
changes the accepted networks' edge density and correlations. Rejections can
also increase runtime as diversity grows; the attempt limit fails clearly
instead of changing the rule or skipping an introduction.

## Performance and reproducibility

The simulation keeps its existing microscopic update order and random draw
order. The microscopic rules follow the supplied
[model description](emergence_of_diversity_in_a_model_ecosystem.md#model-ecosystem):
each time unit consists of `N = L_row * L_col` invasion attempts, each followed
by an introduction trial, with successful changes visible to the next attempt.
The module's initialization settings are retained: it starts fully occupied
with `D` species, while the paper usually starts empty with an introduction
warm-up and reports equivalent subsequent dynamics for a single-species start.
Permanent site removal is the explicit percolation extension.

Lattice-to-species-slot setup uses NumPy arrays; ordinary lattices use
32-bit neighbor indices instead of 64-bit indices, halving the neighbor
table's memory; and tracking arrays are allocated once instead of rebuilding
the full history at every checkpoint. Exporting Gamma avoids a redundant
matrix copy, and setup temporaries are released before long runs.
Event-code and random-number generation
retain their existing types and ordering. Seeded regression tests compare
the lattice, ordered species, Gamma, histories and final RNG state with the
original implementation, including checkpointing and continuation.

The compiled loop also reads the neighbor table through its flat view: an
event code is already `4 * source_site + direction`, so it directly indexes
the chosen neighbor. Site choices and update order stay the same.

When there are no species, or exactly one species occupies every usable site,
all invasion attempts are ineffective until an introduction. The loop still
draws every event code and introduction trial. It skips the ineffective
invasions only when those already drawn trials contain no introduction and
the step has no forced introduction. Model time, diversity records and RNG
state advance exactly as before. A single-species lattice with empty usable
sites takes the ordinary path so that colonization proceeds immediately.

Earlier setup/memory benchmarks on this PC (median of five alternating runs,
Numba compilation warmed, seed 123, no checkpoints) measured:

| Lattice / initial species | Time units | Original | Optimized |
|---|---:|---:|---:|
| 200×200 / 1 (`gamma=0.07`, `alpha=0.0125`) | 1,000 | 0.531 s | 0.492 s |
| 200×200 / 40 (same rates) | 1,000 | 0.676 s | 0.635 s |
| 512×512 / 100 (`gamma=0.1`, `alpha=0.1`) | 100 | 0.955 s | 0.709 s |
| 512×512 / 100 (setup only) | 0 | 0.140 s | 0.027 s |

These include initialization; its improvement contributes less during a
multi-hour run. Hardware, diversity and checkpoint frequency affect the gain.
The parallel API adds throughput across independent runs.

### Experiments with parallel events

`tools/benchmark_event_batches.py` tests two ways of grouping independent
invasions, while preserving exact trajectories:

- Consecutive batches stop before source/target footprints overlap.
- Dependency waves retain the relative order of every pair of events that
  touches a common site, and group events at the same dependency level.

Only lattice reads and writes run in parallel. Species counts, extinctions and
free slots are committed in the original event order; even distant attacks
can affect the same species. Each introduction ends the current group before
new interactions are generated. Choices are pre-drawn for one time unit,
as in the ordinary kernel. Choices for later units are left until after
the current unit's conditional introduction draws.

Both schedulers passed exact state and RNG comparisons but were slower on
this six-CPU machine. With four threads, the larger dependency waves took
0.686 s versus 0.337 s for 200x200, 40 initial species and 500 time units;
for 512x512 and 100 units they took 1.643 s versus 0.677 s. Both used
`gamma=0.07`, `alpha=0.0125` and forced introductions for the first 100 units.
Dependency scanning, bucket construction, thread synchronization and ordered
bookkeeping outweighed the parallel work. These schedulers remain experiments;
production parallelism uses separate independent simulations.

To repeat the measurements on another machine:

```powershell
python tools/benchmark_event_batches.py --side 200 --diversity 40 --timesteps 500
python tools/benchmark_simulation_kernel.py --variants baseline production --size 200 --timesteps 1000 --repeats 5
```

The second tool compares the production loop with a frozen copy of the
earlier compiled kernel. Both use the current setup/history optimizations.
Compilation is excluded, repeated timings alternate order, and every result
is checked against the same seeded trajectory. Its other modes are exploratory
candidates; none changes the production configuration. JSON reports alongside
the tools retain settings, raw timings and checks.

With the final uniform-state shortcut, a 200x200 run starting from one species
(`seed=67`, `gamma=0.07`, `alpha=0.0125`, 1,000 units) took a median 0.290 s
versus 0.533 s for the earlier kernel: 1.84x faster. Starting with 40 species
took 0.694 s versus 0.702 s, within ordinary timing variation. These are five
alternating warmed repetitions, with identical full trajectories and RNG
states; the gain depends on time spent in completely occupied single-species
states. The trial scan is compiled separately to avoid enlarging the active
invasion loop. See `tools/benchmark_kernel_final_200_results.json` for raw data.
On the final 512x512, 40-species, 1,000-unit test, medians were 7.496 s versus
7.208 s across three pairs, about 4% slower; the shortcut offers its benefit
during uniform low-diversity periods. Host timing varied, so use the benchmark
on the target machine when estimating total runtime. That test is recorded in
`tools/benchmark_kernel_final_512_results.json`.

## Checkpoints

When `checkpoint_dir` is set, an atomic `.npz` snapshot is written every
`track_every` time units and at the final time. Each snapshot contains the
lattice, Gamma, species order, history, elapsed time, and random-generator
state.

Most of those snapshots are then deleted again; see
[Snapshot retention](#snapshot-retention) for what survives and why.

```python
# Newest checkpoint in a folder
state = MS.load_checkpoint("checkpoints/base_run")

# A specific checkpoint
state = MS.load_checkpoint(
    "checkpoints/base_run/checkpoint_000000010000.npz"
)

# A checkpoint that pruning removed, replayed from the newest one before it
state = MS.recreate_checkpoint(
    "checkpoints/gamma_07_alpha_0125/checkpoint_000050370000.npz"
)
```

`recreate_checkpoint` loads a snapshot that still exists. A removed one is
replayed from the newest earlier snapshot in the same folder, with the random
state saved there, so the lattice, Gamma, species, histories and random state
equal what the run wrote. Replay runs at about 1,500 time units per second on a
200x200 lattice, so a folder thinned to one snapshot per million is at most
about ten minutes of replay from any of its snapshots.

Resume a crashed run to its original target time:

```python
results = config.resume()
```

## Snapshot retention

A full snapshot history is large. A 100M-timestep run tracked every 10,000
steps writes 10,000 snapshots: 4 GB at `gamma=0.07, alpha=0.0125`, and 57 GB
for the `p=0.50` percolation run, whose ~2,600 coexisting species make each
`Gamma` matrix 6.8 MB. `Gamma` grows with the square of living species, so it
dominates the lattice in any high-diversity run.

Almost all of that is only ever read back to recount patches for a plot, so a
run now counts the patches itself, records them, and deletes the snapshot.

Each run folder therefore ends up holding:

- `analysis.npz` — the complete living-species and patch series for the run,
  the detected swaps, and the run parameters. A few hundred KB.
- the newest snapshot, so the run stays resumable and plottable;
- every snapshot within one window either side of each large swap in living
  species.

A swap is a transition between the run's two diversity regimes. The series is
smoothed, and thresholds are placed at 25% and 60% of the run's high-regime
level; a swap is recorded when the smoothed curve falls to the low threshold
from the high regime, or rises to the high threshold from the low regime. For
`gamma=0.07, alpha=0.0125`, where living species repeatedly collapse from
around 40 to around 1 and recover, this finds each collapse and each recovery
and keeps 1M timesteps of context on both sides.

Tune or disable the policy with `retention`:

```python
config.retention = MS.RetentionPolicy(event_window=2_000_000)
config.retention = MS.RetentionPolicy(keep_all=True)   # keep every snapshot
```

| Field | Default | Meaning |
|---|---|---|
| `keep_all` | `False` | Keep every snapshot, as before. |
| `newest_only` | `False` | Keep only the newest snapshot. |
| `keep_every` | `0` | If positive, keep the first snapshot of each block of this much time and the newest, instead of the swap windows. |
| `event_window` | `1_000_000` | Time kept on each side of a swap. |
| `smooth_samples` | `5` | Moving-average width, in tracked samples. |
| `reference_quantile` | `0.75` | Quantile taken as the high-regime level. |
| `low_fraction` | `0.25` | Low threshold, as a fraction of that level. |
| `high_fraction` | `0.60` | High threshold, as a fraction of that level. |
| `minimum_swing` | `2.0` | Report nothing when the thresholds are closer than this. |
| `detect_every` | `10` | Re-run detection after this many snapshots. |

A snapshot is never deleted until its patch count is recorded, so a folder
written before `analysis.npz` existed is left alone until it is migrated.

### Thinning to one snapshot per million

`tools/prune_checkpoints.py` thins finished runs further, to what replay needs.
In every folder that holds snapshots (a run, each job of a batch, each segment
of a switch capture) it keeps the first snapshot of each whole million time
units, which is the one on the million when it exists, and the folder's newest
snapshot, so the run still loads and resumes. Every other snapshot can be
rebuilt with `MS.recreate_checkpoint`. All other files stay: analysis records,
batch plans, capture series and features, and videos.

Before a snapshot is left out, its patch count must be in the folder's
`analysis.npz`. Missing counts are counted and recorded first, and a snapshot
the record does not track is kept. The tool also replays from a kept snapshot
to the next left-out one in every folder (`--verify N` checks per folder,
default 1). The lattice, Gamma, species, histories and random state must all
match exactly; a folder that fails is kept whole.

Without `--apply` or `--into` it only reports. Quote the patterns, so the tool
expands them rather than the shell; `cmd.exe` does no globbing and PowerShell
does none for a native command:

```powershell
python tools/prune_checkpoints.py "checkpoints/*"            # report only
python tools/prune_checkpoints.py "checkpoints/*" --apply    # delete in place
```

`--into FOLDER` instead copies the given folders, thinned, into one folder and
leaves the sources untouched. Lock files are not copied, and a rerun skips
files already there. `--zip` then writes `FOLDER.zip` with the folder at its
top, and tests every entry's checksum before naming it. To gather everything on
one machine for another:

```powershell
python tools/prune_checkpoints.py "checkpoints/*" "E:/MasterProject/checkpoints/*" --into E:/MasterProject/export_20261117/checkpoints --zip
```

Gather into a new folder each time: the tool refuses a destination that holds
files the gather does not cover. Unzip the archive at the project root of the
other machine, so the run folders land in its `checkpoints/`. `--every` changes
the block size. On 2026-11-17, with the campaign of 9 Nov and the switch
capture included, this kept 1.3 GB of the 102 GB of snapshots, and all 191
replay checks matched. The copy, with records, plans, capture features and
videos, holds 3,565 files (2.2 GB). The zip is 973 MB and sits in
`checkpoints/checkpoints_20261117.zip`.

## Continue or change rules

```python
state = MS.load_checkpoint("checkpoints/base_run")

config.gamma = 0.2
config.T = 1_000_000
config.checkpoint_dir = "checkpoints/gamma_02_branch"

changed = config.run_main(initial_state=state)
```

The saved lattice and Gamma are retained. New settings apply from that state;
`gamma` affects links of newly introduced species. Existing blocked sites stay
blocked, and `p` is not reapplied. Use a new checkpoint folder for each branch.

A branch into a new folder starts its own history. Its diversity and patch
series, `analysis.npz`, and species-introduced count begin at the state it
starts from, so none of the source run's history is copied in. Simulation time
is not reset: a branch from `checkpoint_000100000000.npz` with
`T = 50_000_000` records timesteps 100M to 150M.

Continuing into the folder the state came from extends that run instead, and
keeps its full history:

```python
config.checkpoint_dir = "checkpoints/base_run"
extended = config.run_main(initial_state=config.checkpoint_dir)
```

Pass `continue_history=True` or `False` to `run_main` or `run_percolation` to
override either default. `config.resume()` always keeps the history.

A previous result can be used directly:

```python
changed = config.run_main(initial_state=results)
```

Raw arrays are also accepted:

```python
state = {"lattice": lattice, "Gamma": Gamma}
changed = config.run_main(initial_state=state)
```

Without `current_species`, Gamma rows are assumed to follow ascending positive
species IDs in the lattice.

### Capture one rise and one collapse at high resolution

`tools/run_switch_capture.py` continues one run, keeps every state, and stops
once the run has risen to the high regime and then fallen back. By default it
continues the γ = 0.03 control of the parent B branches
(p = 0.3, alpha = 0.0125, largest cluster, directed cycles 2-6 rejected) from
its last state at t = 150M, keeping a state every 1,000 steps on E:.

```powershell
.\MSvenv\Scripts\python.exe tools/run_switch_capture.py --dry-run
.\MSvenv\Scripts\python.exe tools/run_switch_capture.py
.\MSvenv\Scripts\python.exe tools/run_switch_capture.py --resume E:/MasterProject/checkpoints/YOUR_CAPTURE_FOLDER
```

The source's saved RNG is restored, so this is the control's own trajectory.
Changing `track_every` and splitting the run into segments changes only how
often it is recorded: the final lattice, Gamma and RNG state match one
uninterrupted run. The run is written in segment folders of 1M steps (1,000
states each). Every state stores its run's history so far, so one folder of
1,000-step states would grow with the square of their number.

The capture uses its original stopping rule with living species every
10,000 steps, Gaussian-smoothed with a width of 0.2M steps, high from reaching
50 until falling to 10. A switch counts once the run is 0.8M steps past it,
when later samples can no longer move it. The capture stops `--after-down`
steps (default 2M) after the first collapse that follows a rise.

| Output | Contents |
|---|---|
| `capture_plan.json` | Source, settings and stop rule. |
| `initial_state/` | A copy of the starting checkpoint. |
| `segments/segment_NNNN_tSTART/` | Ordinary run folders: a checkpoint every 1,000 steps and `analysis.npz`. |
| `series.npz` | Living species and patches of the whole capture, and the segment holding each sample. |
| `progress.json` | Current time, regime, rise and collapse times, disk use. |

Each kept state is about 340 KB, so 1M steps take about 0.34 GB and, on this
PC, about 14 minutes. Ctrl+C pauses; resume repeats the unfinished interval
with the same random sequence. `--max-steps` (default 200M) and
`--min-free-gb` (default 20) stop the capture early. A resume may raise them,
or `--after-down`, to continue it.

`analysis/meta_analysis.ipynb` compares the two switch windows and newcomer survival.
`analysis/switch_features.py` computes community and network measures for every kept state
in parallel (about 70 s for 18,631 states with 8 processes) and caches them
in the capture folder as `features.npz`. Building that cache needs every
state, so a capture thinned by `tools/prune_checkpoints.py` keeps its cache
and refuses to rebuild it. `switch_features.states_at` gives the state at any
tracked times: a kept state is loaded and any other is replayed from the kept
state before it. In a thinned capture each replay is up to a million steps,
about ten minutes. The synthesis reads the cached features directly.

`tools/render_switch_videos.py` renders the notebook's rise and collapse
windows as MP4 videos in the capture's `videos/` folder, one frame per kept
state at 30 frames per second (`--fps`), with `--before` and `--after`
padding in millions of steps. Each frame shows the lattice, the living-species
and patch curves with a cursor, and a map of the sites a neighbour could
invade at that moment and of the species younger than 20,000 steps. It needs
`imageio-ffmpeg` for its bundled ffmpeg. A sweep through a large patch takes
less than 1,000 steps, so at that spacing it appears as one frame's change of
colour rather than as a moving front.

`--every-step` instead renders every single step: `--frames` steps (default
7,200, two minutes at the default 60 frames per second) centred on each given
time in millions of steps.

Frames come from the kept states where they exist, and are otherwise replayed
in memory from the newest kept state before them. The kept states hold the
random-number state, so the replay is the run itself. Every kept state the
replay reaches is compared with it (lattice, Gamma, species and random-number
state), and the living species at every tracked sample with `features.npz`;
the render stops if either differs. After the capture is thinned to one state
per million steps, a window can start up to a million steps after the nearest
kept state, about ten minutes of replay before the first frame. Nothing but
the video is written, and the render stops if the output drive falls below
`--min-free-gb` (default 20). Without `--capture`, the tool looks for the
capture in the project's `checkpoints/` first and then in
`E:\MasterProject\checkpoints`.

Species colours follow their IDs by default, so species close in age can look
alike. `--age-colours` instead colours by age. It ranks every species seen in
the video's window by ID, which is arrival order. Hue runs evenly along a
rainbow, from violet for the oldest through blue, green, yellow and red to pink
for the newest. Lightness cycles dark, plain, light along the same order, so
species next to each other in age never look alike. A strip above the curves
shows every species' colour, oldest to newest.

`--highlight` takes species IDs. Those species keep their plain colour at full
strength, and every other species is faded towards light grey. A recoloured
video gets `_age` and/or `_highlight_<IDs>` added to its name, so it never
replaces a plain one.

```powershell
.\MSvenv\Scripts\python.exe tools/render_switch_videos.py
.\MSvenv\Scripts\python.exe tools/render_switch_videos.py --every-step 153.9515 154.5 155
.\MSvenv\Scripts\python.exe tools/render_switch_videos.py --every-step 153.9515 --age-colours --highlight 57538 57627 57632
.\MSvenv\Scripts\python.exe tools/render_switch_videos.py --every-step 154.5 --max-frames 60
```

## Plot

```python
MS.show_results(results)
state = MS.load_checkpoint("checkpoints/base_run")
MS.show_results(state)
```

Add the number of spatial species patches on a separate right-hand y-axis:

```python
MS.show_results(state, show_patchiness=True)
```

The patchiness series is read from the run's `analysis.npz`, which is what
lets a pruned run still plot its full history. A patch is one four-neighbour
connected region of a species, including connections across the periodic
lattice edges. Empty and blocked sites are not counted. Folders without an
analysis record fall back to counting the checkpoint lattices still present,
so the curve there starts at the first available checkpoint, which can be
later than the first diversity record. If checkpoint metadata is unavailable,
provide the folder explicitly:

```python
MS.show_results(
    results,
    show_patchiness=True,
    checkpoint_dir="checkpoints/base_run",
)
```

To plot the curves from a later time, pass `start_timestep`. Use it to hide
the copied source-run history in branch folders written before branches
started their own:

```python
state = MS.load_checkpoint("checkpoints/gamma_075_alpha_0125")
MS.show_results(
    state,
    show_patchiness=True,
    smooth_sigma=20,
    start_timestep=100_000_000,
)
```

Samples before `start_timestep` are dropped before smoothing, so they do not
bleed into the smoothed curve. The printed species-introduced count still
covers the whole recorded history.

To display the lattice nearest to a particular simulation timestep, pass
`lattice_timestep`. The diversity and optional patchiness curves still cover
the complete result period:

```python
MS.show_results(
    results,
    show_patchiness=True,
    lattice_timestep=0.3e7,
)
```

Historical lattices come from the saved checkpoints, so the displayed time is
the closest available checkpoint time. The plot title reports the time that
was actually selected. Under the default retention policy the lattices that
survive are those near a swap, so a request far from one resolves to the
nearest kept snapshot. If checkpoint metadata is unavailable, use the same
`checkpoint_dir` argument shown above.

### Invasion cycles around diversity switches

Use the run's recorded switches and surviving Gamma snapshots to count simple
directed invasion cycles. The default side is the high-diversity side: before
a collapse or after a generation/recovery event.

```python
cycles = MS.show_gamma_cycle_histogram(
    "checkpoints/gamma_07_alpha_0125",
    event_type="collapse",  # or "generation"
    event_index="all",      # combine all matching switches (the default)
    log_y=True,
    fit_model="exponential",
    fit_min_length=10,
    fit_max_length=30,
)
print(cycles["cycle_counts"])
print(cycles["exponential_fit"])
```

A straight trend with logarithmic count and linear cycle length corresponds
to an exponential fit, `count = A * exp(k * length)`. The legend shows `A`
and `k`. Set `fit_model="power_law"` (or the older `fit_power_law=True`) for
`count = C * length**(-alpha)`, which is a straight trend only when **both**
axes are logarithmic. `fit_min_length` and `fit_max_length` choose an
inclusive range for either model; omitting them fits all positive histogram
bins. At least two positive lengths are required. These are descriptive fits
to the chosen bins, including estimated long-cycle counts.

Set `event_index=0` for the first matching switch, `1` for the second, and so
on. By default every possible cycle length is considered, up to the number
of living species in each Gamma matrix. Counts for lengths 2–4 are exact;
longer cycles are **estimates** from weighted random paths. Exact counting
of all simple cycles can take
exponential time. Increase `samples_per_checkpoint` (default 5,000) to make
the longer-cycle estimates more stable; `seed` makes them reproducible.
`cycles["estimated_lengths"]` identifies estimated bars and
`cycles["sample_hits"]` reports how many sampled paths found each length.
Zero hits do not establish that a cycle length is absent. You can still set
`max_cycle_length` to focus on shorter cycles. For very large matrices,
estimated counts can exceed floating-point range; use
`cycles["log10_cycle_counts"]` in that case, which the plot switches to
automatically.

Pass `side="before"` or `side="after"` to override the default, and
`window=100_000` to consider only that many timesteps from each switch.
`log_x=True` also gives a logarithmic length axis. Counts sum over the
selected checkpoints: a cycle that persists for ten snapshots is counted
ten times. Rotating the same cycle does not count it again; opposite directed
cycles count separately. Only retained checkpoints can be analysed, so
pruned gaps contribute no Gamma matrices.

## Animate lattice evolution

Animate a result directly in a notebook. Frames are loaded lazily,
`frame_stride=10` uses every tenth checkpoint, and the endpoint is always
included:

```python
animation = MS.animate_lattice(
    results,
    frame_stride=10,
    interval=150,  # Milliseconds between frames
)
```

A checkpoint directory or individual checkpoint file can be passed instead.
An individual file animates the sibling snapshots only through that file's
timestep. Start/end bounds are inclusive, using the first checkpoint at or
after the start and the last checkpoint at or before the end:

```python
animation = MS.animate_lattice(
    "checkpoints/base_run",
    start_timestep=1e6,
    end_timestep=5e6,
    frame_stride=5,
)
```

Save an ignored GIF under `animations/` by adding `save_path`. MP4 output is
also supported when FFmpeg is installed:

```python
animation = MS.animate_lattice(
    results,
    frame_stride=10,
    save_path="animations/base_run.gif",
)
```

Animations draw on the same snapshots, so under the default retention policy
a run animates the windows around its swaps rather than its whole history.
Set `retention=MS.RetentionPolicy(keep_all=True)` on a run whose full
evolution you intend to animate.

Blocked sites remain black, empty sites remain light gray, and each permanent
species ID keeps the same color across the full animation. Long runs are
automatically limited to 150 evenly spaced frames to help keep notebook
playback compact; set `max_frames=None` to retain every selected checkpoint.
Set `display=False` when saving without inline notebook playback.

## Lattice explorer

`explorer/lattice_explorer.html` is a local browser app for poking a running
lattice. Double-click the file to open it in Edge or Chrome; it needs no
server and sends nothing over the network. It runs the model's rules in
JavaScript, so it can start a fresh lattice, or load a state exported from a
checkpoint (drag a JSON file onto the lattice, or use the Load state button).

Main keys:

- Click: introduce a newcomer on that site that can invade the species there.
- `Space`: play or pause. A paused lattice is frozen, so you can place
  several newcomers and then let them unfold.
- `.` steps one time unit, `,` steps one takeover, `N` runs to the next arrival.
- `R` rewinds to the last Play with the same luck; `Shift+R` rewinds with new luck.
- `I`: inspect a species (what it invades and what invades it).
- Mouse wheel zooms at the cursor, right-drag pans, `0` resets the view.

Export a checkpoint, or a folder's newest checkpoint, as a state:

```
python tools/export_explorer_state.py checkpoints/base_run -o explorer/states/base_run.json
python tools/export_explorer_state.py checkpoints/base_run --timestep 50370000 -o explorer/states/wave.json
```

With `--timestep`, a snapshot that pruning removed is rebuilt by replay, which
can take up to about 13 minutes. The tool prints the shape, time, species count
S and `MS.count_patches` of the lattice, to compare with the app's readout. The
random state is not exported; the app starts its own random stream. Exported
files in `explorer/states/` are not tracked by git.

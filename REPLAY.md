# Which sweeps create diversity?

The completed run combines 1,600 original tasks and 10,060 additional paths. The
800 archived windows are counted once. The combined data contain 6,316,474 completed
episodes and 14,517,705 sweeps. See [the manual](analysis/sim_manual_analysis.ipynb)
for the measured curves and the test across 40 parent runs.

The job measures six parts of the original model and follows each relaxation until no directed invasion is possible. It keeps two experiments separate. The first restores the saved random stream for the next 10,000 steps. The second asks what a newcomer can do if the system has time to settle.

## Run on the server

Put **replay_server.zip** on shared storage. Unpack it once. Activate the existing simulation environment on each node. The pilot used Python 3.12, NumPy 2.5.2, Numba 0.67.0 and Matplotlib 3.11.1. Use the same environment across nodes. All commands below run from the unpacked `replay_server` directory.

```bash
unzip replay_server.zip
cd replay_server
python tools/run_replay.py status --out campaign
```

The archive already contains the plan and all 800 starting states. It needs no access to the original campaign. Use **one** of the following launch methods.

### If the server uses Slurm

```bash
sbatch tools/replay.slurm campaign
```

The template requests three nodes, one task per node and 124 CPUs per task. The six-hour limit is a scheduling choice. Add the account, partition or memory flags used by your cluster if needed. The final step builds the report automatically.

### If you normally start processes on the three nodes yourself

Run each line on its corresponding allocated node. All three must see the **same** unpacked directory.

```bash
# Node 1
nohup bash tools/replay_node.sh campaign 1 > node1.log 2>&1 &
# Node 2
nohup bash tools/replay_node.sh campaign 2 > node2.log 2>&1 &
# Node 3
nohup bash tools/replay_node.sh campaign 3 > node3.log 2>&1 &
```

Check progress from any node. After all three finish, build the report once.

```bash
python tools/run_replay.py status --out campaign
python -m analysis.relay_model campaign
```

### If only cell2 is available

The node numbers select task groups. Running group 2 alone covers 533 tasks.
From the unpacked `replay_server` directory on cell2, run all three groups
in sequence with one worker pool. The report runs after the last group.

```bash
export PYTHON=/nbi/user-scratch/j/jqs943/MSvenv/bin/python WORKERS=124 MPLBACKEND=Agg
nohup bash -ec 'for group in 1 2 3; do bash tools/replay_node.sh campaign "$group"; done; "$PYTHON" -m analysis.relay_model campaign' >> cell2-all.log 2>&1 < /dev/null &
tail -n 15 cell2-all.log
"$PYTHON" tools/run_replay.py status --out campaign
```

### Completion and recovery

The job is complete at **534/534, 533/533 and 533/533**. Repeat the same launch commands after an interruption. Only unfinished tasks run again. A lock blocks a duplicate launcher on one shard. Each task publishes its compressed result by atomic rename. Stop the whole scheduler allocation or process group before restarting an interrupted shard. For a smaller test use `python tools/run_replay.py run --out campaign --node 1 --workers 2 --limit 2`. Those results carry over.

- The worker limit defaults to 124 per node and respects Linux CPU affinity. Set `WORKERS=60` before the shell command to reduce it. The launcher restricts numerical libraries to one thread per process, gives each node a private temporary Numba cache and warms kernels before forking.
- Each task has its own stream based on seed root 6776, original seed, start time, replica and burst. Scheduling order does not affect the results. Input hashes and the simulation code are checked. Keep the staged plan and code unchanged when resuming.
- A capped relaxation stops that continuing path. A capped control is recorded and discarded. A replay endpoint mismatch or trace overflow fails the task. Inspect the node log before rerunning. A larger limit or changed protocol requires a new plan.
- For an early look use `python -m analysis.relay_model campaign --partial`. This writes `campaign/preview` and reads only published task files. A complete report goes in `campaign/report`.

## Add 30 minutes on cell2

After all 1,600 original results are present, copy only the extension script
from the project in Windows PowerShell. The original plan and code stay in place.

```powershell
scp .\tools\extend_replay.py cell1:/nbi/user-scratch/j/jqs943/replay_server/tools/
```

On cell2, from the existing shared deployment, run

```bash
cd /nbi/user-scratch/j/jqs943/replay_server
nohup ../MSvenv/bin/python -u tools/extend_replay.py --minutes 30 --workers 124 >> extra.log 2>&1 < /dev/null &
tail -n 10 extra.log
../MSvenv/bin/python tools/extend_replay.py --status
```

The timer includes warmup. At the deadline the launcher stops dispatching work
and lets active tasks finish. Look for `Finished in` at the end of `extra.log`.
Repeating the command starts another budget and skips every completed task.
An interrupted task restarts from its saved input. One launcher at a time
can extend a given campaign.

Each round adds one new quasistatic path per saved start. The order alternates
settings and rotates parents to balance partial rounds. Replica numbers start at
2 for the original two-replica plan. The 512-burst protocol, paired low-S trials
and cap stay fixed. Only one archived window exists per starting state. New draws
increase the number of trials within the original 40 parents.

The launcher writes `campaign/extra/`. Use the updated local analysis to include
the new data. The original server ZIP's analysis only reads `campaign/results/`.
From Windows PowerShell, using the existing meeting folder, run

```powershell
.\MSvenv\Scripts\python.exe tools\meeting_results.py --fetch-replay 'D:\MasterProject\meeting_20261220_222251'
```

This refreshes the report using both sets of results. For a live preview during
an extension, the fastest tasks may be overrepresented until the last ones finish.

## Read the results

Start with `single_p0.3_g0.03.png` and compare with `archive_p0.3_g0.03.png` where supported. The first shows quasistatic single introductions above the low-S cutoff. The second shows naturally isolated arrivals. Each panel holds starting S in bands and varies F = P/S. Points require 30 episodes and three independent parent runs. For b we also require five observed splits. Light spans show sensitivity to leaving out each parent, including all its starts and replicas. Sparse conditions can have a table without a plot.

| File in the report | Question |
|---|---|
| `paired.csv` | On the same starting lattice, did one or two arrivals increase S? Compare total changes per burst here. |
| `curves.csv`, `seeds.csv` | How do q, r, s, b, j and m vary by p, γ, starting S and F? These include the underlying counts. S_min and F_min are inclusive lower edges. |
| `prey.csv` | At a given actual prey patch count k, does qᵏ agree with extinction? Inspect root and later sweeps separately. |
| `validation.csv`, `errors.csv` | How well do rates measured on other parents predict the omitted parent's mean changes per newcomer? The score is mean absolute error weighted by introductions. The old model is evaluated at the held-out bin's mean S,F only when that mean lies inside its domain. |
| `audit.csv`, `censored.csv` | How many archive changes preceded a known start, how many windows ended active, and where did relaxations reach the cap? A capped event is never labelled a failure to split. |

The raw `results/*.npz` files also retain the order of sweeps, their parent and depth, takeover counts, contacted patches and extinction credits. Read `episodes` in order and take the next `episode["sweeps"]` rows of `sweeps` using column names in `analysis.relay_events.FIELDS`. Species and sweep IDs are local to the episode. The per-site event log is held in memory during scoring. The staged inputs and seeds allow a task to be reproduced.

## What was measured?

**Archive.** For each primary run, take the last 20 whole-million snapshots with a known next sample. Restore the exact RNG, log successful replacements with no extra random draws, reconstruct the final lattice and compare the final S and P with the archive. Score only fully observed episodes from rest to rest. A further introduction on an active lattice belongs to the same episode and is labelled `overlap`. Omit unobserved starts and unfinished tails. Isolated archive events favour shorter relaxations, so keep them separate from the intervention.

**Quasistatic.** First let any ongoing activity settle. Each of two replicas then receives up to 512 bursts. Sample uniformly among the currently enabled directed nearest-neighbour invasions. Every directed edge has equal proposal probability in the full model, so skipping ineffective attempts preserves the order distribution of successful invasions with arrivals turned off. This clock measures successful replacements. Physical waiting times are omitted. A million successful replacements is the relaxation cap. Directed cycles longer than six are allowed.

**Low S.** At S ≤ 10 place two newcomers at distinct uniformly sampled usable sites before any invasion. Draw links in placement order with the original forced prey link and rejection of cycles 2–6. The second newcomer sees the first. A matched control shares the frozen start, first site and first interaction draw. Only the batch advances the chain. Above 10, place one. The cutoff is a testable choice near the low peaks in the December measurements. Separately, four pairs per task start from one species on the same connected habitat. With one forced invader and no reciprocal link, the lone resident is replaced entirely. A second newcomer can leave two surviving species. The branches are named `single`, `batch`, `control`, `founder_one` and `founder_batch`. Never pool these protocols by default.

**A sweep** means one ordered attacker–prey pair within an episode, including the forced takeover on placement. Repeated and spatially separated hits by this same pair count once. This choice should be tested if spatially separate fronts matter. At the first successful non-root takeover, assign the sweep to the last sweep that changed either endpoint. At rest an untouched bond cannot be active. All sweeps on prey attacked by multiple predators are flagged as contested.

| Quantity | Numerator and denominator |
|---|---|
| q | Original prey patches touched by that pair divided by available prey patches, summed over sweeps. Freeze the patch list just before the pair's first hit. The first hit is guaranteed. `q_other` removes one guaranteed patch per sweep. `q_clear` credits the pair removing the last original site of a patch. |
| r | Sweeps taking a species' last living site divided by sweeps. One extinction receives exactly one credit. |
| s | Fraction of sweeps leaving at least one additional surviving piece of a prey patch. |
| b | Additional surviving pieces per split-producing sweep. Leave undefined when there were no splits. |
| j | Distinct other starting patches bordering sites newly taken by a sweep, counted once each while their neighbouring sites are still unchanged. Exclude the attacker and the first targeted patch. `j_third` also excludes other patches of that prey. |
| m | Child sweeps divided by sweeps. Compare `m_root` and `m_relay` to test the common branching assumption. |

Trace each prey from its first attack by any predator. Keep the pieces of its original patches that stayed occupied continuously. Undo the first removals in reverse order. A removal that separated two surviving cores earns one split credit. This attributes a contested cut once and ignores fragments that vanish. Final patches containing none of the original core count as growth on new ground. Two cores joined by new growth count as a merger, as do patches that merged by expansion before their species was attacked.

## Use the measurements in the original model

Per introduced species, let C = 1/(1−m). Estimate r directly and test qᵏ separately. Let e count erased patches beyond one per extinction, u count patches on new ground and v count mergers, all per sweep.

```text
species change      = 1 − C r
extra patch change  = C (b s − e + u − v)
earlier approximation for extra patches = C (b s − γ j)
```

For completed episodes C equals sweeps divided by introductions by construction. The expanded equations reconstruct the same data exactly. Use held-out parents to evaluate prediction. The test measures changes after complete relaxation. It does not establish that the same functions hold during a busy finite-rate trajectory.

```python
from analysis import relay_model as R
groups, *_ = R.collect("campaign")
_, curves = R.summarize(groups)
row = R.lookup(curves, S=90, F=9, p=.30, gamma=.03, arm="single")
print(R.predict(row))                   # species and extra patches per introduction
print(R.predict(row, use_gamma_j=True)) # earlier erosion assumption
```

For local analysis, copy `campaign/plan.json`, `campaign/results/` and `campaign/extra/` together.
Run `python -m analysis.relay_model campaign` to regenerate the tables, or use the
meeting download command above. The notebooks read these tables after checking the
published tasks. The portable ZIP already contains them. Set `REPLAY_DIR` only when
using another campaign. The staged starting lattices are needed to run simulations.

## Regenerate a different job

Only use this step for a new experiment. Use the primary post-split plan from a **stopped or offline** December export. It excludes the separate cell2 reruns. This example recreates the default design in an empty directory.

```bash
python tools/run_replay.py prepare --source /path/to/measure_20261202 --out new_campaign \
  --nodes 3 --starts 20 --replicas 2 --bursts 512 --low-s 10 --batch 2 --founders 4 --mode both
```

Change `--low-s` to test the cutoff, `--batch` for larger bursts, or `--mode` to `archive` or `quasi` for only one experiment. The default 800 starts give 1,600 tasks, at most 819,200 continuing quasistatic bursts, 6,400 founder pairs and 800 exact 10,000-step replays. The original snapshots remain unchanged.

# Research log: emergence of diversity in a lichen-inspired lattice ecosystem

**Current analysis** · [Results by question](analysis/meta_analysis.ipynb) · [Mathematical model](analysis/sim_manual_analysis.ipynb) · [Open tests](RESEARCH_QUESTIONS.md)

Notebook and cell references in dated entries describe the versions used at the time. The four earlier notebooks are available in Git at `e6bc201`.

This log records the project's reasoning, not its code. For each step it gives the question asked,
why it was asked, what was done, what came out, and what that changed in the understanding. The
engineering detail lives in [README.md](README.md), the analyses in [analysis/](analysis/), and the
model's source paper in [articles/emergence_of_diversity_in_a_model_ecosystem.md](articles/emergence_of_diversity_in_a_model_ecosystem.md).

## Conventions

- **Times** are local Danish time: CEST (UTC+2) until 25 Oct 2026 and CET (UTC+1) after it. A commit is
  dated by its commit time. A batch run is dated by the timestamp in its folder name, which is when it
  started. Simulation time is written as t in model time units, where M = 10⁶. One unit is
  N = L_row·L_col invasion attempts, which is 40,000 on the 200 × 200 lattice used throughout.
- **Evidence keys:**
  - `git <hash>`: a commit.
  - `nb <notebook> §n / cell n`: a notebook section or cell.
  - `run <folder>`: a run folder under `checkpoints/` (or `E:\MasterProject\checkpoints\`).
  - `session <date>`: a Claude Code session on this PC. These hold intentions stated in writing at
    the time.
  - `paper Fig. n`: Mitarai, Mathiesen & Sneppen (2012).
- **Why a step was taken** is marked as one of:
  - **Recorded:** written down at the time, in a session or a commit message.
  - **Inferred:** reconstructed afterwards from the code and the order of events. The early phases
    (Aug–early Oct) left only commit messages, so most of their reasons are inferred.
- **Status of a finding:**
  - **Established:** replicated, or seen in many independent runs.
  - **Observed:** seen in one or a few runs.
  - **Hypothesis:** proposed but not yet tested.
- **Mean species** is the time-mean of living species over the second half of a run's own span, unless
  stated otherwise. **Regimes** follow `sim_analysis.ipynb`: the series is Gaussian-smoothed over 0.2M,
  "high" holds from reaching 50 species until falling to 10, and "low" otherwise. Since 11 Nov, entries
  on the 9 Nov campaign use the mode-based lines of `campaign_analysis.ipynb` instead (D19).

---

## 0. Frame of reference

### The model

- **Lattice:** an L × L periodic lattice. Each site holds one sessile species or is empty.
- **Interaction network:** a directed matrix Γ. Each link i → j ("i can invade j") is drawn with
  probability γ when a species arrives, and links never change afterwards.
- **One time unit** is N invasion attempts. Each attempt picks a site and a neighbour. If Γ allows it,
  the neighbour is taken over.
- **Introductions:** new species arrive on random sites at an average of α·γ per time unit. A newcomer
  always gets a forced link to the species it lands on, so it takes that species' site.

This project adds three things to the model:
1. **Blocked sites:** a fraction p of the sites is permanently blocked (percolation).
2. **Largest cluster only** (from 7 Oct): usable sites outside the largest connected cluster are also
   blocked.
3. **Short-cycle rejection** (from 8 Oct): a newcomer's links are redrawn until Γ contains no directed
   cycle of length 2–6.

### What the paper claims

Mitarai, Mathiesen and Sneppen (2012) make four claims that this project tests:
1. **A transition:** for α → 0 there is a first-order transition from high to low diversity at
   γ_c ≈ 0.055. Near γ_c the system is bistable. Their Fig. 3 uses α = 0.0125, γ = 0.07, L = 200.
2. **Patchiness first:** in both directions, a change in patchiness (the number of single-species
   patches) comes before the change in diversity.
3. **Two routes to new patches:** patches form by stochastic fragmentation, either through a linear
   chain A → B → C or through the collapse of a cycle of length ≥ 4.
4. **Cycles of length 4–6 matter most:** they ran a quasistatic simulation (a newcomer arrives only once
   all invasion activity has stopped) with short cycles removed. Removing cycles of length 2–4 raised
   diversity. Removing everything shorter than 6 sent γ = 0.05 to a single species, while γ = 0.025
   stayed above one species. Their conclusion is that linear chains alone cannot keep diversity high,
   and that cycles of length 4–6 are central.

### Guiding question

*Inferred, from the order of experiments:* which mechanism creates and destroys the high-diversity
state, and can spatial structure in the habitat (blocked sites) do the job that short invasion cycles
do in the paper?

---

## 1. Timeline

### Phase I: building the model and reproducing the paper (26 Aug – 2 Oct 2026)

#### 2026-08-26 18:35: the model is implemented (`git cf2f7fd`, `git d6c185f` at 23:29)
- **Done:**
  - [sim_modules.py](sim_modules.py), a Numba kernel. Saved checkpoints include the random-number
    state, so any run can be resumed or branched into new parameters from any saved state.
  - Blocked-site (percolation) runs.
  - First runs: 200 × 200, γ = 0.1, α = 0.01; a branch from γ = 0.1 to γ = 0.2 (`run gamma_02_branch`);
    trial percolation at p = 0.2 and 0.6.
- **Why (inferred):** to have a faithful, reproducible model that can be branched mid-run. Branching
  makes it possible to ask whether an established community survives a change of parameters.

#### 2026-08-27 02:10–23:36: patchiness, animations, and the paper's Fig. 3 parameters (`git 5e6ff95`, `git 7935067`, `git f68b0b3`)
- **Done:**
  - A patch count P: four-neighbour connected regions held by one species, with periodic edges.
  - Lattice animations and the first unit tests.
  - Default parameters moved to α = 0.0125, γ = 0.07, L = 200, exactly those of paper Fig. 3.
- **Why (inferred):** the paper's central observable is P plotted against diversity D (Fig. 3), so the
  first goal was to reproduce Fig. 3.

#### 2026-08-30 20:31: first blocked-site runs (`git ab339b5`)
- **Done:** at γ = 0.07, α = 0.0125, runs at p = 0, 0.05, 0.2 and 0.5 (the p = 0 run was later
  extended to 100M).
- **Result:** means are 23.4 species (p = 0), 42.0 (p = 0.05), 64.5 (p = 0.2) and about 2,560 (p = 0.5).
  - The p = 0 run collapses and recovers repeatedly (10 recorded switches over 100M), as the paper
    describes. This reproduces the paper's bistable regime qualitatively.
  - Blocking sites raises diversity: the first sign of what became the project's main theme.
- **Later understanding:** at p = 0.5 only half the sites are usable, below the site-percolation
  threshold of about 59%. The habitat therefore breaks into many isolated pockets, and each keeps
  species of its own. The roughly 2,600 species are an artefact of fragmentation, which led to the
  largest-cluster rule (7 Oct). Its Γ matrices also made this one run's snapshots grow to 57 GB.
  The p = 0.2 count is inflated too: at its last snapshot 15 of its 64 species lived only in the 56
  cut-off sites. Both runs were removed on 5 Nov; the p = 0 and p = 0.05 runs are one cluster and stay.

#### 2026-09-15 14:18 / 17:25: faster plotting and snapshot retention (`git 3652822`, `git 5bfe5c0`)
- **Why (recorded in the commit and README):** storage was "bloating". A 100M-step run tracked every
  10,000 steps writes 10,000 snapshots: 4 GB at γ = 0.07, and 57 GB for the p = 0.5 run. Γ grows with
  the square of the number of species, about 6.8 MB per matrix at 2,600 species.
- **Done:** each run now keeps:
  - `analysis.npz`, with the full diversity and patch series;
  - its newest snapshot;
  - snapshots within ±1M of each detected regime swap.
  `tools/prune_checkpoints.py` applies the same policy to old runs.
- **Consequence:** lattices from before the capture of Phase V exist only near swaps. Watching a switch
  at fine resolution therefore needed a dedicated capture (29 Oct).

#### 2026-09-28 16:57–17:03: ladders in γ and in p (`git 8976d34`, `git 07ee0cf`)
- **Done:**
  - **γ branches at p = 0.05**, from the p = 0.05, γ = 0.07 run at t = 20M: γ = 0.071, 0.0725, 0.075,
    0.08 and 0.10.
  - **A γ ladder at p = 0:** γ = 0.075 from γ = 0.07 at t = 100M; then γ = 0.08 and 0.09 from γ = 0.075
    at t = 150M.
  - **A p ladder at γ = 0.15:** fresh 30M runs at p = 0.075, 0.1, 0.125, 0.15 and 0.2.
  - **Two branches at p = 0.15:** γ = 0.10 from the γ = 0.15 run at t = 30M, then γ = 0.30 from that
    branch at t = 80M.
- **Why (inferred):** to find where diversity is lost as γ rises, and whether blocked sites move that
  point.
- **Result:** one run per setting; means of each run's own span:

  | Setting | γ | Mean species |
  |---|---|---|
  | p = 0 | 0.075 / 0.08 / 0.09 | 7.7 / 11.8 / 4.6 (against 23.4 at 0.07) |
  | p = 0.05 | 0.071 / 0.0725 / 0.075 / 0.08 / 0.10 | 39.2 / 33.1 / 14.0 / 17.2 / 4.2 |
  | γ = 0.15 | p = 0.075 / 0.10 / 0.125 / 0.15 / 0.20 | 7.4 / 9.9 / 18.4 / 25.9 / 52.2 |
  | p = 0.15 | 0.10 / 0.30 | 45.6 / 28.1 |

- **Reading:**
  - Diversity falls as γ rises, but single runs are noisy: 0.08 came out above 0.075.
  - Blocking raises diversity steeply, even at γ = 0.15–0.3, far above the paper's γ_c.
  - **Caveat:** these runs predate the largest-cluster rule. At p ≤ 0.2 the cut-off pockets are small
    (97 of about 32,000 sites in the later p = 0.2 lattice), so a pocket artefact is unlikely. Still,
    γ ≥ 0.1 with blocking has not been repeated under the rule.
- **Later understanding (5 Nov):** the caveat was wrong. Each pocket, even a single site, keeps a
  species of its own, so the γ = 0.15 ladder counted mostly pocket species. At the last snapshots the
  largest cluster held 3–5 species for p = 0.075–0.15 and 17 at p = 0.2, against 6–62 counted. The
  p ladder and the p = 0.15 branches were removed (see 5 Nov, 14:19).

#### 2026-10-01 12:46 – 2026-10-02 14:30: counting cycles around switches (`git 56c55db`, `git ed9de9e`, `git 1297b35`)
- **Done:** `show_gamma_cycle_histogram` counts directed simple cycles in the Γ snapshots kept near
  swaps. Lengths 2–4 are counted exactly and longer ones estimated from sampled paths. It fits
  exponential or power-law curves to the counts. It was applied to collapses at γ = 0.08, p = 0.05 and
  at γ = 0.07, p = 0, and to rises at γ = 0.075, p = 0. The p = 0.05, γ = 0.0725 run was continued to
  120M (17 swaps).
- **Why (inferred):** the paper credits collapsing cycles of length ≥ 4 with creating patches. The
  question was whether Γ's cycle content differs around collapses and rises.
- **Result:** in all three runs the counts grow roughly exponentially with length, by about 2.6–2.8
  times per extra link between lengths 5 and 25. Counts above length 4 are estimates.
- **Reading (inferred, confirmed later in Phase V):** a diverse Γ always contains vast numbers of long
  cycles. A cycle in Γ is only a possibility, though; it does nothing unless its species are neighbours
  on the lattice. On 31 Oct about 80% of states turned out to be frozen, so counting cycles in Γ cannot
  by itself identify the mechanism.

### Phase II: tooling for controlled, replicated experiments (6–7 Oct)

#### 2026-10-06 11:36: replicated γ sweep with all cycles allowed (`run gamma_sweep_perc05_largest_20261006_113609_5a0ff663`)
- **Done:**
  - 12 values of γ (0.069–0.073 and 0.09–0.12) × 2 repeats, each with its own seed, 50M steps.
  - All runs branch from the p = 0.05, γ = 0.07 run at t = 20M. That lattice has 2,028 blocked sites
    (5.07%), and its usable sites already form a single cluster.
  - Run on another machine and copied to this PC on 9 Oct.
- **Why (inferred):** replicated averages on both sides of the transition seen in September.
- **Result:**
  - γ = 0.069–0.073: 24.7–42.1 species per run, with 0–23 swaps.
  - γ = 0.09–0.12: 4.4–12.5 species, with 13–41 swaps.
- **Conclusion:** with α = 0.0125 and p = 0.05 the high state is lost between γ = 0.073 and 0.09.
  **Established (24 runs).**

#### 2026-10-07 22:52: parallel runs and largest-cluster habitat (`git 9798582`)
- **Why (recorded):** "use all cores", and a "framework for ignoring stuff that isn't the largest
  cluster". A single p = 0.2 run takes about 11 hours per 50M steps.
- **Done:**
  - Parallel independent runs, each with its own reproducible seed, a `batch_plan.json` per batch, and
    resumable sweeps.
  - The largest-cluster-only habitat.
  - Regression tests that compare full trajectories, including the random-number state, against the
    original kernel.
  - A faster kernel: 1.84 × faster in phases where one species fills the lattice.
  - Two schemes for running invasion events in parallel were benchmarked and dropped, because they
    were slower (0.686 s against 0.337 s).
  - The paper itself, added to the repository as Markdown.
- **Significance:** from here on, a blocked lattice is one connected habitat, so isolated pockets can
  no longer create diversity.

### Phase III: closing the cycle route (8–19 Oct)

#### 2026-10-08 01:14–01:25: rejecting cycles of length 2–6 (`git aa9e386`, `run no_short_cycles_perc05_20261008_012527_5832a1ea`)
- **The rule:** when a species arrives, its whole row and column of Γ are redrawn until no directed
  cycle of length 2–6 exists among living species. Initial Γ matrices obey the same rule.
- **Comparison with the paper:** this matches the paper's Fig. 6 rule with cycles of length 7 and up
  allowed. Unlike the paper, it runs in the full (not quasistatic) dynamics, and it rejects length 6
  as well.
- **Why (recorded in part):** the commit calls these "noise sims". The README adds that the rule
  does not remove every cycle or "guarantee pure noise".
- **Why (inferred):** to remove the cycle route the paper calls central. What remains is fragmentation
  by chance, such as linear chains, and the question is whether that alone can sustain diversity.
- **Done:** p = 0.05, the same 12 γ values as the all-cycles sweep, × 2 repeats, run to about 33M.
- **Result:** every run sits at about 3.5–4 species (time means 3.47–3.96). Diversity is gone at every
  γ. This agrees with the paper's collapse to one species at γ = 0.05 with short cycles removed.

#### 2026-10-08 15:19: lower γ without short cycles (`run no_short_cycles_perc05_20261008_151903_7dc539e7`, `git 0ed99cb` at 16:11)
- **Done:** γ = 0.02, 0.03, 0.04 and 0.06 × 4 repeats, p = 0.05, 50M.
- **Why (inferred):** in the paper, γ = 0.025 stayed above one species with short cycles removed.
- **Result:** 3.4–4.3 species in all 16 runs. Diversity does not survive even at γ = 0.02. This is
  stricter than the paper's γ = 0.025 case, which still allowed cycles of length 6; it resembles the
  paper's finding that removing even longer cycles sends that case to one species too.

#### 2026-10-09 01:17: grid of p × γ without short cycles (`run no_short_cycles_p_gamma_20261009_011738_ef440b70`)
- **Done:** p ∈ {0.10, 0.20, 0.30, 0.50} × γ ∈ {0.03, 0.05, 0.07, 0.09}, one run each, from one
  species, 50M.
- **Why (inferred):** in September blocking raised diversity with all cycles allowed. Can blocking
  restore diversity once the cycle route is closed?
- **2026-10-09 11:14 (recorded, session):** the runs were paused because results were needed. The
  three sweeps above were plotted together in `nb sim_notebook` cells 16–21, committed on 19 Oct
  (`git d69a5b2`) after all three had finished.
- **Result:**

  | p | γ = 0.03 | 0.05 | 0.07 | 0.09 |
  |---|---|---|---|---|
  | 0.10 | 4.0 | 4.3 | 4.2 | 4.6 |
  | 0.20 | **94.5** | 11.5 | 7.7 | 7.0 |
  | 0.30 | **90.1** | 25.2 | 15.0 | 12.5 |
  | 0.50 | 2.3 | 2.3 | 2.4 | 2.3 |

  - At p = 0.5 the largest cluster is only a few hundred sites, so the habitat is effectively gone.
  - The p = 0.2, γ = 0.03 run rose by itself from about 10 to about 120 species around t = 27M.
- **Discovery:** blocking around 20–30% of the sites restores high diversity at low γ, without any
  cycle of length ≤ 6. With 10% blocked, or with 50% (the habitat falls apart), it does not.
  **Observed** (one run per cell, but p = 0.2 and p = 0.3 agree).

### Phase IV: introduction rate and link density, from established communities (21–26 Oct)

#### 2026-10-21 01:06: does the introduction rate keep diversity up? (`session 2026-10-21`, `nb sim_notebook cell 22`, `run no_short_cycles_alpha_p20_g003_20261021_011454_0f93dba1`)
- **Why (recorded):** to see whether a higher α is what keeps diversity possible.
- **Design:**
  - **Parent A:** the grid run at p = 0.2, γ = 0.03, at t = 50M with 129 species. Only α changes.
  - **α values:** 12, from 0.001 to 0.012, all below 0.0125. Each branch runs for 100M steps
    (t = 50M → 150M).
  - **Seeds:** root 6768. The grid's root, 6767, would have handed one branch the parent's own random
    sequence.
- **Follow-ups:**
  - **Repeat 2** (seed root 6769, the same parent state) was launched on 22 Oct at 00:55.
  - **Fresh runs r3–r5:** 36 runs from one species, each on its own lattice, 0 → 100M, seed 6771.
    They ran on another machine; their analysis records were copied here on 22 Oct at 23:12.

#### 2026-10-22 00:29–00:55: γ swap, to find where diversity is steady, bistable or absent (`session 2026-10-22`, `nb sim_notebook cell 23`, `run no_short_cycles_gamma_p30_from_g003_20261022_005553_5940261e`)
- **Why (recorded):** to find the γ ranges where diversity is constant, bistable and non-existent.
- **Design:**
  - **Parent B:** the grid run at p = 0.3, γ = 0.03, at t = 50M with 99 species.
  - **γ values:** 0.02, 0.03 (the control), 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07, 0.09, 0.12 and
    0.15, one run each.
  - **Redraw limit raised to 10⁷:** with short cycles forbidden, γ = 0.2 exhausts the limit of 10⁶
    redraws at once. γ = 0.15 needs about 20,000 redraws per newcomer when 99 species are alive.
- **Checked at 00:54 (recorded question):** every run simulates the largest cluster only. The effective
  blocked fraction is 20.4% for p = 0.2 (31,834 usable sites) and 31.3% for p = 0.3 (27,482 usable
  sites).
- **Side finding:** the cost of forbidding short cycles explodes with γ and with the number of
  species, which itself limits the parameters that can be reached. **Observed.**

#### 2026-10-23 10:53–15:09: the analysis notebook, and an audit of which run came from which (`session 2026-10-23`, `nb sim_analysis`, committed `git e6485f5` 26 Oct 13:35)
- **Done:** `alpha_branched_vs_fresh.ipynb`, renamed `sim_analysis.ipynb` once repeat 2 and the γ
  swap had finished.
- **Methodological discoveries:** these change how the runs may be compared.
  - Repeats r1 and r2 branch from the **same** parent state. They are sibling continuations of one
    community, not independent replicates, so averaging them is invalid.
  - No branch kept α = 0.0125, so the α sweep has no unchanged control.
  - Introductions arrive at α·γ, so changing γ also changes the arrival rate (up to 5 × at γ = 0.15).
  - Plots therefore give each run its own colour and marker and draw no group means; a mean of two
    siblings can show a value that no run ever held.
- **Results, α sweep** (`nb sim_analysis §14`):
  - **α ≤ 0.002:** all four branches stay diverse (92–113 species). Yet none of the 24 fresh runs at
    α ≤ 0.007 or α = 0.009 ever reaches 50 species. A diverse community persists here but does not
    form.
  - **α = 0.003–0.008:** 11 of 12 branches collapse, 5.4–93.0M steps after the branch.
  - **α ≥ 0.009:** branches move in both directions. At α = 0.012 all 3 fresh runs become diverse.
  - **Siblings often disagree:** at α = 0.005, 0.009 and 0.010 one branch collapses while the other
    stays diverse. Within 100M steps the outcome is largely chance.
- **Results, γ swap:**
  - **The control moves without any change:** it first collapses at 19.4M, switches 9 times, and spends
    51% of its second half in the high state (mean 38). Parent B was high for all of 25–50M.
  - **γ = 0.02** is the only value that stays diverse throughout (mean 112).
  - **γ = 0.035–0.05** keeps switching (6–22 switches).
  - **γ ≥ 0.055** holds no diverse state. From γ = 0.07 on, it collapses within 0.5–0.8M steps.
  - **At γ ≥ 0.05** the outcome matches the grid runs started from one species, so the starting state
    is forgotten.
- **Results, both experiments:**
  - No species alive at a branch point survives to t = 150M.
  - The number of introductions matches α·γ·T: the largest of 36 deviations is 2.0 √(α·γ·T).
  - Every final community with ≥ 30 species has a link density (connectance) below γ.

### Phase V: inside one switch (29 Oct – 4 Nov)

#### 2026-10-29 14:35: capturing one rise and one collapse at 1,000-step resolution (`session 2026-10-29`, `tools/run_switch_capture.py`, `run E:\MasterProject\checkpoints\switches_p0.3_a0.0125_g0.03_20261029_150918_cd0568f6`)
- **Why (recorded):** detailed videos of the low → high and high → low transitions, at p = 0.3,
  γ = 0.03, α = 0.0125, with short cycles rejected and the largest cluster only.
- **Design:**
  - Continue the γ = 0.03 control of the γ swap from t = 150M with its own saved random-number state,
    so this is the same trajectory.
  - Keep every state 1,000 steps apart. Stop 2M steps after the first collapse that follows a rise,
    using the notebook's regime rule; a switch counts once the run is 0.8M past it.
  - Verified that saving often and splitting the run into segments leave the trajectory unchanged.
- **Outcome:** started at 15:09. It kept 18,631 states over t = 150–168.63M (6.4 GB on E:) and ran at
  about 4.3M steps per hour.

#### 2026-10-31 00:31–00:56: analysis of the switch (`session 2026-10-31`, `nb analysis/switch_analysis.ipynb`, `analysis/switch_features.py`)
- **Done:** the notebooks moved to `analysis/`. Five lattice snapshots were chosen from the smoothed
  species curve:

  | # | Snapshot | t | Species |
  |---|---|---|---|
  | 1 | before the rise | 153.08M | 13 |
  | 2 | steepest rise | 154.61M | 65 |
  | 3 | peak | 156.29M | 120 |
  | 4 | steepest collapse | 163.95M | 83 |
  | 5 | low after the collapse | 166.74M | 4 |

- **Findings, rise (153.08 → 156.28M):**
  - The largest patch breaks up first, from 62% to 34% of the sites (half-way at 154.25M). The patch
    count follows (half-way at 154.29M), and species come last (half-way at 154.69M). For this rise,
    the paper's "patchiness first" holds.
  - Arrivals stay at about 377 per 1M steps, so the rise comes from fewer losses.
  - The share of newcomers that survive 0.1M steps goes from 7–26% before the rise to 44% during it.
- **Findings, establishment:** a newcomer survives 0.1M steps in 39% of cases when the largest patch
  covers under 20% of the sites, against 14% when it covers over 80%. By phase: 18% before the rise,
  32% while high, 17% after the collapse.
- **Findings, the two states:**
  - **The low state is a succession of sweeps:** the species holding the most sites changes 229–249
    times per 1M steps.
  - **The high state is a fast flow of newcomers:** none of the 13 species at snapshot 1 is alive at
    the peak, and 73% of the 120 species at the peak arrived within the previous 1M steps.
- **Findings, collapse (163.51 → 166.74M):** patchiness leads only at the start. Patches fall fastest at
  163.71M and species at 163.95M. Over the whole collapse, though, species are half-way down (164.49M)
  before patches are (164.87M), and before the largest patch has grown back from 35% to 72%.
- **Findings, cycles:**
  - A strongly connected component of 10 or more species (the species on a shared directed cycle) first
    appears at 154.20M, with 36 species. That is close to 1/γ ≈ 33, where a random network forms one.
  - At equal species count, fewer species lie on a cycle during the collapse than during the rise.
  - About 80% of states are frozen: no boundary allows any invasion.
- **Interpretation (hypothesis):** a feedback through the introduction rule.
  - A newcomer replaces the patch it lands on.
  - On a fragmented lattice, most newcomers land on a small patch of a species that has other patches.
    The newcomer is added rather than swapped in, and its small territory is unlikely to be hit by the
    next arrival. Fragmentation raises diversity, and more species keep the lattice fragmented.
  - Consolidation runs the same loop in reverse.

#### 2026-10-31 03:01–03:20: videos at 1,000-step resolution (`tools/render_switch_videos.py`; `rise.mp4`, `collapse.mp4`)
- **Observation:** a newcomer can sweep through a large patch in under 1,000 steps. At this spacing,
  sweeps show as jumps from one frame to the next, so the mechanism needs every single step.

#### 2026-10-31 17:11–17:36: every-step replays around the rise (`steps_000153951500.mp4`, `steps_000154500000.mp4`, `steps_000155000000.mp4`)
- **Method:** each window is replayed in memory from the nearest kept state, which stores the
  random-number state. Every replayed step that lands on a kept state matched it exactly.
- **Discovery:** the jump in patches at 153.951M is the paper's linear chain A → B → C, with each link
  confirmed in Γ.
  - Species 57627 holds 78% of the lattice in one patch.
  - A newcomer, 57633, sweeps into it (from 1,879 to 16,710 sites).
  - An older species, 57563, can invade the newcomer but not 57627. It follows right behind the
    newcomer's front (from 4,289 to 14,809 sites).
  - Remnants of 57627 survive as islands. Patches climb from about 280 to over 500, and the newcomer is
    extinct by 153.952M.
- The windows at 154.5M and 155.0M are mostly frozen.

#### 2026-10-31 17:46–18:06: every-step replays in the collapse (`steps_000164030500.mp4`, `steps_000164276500.mp4`, `steps_000165631500.mp4`)
- **A, extinction burst at 164.0305M:** a newcomer starts a relay through 6 species in turn. The last
  holds about 69% of the lattice, and 9 older species die as the relay passes.
- **B, the largest loss of patches at 164.2765M** (877 → 647 patches): two relays, each started by a
  newcomer. Islands are erased as the relays pass.
- **C, near-monoculture at 165.6315M:** a newcomer that can invade both remaining large species takes
  98% of the lattice.
- **Synthesis (Observed, 4 events):** both directions run as relays down chains of invasion links. What
  differs is the follower:
  - If the follower cannot invade the original species, remnants survive as islands: fragmentation,
    as in the rise.
  - If each follower takes over the ground in turn, islands are erased: consolidation, as in the
    collapse.

#### 2026-11-04: consolidation (`git 7340282`, `git 4332c16`)
- The capture, analysis and video tools were committed.
- Two tests that failed only because the Windows temp folder had two spellings were fixed; 168 of 168
  tests pass.
- This log was started.

#### 2026-11-04 14:08: the "wave" at t = 153,949,554 is a chain, not a 2-cycle (`session 2026-11-04`, every-step replay)
- **Why (recorded):** in the rise videos, a newly introduced species seemed to move through another
  species like a wave. That suggested a 2-cycle: two species that can each invade the other.
- **Done:** replayed every step from t = 153,947,954 to 153,951,153 from the kept states. Every replayed
  step that landed on a kept state matched it exactly. Γ was then read at 153,949,554.
- **Result:**
  - **No cycle at all:** none of the 28 living species can invade each other (no 2-cycles), and no
    species lies on any directed cycle. Connectance is 0.032 (γ = 0.03).
  - **The wave is a linear chain, 57627 → 57632 → 57538:**
    - The newcomer 57632 arrived at 153,949,351 on 57538, which held 71% of the sites.
    - 57632 invades 57538 through its forced link, and the older species 57627 invades 57632.
    - 57627 cannot invade 57538, and 57538 cannot invade either of them.
  - **The band:** 57632 is a band eaten from behind as it advances. It never held more than 4,331 sites
    and was extinct by 153,950,025, 674 steps after it arrived.
  - **The outcome:** 57627 went from 2,480 to 21,564 sites (78%). 57538 fell from 19,422 to 355 sites,
    which survive as 62 islands (16 before). Total patches went from 237 to 285.
  - **Consequence for the rise:** this relay made 57627 dominant. The next relay
    (57563 → 57633 → 57627, from 153,951,020) broke 57627 up in turn. The rise therefore starts with two
    back-to-back chain relays, each leaving islands of the species it passes over.
- **Why 2-cycles cannot occur here:** the newcomer's forced link to the species it lands on is set
  before the short-cycle check (`sim_modules.py`, introduction step). A newcomer whose prey could invade
  it back would be redrawn, so in these runs any travelling band is a chain, or a cycle of length ≥ 7.
- **Follow-up, 14:43: a re-render coloured by age**
  (`videos/steps_000153951500_age_highlight_57538_57627_57632.mp4`).
  - **Why (recorded):** with colours set by species ID, species could look alike. The request was a
    gradient that follows age, older on the left and newer on the right, with the three species above
    standing out.
  - **Colours:** hue runs from violet (oldest) to pink (newest), and lightness cycles over three levels
    so species of neighbouring ages differ.
  - **Highlighting:** 57538 (cyan), 57627 (red) and 57632 (magenta) are drawn at full colour, and all
    other species are faded.
  - **What it shows:** the magenta band moves through the cyan with red close behind. It is visible
    from 0:24 to 0:35.

#### 2026-11-05 11:29–12:40: one snapshot per million, gathered for the move to another machine (`session 2026-11-05`, `tools/prune_checkpoints.py`, `MS.recreate_checkpoint`)
- **Why (recorded):** the work moves to another environment. The request was to collect every
  checkpoint on this PC into one folder and one zip for Google Drive. Only one snapshot per million
  steps is kept, and the others are rebuilt from the saved random state when needed.
- **Done:**
  - All checkpoints on this PC are in two places: the project's `checkpoints/` (29 folders, 67 GB)
    and the switch capture on `E:` (7.4 GB). The only other copies are old runs in the Recycle Bin
    and a scratch run, which were left out.
  - `tools/prune_checkpoints.py` was rewritten. It used to keep snapshots around swaps; it now
    works per folder (run, batch job or capture segment) and keeps the first snapshot of each whole
    million plus the newest. Missing patch counts are recorded before a snapshot goes. It can thin
    in place (`--apply`), or copy the thinned folders into one folder and zip them
    (`--into … --zip`).
  - `MS.recreate_checkpoint` rebuilds a removed snapshot by replaying from the newest earlier one in
    its folder.
  - The video tool and `switch_analysis.ipynb` now replay states the capture no longer keeps.
    `features.npz` is protected from being rebuilt out of a thinned capture.
- **Result:**
  - **Replay is exact for every run family.** One check per folder, 155 in all, replayed from a kept
    snapshot to the next removed one. Lattice, Γ, species, histories and random state matched every
    time. This covered the early single runs, percolation, largest cluster, the no-short-cycle
    grids, the α and γ branches and the capture segments.
  - **Cost:** replay runs at 1,300–1,800 time units per second, so any snapshot is at most about
    13 minutes from its million.
  - **Size:** 875 MB of the 68.9 GB of snapshots are kept. With the analysis records, plans, capture
    series, features and videos, the copy holds 2,434 files (1.8 GB). `checkpoints.zip` is
    936 MB, and every entry's checksum was tested. The originals were left in place.
- **What it changes:**
  - Analyses that read many snapshots (lattice animations, Γ cycle counts summed over snapshots, the
    zoom on a swap in `sim_analysis`) see one snapshot per million unless states are rebuilt.
  - The capture's 1,000-step series and per-state features are kept whole, so its curves and
    statistics do not change.

#### 2026-11-05 14:19: September runs with cut-off pockets removed (`session 2026-11-05`)
- **Why (recorded):** runs from before the largest-cluster rule are "de facto wrong" and are to be
  redone. The alternative considered was to cut each run down to its largest cluster after the fact.
- **Checked:**
  - 21 run folders predate the rule; their snapshots carry no `largest_cluster_only` field. Blocked
    sites never change, so one snapshot gives each run's habitat.
  - **12 already form one cluster**, so the rule would have produced exactly the same run: every
    p = 0 run (`base_run`, `gamma_02_branch`, γ = 0.07–0.09) and every p = 0.05 run (γ = 0.07–0.10).
    They were kept.
  - **9 have usable sites outside the largest cluster.** At their last snapshots:

    | Run | Cut-off sites | Species in the largest cluster | Species only in pockets |
    |---|---|---|---|
    | γ = 0.07, p = 0.2 | 56 | 49 | 15 |
    | γ = 0.07, p = 0.5 | 19,556 | 1 | 2,603 |
    | γ = 0.15, p = 0.075 | 3 | 3 | 3 |
    | γ = 0.15, p = 0.10 | 4 | 3 | 4 |
    | γ = 0.15, p = 0.125 | 17 | 3 | 16 |
    | γ = 0.15, p = 0.15 | 24 | 5 | 21 |
    | γ = 0.15, p = 0.2 | 56 | 17 | 45 |
    | γ = 0.10, p = 0.15 (branch) | 24 | 25 | 24 |
    | γ = 0.30, p = 0.15 (branch) | 24 | 3 | 24 |

- **Why they were not repaired:**
  - The species and patch series were counted over the whole lattice every 10,000 steps, while
    snapshots exist only at some times. Cutting the snapshots down cannot correct the series.
  - A recount would mean replaying each run from its start and counting only the largest cluster:
    470M time units, roughly 70–100 CPU hours. Two runs no longer have their start state (γ = 0.07,
    p = 0.5 and γ = 0.15, p = 0.10; first snapshots at 8.65M and 29M).
  - Even that would not be the rule's model. The old runs spread introductions over every usable
    site, pockets included, so the largest cluster received 99.8% of them at p = 0.2 but only 2% at
    p = 0.5.
  - They are single runs that are to be redone anyway.
- **Done:**
  - The 9 runs (1.8 GB) were moved out of `checkpoints/`, and their thinned copies out of
    `E:\MasterProject\export`, into folders named `delete_me_pre_largest_cluster_runs` on D: (beside
    the project) and on E:, to be deleted.
  - The export and `checkpoints.zip` were rebuilt without them: 843 MB of 67.1 GB of snapshots kept,
    146 replay checks all exact, 2,370 files (1.8 GB), and a 933 MB zip with every checksum tested.
  - `nb sim_notebook` no longer loads or plots them.
- **What it changes:**
  - D3 is withdrawn. Whether blocking raises diversity when all cycles are allowed is open again.
  - The 28 Sep caveat that a pocket artefact was unlikely was wrong. Every pocket keeps a species of
    its own, however small it is.

### Phase VI: a queued campaign for the open questions (9 Nov –)

#### 2026-11-09 16:14: 45 runs aimed at Q3, Q4, Q5, Q7 and D3 (`session 2026-11-09`, `tools/run_campaign.py`, `run E:\MasterProject\checkpoints\campaign_20261109_161426_f78322dc`)
- **Why (recorded):** "what is low hanging fruit for simulations we can start now, for inspection
  later to get information on some of our questions?", then "Write a launcher / tool and just start it."
- **Machine budget:** this PC has 16 physical cores (32 logical).
  - Batch file times on it show that 16 workers ran about 5M steps per hour per run, about 80M/h in
    all.
  - 24 workers ran 2.7–3.4M/h per run, with no more steps in total.
  - The campaign therefore uses 16 slots.
- **Tool:** `tools/run_campaign.py` queues every run as its own child process: a one-job batch, or an
  exact continuation. A freed slot goes to the next run in the plan. A run that stops with an error
  restarts from its newest checkpoint.
- **Design,** in launch order. All runs use short-cycle rejection (2–6) unless stated, and the
  largest cluster only.

  | Group | Question | Runs | Settings | Compare with |
  |---|---|---|---|---|
  | `q4_extend_low_alpha` | Q4 | 4 | α sweep r1/r2 at α = 0.001 and 0.002, continued exactly from 150M to 350M | the same runs to 150M |
  | `q5_fixed_rate_from_B` | Q5 | 4 | parent B, γ = 0.04, 0.05, 0.07, 0.09, with α·γ held at 3.75×10⁻⁴; 100M | γ swap |
  | `q5_raised_alpha_from_B` | Q5 | 4 | parent B, γ = 0.03, α = 0.0167, 0.0208, 0.0292, 0.0375 (the γ swap's arrival rates at those γ); 100M | γ swap control |
  | `q7_threshold_p0` | Q7 | 6 | fresh, p = 0, γ = 0.025 and 0.05 × rejecting none, 2–4 or 2–5; 50M | paper Fig. 6 |
  | `d3_all_cycles_redo` | D3 | 7 | fresh, all cycles allowed: γ = 0.15 at p = 0; γ = 0.07 and 0.15 at p = 0.1, 0.2, 0.3; 50M | `gamma_07_alpha_0125` (p = 0) |
  | `q4_alpha_control_from_A` | Q4, D7 | 2 | parent A, α = 0.0125 (the missing control), siblings; 100M | α sweep |
  | `q4_low_alpha_from_B` | Q4 | 2 | parent B, α = 0.001 and 0.002; 100M | α sweep (parent A) |
  | `q3_p_ladder_g003` | Q3, Q2, D6 | 16 | fresh, γ = 0.03, p = 0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4 × 2 independent seeds; 100M | grid (one run per cell) |

- **Seeds:** root 6772. Run k of the plan uses base seed 6,772,000 + k. Continuations keep their own
  saved random state.
- **Checked before launch:**
  - Parents A and B match the fingerprints recorded in the α-sweep and γ-swap plans.
  - On a 20 × 20 test campaign, a continuation equalled the uninterrupted run in lattice, Γ, random
    state and history.
- **Expected cost:** 4,250M steps, about 53 h at 16 slots if every run made 5M/h.
  - The first 5 minutes ran slower: 3.6–3.8M steps per hour for the diverse branches and
    continuations, and 5.5–6.4M/h for the fresh runs. That is about 67M/h in all.
  - At that pace the campaign takes about 63 h, and the 200M continuations alone take about 52 h.
- **Caveats:**
  - Arm A of Q5 lowers α, and α = 0.003–0.008 collapsed on its own on parent A (D7). Arm B, which
    raises α at fixed γ, is therefore the cleaner test.
  - Fresh p = 0.2 runs took 28–93M to first rise, so a fresh run that never rises within 100M is not
    proof that its p cannot hold diversity. The time to first rise should be recorded.
- **Not in the campaign:**
  - Q1 and Q6 need the relay classifier, not more CPU. The unthinned γ-swap originals on D: still
    keep states every 10,000 steps within ±1M of about 40 switches, and the new runs keep the same
    windows around their own switches.
  - The quasistatic half of Q7 needs new code.

#### 2026-11-11 10:42: first analysis of the finished campaign runs (`session 2026-11-11`, `nb campaign_analysis`)
- **Why (recorded):** "I would like you to create a notebook with a lean analysis of the runs that have
  already finished, with space for more analysis when the other runs finish."
- **What was done:**
  - 27 of 45 runs were done at 10:31. Q5, Q7 and D3 are complete, Q4 has 4 of 8 runs and Q3 has 2
    of 16.
  - `analysis/campaign_analysis.ipynb` has one part per question: the question, how it was tested,
    figures, and a short conclusion.
  - `analysis/campaign_runs.py` opens only runs that the campaign status marks done.
  - Regimes and windows follow `sim_analysis.ipynb`: high from 50 until 10 species (smoothed), with
    means over the second half of each run.
- **Q5 (complete):** the branches from parent B separate link density from arrival rate.
  - **Raising only the rate** (γ = 0.03, α raised to the γ swap's rates) kept all 4 runs high for the
    whole of 50–100M, at a mean of 68–87 species. The unchanged control had 38 species and was high
    51% of the time.
  - **Raising only γ** (α·γ held at 3.75×10⁻⁴) lost diversity as the γ swap did.
    - At γ = 0.07 and 0.09 the collapse came within 1.1M and 0.6M (γ swap: 0.6–0.8M).
    - At γ = 0.04 and 0.05 the means were 13 species, against 49 and 30 in the swap.
- **Q7, threshold half (complete):** fresh runs at p = 0 over 50M.
  - Only γ = 0.05 with all cycles allowed became diverse. It rose at 31.6M and was high for 74% of
    25–50M, at a mean of 67 species.
  - Rejecting 2–4 or 2–5 at γ = 0.05 kept the runs at a mean of about 3 species. So did every rule at
    γ = 0.025, and 2–6 at γ = 0.03 (the p-ladder runs at p = 0).
  - In the paper's quasistatic runs, rejecting 2–4 raised diversity.
- **D3 redo (complete):** all cycles allowed, largest cluster only.
  - At γ = 0.15 the mean was 3.5, 5.4, 11.2 and 17.5 species at p = 0, 0.1, 0.2 and 0.3, all in the
    low regime.
  - At γ = 0.07, the runs at p = 0.1–0.3 never fell below 34 species after their first rise. Their
    means were 45, 52 and 53.
  - The p = 0 run (D1) dropped to about 3 species three times in 50M.
- **Q4 (preliminary):**
  - The extensions of r2 at α = 0.001, r1 at 0.002 and r2 at 0.002 collapsed to a single species, at
    185M, 233M and 264M.
  - Parent B's branch at α = 0.002 collapsed within 6M.
- **Q3 (preliminary):** at p = 0 both seeds stayed at a mean of 3 species for 100M.
- **Interpretation:**
  - γ hurts through link density; more arrivals at the same γ help (D17).
  - At p = 0 in the full dynamics, even cycles of length 2–4 seem needed for diversity to emerge
    (D18). The rejection threshold alone does not explain the gap to the paper.
  - D3 survives in a weak form (D16).
  - The low-α persistence of D7 looks like slow decay rather than bistability, pending the α = 0.0125
    controls.
- **Caveats:**
  - Mostly one run per cell.
  - The fixed-rate arm of Q5 also lowers α, to 0.004–0.009.
  - Q7 starts from one species, whereas the paper started from a diverse state with Γ cleared.
  - 50M is short for a fresh rise at γ = 0.025.

#### 2026-11-11 11:30: high and low states from the modes of alike runs (`session 2026-11-11`, `nb campaign_analysis §1`)
- **Why (recorded):**
  - "the classification of high and low state is a bit outdated. I think we should redefine it
    better."
  - "maybe we can over all the alike runs, identify modes, and then take 0.5*M1 where M1 is the highest
    mode as the crossing line into high state, and the same for low state as defined in the paper."
  - "high and low state is not correctly identifies from me just looking at the plots" (part 3, the
    D3 redo).
  - The user added three papers in `articles/` and pointed to Hofer & Sneppen (2024). The mode rule
    itself is in Uekermann, Mathiesen & Mitarai, Phys. Rev. E 95, 032409 (2017), §III B. They enter
    the high state above 0.5·m and leave it below 0.1·m, where m is the high mode of the frozen
    boundary length.
- **What was done:** the same rule, applied to living species, since our runs do not record the
  frozen boundary length (`analysis/campaign_runs.py`).
  - **Pools:** all 183 finished runs (the campaign and the earlier batches) are pooled by γ, p and
    cycle rule, over α, seed and parent. That gives 70 pools.
  - **Modes:** peaks of each pool's smoothed distribution holding at least 5% of the samples, with a
    dip of at least 10% between them.
  - **Own lines:** a pool whose low mode lies below 0.1·M1 uses in > 0.5·M1 and out < 0.1·M1.
  - **Borrowed lines:** other pools take the lines of the nearest such pool with the same cycle rule
    (same p, else same γ). With no such pool, they are "low only" or "unresolved".
- **Result:**
  - Low modes sit at 1.5–3 species everywhere.
  - High modes: 108 for parent A's setting, 83 for parent B's, 84 with all cycles at γ = 0.05 (p = 0),
    and 36–40 with all cycles at γ = 0.07–0.09.
  - The new lines are close to the old ones for parents A and B (in 54 and 41, out 11 and 8). With all
    cycles at γ ≥ 0.07 they are much lower (in 18–20, out 3.6–4).
- **Changes to the 10:42 entry:**
  - The D1 run is high for 86% of 25–50M (old lines: 16%).
  - The Q5 control is high 64% of its second half (old: 51%).
  - At γ′ = 0.04–0.05 the γ swap is high 65–84% and the fixed-rate arm 9–15%. So the arrival rate
    sets the time spent high, as Uekermann et al. found for α.
  - At γ = 0.15 with all cycles, p = 0.2 and 0.3 are unresolved. Each is a single run at 11–17
    species, and no alike run shows both states.
  - The other conclusions stand.
- **Caveat:** the paper found the frozen boundary length a steadier measure than the species count.
  Recording it would need a change to the simulator.

#### 2026-11-12 10:47: a mathematical frame for the switches (`session 2026-11-12`)
- **Why (recorded):** "how I can model this lichen model mathematically, I am mostly concerned about
  these dynamics of switches between high and low diversity states." `RESEARCH_QUESTIONS.md` also asks
  why switches are sharp rather than a random drift of diversity.
- **Done:** no new runs. The findings above and the papers in `articles/` were read for a reduced
  model. Two checks reuse numbers already in this log.
- **Proposed frame (hypothesis):**
  - Count time in arrivals, n = α·γ·t (375 per 1M at α = 0.0125, γ = 0.03). About 80% of states are
    frozen (D14), so each arrival is close to one self-contained event.
  - Describe the state by the species count S and a fragmentation coordinate F: the largest patch's
    share, the patch count, or the frozen boundary length. One variable cannot give different rise and
    collapse paths (D11, paper Fig. 3B).
  - Each arrival is one of a few events: an addition on a small patch, a clean sweep of the dominant
    patch, a relay that leaves islands, a relay that erases them, or a second arrival during a sweep.
    Their probabilities give a drift and a noise in (S, F).
  - The fragmentation loop of 31 Oct (fragmentation → additions → species → followers → islands) can
    give the drift two stable zeros with an unstable one between them. A switch is then a noise-driven
    escape: dwell times are long and memoryless, transits short, and the paths up and down differ.
  - Dimensionless groups: γ, γ·S, the overlap ε = α·γ·τ_sweep (Uekermann's α·L scaling, since
    τ_sweep grows with L), the blocked fraction against the percolation limit of about 0.41, and the
    system size.
- **Check 1, the arrival clock.** High-state lifetimes counted in arrivals:
  - α = 0.001: 4,050 (collapse 135M after the branch). α = 0.002: 10,980 and 12,840.
  - α = 0.0125, the γ-swap control from parent B: first collapse after 7,275. Parent B at α = 0.002:
    under 360.
  - Counted in arrivals, the low-α communities did not outlast the control. D7's persistence may be
    mostly the slower clock (hypothesis: few runs, two parents).
- **Check 2, the level of the high state.** γ·S_high = 2.5–4.2 for every high mode in D19, while
  S_high itself spans 36–108 species (D20).
- **What it changes:** the relay classifier of Q1 and Q6 would also measure the per-arrival event
  probabilities that the frame needs. See Q8.

#### 2026-11-12 10:56: campaign finished; Q3 and Q4 answered (`session 2026-11-12`, `nb campaign_analysis §5–6`)
- **Why (recorded):** "All runs have finished now, so finish the analysis in the notebook, and
  furthermore reduce the amount of text and prints in that notebook."
- **What was done:**
  - All 45 runs were done by 10:01, and the scheduler closed at 10:39 with none failed.
  - `campaign_analysis.ipynb` was re-run on all 201 finished runs (74 pools). Its printed tables were
    removed and its text shortened; part 1 now gives each pool's lines beside its distribution.
  - Q4 gained a panel of the time high before the first collapse, counted in arrivals (α·γ·t, as
    proposed at 10:47). Q3 gained the time spent high, the level while high (as counted and scaled by
    √area) and the time to the first rise.
  - The ladder runs joined parent B's pool (γ = 0.03, p = 0.3, now 10 runs). Its high mode moved from 83
    to 85 species and its lines to in 42, out 8.5. The γ swap at γ′ = 0.05 is now high 64% of its second
    half (was 65%); the other numbers of 11 Nov stand.
- **Q4 (complete):** all branches were made at 50M; a collapse is the first fall below the exit line.
  - At α ≤ 0.002, 4 of 6 communities collapsed to 1–2 species, 6–213M after the branch: parent A r2 at
    α = 0.001 (at 185M), r1 and r2 at 0.002 (233M, 263M), and parent B at 0.002 (56M). Parent A r1 at
    α = 0.001 was still high at 350M, and parent B at α = 0.001 at 150M.
  - None of the four came back in the 87–165M that followed.
  - The α = 0.0125 controls: parent A s1 collapsed at 127M (7 species at 150M), and s2 stayed high to
    150M. Parent B's control collapsed at 70M and rose again four times, each within 1–14M.
  - In arrivals, the low-α collapses came after 370–12,800 arrivals (still high: 3,000 and 9,000). The
    controls collapsed after 7,400 (parent B) and 28,700 (parent A s1); s2 was still high at 37,500.
    This settles the open item of 10:47: parent A's low-α branches collapsed after 4,000–12,800
    arrivals, its controls after 28,700 or more.
- **Q3 (complete):** fresh runs at γ = 0.03 with lengths 2–6 rejected, 100M, two seeds per p.
  - p = 0 and 0.1: neither seed rose; means of 3–5 species.
  - p = 0.15–0.35: every seed rose. Share of 50–100M high, seeds 1 and 2: 0% and 90% at p = 0.15 (seed 1
    was high from 11M to 44M), 87% and 29% at 0.2, 41% and 100% at 0.25, 51% and 60% at 0.3, 40% and
    76% at 0.35.
  - p = 0.4: neither seed rose. The largest cluster had 12,816 and 19,991 sites (about 27,500 at
    p = 0.3), with means of 11 and 16 species. The blocked-site percolation threshold is about 0.41.
  - Median species while high: 104–119 at p = 0.15–0.2, 91–106 at 0.25, 66–71 at 0.3 and 29–31 at 0.35.
    Scaled by √(40,000 / sites): 113–133, 105–123, 80–85 and 37–39.
  - First rise: after 11–42M at p = 0.15–0.2, and 1.3–12M at 0.25–0.35.
  - New pools: p = 0.15 (high mode 113; in 56, out 11.3) and p = 0.25 (92; in 46, out 9.2). p = 0, 0.1,
    0.35 and 0.4 borrow the lines of p = 0.15 or 0.3.
- **Interpretation:**
  - Q4: the high state is metastable at every α. Low α does not stabilise it; it slows the clock and
    removes the way back (D22). The hysteresis of D7 lies in the way up, not in a second stable state.
  - Q3: a window of p = 0.15–0.35 rather than a sharp optimum (D21). The level of the high state falls
    with p faster than √area, while rises come sooner.
  - At fixed γ = 0.03, γ·S_high falls from 3.4 to 2.6 over p = 0.15–0.3 (about 0.9 at 0.35), so the
    1/γ scaling of D20 leaves a strong dependence on p.
- **Caveats:**
  - Two seeds per p, and one or two runs per Q4 cell. Time spent high differs as much between seeds as
    between settings.
  - At p = 0.35 the runs flicker between about 10 and 80 species with no separate high mode, so their
    % high and level while high rest on the lines borrowed from p = 0.3.

#### 2026-11-17 16:01–16:16: every checkpoint in one zip, campaign included (`session 2026-11-17`, `tools/prune_checkpoints.py`)
- **Why (recorded):** the project moves to another PC. The request was one clean zip of every
  checkpoint on this PC, those on `E:` included, placed in `checkpoints/`.
- **Done:** `tools/prune_checkpoints.py "checkpoints/*" "E:/MasterProject/checkpoints/*" --into
  E:/MasterProject/export_20261117/checkpoints --zip`. A new folder was used so nothing from the
  5 Nov export could slip in. The zip was then moved to `checkpoints/checkpoints_20261117.zip` and
  every entry was tested again there. The sources were left untouched, and every patch count was
  already recorded.
- **Result:**
  - 22 top folders: the 20 on D:, the campaign of 9 Nov and the switch capture.
  - 1.3 GB of the 102 GB of snapshots are kept. The campaign kept 1,055 of 86,498 snapshots.
  - All 191 replay checks were exact.
  - The zip holds 3,565 files (2.2 GB unpacked) in 973 MB.
- **What it changes:** on the other PC, unzip at the project root. `analysis/campaign_runs.py`
  (`CAMPAIGN`, `CHECKPOINTS`) and the `CHECKPOINTS` cell of `sim_analysis.ipynb` still point at
  this PC's absolute paths.

#### 2026-11-18 13:40: a one-variable drift model built from the two loops (`session 2026-11-18`)
- **Why (recorded):** "how I can begin creating a mathematical model for this lichen simulation."
  The starting idea was stated as two loops:
  - followers create patches and patches create diversity, which happens more often at high
    diversity;
  - a dominant species lands and clears out patches, which happens more often at low diversity;
  - both happen in either state, "so given enough time the counter feedbackloop will happen enough
    for a system switch". The two loops are to be described in more depth afterwards.
- **Done:** no new runs. The model was worked out step by step in a tutoring session, starting from
  the one-variable core of the 12 Nov frame.
- **The model (hypothesis):**
  - **Clock and state:** arrivals, n = α·γ·t, and the species count S.
  - **Bookkeeping:** each arrival adds exactly one species, because a newcomer always takes the site
    it lands on. Every extinction, the newcomer's own included, counts as a loss. The drift is then
    f(S) = E[ΔS per arrival | S] = 1 − c(S), with c(S) the mean extinctions per arrival.
  - **Cascades:** a sweep is one species taking over the ground of one prey species. Each sweep sets
    off m new sweeps on average (a branching process), so a cascade holds 1/(1 − m) sweeps on
    average. m depends on S only through γ·S and reaches 1 at γ·S = K.
  - **Islands:** a sweep wipes its prey out with probability r (0 ≤ r ≤ 1); otherwise the prey keeps
    islands. Hence c(S) = r(S) / (1 − γS/K).
  - **With r constant:** one stable crossing, at γ·S* = K(1 − r). It does not depend on γ, which is
    the 1/γ scaling of D20. The drift of γ·S_high with p (3.4 → 2.6 over p = 0.15–0.3) must then sit
    in K, r or both.
  - **With r(S) falling:** r near 1 while the lattice is one big patch, dropping as it breaks up, and
    levelling off at a floor above 0. Then c starts at 1, rises, dips below 1 and rises to infinity
    at S_c = K/γ. That gives three fixed points:
    - a stable low state near S = 1, where sweeps on an unfragmented lattice remove whole species;
    - an unstable point where fragmentation pulls r down (the fragmenting loop);
    - a stable high state where cascades take over.
  - **Bistability is not guaranteed:** three fixed points need r(S) to fall fast enough in the
    middle. This may be why some settings never reach a high state (hypothesis, not tested).
- **What it changes:**
  - The fragmenting loop enters as a fall in r, inside the loss term, rather than as a gain.
  - r(S) (the share of sweeps that leave no islands) and m(S) (new sweeps per sweep) can be measured
    with the relay classifier of Q1 and Q6. The level of the high state alone cannot separate K and
    r, since it fixes only K(1 − r) ≈ 3.
- **Still open:** the noise σ²(S) and the escape times (the "given enough time" part); the low fixed
  point in detail; a second variable F for patchiness first (D11).

#### 2026-11-18 16:06: noise and escape from a well; where the session stopped (`session 2026-11-18`)
- **Why (recorded):** after the 13:40 entry the next step chosen was noise and switching: the "given
  enough time the counter feedbackloop will happen enough" part of the starting idea. The session ran
  as tutoring, "slowly, I dont want the answear given, just point me in the right direction".
- **Worked out:**
  - **Why noise is needed:** the drift alone never switches, since it always pushes back into the
    well. Switches come from the scatter of single arrivals: ΔS = 1 − (extinctions), with mean f(S)
    and variance σ²(S).
  - **What a collapse needs:** a run of large losses that carries S from S* down to S_u against the
    drift. Past S_u the drift finishes the job.
  - **What sets the odds:** escape is harder with a larger distance d = |S* − S_u| and a stronger
    drift |f|, and easier with larger noise σ². Parameters act only through these features. In
    arrivals, α drops out to first order (it converts arrivals into t), though D22 suggests there is
    more to it.
  - **One number:** the units (f in species per arrival, σ² in species² per arrival, d in species)
    combine into d·|f|/σ². This is the barrier ΔU. For varying f and σ², ΔU = ∫ 2|f|/σ² dS from
    S_u to S*, the same integral as in P(S) ∝ exp(∫ 2f/σ² dS).
  - **Step 1, a run of bad luck (done):** k unlucky arrivals in a row, each with probability q, have
    a chance q^k, so the mean wait is (1/q)^k. The depth adds while the wait multiplies.
  - **Step 2, real step sizes (done):**
    - Over N arrivals, ΣΔS ≈ Normal(N·f, N·σ²), because variances of independent arrivals add.
    - Escape needs ΣΔS ≤ −d, so the noise must supply d + N·f. That gives
      P_N ≈ exp(−(d + N·f)² / (2N·σ²)).
    - The exponent is smallest at N* = d/f, where P* ≈ exp(−2·d·f/σ²) = e^(−ΔU).
    - Worked example: d = 30, f = 0.1, σ² = 1 gives N* = 300 and ΔU = 6.
- **Where the session stopped (to resume on another PC):**
  - **Step 3, the waiting time:** presented in outline but not worked through. Each arrival has
    about the same small chance C·e^(−ΔU) of starting a successful escape. The time in a well is
    then memoryless, P(T > n) ≈ e^(−n/τ) with τ ≈ C⁻¹·e^(ΔU) (Kramers' escape rate). Q8's first test,
    exponential dwell times, comes from this.
  - **Question posed, not yet answered:** an escape lasts about N* = d/f arrivals, while the wait
    before it is about e^(ΔU) arrivals. What does that say about the question in
    `RESEARCH_QUESTIONS.md` of why switches are sharp rather than a random drift?
  - **Caveat to carry:** step 2 assumes many small independent steps. Losses are heavy-tailed (one
    relay removed 9 species at 164.03M), so large jumps may cut across the hill and make escapes more
    frequent than e^(−ΔU) predicts.
  - **Directions offered for later:** the low fixed point in detail (c near S = 1–3), and measuring
    f(S) and σ²(S) from the `analysis.npz` series to test the shape of the drift.
  - **How the session ran:** one step and one question per turn, with hints rather than answers.

#### 2026-11-19 10:06: the waiting time, and why switches look sharp (`session 2026-11-19`)
- **Why (recorded):** "let's continue with point 3", resuming the 18 Nov 16:06 entry at step 3.
- **Worked out:**
  - **Per arrival:** each arrival starts a successful escape with a small probability
    p = C·e^(−ΔU). C collects everything step 2 left out: tail against point probability, escape
    lengths near N*, and the curvature of U at the well bottom and the hilltop. Overlapping stretches
    are treated as independent, which holds while p is small.
  - **Survival:** with T the first arrival that starts an escape, P(T > n) = (1 − p)^n.
  - **Memoryless:** P(T > n + m | T > n) = (1 − p)^m, whatever n is. The system has no clock for how
    long it has been in the well.
  - **Exponential:** (1 − p)^n = e^(n·ln(1 − p)) ≈ e^(−np) = e^(−n/τ), with τ = 1/p = C⁻¹·e^(ΔU). τ is
    the mean dwell time, since E[T] = Σ (1 − p)^n = 1/p. This is Kramers' escape rate, 1/τ.
  - **Two time scales:** the escape lasts N* = d/f arrivals, while the wait is τ ∝ e^(ΔU) with
    ΔU ≈ 2·d·f/σ². A larger distance d raises both, but the wait grows exponentially. A stronger drift
    shortens the escape and lengthens the wait.
- **Answer to the sharpness question of `RESEARCH_QUESTIONS.md` (hypothesis), in the user's words:**
  "N* is quite short compared to tau ... which makes the switches sudden and randomly scattered
  throughout S(t)". The long dwells are also why P(S) is bimodal (D19): intermediate S is visited only
  in transit.
- **Rough check with numbers already in this log** (375 arrivals per 1M at α = 0.0125, γ = 0.03):
  - The captured rise and collapse each took about 3.2M steps, about 1,200 arrivals.
  - Dwells range from about 500 arrivals (first rises after 1.3M at p = 0.25–0.35) to 2,700 (the
    capture's high state), 7,400 and 28,700 (the α = 0.0125 controls of D22), and over 37,500.
  - So the separation holds for most dwells, but only by a factor of about 2–30, and the shortest
    dwells are no longer than a transit.
- **When switches should stop looking sharp (worked out by the user):** when the drift is weak or the
  wells are close, τ shrinks toward N* and S(t) wanders. Two predictions, checked against the log:
  - **Higher p:** a fragmented lattice makes the fall in r(S) less extreme, and the high state sits
    lower (D21), so d shrinks too. Both lower ΔU. This matches p = 0.35 at γ = 0.03, whose runs flicker
    between about 10 and 80 species with no separate high mode.
  - **Lower γ:** if f(S) stretches along S by 1/γ at the same height and noise (D20 supports the
    stretch; the height and σ² are untested), d and ΔU grow as 1/γ. From γ = 0.03 to 0.02, N* grows
    1.5 times and τ about e³ ≈ 20 times, so switches become rarer and sharper. This matches the
    γ swap (D9): γ = 0.02 stayed high throughout, 0.035–0.05 kept switching, and γ ≥ 0.055 lost the
    high state within 0.5–0.8M.
  - The user's first guess, that a lower γ would make switches more drift-like, was corrected in the
    session. Stretching the axis lowers the slope of f but not its size, and ΔU depends on the size
    and the distance.
- **Still open:** the low fixed point in detail; measuring f(S) and σ²(S) from the `analysis.npz`
  series; testing exponential dwell times (Q8).

#### 2026-11-19 12:50: a stochastic toy of the drift model (`session 2026-11-19`, `nb analysis/sim_manual_analysis.ipynb`)
- **Why (recorded):** "Do we have what we need, if I want to create a toy math model of this system
  driven on just random noise?" The user then built it in the notebook.
- **The toy:** one step per arrival.
  - **Cascade:** generation by generation, Z_{k+1} ~ Poisson(m·Z_k) from Z_0 = 1, with
    m = min(γS/K, 0.999). The cascade size N is the sum of the Z_k.
  - **Loss:** L = min(S, Binomial(N, r(S))), then S → S + 1 − L.
  - **Islands:** r(S) = r_min + (1 − r_min) / (1 + e^((S − S_half)/ρ)).
  - **Level:** K = 3/(1 − r_min), so that S* = 100 at γ = 0.03.
  - **Consistency:** the mean loss is r/(1 − m) = c(S), so the noise reproduces the drift of the
    13:40 entry (18 Nov).
- **Findings (toy; a few seeds each, measured on a scratch copy of the notebook's model):**
  - **The high state sits at m* = 1 − r_min.** With r_min = 0.01 (S_half = 60, ρ = 2) it is 1% from
    runaway cascades. It collapsed after 132 and 674 arrivals, each time through single cascades
    that removed 14–37 species. The clamp on m also lets S overshoot S_c. Real collapses took about
    1,200 arrivals, through relays of 6–9 species.
  - **The low state absorbs when r ≈ 1 at low S.** At S = 1 every arrival then adds one species and
    removes one. From S = 1 the run never left 1 in 20,000 arrivals (S_half = 60, ρ = 2). At
    S_half = 50, ρ = 10, r_min = 0.2 it reached at most 6 in 100,000 arrivals; started at S = 100 it
    collapsed once and never returned.
  - **A bug, fixed:** a fresh generator with the same seed inside each function call removed all the
    noise. One generator per run fixed it.
  - **Switches both ways** at S_half = 20, ρ = 5, r_min = 0.15 (seed 123):
    - 99 crossings of S = 50 in 100,000 arrivals, 41% of the time high;
    - while high, a mean of 94 and an sd of 11.7 (5–95%: 71–110), skewed down by big cascades;
    - at r_min = 0.3 and 0.5 the sd was 8.8–9.1, but there were only 3 and 1 crossings.
  - **Width of the high state (derived in the session, hypothesis):**
    - Var(S) ≈ σ²(S*) / (2|f′(S*)|), the linear-noise (Ornstein–Uhlenbeck) approximation.
    - With K(1 − r_min) = 3, the noise (about 1/r_min) and the restoring slope cancel, leaving
      Var ≈ 3(1 + r_min)/(2γ): an sd of about 8 at γ = 0.03, whatever r_min is.
    - The excess at small r_min is the heavy tail, and the same cascades cause the collapses.
  - **Less dispersed cascades:** each sweep sets off Binomial(k, m/k) new sweeps, which keeps the mean
    m. With k = 4 the high-state sd was 10.2, with 80 crossings.
  - **The notebook's current settings** (k = 1, r_min = 0.1) are not yet measured. With k = 1 each
    sweep sets off at most one new sweep, so a cascade is a single relay chain of geometric size.
- **Where the session stopped:**
  - **Not yet answered:** derive f′(S*) = −(γ/K)/r_min and see why raising r_min hardly narrows the
    high state.
  - **The target width:** measure the spread of S while high in the campaign runs, or the width of
    the high peak in D19, as the target for the toy.
  - **Still missing:** a low-state mechanism. r near 1 at low S makes the low state absorbing.
    D12's 14–18% establishment in the low state could calibrate a ceiling r_max < 1.

#### 2026-11-22 – 2026-11-25 10:25: the Gaussian barrier rederived, and where the CLT fails (`session 2026-11-22`)
- **Why (recorded):** the session resumed the model on the new PC, with the user "a bit lost on the
  definition of m = S/S_c and the derivation of exp(−ΔU)". The supervisor would like patchiness to
  enter the model. It ran as tutoring, one step per turn. No new runs.
- **Notation:** S_c = K/γ, so f(S) = 1 − r(S)/(1 − S/S_c) is the 18 Nov drift.
- **m = S/S_c, the cascade's reproduction number:**
  - About γS living species can invade the species that just swept, and K is roughly how many such
    invaders it takes for one follow-up sweep. So m = γS/K = S/S_c, like R₀ in an epidemic.
  - Generation k holds m^k sweeps on average, so a cascade holds 1 + m + m² + … = 1/(1 − m) sweeps.
  - At the high state f = 0 gives **m* = 1 − r**: the high state sits below runaway cascades by the
    island-survival margin. This is why the toy at r_min = 0.01 collapsed through huge cascades.
- **Terms fixed in the session:**
  - S_u is the unstable fixed point, f(S_u) = 0. It is the hilltop of the potential U(S) = −∫ f dS,
    not of f. Valleys of U are the stable states.
  - Between S_u and S*, f > 0 pushes S back up. It is 0 at both ends and largest in between. The
    constant f of the derivation stands for its average over that stretch, which is why the general
    barrier is ΔU = ∫ 2f/σ² dS from S_u to S*.
  - Only S_u needs to be reached, not the low state. Past S_u the drift finishes the collapse.
- **The barrier, rederived by the user with numbers** (d = 30, f = 0.1, σ² = 1):
  - Over N arrivals the total has mean N·f and variance N·σ². Escape needs it at −d, a deviation of
    d + N·f, which is z = (d + N·f)/(σ√N) standard deviations.
  - z = 4.00 at N = 100, 3.46 at N = 300 and 4.11 at N = 1,000, so there is a cheapest length.
  - Minimising z² gives N* = d/f = 300, where the noise supplies 2d (half for the distance, half
    against the drift), and z*²/2 = 2df/σ² = ΔU = 6, so P* ≈ e^(−ΔU).
- **The CLT, and where it fails here:**
  - Means and variances add for independent arrivals, with no CLT needed. The cross term averages to
    0 by independence, so the sd grows as √N. Correlated arrivals, where one cascade changes the
    lattice for the next, would break this.
  - Higher features add as well. The third central moment of the sum is N·κ₃, so its skewness is
    κ₃/(σ³√N) and falls as 1/√N. Higher features fall faster, which leaves the Gaussian.
  - The convergence is slow in the tails, which is where escapes happen. A single-arrival skewness of
    −10, an illustrative value, still leaves −0.58 after N* = 300.
  - Negative skew, from rare large cascades and frequent small additions, fattens the lower tail.
    **Collapses are then more likely than e^(−ΔU) predicts.** This gives the reason behind the
    heavy-tail caveat of 18 Nov.
- **Prediction (hypothesis, worked out by the user):**
  - In the low state the losses are capped at S (L = min(S, …)), so the steps are narrow and nearly
    unskewed. Rises get no help from big jumps.
  - **Collapses should be abrupt, through a few large cascades, and rises gradual, through many
    small steps.**
  - *Tests:* the distribution of ΔS per arrival while high and while low, and the shape of S(t)
    through many rises and collapses. The one captured pair took about 1,200 arrivals each way, so
    one event cannot show it.
  - If rises cannot use big jumps in S, something else must carry them. With D11 (patchiness
    first), this points to a second variable F driving rises.
- **The first-passage route (discussed, not worked):** the supervisor suggested first passage instead
  of the Gaussian argument.
  - T(S), the mean arrivals to reach S_u, satisfies an exact equation found by conditioning on the
    first arrival. It gives τ with its prefactor (Kramers) and the same exponent as the Gaussian.
  - It can keep the real jump distribution. The exponent becomes ∫ θ*(S) dS, with θ* the nonzero root
    of E[e^(θΔS) | S] = 1. For Gaussian steps |θ*| = 2f/σ². Heavy downward tails make it smaller.
  - It is the test of Q8's exponential dwell times.
- **Next:** patchiness in the model (a variable F, with r and K depending on it), then the barrier
  with real jumps by first passage.

#### 2026-11-25: patchiness as a second variable F (`session 2026-11-22`)
- **Why (recorded):** "log it first, then let's do patchiness". The supervisor would like patchiness
  in the model, and D11 (patchiness first) needs a second variable. Tutoring, no new runs. All of it
  is hypothesis.
- **The variable:** F = P/S, patches per species. The user first chose the largest patch's share,
  but noted that it does not show whether a species is split. r depends on how the prey is spread,
  so patches per species is the direct measure. F ≥ 1, with F = 1 meaning no islands.
- **Islands in the drift:**
  - q is the chance that a sweep, with any relay, reaches one given patch of its prey,
    independently for each patch. Then r = q^n for a prey with n patches, so r ≈ q^F.
  - This gives f(S, F) = 1 − q^F/(1 − S/S_c).
  - *Caveat:* the mean of q^n is not q to the mean of n.
  - q is really q(F, p): other species' ground and blocked sites both stop sweeps.
- **The F equation, derived by the user:**
  - ΔF = (ΔP − F·ΔS)/S, by the quotient rule. A newcomer (ΔP = ΔS = 1) gives (1 − F)/S, so it pulls
    F toward 1 (300/100 → 301/101).
  - ΔP = 1 − c + G − E: one patch from the newcomer, one lost per extinction, islands made (G) and
    islands eaten (E).
  - Together: **ΔS = 1 − c, ΔF = [(1 − c)(1 − F) + G − E]/S**, with c = q^F/(1 − S/S_c).
  - Growth in S dilutes F, through the first term.
- **G, islands made:**
  - First form: (1 − q^F)/(1 − S/S_c), the failed sweeps.
  - The user saw that one failed sweep can leave several pockets. Hence G = b·(1 − q^F)/(1 − S/S_c),
    with b ≥ 1 the new patches per failed sweep.
  - A *missed* existing patch adds no patch. Only a *broken* patch does, as in the A → B → C pockets
    of D13. Strictly, G needs its own chance of leaving pockets, separate from the miss rate 1 − q.
- **E, islands eaten:**
  - First form: (F − 1)·S·(1 − (1 − γ)^k), with I = (F − 1)·S islands and k neighbours each.
  - The user saw that it overcounts on a mostly frozen lattice (D14). A surviving island has no
    neighbour that can invade it. It can only be eaten by a new neighbour, which means by a sweep of
    the current arrival.
  - Hence E ≈ γ·j(F)/(1 − S/S_c), with j(F) the islands bordering one sweep's ground; j counts
    islands, not species.
  - Islands of one species are decided by one link. That leaves the mean unchanged but makes losses
    lumpier, with a larger variance and jumps in F.
  - *To check:* a species' last island eaten is an extinction, which may already be in c.
- **The feedback:**
  - Fragmentation feeds itself: F ↑ → r ↓ → more island-leaving sweeps → F ↑. Run backwards, it
    consolidates the lattice toward F = 1.
  - The brake is erosion by new neighbours.
  - Both G and E scale with the cascade size, so G − E ≈ [b(1 − q^F) − γ·j(F)]/(1 − S/S_c). Whether
    sweeps fragment or tidy up on balance depends on F alone.
- **The S-nullcline and the low state:**
  - ΔS = 0 gives F = ln(1 − S/S_c)/ln q. It rises with S and diverges at S_c: a higher S needs a
    more fragmented lattice. Above the curve S grows; below it S shrinks.
  - Where it crosses F = 1: **S_low = S_c(1 − q)**, a low state that is not absorbing (unlike the
    toy of 19 Nov).
  - With S_c ≈ 110 (γ = 0.03, r_min = 0.1), S_low ≈ 3 needs q ≈ 0.97, a miss rate of about 3%. The
    low state is set by the miss rate.
- **Prediction for p:**
  - Blocked sites lower q and raise b. S_low should then rise with p while S_high falls (D21), so
    the barrier closes.
  - This fits low states of 3–5 species at p ≤ 0.1, flickering at p = 0.35, and 11–16 species with
    one state at p = 0.4. It is a candidate for the upper edge of the p window.
- **Still open:**
  - the F-nullcline;
  - j(F) and b, and the chance of leaving pockets;
  - possible double counting between c and E;
  - the phase plane;
  - measuring q(p) and b(p) per sweep in the simulations.

#### 2026-11-26: the (S, F) phase plane, and noise in two variables (`session 2026-11-26`, `nb analysis/sim_manual_analysis.ipynb` cells 6–15)
- **Why (recorded):** "I have defined all important equations that we have logged in the research
  log, but now I want to plot phase spaces". This works through the "phase plane" item left open on
  25 Nov. Tutoring, no new runs. All of it is hypothesis.
- **q(F, p):**
  - The user's form is q = q₀·(1 − p/p_c)·(1 − (F − 1)/(F_c − 1)). It falls with p (blocked sites
    stop sweeps) and with F (other species' ground stops them). Fragmentation therefore lowers
    r = q^F twice: through the exponent and through q.
  - The form is linear, so q reaches 0 at the thresholds. The user's reasons: p_c is the
    percolation point of the open sites, about 1 − 0.593 ≈ 0.41 for random site blocking on a square
    lattice, and the p ladder stops at 0.4; F_c is the largest F reached, near S_c. Outside those
    ranges the form gives negative q, so the plotting grid must stay inside them.
- **First check:** at p = 0, (S_low, F = 1) gives dS = 0 but dF = b(1 − q₀)/(q₀·S_low) > 0. Only G
  survives at F = 1. So the 25 Nov low state on F = 1 is not a fixed point; F is pushed up.
- **Fixed points reduce to one variable:** on the S-nullcline c = 1, so dF = (G − E)/S. A fixed point
  needs **b·(1 − r(F)) = γ·a·(F − 1)**, islands made against islands eaten. S drops out.
- **Parameters** (γ = 0.03, S_c = 110, q₀ = 0.97, F_c = 10, p_c = 0.41, p = 0):
  - a = 0.5, b = 1.2: no fixed points. The gain is on top everywhere (erosion at most 0.12 against
    a gain up to 1.2), so F always grows.
  - a = 10, b = 1.1: three fixed points. Stability from the Jacobian:

    | Point | S | F | Eigenvalues | Type |
    |---|---|---|---|---|
    | low | 8.4 | 1.28 | −0.0048, −0.0233 | stable |
    | middle | 42.8 | 2.43 | +0.0009, −0.0313 | saddle |
    | high | 92.4 | 4.08 | −0.0977, −0.0039 | stable |

  - a = 10 means a sweep borders about 10 islands per unit of F − 1. That is a claim to measure,
    not just a fitted value.
- **Deterministic trajectories:** starts near the saddle split between the two states. A start at
  (S, F) = (90, 1.7), next to the high state's S, ends in the low state. **S alone does not set the
  basin;** a lattice with many species but few patches still collapses, in line with D11
  (patchiness first). The boundary between the basins should be the saddle's attracting direction
  (its stable manifold), the 2D version of the 1D hilltop S_u. It has not been traced yet.
- **Noise, derived by the user:**
  - Euler–Maruyama: the kick per step is σ·√dt, since variances of independent steps add, and the
    spread after time T must be σ²T whatever dt is.
  - σ_S ≈ 1 if extinctions per arrival were Poisson (variance = mean = c = 1 on the S-nullcline). This
    is a lower bound, since cascades are heavy-tailed.
  - F kicks scale as 1/S, from ΔF = (ΔP − F·ΔS)/S.
  - The kicks are anti-correlated. One extra extinction (ΔS = ΔP = −1) gives ΔF = (F − 1)/S > 0:
    losing a species with fewer patches than the average F raises the average. In code, S and F
    share one normal draw with coefficient (1 − F)/S, and F gets a second, independent draw of
    size σ_P/S for islands made and eaten.
- **Noisy runs** (from the low state; S clipped to [1, 0.99·S_c], F to [1, F_c − 0.01]; 20,000
  arrivals; seed 1):

  | σ_S = σ_P | Runs reaching S > 70 |
  |---|---|
  | 1 | 0 of 8 |
  | 2 | 0 of 8 |
  | 3 | 3 of 8, first at 6,000–12,000 arrivals |

  Some runs fall back after crossing. The notebook is left at σ = 3 with six starts. Whether F
  climbs before S during a rise has not been examined yet.
- **Issue found by the user: the low state vanishes for any p > 0.**
  - The erosion line γ·a·(F − 1) starts at 0 at F = 1, while the gain starts at b·(1 − q(1, p)) > 0.
    A low fixed point exists only if the line overtakes the gain just above F = 1, and that margin
    is thin.
  - In q, the factor (1 − p/p_c) multiplies q₀ directly. At F = 1 the gain rises from 0.033 at
    p = 0 to 0.059 at p = 0.01, and the low crossing and the saddle are gone:

    | p | Gain at F = 1 | Fixed points (S, F) |
    |---|---|---|
    | 0 | 0.033 | (8.4, 1.28), (42.8, 2.43), (92.4, 4.08) |
    | 0.01 | 0.059 | (96.5, 4.22) |
    | 0.1 | 0.293 | (107.4, 4.58) |
    | 0.3 | 0.814 | (≈110, 4.67) |

  - This contradicts the 25 Nov prediction (S_low rising with p, S_high falling) and the observed low
    states of 3–5 species at p ≤ 0.1. The high state also rises with p, against D21.
  - Candidate causes:
    - q's p-dependence is too steep near F = 1;
    - G counts every miss as new islands, though a missed patch makes none (the 25 Nov caveat that
      G needs its own chance of leaving pockets, separate from 1 − q);
    - E vanishes at F = 1.
- **Still open:**
  - the low state for p > 0 (above);
  - tracing the separatrix;
  - F against S in noisy rises (patchiness first);
  - σ_S, σ_P and a from the simulations.

#### 2026-11-28: a bistable state with a gentler q(F) (`git b1a08c9`, `nb analysis/sim_manual_analysis.ipynb`)
- **Why (inferred):** the 26 Nov form lost its low state for p > 0; parameters were adjusted at p = 0.
- **Change:** q's F factor became 1 − (F − 1)/(2F_c − 1), so q falls half as fast with F; a = 6.5.
- **Result:** two stable states and a saddle at p = 0. Noisy runs (σ_S = 1, σ_P = 2) were started
  from the high state (S, F) = (93, 4.1). Not logged at the time; reconstructed from the commit.

#### 2026-12-01 – 2026-12-02: islands made only by broken patches (`session 2026-12-01`, `nb analysis/sim_manual_analysis.ipynb` cells 6–15)
- **Why (recorded):** fix the 26 Nov issue, the low state vanishing for p > 0. Tutoring, no new
  runs. All of it is hypothesis.
- **G corrected:**
  - The user saw that a missed patch adds no island; only a sweep that enters a patch but fails to
    cover it leaves pockets. So (1 − r) is replaced in G by a new chance s:
    **G = b·s(F, p)/(1 − S/S_c)**. r = q^F stays in c, since misses still drive extinctions.
  - Fixed points still need b·s = γ·a·(F − 1) (from ΔS = 0 ⇒ c = 1, then G = E, and the cascade
    factor cancels). With s(p) alone the left side is flat in F, giving one crossing. Three crossings
    need s to depend on F: slow growth near F = 1, steep in the middle, levelling off at large F.
  - **The user's reasoning for that shape:** few islands make a simple lattice that sweeps cover
    fully; large complex patches break up; many small patches are hard to break again.
  - **Form:** logistic, s = 1/(1 + e^(−k(F − F_m(p)))), with F_m(p) = F_m0·(1 − p/p_c). Higher p
    lowers the midpoint, so patches break sooner. Three crossings need b·k/4 > γ·a.
- **Bug fixed:** `rhs` called G with its arguments in the wrong order (r in place of S, S_c in
  place of F), so s was evaluated at F = 110. Hand-found crossings at p = 0.1 did not appear in the
  stream plot until this was fixed. Also: cell 13 reused `k` as the run index, overwriting the
  logistic's k.
- **Fixed points after the fix** (γ = 0.03, a = 10, b = 1.1, S_c = 110, q₀ = 0.97, F_c = 10,
  p_c = 0.41, k = 3, F_m0 = 3.5; computed 2 Dec):

  | p | low (S, F) | saddle (S, F) | high (S, F) |
  |---|---|---|---|
  | 0 | (3.3, 1.00) | (61.1, 4.00) | (71.3, 4.49) |
  | 0.05 | (16.5, 1.01) | (65.9, 3.21) | (90.4, 4.63) |
  | 0.1 | (30.2, 1.03) | (69.6, 2.54) | (100.4, 4.66) |
  | 0.15 | (47.2, 1.14) | (67.2, 1.79) | (105.8, 4.66) |
  | ≥ 0.2 | — | — | (108.5–109.9, 4.67) |

  - The low state now survives p > 0, as the 25 Nov entry predicted, and merges with the saddle
    between p = 0.15 and 0.2 (a saddle-node), so bistability is lost at higher p.
  - *Against the data:* S_low reaches 30–47 species, where observed low states hold 1.5–6 (D19), and
    S_high rises with p, against D21. The bistable window (p < 0.2) also sits below the observed
    high-diversity window (p = 0.15–0.35).
- **The noise, worked through:**
  - Each step is drift·dt (the mean change per arrival) plus a kick (the scatter around it); √dt
    keeps the variance per arrival fixed whatever dt is.
  - `xi1` is shared because one extinction moves S and F together. With ΔP = ΔS (a single-patch
    species), the quotient rule gives ΔF = ΔS·(1 − F)/S, hence `coef`. Check: S = 100, P = 300,
    losing a one-patch species gives 299/99 = 3.020, ΔF = +0.02; losing an average (3-patch) species
    gives ΔF = 0.
  - **The user's justification:** extinct species are mostly newcomers that never spread (D10:
    73% of species under 1M steps old). *Caveat:* collapses also remove established species with many
    patches, so the shared kick is probably too strong then.
  - `xi2` is the island noise on F alone, of size σ_P/S.
  - Stale comments in cell 11: 4,000,000 × 0.1 is 400,000 arrivals, not 20,000, and S0 = 93 is the
    high state, not the low one.
- **Still open:**
  - a fine p sweep for the saddle-node point;
  - why S_low is too high and S_high rises with p (q's p-dependence again?);
  - tracing the separatrix; F against S in noisy rises;
  - σ_S, σ_P, a, b, k and F_m0 from the simulations.

#### 2026-12-02: three server campaigns for the model, and the frozen boundary recorded (`session 2026-12-02`, `tools/run_campaign.py`)
- **Why (recorded):** with server access again, "schedule some jobs that can run for long with the
  intent of measuring a bunch of the important values for my mathematical model", and "measure gamma
  vs p in a bit higher detail for both with and without short cycles". Budget: about 2/3 of cell1,
  cell2 and cell3 (128 cores each) for about 2 days, continuable. Then: record the boundary length
  between species, which PhysRevE 95, 032409 found a better classifier of high and low states.
- **Frozen boundary, from the paper (Sec. III A):** the number of bonds between different species in
  a standoff (Γ = 0 both ways), divided by 2L², is F_l. It fluctuates less than the species count.
  A sample is high from F_l > 0.5·m until F_l < 0.1·m, with m the high mode, which is the rule
  `campaign_analysis` already applies to S (D19).
- **Recorded since this entry:** each run appends `timestep,frozen,active,contact` (bond counts,
  periodic four-neighbour, each bond once; blocked and empty sites border nothing) to
  `boundaries.csv` at every sample, beside the patch count. `MS.count_boundaries` also works on any
  saved checkpoint, so older snapshots can be scored too. `MS.load_boundaries` reads the file.
- **Campaigns** (fresh from one species, α = 0.0125, 200 × 200, largest cluster, every 10,000 steps):
  - `grid_s1` (seed root 6773) and `grid_s2` (6774), one per node: p = 0–0.4 in steps of 0.05 ×
    γ = 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, with lengths 2–6 rejected and with
    all cycles allowed, 100M each; 180 runs per seed, newest snapshot only.
  - `measure` (6775), open-ended (target 1,000M; stopped and resumed at will), lengths 2–6 rejected,
    snapshots kept ±250k steps around each detected switch:
    - `reference`: γ = 0.03, p = 0.3, 20 seeds: dwell times (Q8), transits, rise against collapse
      paths in (S, F), drift f(S, F) and noise per arrival;
    - `p_ladder`: γ = 0.03, p = 0.15, 0.2, 0.25, 0.35, 12 seeds each: S_low, S_high, F levels and the
      barrier against p (the saddle-node of 1–2 Dec);
    - `gamma_ladder`: p = 0.3, γ = 0.025, 0.035, 0.04, 6 seeds each: the 1/γ scaling (D20) and the
      19 Nov prediction that the barrier grows as 1/γ.
- **Not yet measurable:** the per-sweep quantities (q, b, s, a, r, m) need the relay classifier of Q1
  and Q6; the switch snapshots kept by `measure` are meant for it.

#### 2026-12-10: runs on cell2 ran without cycle rejection; cause and fix (`session 2026-12-10`)
- **Why (recorded):** the campaigns were downloaded to this PC (`checkpoints/*_20261202`, analysis
  records, boundary files and logs only) to be looked at before restarting.
- **Ticket stops:** home and scratch are Kerberos disks (`sec=krb5p`, `sec=krb5i`); tickets last
  24 h and cannot be renewed or lengthened, so every run stopped about a day after the last
  `kinit`. Logs show nothing, since they sit on the same disk. Runs continue exactly on `--resume`.
- **Found:** on cell2 only, 34 grid_s2 runs with lengths 2–6 rejected and 44 of 46 runs of
  `measure_20261202_part2` failed on every resume with "initial Gamma contains a forbidden directed
  cycle": their saved Γ held cycles the rule forbids. One grid_s2 log shows numba refusing to type
  the cycle check except for a limit fixed at 0.
- **Cause:** runs with all cycles allowed called the compiled kernel without the cycle options, so
  numba built a second version of it with the limit fixed at 0. numba's on-disk cache is not safe
  when many processes compile different versions at once (about 126 on cell2, one cache folder on a
  network disk), and runs with a limit loaded the no-limit code and ran without rejection.
- **Scope:** cell1 (`grid_s1`) and cell3 (`measure`, one rule only) show no such error in any of
  their 266 logs. All 229 runs on this PC (3,254 snapshots: the October sweeps, the 9 Nov campaign,
  the α batch) were checked with `tools/check_cycle_rejection.py`, which uses numpy only: no run with
  a limit holds a forbidden cycle, and runs with all cycles hold them about as often as expected.
  Earlier findings stand.
- **Fix:** the kernel now always receives both options as plain integers (0 = no limit), so one
  compiled version serves every run (`tests/test_kernel_single_version.py`); the scheduler compiles
  once in a single process before starting runs; `run_campaign.py --reset` moves runs aside so they
  start again from scratch on their own seed, reproducing their trajectory exactly.
- **Data:** the cell2 runs (`grid_s2`, `measure_20261202_part2`) are not trusted and are to be
  redone from scratch; `grid_s1` and `measure` stand, pending the server-side check of their
  snapshots.
- **Server check (same day):** `check_cycle_rejection.py` on the snapshots on the server. All 180
  `grid_s1` runs are clean: no limit run holds a forbidden cycle, and no all-cycles run lacks the
  short cycles expected of it (the grid keeps only each run's newest snapshot; the resume check
  covers its earlier sessions, and no `grid_s1` log shows it failing). The 40 `measure` runs of
  cell3 are clean over up to 20 snapshots each. The 46 runs that `--split` moved to
  `measure_20261202_part2` (cell2; their folders stay under `measure_20261202`) are all BROKEN,
  with the first forbidden cycle (length 2) near t ≈ 83M in each. That is at a resume, so the
  first session was probably sound, but the runs are redone from scratch: there is no tool for
  rewinding a run to an earlier snapshot.

#### 2026-12-16 20:37 · Combining the analyses and checking the model against the pilot

- Recomputed the comparisons from 201 archived records plus the high-resolution capture. No new lattice runs. The early γ branches now exclude inherited history and the short October sweep ends at its last sample. At p = 0 the γ = 0.09 branch loses its own separated high mode, qualifying D19.
- The manual retains the notebook's a = 7, k = 5, F_m0 = 4, distinct from the 2 December illustration. Its only equilibrium at p = 0.30, γ = 0.03 is (110.0, 6.24) to the precision shown. Both November Q3 seeds switch at this setting (D23).
- The measure campaign now keeps one snapshot per million steps and the newest snapshot (`e6bc201`). The full sample series remains available. See [server imports](README.md#adding-server-results) for the cell2 exclusions.

#### 2026-12-18 00:53 · Which parts of the model survive the December measurements?

- **Why.** The pilot exceeded the numerical bounds and the model predicted only one equilibrium at p = 0.30, γ = 0.03. Test the direction of change at matched fragmentation before choosing new functions.
- **Source.** Offline download of 17 December, `D:\MasterProject\checkpoints\measure_20261202`, seed root 6775. Fit the 40 primary runs (five per setting, 1,218,233 intervals). Reserve 41 shorter runs from the sibling split plan for testing (212,339 intervals). The target is 1,000M steps. All records are partial.
- **Audit.** The split runs with records have new batch plans dated 10–16 December, matching seeds, histories from one species at time zero and snapshots dated after their plans. Checked all 4,107 primary and 1,579 split networks with `tools.check_cycle_rejection.shortest_cycle`. None contained a forbidden cycle. Five split jobs had empty batch plans and no histories (p = 0.15 and 0.20 seeds 11–12, reference seed 14). Nine missing primary boundary samples remain missing. No simulated data were altered.
- **Reference.** 52.6% of 148,086 states exceed the old range. At 8 ≤ F < 10 the mean change in I per expected arrival goes from +2.06 for 10–19 species to −1.08 for 90–109. All five seeds agree in sign. At twice the lag the rates are +1.55 and −0.91. The reserved runs give +1.88 and −0.82. The original island balance can only change magnitude with S below the pole.
- **Spatial check.** Recounted patches on the last 20 whole-million snapshots per reference seed. In the 27 with 8 ≤ F < 10, single-patch species occupy 52.5% of sites on average. A mean patch count hides the most exposed prey. The area-weighted coverage calculation is a sensitivity test.
- **Model.** The [manual](analysis/sim_manual_analysis.ipynb) fits species and extra-patch changes per expected arrival. At S = 60–79 and 8 ≤ F < 10, mean island drift goes from +2.05 at zero active bonds to −6.82 at 100–199. Adding starting activity improves prediction on the reserved runs at all eight settings. The compact fit reduces squared error by 10.0% for S and 12.9% for I versus zero change on the 14 reference restarts. The [coefficients](analysis/measure_fits.csv) describe 10,000-step intervals. Sweep probabilities and long-term stability remain open.

#### 2026-12-18 01:23 · From net changes to individual sweeps

- **Why.** The original island equation needs six event measurements. The supervisor suggested introducing at least two species together at low diversity to escape the one-species state under quasistatic dynamics.
- **Pilot.** `checkpoints/replay_check_20261218`, seed root 6776, 15 starts across five primary reference runs from root 6775. Replayed 10,000 steps per start and matched archived S and P at all 15 endpoints. Ran separate quasistatic branches of up to 256 bursts. Scored 3,645 completed episodes with 11,314 directed-pair sweeps across protocols. Two relaxations reached one million successful replacements. Keep capped paths out of completed-event rates and report them separately.
- **Low diversity.** On the same connected habitats reset to S = 1, diversity increased in 0/60 single and 57/60 double introductions. At S ≤ 10 in evolving communities, the corresponding counts were 6/69 and 46/69, with only two parent seeds represented. This is a burst comparison, not a per-arrival effect.
- **First shapes.** In quasistatic single events at 80–109 species, q fell from 0.29 to 0.13 and r from 0.31 to 0.15 as F rose from about 7 to 13. The split frequency s stayed near 0.14. In 1,488 held-out introductions from four parents the mean absolute error of binned island drift was 5.91 with γj and 2.68 with measured erasure, growth on new ground and mergers. These exploratory estimates depend on the [sweep definitions](REPLAY.md).
- **Server job.** Staged 800 audited snapshots for 1,600 independent tasks on three nodes. The full campaign has not been submitted. The [manual](analysis/sim_manual_analysis.ipynb) reads completed results via `REPLAY_DIR`.

#### 2026-12-18 01:32 · Time and disk budget for the full replay

- **Benchmark.** To size the job, ran 16 full-length tasks from `checkpoints/replay_20261218` (seed root 6776) in a temporary directory, using three local workers. For each of eight settings, chose starts near the first and third quartiles of S and alternated which included archive replay. Two paths hit the relaxation cap. No production results were written.
- **Time.** Tasks averaged 23.0 CPU seconds locally. Replaying a 10,000-step window took about 7.8 CPU seconds here, versus about 16.7 seconds of simulation at the median December server rate of 2.16 million steps per hour. Scaling task times by that ratio across the 534/533/533 task queues gives roughly four minutes for computation under ideal scheduling. Allow **8–20 minutes after allocation** for startup, shared memory and storage contention, long tasks and the serial report. Actual throughput at 124 workers per node is unmeasured. The six-hour Slurm limit is a ceiling.
- **Storage.** Compressed files averaged 25,542 bytes, projecting to 41 MB for 1,600 tasks. Allow **60–90 MB of new output** including tables and figures. The ZIP is 135 MB and expands to 831 MB. Reserve **2 GB shared** for the complete job with headroom. Each launcher also uses temporary local cache space.

---

#### 2026-12-20 · Which conclusions hold on the longer runs?

- **Source.** Run `python tools/meeting_results.py --offline D:\MasterProject\meeting_20261220_222251` to recreate the report. The five plans yielded 441 usable histories. Five split measurements failed. No forbidden short cycle was found in the restricted runs. For 119 histories the newest lattice was one sample ahead. The overlapping histories matched exactly, so the final uncounted interval was omitted.
- **Grid.** Rejecting cycles of length 2–6 lowered mean diversity at 86 of 90 settings over 50–100M steps in the first grid. The median change was −47.6 species. In the shared 22.5–45M window the two seeds agreed on the sign at 75 of 90 settings. The second grid remains partial.
- **Patch balance.** At p = 0.30 and γ = 0.03, 52.6% of 176,215 primary states exceeded the old range. At 8 ≤ F < 10, mean ΔI per expected introduction went from +2.05 at 10–19 species to −1.15 at 90–109. Reserved runs gave +1.73 and −1.18. Giving each 0.25-wide F band equal weight gave +2.06 and −1.26 in the primary runs.
- **Prediction.** The December 17 coefficients reduced squared error by 10.3% for S and 12.8% for I on 28,128 later reference intervals. The new fit used 40 primary runs and reserved 41. Adding starting activity improved patch prediction at all eight settings. The snapshot’s coefficients are in `meeting/measure_fits.csv`. The archived table is unchanged. Frozen-boundary gaps still prevent the residence-time analysis.
- **Replay.** The five campaigns contained no new quasistatic tasks. The event curves in the initial report come from the 15-task December 18 pilot. [Single-node instructions](REPLAY.md#if-only-cell2-is-available) cover the separate 1,600 tasks.

---

#### 2026-12-21 · What survived the 30-minute extension?

- **Evidence.** The 20 December replay includes 1,600 original and 10,060 additional tasks. The random streams are unique, but all paths descend from 800 starting lattices and 40 independent parents. The original 800 windows enter once. The combined report counted 6,316,474 completed episodes, 14,517,705 sweeps and 965 capped trials. Of these caps, 954 occurred during single introductions.
- **Low diversity.** At p = 0.30 and γ = 0.03, diversity rose in 0 versus 5,501 of 5,828 paired one-species resets. In 40,375 evolving low-S pairs it rose in 3,331 single and 22,272 double trials. Both comparisons count whole bursts. The choice of ten species as a cutoff still needs testing.
- **Event model.** At 80–109 species, as mean F rose from 7.22 to 13.17, q fell from 0.284 to 0.175 and r from 0.292 to 0.196. The split frequency stayed near 0.15. Near F = 9, first and later sweeps averaged 1.29 and 0.58 children. The measured cascade averaged 3.88 sweeps per newcomer even at 110–139 species. In all eight settings, counting erasures, new patches and mergers predicted the held-out mean patch change better than γj. Reference mean absolute error fell from 3.105 to 0.305 across five parents. Only 2,035 isolated archived episodes were scored across the eight settings. Transfer to ongoing simulations remains open.
- **Revision.** The longer primary measurement histories resolve two pooled species peaks at γ = 0.025 and 0.030, but the earlier second peak at 0.035 no longer meets the threshold. Treat 2.3/γ as a guide through two points. The active [coefficient table](analysis/measure_fits.csv) now uses 20 December data. The [frozen 17 December table](analysis/measure_fits_20261217.csv) is used only for the later-interval check.

#### 2026-12-28 · Does the low-γ corner stay poor once pairs may arrive?

- **Why (requested).** At p ≤ 0.05 and γ ≤ 0.03 the grid had one or two seeds per setting, and a switch out of the low state is too rare to sample.
- **Rule.** An arrival that finds S ≤ 10 places two newcomers at distinct sites, as in the replay. Arrival times are unchanged, so the low state gets twice as many newcomers.
- **Runs.** `tools/run_low_gamma_pairs.py`, seed root 6777, `low_gamma_pairs`: p = 0, 0.05 × γ = 0.02, 0.025, 0.03, both cycle rules, 100 seeds each, 100M steps, 200 × 200, α = 0.0125. The kernel jumps between successful invasions. With single arrivals it agrees statistically with `sim_modules` over 500 seeds in each of two small-lattice cases.
- **All cycles allowed.** Mean species over 50–100M were 102.6, 223.0 and 206.8 at p = 0, and 185.6, 225.3 and 202.9 at p = 0.05. At γ = 0.02 only 36% (p = 0) and 64% (p = 0.05) of runs averaged above 50 species, so those means mix two groups.
- **Cycles 2–6 rejected.** Means were 16.4–29.8 and 3–16% of runs averaged above 50. Most runs stayed low.
- **Limit.** The low-state mean of about 12 follows the S ≤ 10 cutoff. In single-seed tests of 6M steps at p = 0, γ = 0.03 it was 2.0, 4.3, 6.1 and 12.1 with no pairs and cutoffs 1, 3 and 10. Do not compare it with the 3–4 species of the original grid.
- **Report.** `analysis/low_gamma_grid.py` replaces those 12 cells in the grid figure. Short-cycle rejection then lowers the mean at 88 of 90 settings, median −56.7 species (before: 86 of 90, −47.6). The outlined cells use a different arrival rule from the rest.

---

## 2. Register of discoveries

| ID | Finding | Status | First seen | Evidence |
|---|---|---|---|---|
| D1 | At the paper's Fig. 3 parameters the model switches repeatedly between high and low diversity | Observed (1 run) | 30 Aug | `run gamma_07_alpha_0125` |
| D2 | With all cycles allowed, p = 0.05 and α = 0.0125, the high state is lost between γ = 0.073 and 0.09 | Established (24 runs) | 6 Oct | `run gamma_sweep_perc05_largest_…` |
| D3 | ~~Blocked sites raise diversity when all cycles are allowed (γ = 0.15: 7 → 52 species as p goes 0.075 → 0.2)~~ | Withdrawn 5 Nov: mostly species in cut-off pockets; the largest cluster held 3–5 species for p ≤ 0.15 and 17 at p = 0.2 | 28 Sep | `run gamma_15_alpha_0125_perc_*` (removed 5 Nov) |
| D4 | A habitat broken into pockets creates spurious diversity, even when the pockets are single sites; hence the largest-cluster rule | Established (methodological) | 30 Aug / 7 Oct; 5 Nov | `run gamma_07_alpha_0125_perc_50` (removed 5 Nov; 2,603 of 2,604 species outside the largest cluster), `git 9798582` |
| D5 | With cycles of length 2–6 rejected and p ≤ 0.1, diversity is lost at every γ from 0.02 to 0.12 | Established (44 runs) | 8 Oct | three sweeps, Phase III |
| D6 | With 20–30% of sites blocked, high diversity returns at γ = 0.03 without short cycles (90–95 species), but not at γ ≥ 0.05, nor at p = 0.1 or 0.5 | Observed (1 run per cell; p = 0.2 and 0.3 agree). Refined 12 Nov by D21 (2 seeds per p) | 9 Oct | `run no_short_cycles_p_gamma_…` |
| D7 | Hysteresis in α: at α ≤ 0.002 an established community persists, but fresh runs need α ≳ 0.008–0.012 to become diverse | Observed (2 siblings + 3 fresh runs per α). Revised 12 Nov (D22): the persistence was a slow clock; 4 of 6 low-α communities collapsed and none came back, so the hysteresis lies in the way up | 23 Oct | `nb sim_analysis §2–7`, `nb campaign_analysis §5` |
| D8 | A community's fate is largely chance: sibling branches diverge, and the unchanged control drops from 100% to 51% of its time high | Established for these runs | 23 Oct | `nb sim_analysis §7, §11` |
| D9 | γ swap from a diverse state: only γ = 0.02 holds, 0.035–0.05 flicker, γ ≥ 0.055 is lost, and at γ ≥ 0.05 the starting state is forgotten | Observed (1 run per γ) | 23 Oct | `nb sim_analysis §10–12` |
| D10 | The diverse state is a flow of newcomers, not a stable assembly: no species alive at a branch survives 100M, and 73% of peak species are under 1M steps old | Established (all branches) + Observed (capture) | 23 Oct / 31 Oct | `nb sim_analysis §9`, `nb switch_analysis §7` |
| D11 | The rise starts with the break-up of the dominant patch (patchiness first) | Observed (1 rise) | 31 Oct | `nb switch_analysis §3, §5` |
| D12 | Newcomers establish more often on a fragmented lattice (39% against 14%) | Observed (1 capture, many newcomers) | 31 Oct | `nb switch_analysis §5` |
| D13 | Without short cycles, patches form by linear chain relays whose follower cannot invade the original species; collapses are relays that erase islands. Travelling bands in the videos are such chains, not 2-cycles | Observed (5 events) | 31 Oct; 4 Nov | every-step videos; replay at 153,949,554 |
| D14 | Cycles in Γ track the species count (a large cycle-connected group appears near S ≈ 1/γ), and about 80% of states are frozen, so cycles in Γ are rarely active on the lattice | Observed (1 capture) | 31 Oct | `nb switch_analysis §6` |
| D15 | The cost of rejecting short cycles explodes with γ and species count (γ = 0.2 is unreachable at 99 species) | Observed (technical) | 22 Oct | `session 2026-10-22` |
| D16 | D3 in a weak form: with all cycles allowed and the largest cluster only, blocked sites keep γ = 0.07 in its high state (p = 0.1–0.3: no collapse, against three in 50M at p = 0) and add species at γ = 0.15 (3.5 → 17.5 as p goes 0 → 0.3). Whether γ = 0.15 at p = 0.2–0.3 is a high state is unresolved by the mode rule | Observed (1 run per cell) | 11 Nov | `nb campaign_analysis §1, §4` |
| D17 | γ acts through link density, not through the arrival rate α·γ. From parent B, a higher rate at γ = 0.03 kept 4 of 4 runs high (68–87 species), while a higher γ at a fixed rate lost diversity (never high in the second half at γ ≥ 0.07). The rate sets the time spent high: at γ′ = 0.04–0.05 the γ swap was high 64–84%, the fixed-rate arm 9–15% (as Uekermann et al. 2017 found for α) | Observed (1 run per cell) | 11 Nov | `nb campaign_analysis §2` |
| D18 | At p = 0 in the full dynamics, starting from one species, rejecting even cycles of length 2–4 stops diversity forming at γ = 0.05, where all cycles allowed rose at 31.6M. The paper's quasistatic runs gained diversity from that rejection | Observed (1 run per cell, 50M) | 11 Nov | `nb campaign_analysis §3` |
| D19 | The high state's level depends strongly on the setting: high modes of 113, 108, 92 and 85 species at p = 0.15, 0.2, 0.25 and 0.3 (γ = 0.03, 2–6 rejected), 84 (all cycles, γ = 0.05) and 36–40 (all cycles, γ = 0.07–0.09); the low mode is 1.5–6 species everywhere. Fixed lines at 10 and 50 species misclassify the all-cycles runs at γ ≥ 0.07 | Established (74 pools, 201 runs; updated 12 Nov) | 11 Nov | `nb campaign_analysis §1` |
| D20 | The high state's level scales roughly as 1/γ: γ·S_high = 2.5–4.2 for every high mode in D19, while S_high spans 36–108. Each species can then invade about three living species | Observed (the D19 modes; the settings also differ in p and cycle rule) | 12 Nov | D19, 12 Nov entry |
| D21 | At γ = 0.03 with lengths 2–6 rejected, fresh runs reach the high state for p = 0.15–0.35 but not at p ≤ 0.1 or 0.4 within 100M. Within that window the high state's level falls with p (median 104–119 → about 30 species), also after √area scaling, while first rises come sooner (11–42M → 1–12M). Time spent high varies as much between seeds as with p | Observed (2 seeds per p) | 12 Nov | `nb campaign_analysis §6` |
| D22 | The high state is metastable at every α. At α ≤ 0.002, 4 of 6 communities collapsed (6–213M after the branch) and none came back in 87–165M; at α = 0.0125 they collapse too, but parent B's rose again four times within 1–14M. Counted in arrivals, low α shortens the high state rather than lengthening it (370–12,800 arrivals against 7,400–28,700 and more) | Observed (1–2 runs per cell, two parents) | 12 Nov | `nb campaign_analysis §5` |
| D23 | At p = 0.30, γ = 0.03, 56.2% of pilot samples fall outside S < 110, F ≤ 10. Median F is 12.5–12.7 while low and 9.5–9.8 while high. Check the ratio and domain before fitting. | Observed (2 seeds) | 16 Dec | `q3_p_ladder_g003/p0.3_s1` and `p0.3_s2`, seed root 6772 |
| D24 | At F near nine, extra patches accumulate at low S and disappear at high S. Starting activity predicts additional loss at similar S and F. The original S-independent sign of island balance fails. | Observed (5 reference seeds, direction repeated in the separate batch) | 18 Dec | `measure_20261202`, seed root 6775 |
| D25 | In a frozen connected one-species habitat with reciprocal links rejected, one forced invader replaces the resident. Two distinct introductions before relaxation can leave two species. | Confirmed in 5,501 of 5,828 reference double introductions across five parents | 18 Dec | Extended replay, seed root 6776 |
| D26 | Rejecting cycles of length 2–6 reduced late mean diversity at 86 of 90 settings. Both seeds agreed on the direction at 75 settings in the shared window. | Complete first grid and partial second grid | 20 Dec | December grid, seed roots 6773 and 6774 |
| D27 | The expanded patch balance reduced the error of held-out parent averages at all eight settings. | Completed quasistatic single introductions, five parents per setting | 20 Dec | Extended replay, section 7 of the manual |

**Relation to the paper.** D1, D2, D5 and D11 agree with it. D6 and D13 qualify its conclusion. In a
habitat with blocked sites, high diversity arises at low γ with no cycle shorter than 7, and the patch
creation observed so far runs through linear chain relays. The paper found chains alone insufficient
on an unblocked lattice. Cycles of length ≥ 7 are still allowed here, so their role is not excluded.
D18 departs from its Fig. 6. There, rejecting cycles of length 2–4 raised diversity; in our full
dynamics from one species, the same rejection prevented it. The starts differ: the paper began from a
diverse state. D17 agrees with Uekermann et al. (2017), for whom γ sets which states are available and
α the time spent in them. The papers are in `articles/`.

---

## 3. Open questions and hypotheses

The [question index](RESEARCH_QUESTIONS.md) tracks Q1–Q8 and the measurements needed for the model.

---

## 4. Methodological lessons

- **Branches:**
  - A branch keeps its parent's lattice and Γ and draws new random numbers from its own seed.
  - Branches from one state are siblings, not replicates. Their lineage is recorded in
    `batch_plan.json`, never in folder names.
  - Reusing a seed root reproduces a random sequence, which is why 6767 was avoided for branches of the
    grid.
- **Older branch folders** (from before branches started their own history) contain the source run's
  history. Use `start_timestep` when plotting them.
- **Changing γ** also changes the introduction rate α·γ.
- **Effective p** exceeds nominal p once the cut-off pockets are blocked: 20.4% for p = 0.2 and 31.3%
  for p = 0.3.
- **No pocket is too small to matter:** a cut-off pocket, even a single site, keeps a species of its own
  until a newcomer lands on it. A few dozen cut-off sites therefore add a few dozen species to the
  count. Only runs whose usable sites form one cluster are kept.
- **Switch detectors:** The simulator's retention rule, the capture's fixed 10/50 thresholds and the pooled mode rule answer different questions. The synthesis uses species modes for historical comparisons. The manual uses frozen boundary modes for new measurements.
- **Cycle counts above length 4** are sampled estimates, and counts sum over snapshots.
- **Speed changes are verified bit-exact:** every kernel change is checked against full trajectories,
  including the random-number state.
- **Any snapshot can be rebuilt:** the random draws do not depend on how the steps are split between
  calls, so replaying from a saved snapshot reproduces the run exactly. Since 5 Nov only one snapshot
  per million is kept, and a rebuild costs up to about 13 minutes.
- **Plotting:** one colour and marker per run, kept fixed, and no means over n ≤ 3 sibling runs.
- **CPU:** on this PC more than about 16 runs at once (one per physical core) slows every run without
  adding steps in total.
- **Running runs:** do not open a running run's files. Windows cannot replace or delete a file
  another process holds open, so the run stops with an error.

---

## 5. Where the data lives

| Data | Location |
|---|---|
| Early single runs (Aug–Sep), p = 0 and 0.05 only | `checkpoints/gamma_*`, `checkpoints/base_run`, `checkpoints/gamma_02_branch` |
| Sweeps and grids (Oct) | `checkpoints/gamma_sweep_perc05_largest_…`, `checkpoints/no_short_cycles_*` |
| Fresh α runs r3–r5 (analysis records only) | `checkpoints/alpha_p20_g003_fresh_rep3-5_analysis` |
| Switch capture, features and videos | `checkpoints/switches_p0.3_a0.0125_g0.03_20261029_150918_cd0568f6` |
| Campaign of 9 Nov (45 runs: Q3–Q5, Q7, D3) | `checkpoints/campaign_20261109_161426_f78322dc`; plan, status and log inside |
| December measurements, exported 17 Dec | `D:\MasterProject\checkpoints\measure_20261202`, with sibling plan `measure_20261202_part2` |
| Low-γ runs with paired arrivals (28 Dec) | `data/low_gamma_pairs/` inside the portable ZIP, or `D:\MasterProject\low_gamma_pairs` on the original PC |
| Combined 20 December data and extended replay | `data/meeting_20261220_222251/` inside the portable ZIP, or `D:\MasterProject\meeting_20261220_222251` on the original PC |
| All of the above, one snapshot per million (17 Nov) | `checkpoints/checkpoints_20261117.zip` (973 MB), unzipped copy in `E:\MasterProject\export_20261117\checkpoints`; unzip at the project root elsewhere. The 5 Nov export in `E:\MasterProject\export` lacks the campaign |
| Analyses | [Combined results](analysis/meta_analysis.ipynb) and [model](analysis/sim_manual_analysis.ipynb) |

---

## 6. Adding to this log

Add each new step at the end of section 1, under a heading with the date and local time. Give it:
- the question and **why** it was asked (recorded or inferred);
- what was done, with the run folder and seed root;
- the result, in numbers;
- what it changes in the understanding.

Then add any new finding to section 2 with its status, and update the [question index](RESEARCH_QUESTIONS.md).

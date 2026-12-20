# Why does diversity rise and collapse?

Start with the [combined results](analysis/meta_analysis.ipynb) or the [model and data checks](analysis/sim_manual_analysis.ipynb). The [research log](RESEARCH_LOG.md) preserves the experiments, replay times and revisions.

## What the simulations show

| Question | Current answer | Limit |
|---|---|---|
| Q3 · Is there an optimal blocked fraction? | At γ = 0.03 both November seeds reached high diversity at each tested p from 0.15 to 0.35. Earlier rises at larger p came with fewer species while high. | Two seeds per setting. The p = 0.35 classification borrows thresholds. |
| Q4 · Does low α stabilise a diverse community? | Four of six established branches at α ≤ 0.002 collapsed and none recovered during follow-up. | Two runs ended high. Eventual lifetimes remain uncertain. |
| Q5 · Does γ act only through the arrival rate? | Raising γ at fixed αγ still reduced diversity. Raising only the arrival rate kept all four branches high throughout the second half. | The branches share one parent. |
| Q7 · Does the cycle cutoff explain the difference from Fig. 6? | Rejecting 2–6 cycles reduced mean diversity at 86 of 90 settings over 50–100M steps. In the 22.5–45M overlap, the two seeds agreed in sign at 75 settings. | Match the paper’s diverse start with Γ cleared and quasistatic arrivals before attributing the difference. |

## What to test next

- **Q1 · What starts a rise?** Two chain relays broke up successive dominant patches in the captured rise. Compare the rate of such events before rises with matched low-state intervals.
- **Q2 · How does blocking help?** Separate the probability of breaking a patch from the survival of the resulting islands. Compare p = 0 and 0.30 at matched species count and patch size. Test whether long cycles are active on the lattice.
- **Q6 · Which relays erase islands?** Record the newcomer B, follower A and prey C in A → B → C. Test whether A → C, chain length and blocked neighbours predict loss of C. Under independent links, k potential invaders hit C with probability 1 − (1 − γ)ᵏ. Forced links and cycle rejection can change that baseline.
- **Q8 · Are switches noise-driven escapes?** Compare residence and transit times, rise and collapse paths, and conditional drift across fresh seeds. Check whether frozen boundaries distinguish states more reliably than species counts. Three missing boundary samples and a low peak above the exit threshold still prevent the December residence test.

### What changed after the longer runs?

At p = 0.30 and γ = 0.03, hold fragmentation between eight and ten patches per species. The mean change in extra patches per expected arrival is **+2.05** for 10–19 species and **−1.15** for 90–109. Separate runs give +1.73 and −1.18. Starting activity improved patch prediction at all eight settings. Only γ = 0.025 and 0.030 still have two resolved pooled species peaks at p = 0.30. The former 2.3/γ guide now rests on two points.

The [extended replay](REPLAY.md) has 11,660 paths across 40 parents. In 5,828 reference resets to one species, the number of species rose zero times with one arrival and 5,501 times with two. In the evolving community at S ≤ 10, the corresponding fractions were 8.3% and 55.2% across 40,375 paired starts. The comparison is per burst.

In the [manual](analysis/sim_manual_analysis.ipynb), direct measurements of erasure, new patches and mergers beat the γj approximation at every setting. Error in the reference parent averages fell from 3.105 to 0.305 extra patches per newcomer. The remaining test is whether those relaxed-event rates explain trajectories with continuing arrivals.

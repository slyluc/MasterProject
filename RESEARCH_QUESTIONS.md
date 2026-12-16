# Why does diversity rise and collapse?

Start with the [combined results](analysis/meta_analysis.ipynb) or the [model and data checks](analysis/sim_manual_analysis.ipynb). The [research log](RESEARCH_LOG.md) preserves the experiments, replay times and revisions.

## What the simulations show

| Question | Current answer | Limit |
|---|---|---|
| Q3 · Is there an optimal blocked fraction? | At γ = 0.03 both fresh seeds reached high diversity at each tested p from 0.15 to 0.35. Earlier rises at larger p came with fewer species while high. | Two seeds per setting. The p = 0.35 classification borrows thresholds. |
| Q4 · Does low α stabilise a diverse community? | Four of six established branches at α ≤ 0.002 collapsed and none recovered during follow-up. | Two runs ended high. Eventual lifetimes remain uncertain. |
| Q5 · Does γ act only through the arrival rate? | Raising γ at fixed αγ still reduced diversity. Raising only the arrival rate kept all four branches high throughout the second half. | The branches share one parent. |
| Q7 · Does the cycle cutoff explain the difference from Fig. 6? | At p = 0 and γ = 0.05, rejecting even 2–4 kept the fresh run near three species. | Match the paper’s diverse start with Γ cleared and quasistatic arrivals before attributing the difference. |

## What to test next

- **Q1 · What starts a rise?** Two chain relays broke up successive dominant patches in the captured rise. Compare the rate of such events before rises with matched low-state intervals.
- **Q2 · How does blocking help?** Separate the probability of breaking a patch from the survival of the resulting islands. Compare p = 0 and 0.30 at matched species count and patch size. Test whether long cycles are active on the lattice.
- **Q6 · Which relays erase islands?** Record the newcomer B, follower A and prey C in A → B → C. Test whether A → C, chain length and blocked neighbours predict loss of C. Under independent links, k potential invaders hit C with probability 1 − (1 − γ)ᵏ. Forced links and cycle rejection can change that baseline.
- **Q8 · Are switches noise-driven escapes?** Compare residence and transit times, rise and collapse paths, and conditional drift across fresh seeds. Check whether frozen boundaries distinguish states more reliably than species counts. Test the proposed 1/γ scaling at fixed p.

### Measurements for the model

Use the series to estimate changes in species S, patches per species F = P/S and extra patches I = P − S. For **s(F,p)** record the fraction of sweeps that break a patch. For **j(S,F)** count distinct islands exposed per sweep. Only event replays distinguish creation from erosion. Keep final-patch extinctions separate.

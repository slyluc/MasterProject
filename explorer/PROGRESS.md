# Lattice explorer: build record

**Status (3 Dec 2026): complete and verified, not committed.** The design and module contract are
in [PLAN.md](PLAN.md). How to use the app and the exporter is in the README section
"Lattice explorer".

## What was built

| Part | Files | Built by |
|---|---|---|
| Simulation core: kernel rules, kinetic Monte Carlo over active bonds, cycle rejection, percolation, snapshots, import/export | `sim.js` | Fable 5.2 / high |
| WebGL renderer and lichen palette | `render.js`, `palette.js` | Opus 5.5 / high |
| Page, design, controls, readouts, main loop | `lattice_explorer.html`, `style.css`, `font.css`, `ui.js` | Opus 5.5 / high |
| Self-tests, including a literal port of the kernel loop | `selftest.js` | Sonnet 5.5 / high |
| Checkpoint exporter and its tests | `tools/export_explorer_state.py`, `tests/test_export_explorer_state.py` | Sonnet 5.5 / medium |
| Independent review of `sim.js` against `sim_modules.py` | none (read-only) | Opus 5.5 / medium |

## Verification

- `node explorer/selftest.js`: **all 13 tests pass** in about 8 s.
  - The kinetic MC agrees in distribution with a literal port of `_run_compiled_simulation`: a
    40×40 sweep takes 55.3 vs 55.5 tu, with matching spreads and KS tests, including blocked sites,
    arrivals and cycle rejection.
  - Four deliberately broken copies of `sim.js` were each caught.
- **Independent review:** no defect that changes the dynamics. It confirmed the active set, clocks,
  tie order, forced arrivals, cycle check (0 mismatches in 34,400 candidates), percolation, readouts
  and import/export. A 40-configuration fuzz test passes, re-run after the fixes below.
- **Import:** checked against Python. Straight after loading, JS S, P and bond counts equal
  `count_patches` and `count_boundaries` on the source checkpoints (`sample_high`: S 172, P 1,121,
  4,277 frozen and 0 active bonds).
- **The real page in headless Edge**, with real key and mouse events: play, pause, three clicks
  while paused, unfold, rewind to the exact Play time, rewind with new luck, next arrival, and
  Inspect all work, with no script errors.
- **Arrival clock:** the mean of 300 waits was 2,475 tu, against 2,667 expected (z = −1.2).
  Rewinding with new luck redraws the arrival time.
- **Python:** `MSvenv/Scripts/python.exe -m pytest tests -q` gives 202 passed, 535 subtests passed.
- **Performance:** about 2.5 ms of JS per frame at 1,000 tu/s on `sample_high`. Headless Edge here
  only offers software GL, so check real-GPU fps once in a normal browser with `#debug`.

## Fixes after the review (3 Dec)

1. `changedAt` (float32, stored as t − t0) lost resolution in long fresh sessions. t0 now moves up
   to t once it lags by 1e5 tu (`_maybeRebaseGlow`).
2. An arrival rate α·γ/N > 1 was silently capped. It is now refused, as in Python.
3. Next arrival runs with a 1.5 s budget, so it can't freeze the page, and says why it stopped
   (new `lastRun` getter).
4. `importState` rejects duplicate species ids; `exportState` refuses more than 32,766 species.
5. In `ui.js`, a refused natural arrival now pauses the run and shows the reason.

## Known limits

- The JS dynamics match the kernel in distribution, not bit for bit. A loaded checkpoint continues
  with the app's own random stream.
- A Γ imported with short cycles is accepted. The cycle rule applies to future arrivals only, as in
  the app's own note on links.
- Exported states in `explorer/states/` are ignored by git; the two samples there are local copies.

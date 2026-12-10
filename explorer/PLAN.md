# Lattice explorer: a hands-on cascade viewer for the lichen model

## Context

The research log traces rises and collapses to **relays down chains of invasion links** (D13, 4 replayed
events). If the follower can't invade the original species, islands survive (fragmentation). If each
follower takes the ground in turn, islands are erased (consolidation). So far each event has been
studied by replaying the Python kernel offline and rendering videos. You want a fast, minimal,
good-looking local app where you can:

- run the model with all cycles allowed, or with cycles of length 2–K rejected, setting every
  important parameter;
- **click a site to introduce a newcomer that can invade the species you clicked**, while the
  lattice is running;
- **freeze the lattice, place several newcomers, then let it unfold**;
- watch the cascades that make and erase patches.

Decisions so far: a single local HTML file in the repo, with nothing sent over the network. The colour
direction is **lichen on granite**.

## Approach in one paragraph

One self-contained file, `explorer/lattice_explorer.html`, with inline JS and CSS and the font embedded.
It opens by double-click (`file://`), so no server, build step or module imports. The simulation is a
JS port of the kernel's rules, made fast with a **rejection-free (kinetic) Monte Carlo over the set of
active bonds**. It is statistically identical to `_run_compiled_simulation`, but jumps straight past
frozen time instead of burning attempts. It is not bit-exact with NumPy's PCG64 stream. Rendering is
one WebGL2 fragment shader that draws the lattice, rock, patch rims, live bonds and fading fronts at
screen resolution. A small Python exporter turns any checkpoint into a state the app can load. This
matters because a high-diversity state takes 10–90M time units to grow, which is out of reach in a
browser session.

---

## 1. Simulation core (JS, main thread, typed arrays)

Port these rules from `sim_modules.py`:

| Rule | Source |
|---|---|
| Attempt: random source site and one of 4 directions (up, right, down, left). The source invades the target if it is empty-usable, or if `Γ[src][tgt]` and they differ. Blocked targets are null. N attempts per time unit, blocked sites included. | `_run_compiled_simulation` L2741–2796 |
| Arrival: Bernoulli αγ/N after every attempt; site uniform over usable sites. Draw the row (new→live), then the column (live→new), each Bernoulli(γ), self = 0, forced link new→resident applied after the draws. Redraw the whole row and column until no forbidden cycle, up to the redraw limit. | L2798–2866 |
| Forbidden-cycle check, through the newcomer only (2-cycle test, then BFS to depth K−2) | `_new_species_closes_forbidden_cycle` L2425–2478 |
| Initial Γ (D×D, whole-matrix redraw when rejecting) | `update_Gamma` L2554–2567, `_has_forbidden_directed_cycle` L2390–2422 |
| Initial lattice (each of D species gets one site, the rest random, then shuffled) | `create_lattice` L2326–2365 |
| Blocked mask from p, then largest periodic 4-neighbour cluster (ties: first root in row-major order) | `percolation_simulation` L3762–3767, `_largest_usable_cluster_mask` L3562–3598 |
| Patch count (union-find, right and down bonds, periodic) | `_count_lattice_patches` L3843–3872 |
| Bond classes contact / frozen / active (same vocabulary as `boundaries.csv`) | `count_boundaries` L3879–3911 |

The data layout mirrors the kernel:
- an `Int32Array` lattice of slots (−1 empty, −2 blocked);
- a dense `Uint8Array` Γ indexed by slot, with capacity doubling;
- slot→id, counts, a live list with swap-remove, and a free-slot stack;
- `arrivedAt` per slot;
- `changedAt` (Float32) per site, for the front glow.

**Speed: kinetic MC over active directed bonds.**
- A directed bond has the same code as the kernel's event code, `4·site + dir`. It is active if the
  source is occupied and the target is empty-usable, or if Γ allows the invasion.
- Keep `activeList` (≤ 4N) and `posInList` (4N, −1 when absent). After any site change, re-evaluate
  its 4 outgoing and 4 incoming codes, so 8 O(1) updates.
- Per attempt, an invasion succeeds with probability A/(4N) and an arrival happens with
  probability αγ/N, independently. Draw geometric attempt-counts for both clocks. The smaller one
  fires; on a tie the invasion goes first, as in the kernel. The invasion clock is redrawn after
  every change of A. The arrival clock is redrawn only when α or γ changes.
- The fired invasion is a uniform pick from `activeList`. Time is attempts/N. This matches the
  kernel in distribution.
- **Frozen spells (A = 0, about 80% of states):** with "Skip frozen spells" on, time jumps to the next
  arrival. With natural arrivals off, the status reads "Frozen" until you click.
- Budget about 8 ms of simulation per frame. If the requested speed can't be met, the speed readout
  shows the achieved rate ("340 of 1,000 tu/s").
- Seeded PRNG (sfc32), with its state stored in snapshots, so a rewind replays the same luck.

**Manual introductions** use the same arrival function with the clicked site, so they get the same Γ
draw, forced link and cycle rule. If the redraw limit is exhausted, the placement is refused with the
message: "No links without a cycle of length ≤ K in 1,000,000 draws. Lower γ or the cycle limit."
(The kernel raises in that case; natural arrivals pause the run with the same message.) Clicking an
empty site places the newcomer with no forced link; clicking a blocked site does nothing.

**Snapshots:** each press of Play stores lattice, `changedAt`, Γ (live part), slot tables, clocks, t
and RNG in a ring of 20. **Rewind** restores the last one exactly (same luck). **Rewind with new luck**
restores it and reseeds, to see a different unfolding of the same placement.

## 2. Rendering (WebGL2, one full-screen fragment shader)

Textures:
- lattice slots (R16UI, sentinels for empty and blocked);
- `changedAt` (R32F);
- a palette per slot (RGBA8: colour plus a highlight or fade flag);
- Γ (R8UI, capacity²), used for the live-bond test in the shader.

Only dirty textures are uploaded each frame; at 200×200 that is under 250 KB.

What the shader draws, per screen pixel:
- **Species colour**, from the age palette below.
- **Rock** (blocked sites): granite base with a hash-noise speckle, stable per site.
- **Front glow:** the colour is mixed toward warm white by exp(−(t − changedAt)/τ_trail). Moving
  bands and erased islands light up even at high speed. τ_trail is set in View (default 30 tu).
- **Patch rims:** when a cell is drawn at 6 px or more, a 1-device-px dark rim where a neighbour holds
  another species. This is the "map lichen" look, and it makes islands countable by eye.
- **Live bonds** (toggle):
  - zoomed in: active borders are drawn as bright hairlines instead of dark rims;
  - zoomed out: cells on no active bond are dimmed by about 35%, so the parts of the lattice that
    can still move read at a glance.
- **Inspect overlay:** the selected species in magenta, species it can invade in cyan, species that
  can invade it in red, and all others faded toward stone. This is the mapping of the
  57538/57627/57632 render.

The canvas is sized by devicePixelRatio. Wheel zooms at the cursor, right- or middle-drag pans, and
`0` resets the view.

## 3. Visual design system

**Subject, audience, job.** A bench instrument for the lichen lattice, for you (and to show the
supervisor). Its job is to poke a living lattice and see what the cascade does.

**Palette.** Chrome tokens on `:root`, a dark variant under `prefers-color-scheme`, and the
`data-theme` override:

| Token | Light | Dark | Role |
|---|---|---|---|
| `--ground` | `#E4E5E0` | `#232725` | app background (pale and wet granite) |
| `--ink` | `#262A27` | `#E2E4DF` | text and icons |
| `--ink-soft` | `#5D625E` | `#9BA09B` | secondary text, inactive controls |
| `--rock` | `#8A8D88` | `#5E615D` | blocked sites (with speckle) |
| `--rim` | `#1C1E1B` | `#0E0F0E` | patch rims |
| `--focus` | `#3C5A78` | `#8FB0CF` | focus ring, active tool, manual-arrival ticks |
| `--sel` / `--prey` / `--pred` | `#D63FB0` / `#2BB3C9` / `#D93A3A` | same | inspect overlay |

**Species ramp** (OKLCH, by age rank):
- Hue runs from slate-blue `#6F8296` (oldest) through sea-green, moss and chartreuse to sulphur and
  Xanthoria orange `#EE9A2E` (newest).
- Chroma rises with youth, so newcomers are vivid and old species are muted.
- Lightness cycles over 3 levels between neighbours in age, as in `render_switch_videos.py`.
- The ramp is re-spread only when species are added or lost, so colours don't flicker.
- Optional "colour by id" mode: a hashed hue for maximum contrast.

**Type.** One family: **Geologica**, a variable font whose name and slightly mineral character suit
the subject. It is embedded as a base64 Latin woff2 subset so the file stays offline.
- Tabular figures for all numbers; verify `tnum` when building, and fall back to Segoe UI Variable.
- Scale: 12 for hints, 13 for labels and values, 15 for section names, 20 for the time readout.
- Weights 400 and 600 only. Sentence case everywhere, with no all-caps labels and no eyebrows.

**Layout.** The lattice is as large as the viewport height allows, left-aligned. A 272 px rail sits on
the right, separated from the lattice by a change of tone, with no border or shadow. Labels in the
rail are left-aligned and values right-aligned. Below 900 px wide, the rail drops under the lattice.

```
+--------------------------------------------------+-------------------+
| t 153,949,351   Running                          | Presets  [Capture]|
| +----------------------------------------------+ | Habitat           |
| |                                              | |  Size    200x200  |
| |                                              | |  p          0.30  |
| |          LATTICE  (square, max height)       | |  Largest cluster ✓|
| |   rock speckle, lichen patches, rims,        | |  D / seed  1 / 7  |
| |   glowing fronts                             | |  [New lattice]    |
| |                                              | | Links             |
| |                                              | |  γ         0.030  |
| |                                              | |  Cycles  reject   |
| +----------------------------------------------+ |          2 to [6] |
| ▶  step  takeover  next arrival  rewind          | Arrivals α 0.0125 |
|    speed ──────●──── 120 tu/s    Spawn | Inspect | View  …          |
+--------------------------------------------------+ S  ~~~~~~~~~~     |
                                                   | F  ~~~~~~~~~~     |
                                                   | Placed: #1042 …   |
                                                   +-------------------+
```

**Principles.**
1. The lattice is the interface; everything else recedes into stone tones.
2. All motion comes from the simulation. The UI has no entrance animations, only feedback on state
   changes (play/pause, refused placement).
3. Colour encodes age and relations, never decoration.
4. Every experiment can be undone: rewind to the moment you pressed Play.

**Review against generic defaults (changed before building):**
- The first idea was a dark dashboard with a viridis palette and a stack of sliders. That is the
  default "simulation UI". It was replaced with granite and lichen, which come from the model's own
  origin and give blocked sites a physical meaning (bare rock).
- Slider stacks became compact number fields that you **drag to scrub** (and can type into). The only
  slider is speed.
- No monospace data labels (tabular sans figures instead), no cards, no middle-dot meta strings, no
  arrow glyphs in buttons.
- The one bold element is the lattice rendering itself: lichen colours, rims, and glowing fronts.
  The rail stays quiet.

## 4. Controls and interaction

**Parameters** (all in the rail):
- **Presets.** "Paper Fig. 3": all cycles, γ 0.07, α 0.0125, p 0. "Capture setting": reject 2–6,
  γ 0.03, α 0.0125, p 0.3, largest cluster.
- **Habitat:** rows × cols (default 200×200, up to 512), p, largest cluster only, D, seed. These
  apply on **New lattice**; edited fields are marked as pending.
- **Links:** γ; cycles "Allow all" or "Reject 2 to K" (default K = 6); redraw limit (default 10⁶).
  These apply to future arrivals only, like a branch, since links never change.
- **Arrivals:** natural arrivals on/off, α (shown with "about one every 2,667 tu"), and force one
  arrival in each of the first 100 tu.
- **Run:** speed, a log slider from 0.5 to 5,000 tu/s; skip frozen spells.
- **View:** colour by age or by id; front glow and its τ; patch rims; live bonds; theme.
- **State:** Load state (drag a JSON onto the lattice or use the button); Save state. Both use one
  format, shared with the exporter.

**Readouts:**
- Over the lattice: t, and Running, Paused or Frozen.
- In the rail:
  - S, P, F = P/S, largest patch share, and active, frozen and contact bonds, recomputed about
    5 times a second;
  - sparklines of S and F over a sliding window, with ticks for natural arrivals (ink) and manual
    ones (`--focus`);
  - **Since Play:** ΔS, ΔP, and the largest-patch share then and now, as the outcome of each
    experiment;
  - **Placed:** the last 8 manual newcomers: id, the species it was placed on, and its fate ("alive,
    1,212 sites, 3 patches" or "extinct after 674 tu"). Clicking a row inspects that species.
- On hover: the site, species id, arrival time (or "before load"), sites, patches, how many live
  species it invades, and how many invade it.

**Keys and mouse:**

| Input | Action |
|---|---|
| Click (Spawn tool) | introduce a newcomer on the clicked site, running or paused |
| Shift + click | plant the selected species there, with no new links (for building relays by hand) |
| `I`, or hold Alt | Inspect: hover shows relations, click pins the selection, Esc clears it |
| Space | play / pause (pausing freezes the lattice; placements show a ring until Play) |
| `.` / `,` | step one time unit / one takeover |
| `N` | advance to the next arrival |
| `R` / Shift + `R` | rewind (same luck) / rewind with new luck |
| `[` `]` | slower / faster |
| Wheel, right-drag, `0` | zoom, pan, reset view |

Keyboard focus is always visible, and reduced-motion turns the front glow into a static tint.

## 5. Loading real states: `tools/export_explorer_state.py`

```
python tools/export_explorer_state.py <checkpoint.npz | folder> [--timestep T] -o explorer/states/name.json
```

- Uses `MS.load_checkpoint` (sim_modules.py L912), or `MS.recreate_checkpoint(folder, T)` (L1027) to
  rebuild a pruned snapshot. A rebuild costs up to about 13 min, and the script says so before it
  starts.
- Writes JSON with:
  - `format: "lattice-explorer/1"`, the shape and `t`;
  - γ, α, p, `effective_p`, `largest_cluster_only`, `max_forbidden_cycle_length`, and the redraw limit;
  - `species` (ids in Γ order) and `newest_species`;
  - the lattice as base64 Int16 compact indices (−1 blocked, −2 empty);
  - Γ as base64 `np.packbits(Gamma, axis=1)`.
- Prints S and `count_patches(lattice)` so they can be compared with the app's readout. The RNG
  state is dropped; the browser starts its own stream from the loaded state.
- Example: the state just before the 153,949,351 wave newcomer, rebuilt from the capture folder, to
  replay that relay by hand and try variants.
- `explorer/states/` is added to `.gitignore`.

## Files

The app is one folder of **classic scripts**, loaded with `<script src>`. Classic scripts work over
`file://`, unlike ES modules, workers and fetch, so double-click still works with no build step, and
parallel agents never edit the same file.

| File | Change |
|---|---|
| `explorer/lattice_explorer.html` | new; page shell; loads the files below in order |
| `explorer/style.css`, `explorer/font.css` | new; tokens and layout; Geologica as base64 woff2, with a system fallback |
| `explorer/sim.js` | new; simulation core (no DOM; also runs under Node) |
| `explorer/palette.js` | new; lichen age ramp and the inspect overlay |
| `explorer/render.js` | new; WebGL2 renderer, zoom, pan, picking |
| `explorer/ui.js` | new; rail, controls, keys, readouts, sparklines, main loop |
| `explorer/selftest.js` | new; loaded only for `#selftest`; includes a literal port of the kernel loop |
| `tools/export_explorer_state.py` | new; checkpoint → JSON |
| `tests/test_export_explorer_state.py` | new; exports a tiny 20×20 run made with the existing `SimulationConfig` into a tmp folder, decodes the JSON, and checks lattice, Γ, species and the blocked mask against `load_checkpoint` |
| `README.md` | a short "Lattice explorer" section: how to open it, the keys, and how to export a state |
| `.gitignore` | `explorer/states/` |

## Module contract (shared by all agents)

Every script attaches one global (`globalThis.X`) and imports nothing. Only `ui.js` and `render.js`
touch the DOM.

**`sim.js` defines `globalThis.LatticeSim`:**
```js
class LatticeSim {
  newLattice(p)        // {rows, cols, p, largestClusterOnly, D, seed, gamma, alpha,
                       //  cycleK /*0 = allow all*/, redrawLimit, naturalArrivals, populateFirst100, skipFrozen}
  setParams(partial)   // gamma, alpha, cycleK, redrawLimit, naturalArrivals, populateFirst100, skipFrozen
                       //   (future arrivals only; redraws the arrival clock)
  advance(dtTu, budgetMs) // -> {advancedTu, takeovers, arrivals, hitBudget, skippedFrozen}
  stepTakeover()       // exactly one invasion, or the arrival if its clock fires first -> bool
  toNextArrival()      // run until the next natural arrival has happened -> bool (false if arrivals are off)
  introduceAt(site)    // -> {ok, slot, id, residentSlot, residentId, message}  (same rule as natural arrivals)
  plantAt(site, slot)  // existing species, no new links -> bool
  snapshot()           // -> opaque object (deep copy, includes RNG and clocks)
  restore(snap, {reseed = false} = {})
  stats()              // -> {S, P, F, largestShare, active, frozen, contact, usable}  (undirected bonds)
  speciesInfo(slot)    // -> {slot, id, arrivedAt /*null if before load*/, sites, patches, preyCount, predatorCount}
  preyOf(slot), predatorsOf(slot) // -> Int32Array of live slots
  drainEvents()        // -> [{type:'arrival'|'extinction', t, id, slot, site, manual, residentId}]
  exportState(), importState(obj) // the "lattice-explorer/1" JSON (§5); the app adds {rng, arrivedAt, t0}
  // read-only public fields
  rows, cols, N, t, t0, A, newestId, params,
  lat /*Int32Array N: slot ≥ 0, −1 empty, −2 blocked*/,
  changedAt /*Float32Array N, stores t − t0; −1e9 = never*/,
  cap, gamma /*Uint8Array cap*cap, [inv*cap+prey]*/, slotId /*Int32Array cap, −1 free*/,
  counts, arrivedAt /*Float64Array cap*/, live /*Int32Array*/, liveCount,
  latVersion, gammaVersion, speciesVersion   // bump on change, so render and ui upload or recompute lazily
}
```
`changedAt` is stored relative to `t0` (the load or new-lattice time), because float32 can't resolve
single time units near t = 1.5×10⁸.

**`palette.js` defines `globalThis.LichenPalette`:**
- `build(sim, mode /*'age'|'id'*/)` returns a `Uint8Array(cap*4)` of RGBA per slot (free slots α = 0).
- `overlay(sim, selectedSlot)` returns a `Uint8Array(cap)`: 0 normal, 1 selected, 2 prey,
  3 predator, 4 faded (or `null` if nothing is selected).
- `css(rgbaArray, slot)` returns `'rgb(r g b)'` for swatches in the rail.

**`render.js` defines `globalThis.LatticeRenderer`:**
- `new LatticeRenderer(canvas)` throws an `Error` with a readable message if WebGL2 is missing.
- `resize()`
- `draw(sim, opts)`, where `opts` is `{palette, paletteVersion, overlay, glow, tau, rims, liveBonds,
  reducedMotion, theme, markers: [site,...]}`.
- `zoomAt(clientX, clientY, factor)`, `panBy(dxCss, dyCss)`, `resetView()`
- `siteAt(clientX, clientY)` returns a site index, or −1.
- `cellSizePx`, a getter in device px.

**`selftest.js` defines `globalThis.runSelfTests(LatticeSim)`.** It returns
`{pass, lines:[...]}`, writes the result to `<pre id="selftest">` when a DOM exists, and also runs
under Node: `node -e "…require sim.js and selftest.js…"`.

## Execution: parallel agents (auto mode)

Wave 1 runs at once. Each agent owns disjoint files, reads this plan, and builds against the
contract above:

| Agent | Model / effort | Owns |
|---|---|---|
| A, sim core | Fable 5.2 / high | `explorer/sim.js` (correctness-critical: kernel rules, kinetic MC, cycle check, percolation, patches, snapshots, import/export) |
| B, renderer | Opus 5.5 / high | `explorer/render.js`, `explorer/palette.js` (shader, rock speckle, rims, glow, live bonds, overlay, OKLCH ramp) |
| C, UI and design | Opus 5.5 / high | `explorer/lattice_explorer.html`, `style.css`, `font.css`, `ui.js` (rail, scrub fields, keys, readouts, sparklines, Placed list, main loop, design tokens in §3) |
| D, exporter | Sonnet 5.5 / medium | `tools/export_explorer_state.py`, `tests/test_export_explorer_state.py`, README section, `.gitignore` |
| E, self-tests | Sonnet 5.5 / high | `explorer/selftest.js`, including a literal port of the kernel loop for the kinetic MC comparison |

Wave 2, me plus agents:
1. Integrate: run the self-tests under Node and in headless Edge, then route each failure back to
   its owner through SendMessage.
2. Take screenshots and critique the visuals myself, then send fixes to B or C.
3. A fresh independent review of `sim.js` against the kernel by Opus 5.5 at medium effort, given the
   code and the kernel line references but not this plan's conclusions.
4. Run the full pytest suite, then report.

## Verification

1. `python -m pytest tests/test_export_explorer_state.py`, and the full suite still passes
   (`python -m pytest tests`).
2. Open `explorer/lattice_explorer.html#selftest` in Edge or Chrome. All in-page checks must pass:
   - the active-bond set equals a brute-force recount after 10⁵ events with arrivals;
   - no directed cycle of length ≤ K among live species after 500 arrivals at γ = 0.1, K = 6
     (brute-force DFS);
   - the largest-cluster mask is connected and kept the right component;
   - the patch count equals a plain flood fill;
   - **kinetic MC against a literal port of the kernel loop:** the distribution of times for one
     invader to sweep a 40×40 resident from a single site agrees in mean and spread within 3 SE over
     500 seeds. This verifies the speed trick against the kernel's own rule.
3. Export a real state from `checkpoints/` and load it. The app's S and P equal the exporter's
   printout.
4. Performance, with the `#debug` overlay showing fps and achieved tu/s at 200×200:
   - 60 fps and at least 1,000 tu/s on a loaded high-diversity state;
   - stays responsive on a fresh D = 50 lattice;
   - a click is visible on the next frame.
5. Visual self-critique: capture screenshots with headless Edge
   (`msedge --headless=new --screenshot`) at three zooms and in both themes. Check rims, glow,
   inspect colours, and rail legibility. Then run the hand flow: preset, then click while running,
   then pause, place 3 newcomers, play, rewind, and rewind with new luck.

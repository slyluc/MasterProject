/* Lattice explorer: species colours and the inspect overlay.
 *
 * Classic script, no imports. Attaches globalThis.LichenPalette.
 *
 *   build(sim, mode)            -> Uint8Array(cap*4) RGBA per slot (free slots alpha 0)
 *   overlay(sim, selectedSlot)  -> Uint8Array(cap): 0 normal, 1 selected, 2 prey, 3 predator,
 *                                  4 faded; null when nothing is selected
 *   css(rgba, slot)             -> 'rgb(r g b)'
 *
 * Age mode ranks the live species by permanent id (ids rise with arrival) and walks the lichen
 * ramp in OKLCH: slate-blue (oldest), sea-green, moss, chartreuse, sulphur, Xanthoria orange
 * (newest). Chroma and lightness rise with youth, so old species are muted and newcomers vivid.
 * Lightness also cycles over three levels between neighbours in age, as in
 * tools/render_switch_videos.py, so species of neighbouring ages never look alike.
 *
 * The lightness level of a species is remembered per sim (by id) once assigned, so an
 * extinction does not reshuffle the levels of every younger species. A new species takes the
 * level that neither of the two species just older than it has; with that rule, the loss of any
 * single species still leaves its two neighbours on different levels.
 */
(function () {
  'use strict';

  // ---- OKLab / OKLCH <-> sRGB (Björn Ottosson's matrices) ----

  function srgbToLinear(c) {
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  function linearToSrgb(c) {
    return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  }

  function linearToOklab(r, g, b) {
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    return [
      0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
      1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
      0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ];
  }

  function oklabToLinear(L, a, b) {
    const l = L + 0.3963377774 * a + 0.2158037573 * b;
    const m = L - 0.1055613458 * a - 0.0638541728 * b;
    const s = L - 0.0894841775 * a - 1.2914855480 * b;
    const l3 = l * l * l, m3 = m * m * m, s3 = s * s * s;
    return [
      4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
      -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
      -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
    ];
  }

  function hexToOklch(hex) {
    const n = parseInt(hex.slice(1), 16);
    const lab = linearToOklab(srgbToLinear(((n >> 16) & 255) / 255),
                              srgbToLinear(((n >> 8) & 255) / 255),
                              srgbToLinear((n & 255) / 255));
    let h = Math.atan2(lab[2], lab[1]) * 180 / Math.PI;
    if (h < 0) h += 360;
    return [lab[0], Math.hypot(lab[1], lab[2]), h];
  }

  function lchToLinear(L, C, h) {
    const hr = h * Math.PI / 180;
    return oklabToLinear(L, C * Math.cos(hr), C * Math.sin(hr));
  }

  const EPS = 1e-4;
  function inGamut(rgb) {
    return rgb[0] >= -EPS && rgb[0] <= 1 + EPS && rgb[1] >= -EPS && rgb[1] <= 1 + EPS &&
           rgb[2] >= -EPS && rgb[2] <= 1 + EPS;
  }

  /** OKLCH -> sRGB bytes, mapped into gamut by lowering chroma at fixed L and h. */
  function oklchToSrgb8(L, C, h, out, o) {
    L = Math.min(1, Math.max(0, L));
    let rgb = lchToLinear(L, C, h);
    if (!inGamut(rgb)) {
      let lo = 0, hi = C;
      for (let i = 0; i < 22; i++) {
        const mid = 0.5 * (lo + hi);
        if (inGamut(lchToLinear(L, mid, h))) lo = mid; else hi = mid;
      }
      rgb = lchToLinear(L, lo, h);
    }
    for (let k = 0; k < 3; k++) {
      const v = linearToSrgb(Math.min(1, Math.max(0, rgb[k])));
      out[o + k] = Math.round(Math.min(1, Math.max(0, v)) * 255);
    }
    out[o + 3] = 255;
  }

  // ---- The lichen ramp ----

  const RAMP_HEX = ['#6F8296', '#5E9A86', '#7FA25A', '#B7C548', '#E6D545', '#EE9A2E'];
  const RAMP = RAMP_HEX.map(hexToOklch);
  // The oldest stop is lifted a little in lightness and chroma, so the oldest species read as
  // blue-grey lichen, clearly lighter and bluer than the dark granite, not as more grey stone.
  RAMP[0][0] = Math.max(RAMP[0][0], 0.63);
  RAMP[0][1] = Math.max(RAMP[0][1], 0.056);
  // Make each segment take the short way round the hue circle.
  for (let i = 1; i < RAMP.length; i++) {
    while (RAMP[i][2] - RAMP[i - 1][2] > 180) RAMP[i][2] -= 360;
    while (RAMP[i][2] - RAMP[i - 1][2] < -180) RAMP[i][2] += 360;
  }

  /** The ramp at f in [0, 1] (0 oldest, 1 newest), as [L, C, h]. */
  function rampAt(f) {
    const x = Math.min(1, Math.max(0, f)) * (RAMP.length - 1);
    const i = Math.min(RAMP.length - 2, Math.floor(x));
    const u = x - i, a = RAMP[i], b = RAMP[i + 1];
    return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
  }

  // Three lightness levels: darker, plain, lighter. Species stay within [L_MIN, L_MAX], so even
  // the darker level sits well above the rock (OKLCH L about 0.36-0.45 in both themes).
  // The darker step shrinks with youth (f), so the newest species never sink into browns.
  const L_DARK = -0.10, L_LIGHT = 0.08, L_MIN = 0.52, L_MAX = 0.92;
  function levelLightness(L, level, f) {
    if (level === 0) return Math.max(L_MIN, L + L_DARK * (1 - 0.45 * (f || 0)));
    if (level === 2) return Math.min(L_MAX, L + L_LIGHT);
    return Math.min(L_MAX, L);
  }

  // ---- Persistent lightness levels per sim ----

  const levelCache = new WeakMap(); // sim -> {levels: Map(id -> level), lastT}

  function liveSorted(sim) {
    const n = sim.liveCount | 0;
    const slots = new Int32Array(n);
    for (let i = 0; i < n; i++) slots[i] = sim.live[i];
    const ids = sim.slotId;
    slots.sort(function (a, b) { return ids[a] - ids[b]; });
    return slots;
  }

  function assignLevels(sim, slots) {
    let cache = levelCache.get(sim);
    if (!cache) { cache = { levels: new Map(), lastT: -Infinity }; levelCache.set(sim, cache); }
    const levels = cache.levels, ids = sim.slotId, n = slots.length;
    if (sim.t < cache.lastT) {
      // Rewind, reload or new lattice: ids above the newest live one may be handed out again.
      const maxId = n ? ids[slots[n - 1]] : -1;
      for (const id of Array.from(levels.keys())) if (id > maxId) levels.delete(id);
      let clash = false;
      for (let i = 1; i < n && !clash; i++) {
        const a = levels.get(ids[slots[i - 1]]), b = levels.get(ids[slots[i]]);
        clash = a !== undefined && a === b;
      }
      if (clash) levels.clear();
    }
    cache.lastT = sim.t;
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const id = ids[slots[i]];
      let lv = levels.get(id);
      if (lv === undefined) {
        const p1 = i >= 1 ? out[i - 1] : -1, p2 = i >= 2 ? out[i - 2] : -1;
        if (p1 < 0) lv = 1; // the oldest (or a lone) species starts on the plain level
        else if (p2 < 0 || p2 === p1) lv = (p1 + 1) % 3;
        else lv = 3 - p1 - p2; // the level neither predecessor has
        levels.set(id, lv);
      }
      out[i] = lv;
    }
    // Keep the map from growing without bound over very long runs.
    if (levels.size > 4 * n + 4096) {
      const keep = new Set();
      for (let i = 0; i < n; i++) keep.add(ids[slots[i]]);
      for (const id of Array.from(levels.keys())) if (!keep.has(id)) levels.delete(id);
    }
    return out;
  }

  // ---- Public API ----

  const GOLDEN = 0.6180339887498949;
  const AGE_STRETCH = 1.6;  // see build()
  const LEVEL_HUE = 7;      // degrees of hue turn for the darker / lighter level

  function build(sim, mode) {
    const cap = sim.cap | 0;
    const out = new Uint8Array(cap * 4); // free slots stay at alpha 0
    const slots = liveSorted(sim);
    const n = slots.length;
    if (mode === 'id') {
      for (let i = 0; i < n; i++) {
        const s = slots[i], id = sim.slotId[s];
        const h = ((id * GOLDEN) % 1) * 360 + 25;
        const lv = ((id % 3) + 3) % 3;
        oklchToSrgb8(levelLightness(0.70, lv), 0.115, h, out, s * 4);
      }
      return out;
    }
    const levels = assignLevels(sim, slots);
    for (let i = 0; i < n; i++) {
      // Rank -> ramp position, stretched toward the young end (f = r^1.6): in real states the
      // youngest tenth of the species usually holds most of the area, so the ramp's warm end
      // gets more room per rank. A lone species (a fresh lattice) is the oldest: slate-blue.
      const f = n > 1 ? Math.pow(i / (n - 1), AGE_STRETCH) : 0;
      const lch = rampAt(f);
      // Chroma rises with youth on top of the ramp's own rise, so the oldest stay muted.
      const C = lch[1] * (0.9 + 0.2 * f);
      // The darker and lighter levels also turn the hue a little either way, so neighbours in
      // age differ in hue as well as lightness where the ramp is crowded.
      const h = lch[2] + (levels[i] - 1) * LEVEL_HUE;
      oklchToSrgb8(levelLightness(lch[0], levels[i], f), C, h, out, slots[i] * 4);
    }
    return out;
  }

  function overlay(sim, selectedSlot) {
    if (selectedSlot === null || selectedSlot === undefined || selectedSlot < 0) return null;
    const cap = sim.cap | 0, g = sim.gamma, sel = selectedSlot | 0;
    const out = new Uint8Array(cap);
    const n = sim.liveCount | 0;
    for (let i = 0; i < n; i++) {
      const s = sim.live[i];
      if (s === sel) { out[s] = 1; continue; }
      const prey = g[sel * cap + s] !== 0;      // selected can invade s
      const predator = g[s * cap + sel] !== 0;  // s can invade selected
      // A species that is both prey and predator (a 2-cycle, possible when cycles are allowed)
      // is shown as a predator: the threat to the selected species is the more telling relation.
      out[s] = predator ? 3 : prey ? 2 : 4;
    }
    if (sel < cap && sim.slotId[sel] >= 0) out[sel] = 1;
    return out;
  }

  function css(rgba, slot) {
    const o = slot * 4;
    return 'rgb(' + rgba[o] + ' ' + rgba[o + 1] + ' ' + rgba[o + 2] + ')';
  }

  globalThis.LichenPalette = {
    build: build,
    overlay: overlay,
    css: css,
    // Exposed for tests and for the renderer's chrome colours; not part of the contract.
    _oklchToSrgb8: oklchToSrgb8,
    _hexToOklch: hexToOklch,
  };
})();

/* Lattice explorer: self-tests for the simulation core (explorer/sim.js).
 *
 * Classic script, no imports. Defines globalThis.runSelfTests(LatticeSim, opts).
 *
 *   Node:     node explorer/selftest.js [--quick] [--only=5,7] [--seeds=N] [--seed=N] [--quiet]
 *   Browser:  load sim.js, then this file, then call
 *               runSelfTests(LatticeSim, {quick: true})
 *             It writes the lines into <pre id="selftest"> (created if missing)
 *             and sets document.title to "selftest: PASS" or "selftest: FAIL".
 *             In a browser, quick mode is the default unless location.hash
 *             contains "full".
 *
 * opts: {quick, only: ['5','7a',...] (id prefixes), log: fn(line), seed (harness PRNG), seeds (samples per statistical comparison)}
 *
 * Only public contract fields of LatticeSim are used. The kinetic Monte Carlo
 * (test 5) is compared with a literal JS port of the attempt loop of
 * _run_compiled_simulation in sim_modules.py (N attempts per time unit, random
 * source and direction, Bernoulli alpha*gamma/N arrival after every attempt).
 */
(function () {
  'use strict';

  var G = typeof globalThis !== 'undefined' ? globalThis : (typeof window !== 'undefined' ? window : this);
  var BIG = 1e7; // "no wall-clock budget" for advance()

  function now() {
    return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();
  }

  // ---------------------------------------------------------------- PRNG
  // sfc32 seeded through splitmix32. Used only by the test harness and by the
  // literal kernel port; it is unrelated to the PRNG inside sim.js.
  function makeRng(seed) {
    var s = (seed >>> 0) || 1;
    function sm() {
      s = (s + 0x9e3779b9) >>> 0;
      var z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
      return (z ^ (z >>> 16)) >>> 0;
    }
    var a = sm() | 0, b = sm() | 0, c = sm() | 0, d = sm() | 0;
    function next() {
      var t = (((a + b) | 0) + d) | 0;
      d = (d + 1) | 0;
      a = b ^ (b >>> 9);
      b = (c + (c << 3)) | 0;
      c = (c << 21) | (c >>> 11);
      c = (c + t) | 0;
      return (t >>> 0) / 4294967296;
    }
    for (var i = 0; i < 16; i++) next();
    return {
      next: next,
      int: function (n) { return Math.floor(next() * n); }
    };
  }

  function hashStr(str) {
    var h = 2166136261 >>> 0;
    for (var i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; }
    return h >>> 0;
  }

  // ------------------------------------------------------------ base64 etc.
  function b64enc(u8) {
    if (typeof Buffer !== 'undefined') return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('base64');
    var s = '';
    for (var i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
    return btoa(s);
  }
  function b64dec(str) {
    if (typeof Buffer !== 'undefined') { var b = Buffer.from(str, 'base64'); return new Uint8Array(b.buffer, b.byteOffset, b.length); }
    var bin = atob(str), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function encInt16(arr) {
    var u8 = new Uint8Array(arr.length * 2);
    for (var i = 0; i < arr.length; i++) { var v = arr[i]; u8[2 * i] = v & 255; u8[2 * i + 1] = (v >> 8) & 255; }
    return b64enc(u8);
  }
  function decInt16(str) {
    var u8 = b64dec(str), n = u8.length >> 1, out = new Int16Array(n);
    for (var i = 0; i < n; i++) out[i] = ((u8[2 * i] | (u8[2 * i + 1] << 8)) << 16) >> 16;
    return out;
  }
  // numpy-style np.packbits(M, axis=1), big bit order; M is D*D row-major.
  function packRows(M, D) {
    var rb = Math.ceil(D / 8), out = new Uint8Array(D * rb);
    for (var i = 0; i < D; i++) for (var j = 0; j < D; j++) if (M[i * D + j]) out[i * rb + (j >> 3)] |= (0x80 >> (j & 7));
    return b64enc(out);
  }
  function unpackRows(str, D) {
    var rb = Math.ceil(D / 8), u8 = b64dec(str), M = new Uint8Array(D * D);
    if (u8.length !== D * rb) return null;
    for (var i = 0; i < D; i++) for (var j = 0; j < D; j++) M[i * D + j] = (u8[i * rb + (j >> 3)] >> (7 - (j & 7))) & 1;
    return M;
  }

  // ---------------------------------------------------------- lattice utils
  var nbCache = {};
  // nb[4*site+dir]: dir 0 up, 1 right, 2 down, 3 left, periodic.
  function neighbours(rows, cols) {
    var key = rows + 'x' + cols;
    if (nbCache[key]) return nbCache[key];
    var nb = new Int32Array(4 * rows * cols);
    for (var r = 0; r < rows; r++) for (var c = 0; c < cols; c++) {
      var s = r * cols + c;
      nb[4 * s] = ((r + rows - 1) % rows) * cols + c;
      nb[4 * s + 1] = r * cols + (c + 1) % cols;
      nb[4 * s + 2] = ((r + 1) % rows) * cols + c;
      nb[4 * s + 3] = r * cols + (c + cols - 1) % cols;
    }
    nbCache[key] = nb;
    return nb;
  }

  // Connected components of sites with key(site) >= 0 joined when keys are
  // equal, periodic 4-neighbourhood. Components are numbered in row-major
  // order of their first site. Returns {count, sizes, label}.
  function components(rows, cols, keyArr) {
    var N = rows * cols, nb = neighbours(rows, cols);
    var label = new Int32Array(N).fill(-1), sizes = [], stack = new Int32Array(N), count = 0;
    for (var s0 = 0; s0 < N; s0++) {
      if (keyArr[s0] < 0 || label[s0] >= 0) continue;
      var k = keyArr[s0], sp = 0, size = 0;
      stack[sp++] = s0; label[s0] = count;
      while (sp) {
        var s = stack[--sp]; size++;
        for (var d = 0; d < 4; d++) {
          var t = nb[4 * s + d];
          if (label[t] < 0 && keyArr[t] === k) { label[t] = count; stack[sp++] = t; }
        }
      }
      sizes.push(size); count++;
    }
    return { count: count, sizes: sizes, label: label };
  }

  // Count of active directed bonds, as the plan defines them: source occupied,
  // target empty-usable, or Gamma[src][tgt] with different species.
  function countActive(rows, cols, lat, gam, cap) {
    var N = rows * cols, nb = neighbours(rows, cols), n = 0;
    for (var s = 0; s < N; s++) {
      var a = lat[s];
      if (a < 0) continue;
      for (var d = 0; d < 4; d++) {
        var t = lat[nb[4 * s + d]];
        if (t === -1) n++;
        else if (t >= 0 && t !== a && gam[a * cap + t]) n++;
      }
    }
    return n;
  }

  // Port of count_boundaries: right and down bond of every site, once each.
  function boundaries(rows, cols, lat, gam, cap) {
    var N = rows * cols, nb = neighbours(rows, cols), frozen = 0, active = 0;
    for (var s = 0; s < N; s++) {
      var a = lat[s];
      if (a < 0) continue;
      for (var k = 1; k <= 2; k++) {
        var b = lat[nb[4 * s + k]];
        if (b < 0 || b === a) continue;
        if (gam[a * cap + b] || gam[b * cap + a]) active++; else frozen++;
      }
    }
    return { frozen: frozen, active: active, contact: frozen + active };
  }

  function patchStats(rows, cols, lat) {
    var key = new Int32Array(rows * cols);
    for (var i = 0; i < key.length; i++) key[i] = lat[i] >= 0 ? lat[i] : -1;
    var comp = components(rows, cols, key), largest = 0;
    for (var j = 0; j < comp.sizes.length; j++) if (comp.sizes[j] > largest) largest = comp.sizes[j];
    return { P: comp.count, largest: largest };
  }

  // Shortest directed cycle search over a small digraph given as adjacency
  // lists. Returns an array of nodes of a cycle with 2 <= length <= K, or null.
  function findShortCycle(adj, n, K) {
    var onPath = new Uint8Array(n);
    function search(start) {
      var nodes = [start];
      function rec(u) {
        var depth = nodes.length - 1, out = adj[u]; // depth = edges from start to u
        for (var i = 0; i < out.length; i++) {
          var v = out[i];
          if (v === start) { if (depth + 1 >= 2 && depth + 1 <= K) return true; continue; }
          if (v < start || onPath[v] || depth + 1 >= K) continue;
          onPath[v] = 1; nodes.push(v);
          if (rec(v)) return true;
          nodes.pop(); onPath[v] = 0;
        }
        return false;
      }
      onPath[start] = 1;
      var found = rec(start);
      onPath[start] = 0;
      return found ? nodes.slice() : null;
    }
    for (var s = 0; s < n; s++) {
      var c = search(s);
      if (c) return c;
    }
    return null;
  }

  function liveSlots(sim) {
    var out = [];
    for (var i = 0; i < sim.liveCount; i++) out.push(sim.live[i]);
    return out;
  }
  function liveCycle(sim, K) {
    var L = liveSlots(sim), n = L.length, cap = sim.cap, g = sim.gamma, adj = [];
    for (var i = 0; i < n; i++) {
      var a = [];
      for (var j = 0; j < n; j++) if (i !== j && g[L[i] * cap + L[j]]) a.push(j);
      adj.push(a);
    }
    var c = findShortCycle(adj, n, K);
    return c ? c.map(function (i) { return sim.slotId[L[i]]; }) : null;
  }
  function slotOfId(sim, id) {
    for (var i = 0; i < sim.cap; i++) if (sim.slotId[i] === id) return i;
    return -1;
  }

  // Structural invariants of a LatticeSim; returns a list of error strings.
  function checkBookkeeping(sim, label) {
    var errs = [], rows = sim.rows, cols = sim.cols, N = rows * cols, cap = sim.cap, lat = sim.lat;
    label = label ? label + ': ' : '';
    if (sim.N !== N) errs.push(label + 'N=' + sim.N + ' but rows*cols=' + N);
    if (lat.length < N) { errs.push(label + 'lat too short'); return errs; }
    var tally = new Int32Array(cap), bad = 0;
    for (var s = 0; s < N; s++) {
      var v = lat[s];
      if (v === -1 || v === -2) continue;
      if (v < 0 || v >= cap || sim.slotId[v] < 0) { bad++; continue; }
      tally[v]++;
    }
    if (bad) errs.push(label + bad + ' sites hold an invalid or dead slot');
    var inLive = new Uint8Array(cap), dup = 0;
    for (var i = 0; i < sim.liveCount; i++) {
      var sl = sim.live[i];
      if (sl < 0 || sl >= cap) { errs.push(label + 'live[' + i + ']=' + sl + ' out of range'); continue; }
      if (inLive[sl]) dup++;
      inLive[sl] = 1;
    }
    if (dup) errs.push(label + dup + ' duplicate entries in live list');
    var nOcc = 0, mism = 0;
    for (var q = 0; q < cap; q++) {
      if (tally[q] > 0) nOcc++;
      if (sim.counts[q] !== tally[q] && (tally[q] > 0 || sim.slotId[q] >= 0)) mism++;
      if ((tally[q] > 0) !== (inLive[q] === 1)) mism++;
      if (sim.slotId[q] >= 0 && !inLive[q]) mism++;
    }
    if (mism) errs.push(label + mism + ' slots disagree between counts/live/slotId and the lattice');
    if (nOcc !== sim.liveCount) errs.push(label + 'liveCount=' + sim.liveCount + ' but ' + nOcc + ' species occupy sites');
    var g = sim.gamma, gbad = 0;
    for (var a = 0; a < sim.liveCount; a++) {
      var la = sim.live[a];
      if (g[la * cap + la]) gbad++;
      for (var b = 0; b < sim.liveCount; b++) { var gv = g[la * cap + sim.live[b]]; if (gv !== 0 && gv !== 1) gbad++; }
    }
    if (gbad) errs.push(label + gbad + ' gamma entries on live slots are not 0/1 or have a nonzero diagonal');
    var brute = countActive(rows, cols, lat, g, cap);
    if (sim.A !== brute) errs.push(label + 'A=' + sim.A + ' but brute-force active bonds=' + brute);
    return errs;
  }

  function copyState(sim) {
    return { lat: Int32Array.from(sim.lat), t: sim.t, newestId: sim.newestId, liveCount: sim.liveCount,
      ids: liveSlots(sim).map(function (s) { return sim.slotId[s]; }).sort(function (a, b) { return a - b; }) };
  }
  function sameLattice(a, b) {
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  // Compare two sims by species id (slot numbering may differ).
  function sameByIds(s1, s2) {
    if (s1.rows !== s2.rows || s1.cols !== s2.cols) return 'shape differs';
    var N = s1.rows * s1.cols;
    for (var s = 0; s < N; s++) {
      var a = s1.lat[s], b = s2.lat[s];
      if (a < 0 || b < 0) { if (a !== b) return 'site ' + s + ' differs (' + a + ' vs ' + b + ')'; continue; }
      if (s1.slotId[a] !== s2.slotId[b]) return 'site ' + s + ' holds id ' + s1.slotId[a] + ' vs ' + s2.slotId[b];
    }
    var L1 = liveSlots(s1), L2 = liveSlots(s2);
    if (L1.length !== L2.length) return 'live count differs';
    for (var i = 0; i < L1.length; i++) {
      var id1 = s1.slotId[L1[i]], j = slotOfId(s2, id1);
      if (j < 0) return 'id ' + id1 + ' missing';
      for (var k = 0; k < L1.length; k++) {
        var id2 = s1.slotId[L1[k]], j2 = slotOfId(s2, id2);
        if (s1.gamma[L1[i] * s1.cap + L1[k]] !== s2.gamma[j * s2.cap + j2]) return 'gamma differs for ids ' + id1 + ',' + id2;
      }
    }
    return null;
  }

  // ----------------------------------------------------- state construction
  // Build a "lattice-explorer/1" JSON object from plain arrays.
  //   lattice: Int16Array of compact species indices (-1 blocked, -2 empty)
  //   M: Uint8Array D*D (invader row, prey column); ids: species ids in index order
  function buildState(o) {
    var D = o.ids.length, blocked = 0, N = o.rows * o.cols;
    for (var i = 0; i < N; i++) if (o.lattice[i] === -1) blocked++;
    var newest = o.newest !== undefined ? o.newest : Math.max.apply(null, o.ids);
    return {
      format: 'lattice-explorer/1', rows: o.rows, cols: o.cols, t: o.t !== undefined ? o.t : 0,
      gamma: o.gamma !== undefined ? o.gamma : 0.3, alpha: o.alpha !== undefined ? o.alpha : 0,
      p: o.p !== undefined ? o.p : blocked / N, effective_p: blocked / N,
      largest_cluster_only: !!o.lcc, max_forbidden_cycle_length: o.K || 0,
      max_cycle_rejection_attempts: o.redraw || 1000000,
      species: o.ids.slice(), newest_species: newest,
      lattice: encInt16(o.lattice), gamma_bits: packRows(o.M, D)
    };
  }

  // Blocked mask with only the largest periodic component of usable sites kept
  // (if keepLargest), Bernoulli(p) blocked otherwise. Returns Uint8Array 1=blocked.
  function makeMask(rows, cols, p, rng, keepLargest) {
    var N = rows * cols, blocked = new Uint8Array(N), key = new Int32Array(N);
    for (var i = 0; i < N; i++) { blocked[i] = rng.next() < p ? 1 : 0; key[i] = blocked[i] ? -1 : 0; }
    if (keepLargest) {
      var comp = components(rows, cols, key), best = -1, bs = 0;
      for (var c = 0; c < comp.count; c++) if (comp.sizes[c] > bs) { bs = comp.sizes[c]; best = c; }
      for (var s = 0; s < N; s++) if (!blocked[s] && comp.label[s] !== best) blocked[s] = 1;
    }
    return blocked;
  }

  function randomMatrix(D, density, rng) {
    var M = new Uint8Array(D * D);
    for (var i = 0; i < D; i++) for (var j = 0; j < D; j++) if (i !== j && rng.next() < density) M[i * D + j] = 1;
    return M;
  }

  // Species from periodic Voronoi blobs, so patches are large; some empties and blocked sites.
  function blobLattice(rows, cols, D, nBlobs, pBlocked, pEmpty, rng) {
    var N = rows * cols, lat = new Int16Array(N), seeds = [];
    for (var b = 0; b < nBlobs; b++) seeds.push({ r: rng.int(rows), c: rng.int(cols), sp: b < D ? b : rng.int(D) });
    for (var s = 0; s < N; s++) {
      var r = (s / cols) | 0, c = s % cols, best = 1e9, sp = 0;
      for (var k = 0; k < nBlobs; k++) {
        var dr = Math.abs(r - seeds[k].r), dc = Math.abs(c - seeds[k].c);
        dr = Math.min(dr, rows - dr); dc = Math.min(dc, cols - dc);
        var d2 = dr * dr + dc * dc;
        if (d2 < best) { best = d2; sp = seeds[k].sp; }
      }
      var u = rng.next();
      lat[s] = u < pBlocked ? -1 : (u < pBlocked + pEmpty ? -2 : sp);
    }
    return lat;
  }

  var DEFAULTS = { rows: 60, cols: 60, p: 0, largestClusterOnly: true, D: 8, seed: 1, gamma: 0.3, alpha: 0.02,
    cycleK: 0, redrawLimit: 1000000, naturalArrivals: true, populateFirst100: false, skipFrozen: false };
  function fresh(LS, over) {
    var sim = new LS();
    var p = {}, k;
    for (k in DEFAULTS) p[k] = DEFAULTS[k];
    for (k in over) p[k] = over[k];
    sim.newLattice(p);
    return sim;
  }
  function imported(LS, json, params) {
    var sim = new LS();
    sim.importState(JSON.parse(JSON.stringify(json)));
    if (params) sim.setParams(params);
    return sim;
  }

  // ----------------------------------------------------------- statistics
  function meanSd(x) {
    var n = x.length, m = 0, i;
    for (i = 0; i < n; i++) m += x[i];
    m /= n;
    var v = 0;
    for (i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    return { n: n, mean: m, sd: n > 1 ? Math.sqrt(v / (n - 1)) : 0 };
  }
  function ksStat(x, y) {
    var a = Float64Array.from(x).sort(), b = Float64Array.from(y).sort();
    var i = 0, j = 0, d = 0, n = a.length, m = b.length;
    while (i < n && j < m) {
      var v = Math.min(a[i], b[j]);
      while (i < n && a[i] <= v) i++;
      while (j < m && b[j] <= v) j++;
      d = Math.max(d, Math.abs(i / n - j / m));
    }
    return d;
  }
  function f(x, d) { return (typeof x === 'number' && isFinite(x)) ? x.toFixed(d === undefined ? 2 : d) : String(x); }

  // Compare sim vs kernel samples: mean within 3 combined SE, SD ratio within
  // sdTol, and a two-sample KS test at about the 0.1% level.
  function compareSamples(label, sx, ky, sdTol) {
    var a = meanSd(sx), b = meanSd(ky);
    var se = Math.sqrt(a.sd * a.sd / a.n + b.sd * b.sd / b.n);
    var z = se > 0 ? (a.mean - b.mean) / se : (a.mean === b.mean ? 0 : Infinity);
    var ratio = b.sd > 0 ? a.sd / b.sd : (a.sd === 0 ? 1 : Infinity);
    var D = ksStat(sx, ky), crit = 1.95 * Math.sqrt((a.n + b.n) / (a.n * b.n));
    var ok = Math.abs(z) <= 3 && Math.abs(ratio - 1) <= sdTol && D <= crit;
    var note = (a.sd === 0 && b.sd > 0) ? ' [all sim samples identical: does restore(...,{reseed:true}) give fresh luck each call?]' : '';
    return { ok: ok, line: label + ': sim mean ' + f(a.mean) + ' sd ' + f(a.sd) + ' (n=' + a.n + ') | kernel mean ' + f(b.mean) +
      ' sd ' + f(b.sd) + ' (n=' + b.n + ') | z=' + f(z) + ' sdRatio=' + f(ratio, 3) + ' KS=' + f(D, 3) + ' (crit ' + f(crit, 3) + ')' + (ok ? '' : '  <-- OUT') + note };
  }

  // ------------------------------------------------ literal kernel port
  // Plain-array copy of a LatticeSim; the port never touches the sim again.
  function makePort(sim) {
    var cap = sim.cap, N = sim.rows * sim.cols, usable = [], free = [], i;
    var live = new Int32Array(cap);
    for (i = 0; i < sim.liveCount; i++) live[i] = sim.live[i];
    for (i = 0; i < N; i++) if (sim.lat[i] !== -2) usable.push(i);
    for (i = cap - 1; i >= 0; i--) if (sim.slotId[i] < 0) free.push(i);
    return {
      rows: sim.rows, cols: sim.cols, N: N, nb: neighbours(sim.rows, sim.cols), cap: cap,
      lat: Int32Array.from(sim.lat), gamma: Uint8Array.from(sim.gamma).slice(0, cap * cap),
      slotId: Int32Array.from(sim.slotId), counts: Int32Array.from(sim.counts).slice(0, cap),
      live: live, liveCount: sim.liveCount, newest: sim.newestId, free: free,
      usable: Int32Array.from(usable), t: 0
    };
  }
  function portClone(P) {
    return {
      rows: P.rows, cols: P.cols, N: P.N, nb: P.nb, cap: P.cap, lat: P.lat.slice(), gamma: P.gamma.slice(),
      slotId: P.slotId.slice(), counts: P.counts.slice(), live: P.live.slice(), liveCount: P.liveCount,
      newest: P.newest, free: P.free.slice(), usable: P.usable, t: 0
    };
  }
  function portGrow(P) {
    var oc = P.cap, nc = oc * 2, g = new Uint8Array(nc * nc), i;
    for (i = 0; i < oc; i++) g.set(P.gamma.subarray(i * oc, (i + 1) * oc), i * nc);
    var sid = new Int32Array(nc).fill(-1); sid.set(P.slotId);
    var cnt = new Int32Array(nc); cnt.set(P.counts);
    var lv = new Int32Array(nc); lv.set(P.live);
    P.gamma = g; P.slotId = sid; P.counts = cnt; P.live = lv; P.cap = nc;
    for (i = nc - 1; i >= oc; i--) P.free.push(i);
  }
  function portExtinct(P, slot) {
    var pos = -1, i;
    for (i = 0; i < P.liveCount; i++) if (P.live[i] === slot) { pos = i; break; }
    P.live[pos] = P.live[P.liveCount - 1];
    P.liveCount--;
    P.slotId[slot] = -1;
    P.free.push(slot);
  }
  // Literal port of _new_species_closes_forbidden_cycle.
  function portClosesCycle(P, newSlot, K) {
    var Gm = P.gamma, cap = P.cap, live = P.live, lc = P.liveCount, i;
    if (K < 2 || lc === 0) return false;
    var hasOut = false, hasIn = false;
    for (i = 0; i < lc; i++) {
      var o = live[i], out = Gm[newSlot * cap + o] !== 0, inc = Gm[o * cap + newSlot] !== 0;
      hasOut = hasOut || out; hasIn = hasIn || inc;
      if (out && inc) return true;
    }
    if (K === 2 || !hasOut || !hasIn) return false;
    var dist = new Int32Array(lc).fill(-1), queue = new Int32Array(lc), qs = 0, qe = 0;
    for (i = 0; i < lc; i++) if (Gm[newSlot * cap + live[i]]) { dist[i] = 0; queue[qe++] = i; }
    while (qs < qe) {
      var cp = queue[qs++], cs = live[cp], nd = dist[cp] + 1;
      if (nd > K - 2) continue;
      for (var tp = 0; tp < lc; tp++) {
        if (dist[tp] !== -1) continue;
        var ts = live[tp];
        if (Gm[cs * cap + ts] === 0) continue;
        if (Gm[ts * cap + newSlot]) return true;
        dist[tp] = nd; queue[qe++] = tp;
      }
    }
    return false;
  }
  // The arrival block of the kernel. Returns the slot that went extinct, or -1.
  function portArrival(P, rng, o) {
    var site = P.usable[Math.floor(rng.next() * P.usable.length)];
    var replaced = P.lat[site], i;
    if (!P.free.length) portGrow(P);
    var ns = P.free.pop();
    P.newest++;
    P.slotId[ns] = P.newest; P.counts[ns] = 1;
    var attempts = 0;
    for (;;) {
      var cap = P.cap, Gm = P.gamma;
      for (i = 0; i < P.liveCount; i++) Gm[ns * cap + P.live[i]] = rng.next() < o.gamma ? 1 : 0;
      Gm[ns * cap + ns] = 0;
      for (i = 0; i < P.liveCount; i++) Gm[P.live[i] * cap + ns] = rng.next() < o.gamma ? 1 : 0;
      if (replaced >= 0) Gm[ns * cap + replaced] = 1;
      if (!o.cycleK || !portClosesCycle(P, ns, o.cycleK)) break;
      if (++attempts >= 1000000) throw new Error('port: cycle rejection limit');
    }
    P.live[P.liveCount++] = ns;
    P.lat[site] = ns;
    if (replaced >= 0) {
      P.counts[replaced]--;
      if (P.counts[replaced] === 0) { portExtinct(P, replaced); return replaced; }
    }
    return -1;
  }
  // N attempts per time unit; source and direction from one draw of 4N, the
  // arrival Bernoulli(alpha*gamma/N) after every attempt.
  // o: {alpha, gamma, cycleK, maxTu, stopFn(P, extinctSlot) -> bool}
  // Returns {tFirst (time of first extinction or null), tEnd, stopped}.
  function portRun(P, rng, o) {
    var N = P.N, nb = P.nb, lat = P.lat, fourN = 4 * N;
    var prob = o.alpha * o.gamma / N, attempts = 0, tFirst = null, stopped = false;
    for (var tu = 1; tu <= o.maxTu && !stopped; tu++) {
      for (var e = 0; e < N; e++) {
        attempts++;
        var code = Math.floor(rng.next() * fourN);
        var ss = lat[code >> 2];
        if (ss >= 0) {
          var tgt = nb[code], ts = lat[tgt];
          if (ts === -1) {
            lat[tgt] = ss; P.counts[ss]++;
          } else if (ts >= 0 && ts !== ss && P.gamma[ss * P.cap + ts] !== 0) {
            lat[tgt] = ss; P.counts[ss]++; P.counts[ts]--;
            if (P.counts[ts] === 0) {
              portExtinct(P, ts);
              if (tFirst === null) tFirst = attempts / N;
              if (o.stopFn && o.stopFn(P, ts)) { stopped = true; break; }
            }
          }
        }
        if (prob > 0 && rng.next() < prob) {
          var ex = portArrival(P, rng, o);
          if (ex >= 0) {
            if (tFirst === null) tFirst = attempts / N;
            if (o.stopFn && o.stopFn(P, ex)) { stopped = true; break; }
          }
        }
      }
    }
    P.t = attempts / N;
    return { tFirst: tFirst, tEnd: attempts / N, stopped: stopped };
  }

  // ------------------------------------------------------------ test runner
  function runSelfTests(LatticeSim, opts) {
    opts = opts || {};
    var isBrowser = typeof document !== 'undefined';
    var quick = opts.quick !== undefined ? !!opts.quick
      : (isBrowser && !(typeof location !== 'undefined' && /full/.test(location.hash || '')));
    var baseSeed = opts.seed !== undefined ? opts.seed : 20240611;
    var lines = [], allPass = true, tStart = now();
    var nSeeds = opts.seeds ? opts.seeds : (quick ? 150 : 400);
    var sdTol = quick ? 0.30 : 0.15;
    var LS = LatticeSim;

    function emit(s) { lines.push(s); if (opts.log) { try { opts.log(s); } catch (e) { /* ignore */ } } }
    function selected(id) {
      if (!opts.only || !opts.only.length) return true;
      for (var i = 0; i < opts.only.length; i++) if (String(id).indexOf(String(opts.only[i])) === 0) return true;
      return false;
    }

    function runTest(id, name, fn) {
      if (!selected(id)) return;
      var fails = [], infos = [], t0 = now();
      var T = {
        check: function (cond, msg) { if (!cond) fails.push(msg); return !!cond; },
        info: function (msg) { infos.push(msg); },
        rng: function (tag) { return makeRng((baseSeed ^ hashStr(id + (tag || ''))) >>> 0); }
      };
      try { fn(T); } catch (e) {
        fails.push('exception: ' + (e && e.stack ? String(e.stack).split('\n').slice(0, 4).join(' | ') : String(e)));
      }
      var ok = fails.length === 0;
      if (!ok) allPass = false;
      emit((ok ? 'PASS' : 'FAIL') + '  [' + id + '] ' + name + '  (' + Math.round(now() - t0) + ' ms)');
      for (var i = 0; i < infos.length; i++) emit('        ' + infos[i]);
      for (var j = 0; j < Math.min(fails.length, 8); j++) emit('      ! ' + fails[j]);
      if (fails.length > 8) emit('      ! ... and ' + (fails.length - 8) + ' more');
    }

    // Run a statistical comparison; if it is out of tolerance repeat once with
    // fresh seeds and fail only if both rounds are out (3-sigma tests fail by
    // chance a fraction of a percent of the time; a real bias fails both).
    function twoRounds(T, label, fn) {
      var r = fn(0), i;
      for (i = 0; i < r.lines.length; i++) T.info(r.lines[i]);
      if (!r.ok) {
        T.info(label + ': outside tolerance, repeating once with fresh seeds');
        r = fn(1);
        for (i = 0; i < r.lines.length; i++) T.info(r.lines[i]);
      }
      T.check(r.ok, label + ': sim and kernel disagree in both rounds');
    }

    function bookkeeping(T, sim, label) {
      var errs = checkBookkeeping(sim, label);
      for (var i = 0; i < Math.min(errs.length, 3); i++) T.check(false, errs[i]);
      return errs.length === 0;
    }
    function usableSites(sim) {
      var u = [];
      for (var i = 0; i < sim.rows * sim.cols; i++) if (sim.lat[i] !== -2) u.push(i);
      return u;
    }

    // ---------------------------------------------------------------- 1
    runTest('1', 'active-bond bookkeeping: sim.A equals a brute-force recount', function (T) {
      var nEvents = quick ? 30000 : 100000;
      var variants = [
        { name: 'p=0.2 largest cluster, all cycles allowed', over: { rows: 60, cols: 60, p: 0.2, D: 8, gamma: 0.3, alpha: 1.0, seed: 11 } },
        { name: 'p=0.2 no cluster filter, reject 2-cycles, populateFirst100', over: { rows: 60, cols: 60, p: 0.2, largestClusterOnly: false, D: 8, gamma: 0.12, alpha: 2, cycleK: 2, populateFirst100: true, seed: 12 } }
      ];
      variants.forEach(function (v, vi) {
        var rng = T.rng('v' + vi), sim = fresh(LS, v.over), usable = usableSites(sim);
        var events = 0, sinceCheck = 0, checks = 0, ok = bookkeeping(T, sim, v.name + ' t=0');
        var id0 = sim.newestId, tPrev = sim.t, maxCap = sim.cap, takeoversTrue = 0, guard = 0;
        while (events < nEvents && ok && guard++ < 100000) {
          var mode = rng.int(4), n = 0;
          if (mode === 0) {
            var k = 1 + rng.int(200);
            for (var i = 0; i < k; i++) { if (sim.stepTakeover()) takeoversTrue++; n++; }
          } else if (mode === 1) {
            var r = sim.advance(rng.next() * 3, BIG);
            n = (r && r.takeovers) || 1;
          } else if (mode === 2) {
            var res = sim.introduceAt(usable[rng.int(usable.length)]);
            n = 1;
            if (res && !res.ok) T.check(false, 'introduceAt refused unexpectedly: ' + res.message);
          } else {
            var r2 = sim.advance(0.05 + rng.next() * 0.2, BIG);
            n = (r2 && r2.takeovers) || 1;
          }
          events += n; sinceCheck += n;
          T.check(sim.t >= tPrev, 'time went backwards');
          tPrev = sim.t;
          maxCap = Math.max(maxCap, sim.cap);
          if (sinceCheck >= 1500 || mode === 2) {
            if (mode !== 2 || rng.next() < 0.1) { ok = bookkeeping(T, sim, v.name + ' after ' + events + ' events'); checks++; sinceCheck = 0; }
          }
        }
        ok = bookkeeping(T, sim, v.name + ' final') && ok; checks++;
        var st = sim.stats();
        T.check(sim.newestId > id0, v.name + ': no arrival happened, the test is not exercising arrivals');
        T.info(v.name + ': ' + events + ' events, ' + checks + ' recounts, ' + (sim.newestId - id0) + ' arrivals, S=' + sim.liveCount +
          ', cap ' + maxCap + ', A=' + sim.A + ', stats.active+...=' + (st ? st.active + '/' + st.frozen + '/' + st.contact : 'n/a'));
      });
    });

    // ---------------------------------------------------------------- 2
    runTest('2', 'cycle rule: no directed cycle of length 2..K among live species; forced links', function (T) {
      var K = 6;
      // detector self-check on hand-made graphs
      T.check(findShortCycle([[1], [2], [0]], 3, 3) !== null, 'detector misses a 3-cycle (K=3)');
      T.check(findShortCycle([[1], [2], [0]], 3, 2) === null, 'detector reports a 3-cycle for K=2');
      T.check(findShortCycle([[1], [0]], 2, 2) !== null, 'detector misses a 2-cycle');
      T.check(findShortCycle([[1], [2], [3], [0]], 4, 3) === null && findShortCycle([[1], [2], [3], [0]], 4, 4) !== null, 'detector length bound wrong');

      var rng = T.rng(), target = 300;
      var sim = fresh(LS, { rows: 40, cols: 40, p: 0.1, D: 10, gamma: 0.1, alpha: 1, cycleK: K, seed: 21 });
      var usable = usableSites(sim), id0 = sim.newestId;
      var c0 = liveCycle(sim, K);
      T.check(!c0, 'initial species already contain a short cycle: ids ' + c0);
      var manual = [], introOk = 0, manualResExtinct = 0, refused = 0, naturalEv = 0, manualEv = 0, cycleChecks = 1, iter = 0;

      // blocked site must be refused and leave everything untouched
      var blockedSite = -1;
      for (var s = 0; s < sim.rows * sim.cols; s++) if (sim.lat[s] === -2) { blockedSite = s; break; }
      if (blockedSite >= 0) {
        var before = Int32Array.from(sim.lat), nid = sim.newestId, rb = sim.introduceAt(blockedSite);
        T.check(!(rb && rb.ok) && sameLattice(before, sim.lat) && sim.newestId === nid, 'introduceAt on a blocked site must do nothing');
      }

      function intro(site) {
        var preSlot = sim.lat[site], preId = preSlot >= 0 ? sim.slotId[preSlot] : -1;
        var r = sim.introduceAt(site);
        if (!r || !r.ok) { refused++; return; }
        introOk++;
        T.check(sim.lat[site] === r.slot, 'newcomer slot not on the clicked site');
        T.check(sim.slotId[r.slot] === r.id, 'slotId[newcomer] != returned id');
        T.check(r.id === sim.newestId, 'returned id is not newestId');
        if (preSlot >= 0) {
          T.check(r.residentSlot === preSlot && r.residentId === preId, 'resident slot/id wrong in introduceAt result');
          var alive = sim.slotId[preSlot] === preId;
          if (alive) T.check(sim.gamma[r.slot * sim.cap + preSlot] === 1, 'no forced link newcomer->resident right after introduceAt (id ' + r.id + ' -> ' + preId + ')');
          else manualResExtinct++;
          manual.push({ id: r.id, res: preId });
        } else {
          T.check(!(r.residentSlot >= 0), 'empty site reported a resident');
        }
      }

      var forcedChecks = 0, forcedBad = 0;
      // forced links persist for as long as both species are alive
      function forcedSweep() {
        manual.forEach(function (m) {
          var a = slotOfId(sim, m.id), b = slotOfId(sim, m.res);
          if (a >= 0 && b >= 0) { forcedChecks++; if (sim.gamma[a * sim.cap + b] !== 1) forcedBad++; }
        });
      }

      while (sim.newestId - id0 < target && iter++ < 5000) {
        sim.advance(6, BIG);
        intro(usable[rng.int(usable.length)]);
        var ev = sim.drainEvents ? sim.drainEvents() : [];
        for (var i = 0; i < ev.length; i++) if (ev[i].type === 'arrival') { if (ev[i].manual) manualEv++; else naturalEv++; }
        if (iter % 10 === 0) {
          var c = liveCycle(sim, K); cycleChecks++; forcedSweep();
          T.check(!c, 'forbidden cycle among live ids ' + c + ' after ' + (sim.newestId - id0) + ' arrivals');
          if (c) break;
        }
      }
      var cf = liveCycle(sim, K); cycleChecks++;
      T.check(!cf, 'forbidden cycle among live ids ' + cf + ' at the end');
      var arrivals = sim.newestId - id0;
      T.check(arrivals >= target, 'only ' + arrivals + ' arrivals reached');

      forcedSweep();
      T.check(forcedBad === 0, forcedBad + ' forced-link checks failed: a manual newcomer lost its link to the resident it replaced');
      T.check(manualEv === introOk, 'drainEvents reports ' + manualEv + ' manual arrivals but ' + introOk + ' introduceAt calls succeeded');
      T.check(naturalEv + manualEv === arrivals, 'drainEvents arrivals (' + naturalEv + ' natural + ' + manualEv + ' manual) != newestId delta ' + arrivals);
      bookkeeping(T, sim, 'cycle run end');
      T.info('K=' + K + ', gamma=0.1: ' + arrivals + ' arrivals (' + naturalEv + ' natural, ' + manualEv + ' manual, ' + refused + ' refused), live S=' + sim.liveCount +
        ', ' + cycleChecks + ' DFS sweeps, ' + forcedChecks + ' forced-link persistence checks over ' + manual.length + ' manual newcomers (' + manualResExtinct + ' residents died at once, not checkable)');

      // control: same run with all cycles allowed should usually contain short cycles (information only)
      var ctl = fresh(LS, { rows: 40, cols: 40, p: 0.1, D: 10, gamma: 0.1, alpha: 1, cycleK: 0, seed: 22 });
      var cid0 = ctl.newestId, cit = 0;
      while (ctl.newestId - cid0 < target && cit++ < 5000) ctl.advance(6, BIG);
      T.info('control (cycleK=0): short cycle ' + (liveCycle(ctl, K) ? 'present (as expected)' : 'absent by chance') + ' after ' + (ctl.newestId - cid0) + ' arrivals');
    });

    // ---------------------------------------------------------------- 3
    runTest('3', 'percolation: largest-cluster mask is a single periodic component', function (T) {
      var cases = [[0.30, 31], [0.35, 32], [0.40, 33], [0.45, 34]], rows = 60, cols = 60, N = rows * cols;
      var strong = 0, strongTried = 0, strongSkipped = 0;
      cases.forEach(function (cs) {
        var p = cs[0], seed = cs[1];
        var sim = fresh(LS, { rows: rows, cols: cols, p: p, largestClusterOnly: true, D: 3, seed: seed, alpha: 0 });
        var key = new Int32Array(N), blocked = 0, i;
        for (i = 0; i < N; i++) { key[i] = sim.lat[i] === -2 ? -1 : 0; if (sim.lat[i] === -2) blocked++; }
        var comp = components(rows, cols, key);
        T.check(comp.count === 1, 'p=' + p + ': usable sites form ' + comp.count + ' components, expected 1');
        var eff = blocked / N, tol = 4 * Math.sqrt(p * (1 - p) / N);
        T.check(eff >= p - tol, 'p=' + p + ': effective blocked fraction ' + f(eff, 4) + ' < p - 4 sigma (' + f(p - tol, 4) + ')');
        var st = sim.stats();
        T.check(st.usable === N - blocked, 'p=' + p + ': stats().usable=' + st.usable + ' but ' + (N - blocked) + ' usable sites on the lattice');
        var ex = sim.exportState();
        if (ex && typeof ex.effective_p === 'number') T.check(Math.abs(ex.effective_p - eff) < 1e-9, 'exportState().effective_p ' + ex.effective_p + ' != ' + eff);
        T.check(sim.stats().S === sim.liveCount && sim.liveCount === 3, 'p=' + p + ': expected 3 species');
        bookkeeping(T, sim, 'percolation p=' + p);
        // stays true after running
        sim.advance(20, BIG);
        var key2 = new Int32Array(N);
        for (i = 0; i < N; i++) key2[i] = sim.lat[i] === -2 ? -1 : 0;
        T.check(components(rows, cols, key2).count === 1, 'p=' + p + ': mask changed or split after advance');

        // strong check, if the same seed with the filter off draws the same raw mask
        var raw = fresh(LS, { rows: rows, cols: cols, p: p, largestClusterOnly: false, D: 3, seed: seed, alpha: 0 });
        var sub = true, rkey = new Int32Array(N);
        for (i = 0; i < N; i++) { rkey[i] = raw.lat[i] === -2 ? -1 : 0; if (sim.lat[i] !== -2 && raw.lat[i] === -2) sub = false; }
        strongTried++;
        if (!sub) { strongSkipped++; return; }
        var rc = components(rows, cols, rkey), best = -1, bs = 0;
        for (var c = 0; c < rc.count; c++) if (rc.sizes[c] > bs) { bs = rc.sizes[c]; best = c; }
        var same = true;
        for (i = 0; i < N; i++) if ((rc.label[i] === best) !== (sim.lat[i] !== -2)) { same = false; break; }
        T.check(same, 'p=' + p + ': kept component is not the largest component of the same-seed raw mask (raw had ' + rc.count + ' components, largest ' + bs + ')');
        if (same) strong++;
      });
      // control: with the filter off at high p there are several components, so check (a) is meaningful
      var ctl = fresh(LS, { rows: rows, cols: cols, p: 0.45, largestClusterOnly: false, D: 3, seed: 34, alpha: 0 }), ck = new Int32Array(N);
      for (var q = 0; q < N; q++) ck[q] = ctl.lat[q] === -2 ? -1 : 0;
      T.info('control (filter off, p=0.45): ' + components(rows, cols, ck).count + ' usable components');
      T.info('same-seed largest-component check ran on ' + strong + '/' + strongTried + ' masks' + (strongSkipped ? ' (' + strongSkipped + ' skipped: raw mask differs from the filtered mask for the same seed)' : ''));
    });

    // ---------------------------------------------------------------- 4
    runTest('4', 'patches and bonds: stats() equals own flood fill and count_boundaries port', function (T) {
      var shareKinds = {};
      function compare(sim, label) {
        var rows = sim.rows, cols = sim.cols, N = rows * cols, cap = sim.cap;
        var st = sim.stats(), ps = patchStats(rows, cols, sim.lat), bd = boundaries(rows, cols, sim.lat, sim.gamma, cap);
        var usable = 0, occ = 0;
        for (var i = 0; i < N; i++) { if (sim.lat[i] !== -2) usable++; if (sim.lat[i] >= 0) occ++; }
        T.check(st.S === sim.liveCount, label + ': S=' + st.S + ' vs liveCount ' + sim.liveCount);
        T.check(st.P === ps.P, label + ': P=' + st.P + ' vs flood fill ' + ps.P);
        if (st.S > 0) T.check(Math.abs(st.F - ps.P / st.S) < 1e-9, label + ': F=' + st.F + ' vs P/S ' + (ps.P / st.S));
        T.check(st.active === bd.active, label + ': active=' + st.active + ' vs ' + bd.active);
        T.check(st.frozen === bd.frozen, label + ': frozen=' + st.frozen + ' vs ' + bd.frozen);
        T.check(st.contact === bd.contact, label + ': contact=' + st.contact + ' vs ' + bd.contact);
        T.check(st.usable === usable, label + ': usable=' + st.usable + ' vs ' + usable);
        var kind = null, ls = st.largestShare, tolr = 1e-9;
        if (Math.abs(ls - ps.largest / usable) < tolr) kind = 'largest patch / usable sites';
        if (Math.abs(ls - ps.largest / occ) < tolr) kind = (kind && occ === usable) ? kind : (kind ? kind + ' (= / occupied)' : 'largest patch / occupied sites');
        if (!kind && Math.abs(ls - ps.largest / N) < tolr) kind = 'largest patch / all sites';
        T.check(!!kind, label + ': largestShare=' + ls + ' matches none of largest(' + ps.largest + ')/usable(' + usable + ')/occupied(' + occ + ')/N');
        if (kind && usable !== occ) shareKinds[kind] = true;
        return { P: ps.P, S: st.S, active: st.active, frozen: st.frozen, contact: st.contact };
      }
      // (i) dynamic states with arrivals, blocked sites
      var sim = fresh(LS, { rows: 40, cols: 40, p: 0.15, D: 12, gamma: 0.25, alpha: 0.4, seed: 41 }), last = null;
      for (var k = 0; k < 8; k++) { last = compare(sim, 'run t+' + (k * 15)); bookkeeping(T, sim, 'run step ' + k); sim.advance(15, BIG); }
      T.info('dynamic run last checkpoint: S=' + last.S + ' P=' + last.P + ' active/frozen/contact=' + last.active + '/' + last.frozen + '/' + last.contact);
      // (ii) hand-made states with blobs, empty and blocked sites, random gamma
      var rng = T.rng('h'), tot = [];
      for (var h = 0; h < 4; h++) {
        var D = 5 + h, rows = 30 + 3 * h, cols = 33 - 2 * h;
        var lat = blobLattice(rows, cols, D, 14 + 4 * h, 0.12, 0.06, rng);
        var ids = []; for (var i = 0; i < D; i++) ids.push(7 * i + 2);
        var M = randomMatrix(D, 0.25, rng);
        var s2 = imported(LS, buildState({ rows: rows, cols: cols, lattice: lat, M: M, ids: ids, gamma: 0.25, alpha: 0 }), { alpha: 0, naturalArrivals: false });
        bookkeeping(T, s2, 'hand-made ' + h);
        var r = compare(s2, 'hand-made ' + h + ' (' + rows + 'x' + cols + ', D=' + D + ')');
        tot.push(r.P + 'p/' + r.active + 'a/' + r.frozen + 'f');
      }
      T.info('hand-made states (P/active/frozen): ' + tot.join(', '));
      var kinds = Object.keys(shareKinds);
      if (kinds.length) T.info('largestShare definition observed on states with empty sites: ' + kinds.join('; '));
    });

    // ---------------------------------------------------------------- 5
    // Scenario builders. Species ids are 1.. in index order.
    function sweepScenarioA() {
      var rows = 40, cols = 40, N = rows * cols, lat = new Int16Array(N); // all species index 0 (A)
      var centre = 20 * cols + 20; lat[centre] = 1;                          // B at one site
      var M = new Uint8Array(4); M[1 * 2 + 0] = 1;                           // B -> A only
      return imported(LS, buildState({ rows: rows, cols: cols, lattice: lat, M: M, ids: [1, 2], alpha: 0, gamma: 0.3 }),
        { alpha: 0, naturalArrivals: false, skipFrozen: false, cycleK: 0 });
    }
    function chainScenarioB(rng) {
      var rows = 40, cols = 40, N = rows * cols, blocked = makeMask(rows, cols, 0.25, rng, true), lat = new Int16Array(N), s;
      for (s = 0; s < N; s++) lat[s] = blocked[s] ? -1 : 0;
      var b = -1;
      for (var dr = 0; dr <= 8 && b < 0; dr++) for (var dc = 0; dc <= 8 && b < 0; dc++) {   // usable pair near the centre
        var s0 = (20 + dr) * cols + (20 + dc), s1 = s0 + 1;
        if (!blocked[s0] && !blocked[s1]) { b = s0; lat[s0] = 1; lat[s1] = 2; }
      }
      if (b < 0) throw new Error('scenario b: no site found');
      var M = new Uint8Array(9);
      M[2 * 3 + 1] = 1; // C -> B
      M[1 * 3 + 0] = 1; // B -> A
      return imported(LS, buildState({ rows: rows, cols: cols, lattice: lat, M: M, ids: [1, 2, 3], alpha: 0, gamma: 0.3, lcc: true }),
        { alpha: 0, naturalArrivals: false, skipFrozen: false, cycleK: 0 });
    }
    // Sim side: run stepTakeover until B is extinct or one species is left.
    // Returns times relative to the start, and the number of C sites at the end.
    function simSweep(sim, snap, slotB, slotC) {
      sim.restore(snap, { reseed: true });
      var t0 = sim.t, lc = sim.liveCount, tFirst = null, bFirst = false, guard = 0;
      while (sim.liveCount > 1 && guard++ < 200000) {
        if (!sim.stepTakeover()) break;
        if (sim.liveCount < lc) {
          lc = sim.liveCount;
          if (tFirst === null) { tFirst = sim.t - t0; bFirst = slotB >= 0 && sim.slotId[slotB] < 0; }
          if (slotB >= 0 && sim.slotId[slotB] < 0) break; // B died: frozen A + C, as in the port's stop rule
        }
      }
      return { tFirst: tFirst, tEnd: sim.t - t0, bFirst: bFirst, mono: sim.liveCount === 1, nC: slotC >= 0 ? sim.counts[slotC] : -1 };
    }

    runTest('5a', 'kinetic MC vs literal kernel loop: one invader sweeping a 40x40 resident (alpha=0)', function (T) {
      var sim = sweepScenarioA();
      var errs = checkBookkeeping(sim, 'scenario a'); T.check(errs.length === 0, errs[0]);
      T.check(sim.A === 4, 'scenario a: expected 4 active bonds at the start, got ' + sim.A);
      var snap = sim.snapshot(), base = makePort(sim);
      var slotA = slotOfId(sim, 1), slotB = slotOfId(sim, 2);
      twoRounds(T, 'time until A is extinct (stepTakeover)', function (round) {
        var sx = [], ky = [], rng = makeRng((baseSeed ^ hashStr('5a' + round)) >>> 0), i;
        for (i = 0; i < nSeeds; i++) {
          var r = simSweep(sim, snap, slotB); sx.push(r.tEnd);
          if (!r.mono) T.check(false, 'sim sweep ended before monoculture');
        }
        for (i = 0; i < nSeeds; i++) {
          var P = portClone(base);
          var o = portRun(P, rng, { alpha: 0, gamma: 0, cycleK: 0, maxTu: 100000, stopFn: function (Q) { return Q.liveCount === 1; } });
          ky.push(o.tEnd);
        }
        var c = compareSamples('A extinct time [tu]', sx, ky, sdTol);
        return { ok: c.ok, lines: [c.line] };
      });
      // same, but driving the sim with advance(1) so that advance()'s clock handling is tested
      twoRounds(T, 'whole time units until A is extinct (advance(1))', function (round) {
        var sx = [], ky = [], rng = makeRng((baseSeed ^ hashStr('5a-adv' + round)) >>> 0), i, guard;
        for (i = 0; i < nSeeds; i++) {
          sim.restore(snap, { reseed: true });
          var n = 0; guard = 0;
          while (sim.liveCount > 1 && guard++ < 100000) { var r = sim.advance(1, BIG); n++; if (r && r.hitBudget) T.check(false, 'advance hit a 1e7 ms budget'); }
          sx.push(n);
        }
        for (i = 0; i < nSeeds; i++) {
          var P = portClone(base);
          var o = portRun(P, rng, { alpha: 0, gamma: 0, cycleK: 0, maxTu: 100000, stopFn: function (Q) { return Q.liveCount === 1; } });
          ky.push(Math.ceil(o.tEnd - 1e-12));
        }
        var c = compareSamples('ceil(A extinct time) [tu]', sx, ky, sdTol);
        return { ok: c.ok, lines: [c.line] };
      });
      T.check(slotA >= 0, 'species A not found');
    });

    runTest('5b', 'kinetic MC vs literal kernel loop: blocked sites (p=0.25), chain C->B->A, C starts next to B', function (T) {
      var sim = chainScenarioB(T.rng('mask'));
      var errs = checkBookkeeping(sim, 'scenario b'); T.check(errs.length === 0, errs[0]);
      var snap = sim.snapshot(), base = makePort(sim), slotB = slotOfId(sim, 2), slotC = slotOfId(sim, 3);
      twoRounds(T, 'chain C->B->A', function (round) {
        var rng = makeRng((baseSeed ^ hashStr('5b' + round)) >>> 0), i, lines = [];
        var s1 = [], s2 = [], sb = 0, k1 = [], k2 = [], kb = 0;
        for (i = 0; i < nSeeds; i++) {
          var r = simSweep(sim, snap, slotB, slotC);
          s1.push(r.tFirst); s2.push(r.nC); if (r.bFirst) sb++;
        }
        for (i = 0; i < nSeeds; i++) {
          var P = portClone(base);
          var o = portRun(P, rng, { alpha: 0, gamma: 0, cycleK: 0, maxTu: 100000, stopFn: function (Q) { return Q.slotId[slotB] < 0 || Q.liveCount === 1; } });
          k1.push(o.tFirst); k2.push(P.counts[slotC]);
          if (P.slotId[slotB] < 0) kb++;
        }
        var c1 = compareSamples('time to first extinction (B) [tu]', s1, k1, sdTol);
        var c2 = compareSamples('sites held by C when B dies', s2, k2, sdTol);
        lines.push(c1.line, c2.line, 'B dies first in ' + sb + '/' + nSeeds + ' sim runs, ' + kb + '/' + nSeeds + ' kernel runs');
        return { ok: c1.ok && c2.ok, lines: lines };
      });
    });

    // Arrivals and cycle rejection included, fixed horizon.
    function arrivalScenario(rngSeed, K, gam, alpha) {
      var rng = makeRng(rngSeed), rows = 20, cols = 20, D = 6, N = rows * cols, lat = new Int16Array(N), i;
      for (i = 0; i < N; i++) { var u = rng.next(); lat[i] = u < 0.08 ? -1 : (u < 0.13 ? -2 : rng.int(D)); }
      for (i = 0; i < D; i++) lat[i] = i; // make sure each species exists
      var M = randomMatrix(D, 0.3, rng), ids = [1, 2, 3, 4, 5, 6];
      return imported(LS, buildState({ rows: rows, cols: cols, lattice: lat, M: M, ids: ids, gamma: gam, alpha: alpha, K: K }),
        { alpha: alpha, gamma: gam, cycleK: K, naturalArrivals: true, skipFrozen: false, populateFirst100: false });
    }
    [[0, 0.3, 3, 15], [3, 0.2, 3, 12]].forEach(function (cfg, ci) {
      var K = cfg[0], gam = cfg[1], alpha = cfg[2], Th = cfg[3];
      runTest('5' + (ci ? 'd' : 'c'), 'kinetic MC vs literal kernel loop with arrivals: cycleK=' + K + ', gamma=' + gam + ', alpha=' + alpha + ', T=' + Th + ' tu', function (T) {
        var sim = arrivalScenario(777 + ci, K, gam, alpha);
        var errs = checkBookkeeping(sim, 'arrival scenario'); T.check(errs.length === 0, errs[0]);
        var snap = sim.snapshot(), base = makePort(sim), id0 = sim.newestId;
        twoRounds(T, 'arrival scenario', function (round) {
          var rng = makeRng((baseSeed ^ hashStr('5c' + ci + round)) >>> 0), i;
          var sS = [], sA = [], sN = [], kS = [], kA = [], kN = [];
          for (i = 0; i < nSeeds; i++) {
            sim.restore(snap, { reseed: true });
            var tR = sim.t, r = sim.advance(Th, BIG);
            if (r && r.hitBudget) T.check(false, 'advance hit a 1e7 ms budget');
            if (r && r.refused) T.check(false, 'advance() refused an arrival: ' + r.message);
            if (Math.abs((sim.t - tR) - Th) > 1e-6) T.check(false, 'advance(' + Th + ') moved time by ' + (sim.t - tR) + (r && r.refused ? ' (refused)' : ''));
            sS.push(sim.liveCount); sA.push(sim.A); sN.push(sim.newestId - id0);
            if (i === 0) bookkeeping(T, sim, 'arrival scenario after advance');
          }
          for (i = 0; i < nSeeds; i++) {
            var P = portClone(base);
            portRun(P, rng, { alpha: alpha, gamma: gam, cycleK: K, maxTu: Th });
            kS.push(P.liveCount); kN.push(P.newest - id0);
            kA.push(countActive(P.rows, P.cols, P.lat, P.gamma, P.cap));
          }
          var c1 = compareSamples('species alive at T', sS, kS, sdTol), c2 = compareSamples('active bonds at T', sA, kA, sdTol), c3 = compareSamples('arrivals up to T', sN, kN, sdTol);
          return { ok: c1.ok && c2.ok && c3.ok, lines: [c1.line, c2.line, c3.line] };
        });
      });
    });

    // ---------------------------------------------------------------- 6
    function singleSpecies(rows, cols, pBlocked, seed, alpha, gam) {
      var rng = makeRng(seed), N = rows * cols, lat = new Int16Array(N), blocked = makeMask(rows, cols, pBlocked, rng, true);
      for (var s = 0; s < N; s++) lat[s] = blocked[s] ? -1 : 0;
      return imported(LS, buildState({ rows: rows, cols: cols, lattice: lat, M: new Uint8Array(1), ids: [1], alpha: alpha, gamma: gam, lcc: true }),
        { alpha: alpha, gamma: gam, cycleK: 0, naturalArrivals: true, skipFrozen: false, populateFirst100: false });
    }
    // counts[i] ~ Poisson(lambdas[i]): total within 3 sigma, mean of z^2 within [0.3, 2.4].
    function poissonCheck(label, counts, lambdas) {
      var tot = 0, mu = 0, z2 = 0, i;
      for (i = 0; i < counts.length; i++) { tot += counts[i]; mu += lambdas[i]; z2 += Math.pow(counts[i] - lambdas[i], 2) / lambdas[i]; }
      var sig = Math.sqrt(mu), disp = z2 / counts.length;
      var ok = Math.abs(tot - mu) <= 3 * sig && disp >= 0.3 && disp <= 2.4;
      return { ok: ok, line: label + ': ' + tot + ' arrivals, expected ' + f(mu, 1) + ' +/- ' + f(sig, 1) + ' (z=' + f((tot - mu) / sig) + '), dispersion mean z^2=' + f(disp) + ' over ' + counts.length + ' windows' + (ok ? '' : '  <-- OUT') };
    }

    runTest('6a', 'arrival rate: counts follow Poisson(alpha*gamma*T), no skipping', function (T) {
      twoRounds(T, 'Poisson count', function (round) {
        var alpha = 2, gam = 0.5, win = 10, nWin = 20; // alpha*gamma = 1 per tu, 10 expected per window
        var sim = singleSpecies(30, 30, 0.1, 61 + round, alpha, gam), counts = [], lambdas = [], sumRet = 0;
        var id0 = sim.newestId;
        for (var w = 0; w < nWin; w++) {
          var before = sim.newestId, r = sim.advance(win, BIG);
          if (r && r.hitBudget) T.check(false, 'advance hit a 1e7 ms budget');
          counts.push(sim.newestId - before); lambdas.push(win * alpha * gam); if (r) sumRet += r.arrivals || 0;
        }
        var ev = sim.drainEvents ? sim.drainEvents() : [], nat = 0;
        for (var i = 0; i < ev.length; i++) if (ev[i].type === 'arrival' && !ev[i].manual) nat++;
        var res = poissonCheck('alpha*gamma=1 tu^-1, T=' + (win * nWin) + ' tu', counts, lambdas);
        var tot = sim.newestId - id0;
        T.check(sumRet === tot, 'advance() reported ' + sumRet + ' arrivals in total but newestId grew by ' + tot);
        T.check(nat === tot, 'drainEvents() has ' + nat + ' natural arrivals but newestId grew by ' + tot);
        bookkeeping(T, sim, 'after Poisson run');
        return { ok: res.ok, lines: [res.line] };
      });
    });

    runTest('6b', 'frozen spells: skipFrozen jumps to arrivals and keeps the arrival rate', function (T) {
      twoRounds(T, 'skipFrozen Poisson count', function (round) {
        var alpha = 0.02, gam = 0.5, chunk = 1000, nChunk = 20; // 0.01 per tu: about 10 per chunk, 200 total
        var sim = singleSpecies(30, 30, 0.1, 62 + round, alpha, gam);
        sim.setParams({ skipFrozen: true });
        var id0 = sim.newestId, t0 = sim.t, lines = [];
        T.check(sim.A === 0, 'single-species state should have no active bonds, A=' + sim.A);
        // toNextArrival from a frozen state
        var wall = now(), ok1 = sim.toNextArrival(), wallMs = now() - wall;
        T.check(ok1 === true, 'toNextArrival() returned ' + ok1 + ' with arrivals on');
        T.check(sim.newestId === id0 + 1, 'toNextArrival() should have produced exactly one arrival, got ' + (sim.newestId - id0));
        T.check(sim.t > t0, 'toNextArrival() did not advance time');
        lines.push('toNextArrival from a frozen state: dt=' + f(sim.t - t0, 1) + ' tu in ' + f(wallMs, 1) + ' ms wall (mean wait 100 tu)');
        // long advances with skipping. A skip may end on an arrival beyond the requested dt, so
        // compare the arrival count with the time actually elapsed.
        var counts = [], lambdas = [], skippedAny = false, hit = false, adv = 0, sumRet = 0, under = 0, over = 0;
        var startId = sim.newestId, tStart = sim.t;
        wall = now();
        for (var c = 0; c < nChunk; c++) {
          var before = sim.newestId, tb = sim.t, r = sim.advance(chunk, 5000);
          if (r) {
            if (r.hitBudget) hit = true;
            if (r.skippedFrozen) skippedAny = true;
            adv += r.advancedTu; sumRet += r.arrivals || 0;
            if (r.advancedTu < chunk - 1e-6) under++;
            over = Math.max(over, r.advancedTu - chunk);
          }
          counts.push(sim.newestId - before); lambdas.push((sim.t - tb) * alpha * gam);
        }
        wallMs = now() - wall;
        T.check(!hit, 'advance() hit its 5000 ms budget with skipFrozen on');
        T.check(skippedAny, 'advance() never reported skippedFrozen on a state that is frozen most of the time');
        T.check(under === 0, 'advance() returned advancedTu < dt in ' + under + ' calls without hitting the budget');
        T.check(Math.abs((sim.t - tStart) - adv) < 1e-6 * adv + 1e-6, 'sim.t moved by ' + (sim.t - tStart) + ' but advancedTu summed to ' + adv);
        T.check(sumRet === sim.newestId - startId, 'advance() arrivals ' + sumRet + ' != newestId delta ' + (sim.newestId - startId));
        var res = poissonCheck('skipFrozen, alpha*gamma=0.01 tu^-1, ' + f(sim.t - tStart, 0) + ' tu elapsed', counts, lambdas);
        lines.push(res.line + '; ' + f(wallMs, 0) + ' ms wall; largest overshoot of dt ' + f(over, 1) + ' tu');
        bookkeeping(T, sim, 'after skipFrozen run');
        return { ok: res.ok, lines: lines };
      });
    });

    runTest('6c', 'populateFirst100: one forced arrival in each of the first 100 tu (alpha=0)', function (T) {
      var sim = fresh(LS, { rows: 30, cols: 30, p: 0, D: 5, gamma: 0.3, alpha: 0, populateFirst100: true, naturalArrivals: true, seed: 63 });
      var id0 = sim.newestId;
      sim.advance(50, BIG);
      var a50 = sim.newestId - id0;
      T.check(a50 >= 49 && a50 <= 51, 'after 50 tu expected about 50 forced arrivals, got ' + a50);
      sim.advance(51, BIG);
      var a101 = sim.newestId - id0;
      T.check(a101 === 100, 'after 101 tu expected exactly 100 forced arrivals, got ' + a101);
      sim.advance(100, BIG);
      T.check(sim.newestId - id0 === 100, 'arrivals continued after tu 100 with alpha=0 (' + (sim.newestId - id0) + ')');
      bookkeeping(T, sim, 'populateFirst100');
      T.info('forced arrivals: ' + a50 + ' after 50 tu, ' + a101 + ' after 101 tu, ' + (sim.newestId - id0) + ' after 201 tu');
    });

    // ---------------------------------------------------------------- 7
    runTest('7', 'snapshots: restore reproduces the same luck, reseed gives a new unfolding', function (T) {
      var sim = fresh(LS, { rows: 30, cols: 30, p: 0.1, D: 10, gamma: 0.3, alpha: 0.3, seed: 71 }), rng = T.rng();
      var usable = usableSites(sim);
      sim.advance(20, BIG);
      var snap = sim.snapshot(), base = copyState(sim), baseExport = sim.exportState();
      var sites = [usable[rng.int(usable.length)], usable[rng.int(usable.length)], usable[rng.int(usable.length)]];
      function script() {
        sim.advance(15, BIG);
        sim.introduceAt(sites[0]);
        for (var i = 0; i < 40; i++) sim.stepTakeover();
        sim.advance(10, BIG);
        sim.introduceAt(sites[1]);
        sim.advance(10, BIG);
        sim.introduceAt(sites[2]);
        sim.advance(5, BIG);
        var st = copyState(sim); st.changed = Float32Array.from(sim.changedAt); st.exp = sim.exportState();
        return st;
      }
      var r1 = script();
      T.check(sim.t > base.t, 'script did not advance time');
      sim.restore(snap);
      var back = copyState(sim);
      T.check(sameLattice(back.lat, base.lat) && back.t === base.t && back.newestId === base.newestId, 'restore(snap) did not bring back the snapshot lattice/t/newestId');
      bookkeeping(T, sim, 'right after restore');
      var e0 = sim.exportState();
      T.check(e0.lattice === baseExport.lattice && e0.gamma_bits === baseExport.gamma_bits, 'exportState after restore differs from export at snapshot time');
      var r2 = script();
      T.check(sameLattice(r1.lat, r2.lat) && r1.t === r2.t && r1.newestId === r2.newestId, 'same advance after restore(snap) gave a different lattice/t/newestId');
      T.check(r1.exp.lattice === r2.exp.lattice && r1.exp.gamma_bits === r2.exp.gamma_bits, 'same advance after restore(snap) gave different exported lattice or gamma');
      T.check(sameLattice(r1.changed, r2.changed), 'changedAt differs after replay');
      sim.restore(snap);
      var r3 = script();
      T.check(sameLattice(r1.lat, r3.lat) && r1.t === r3.t, 'third replay from the same snapshot differs: snapshot was consumed or aliased');
      bookkeeping(T, sim, 'after replays');

      sim.restore(snap, { reseed: true });
      var back2 = copyState(sim);
      T.check(sameLattice(back2.lat, base.lat) && back2.t === base.t, 'restore(snap,{reseed:true}) must restore the same lattice before running');
      var r4 = script();
      sim.restore(snap, { reseed: true });
      var r5 = script();
      var d14 = 0, d45 = 0;
      for (var i = 0; i < r1.lat.length; i++) { if (r1.lat[i] !== r4.lat[i]) d14++; if (r4.lat[i] !== r5.lat[i]) d45++; }
      T.check(d14 > 0, 'reseeded replay is identical to the original');
      T.check(d45 > 0, 'two consecutive reseeded replays are identical: reseed must give fresh luck on every call');
      bookkeeping(T, sim, 'after reseeded replays');
      T.info('replays identical (3x); reseeded replays differ at ' + d14 + ' and ' + d45 + ' of ' + r1.lat.length + ' sites');
    });

    // ---------------------------------------------------------------- 8
    runTest('8', 'export -> import -> export round trip, and schema decoding', function (T) {
      var variants = [
        { name: 'D=12, 40x40, p=0.15', over: { rows: 40, cols: 40, p: 0.15, D: 12, gamma: 0.3, alpha: 0.4, seed: 81 }, run: 60 },
        { name: 'D=20, 30x34, no blocked, many arrivals', over: { rows: 30, cols: 34, p: 0, D: 20, gamma: 0.2, alpha: 3, seed: 82 }, run: 150 }
      ];
      variants.forEach(function (v) {
        var sim = fresh(LS, v.over);
        sim.advance(v.run, BIG);
        var e1 = sim.exportState(), D = e1.species.length, N = e1.rows * e1.cols;
        var j1 = JSON.stringify(e1), e1c = JSON.parse(j1);
        T.check(e1.format === 'lattice-explorer/1', v.name + ': wrong format string ' + e1.format);
        ['rows', 'cols', 't', 'gamma', 'alpha', 'p', 'effective_p', 'largest_cluster_only', 'max_forbidden_cycle_length',
          'max_cycle_rejection_attempts', 'species', 'newest_species', 'lattice', 'gamma_bits'].forEach(function (k) {
          T.check(e1[k] !== undefined, v.name + ': exportState() has no field ' + k);
        });
        T.check(D === sim.liveCount, v.name + ': species list has ' + D + ' entries, liveCount ' + sim.liveCount);
        T.check(e1.newest_species === sim.newestId, v.name + ': newest_species ' + e1.newest_species + ' != newestId ' + sim.newestId);
        // decode the strings independently and compare with the live arrays
        var lat16 = decInt16(e1.lattice), M = unpackRows(e1.gamma_bits, D);
        T.check(lat16.length === N, v.name + ': lattice decodes to ' + lat16.length + ' values, expected ' + N);
        T.check(M !== null, v.name + ': gamma_bits has the wrong byte length for D=' + D);
        if (M && lat16.length === N) {
          var bad = 0, badG = 0, i, j;
          for (i = 0; i < N; i++) {
            var cv = lat16[i], sl = sim.lat[i];
            if (sl === -2) { if (cv !== -1) bad++; }
            else if (sl === -1) { if (cv !== -2) bad++; }
            else if (cv < 0 || cv >= D || e1.species[cv] !== sim.slotId[sl]) bad++;
          }
          T.check(bad === 0, v.name + ': ' + bad + ' exported lattice entries disagree with the live lattice (-1 blocked, -2 empty, else index into species)');
          for (i = 0; i < D; i++) {
            var si = slotOfId(sim, e1.species[i]);
            if (M[i * D + i]) badG++;
            for (j = 0; j < D; j++) {
              var sj = slotOfId(sim, e1.species[j]);
              if (si < 0 || sj < 0 || M[i * D + j] !== sim.gamma[si * sim.cap + sj]) badG++;
            }
          }
          T.check(badG === 0, v.name + ': ' + badG + ' gamma_bits entries disagree with the live Gamma (row = invader, big bit order)');
        }
        // round trip into a fresh instance and into the same instance
        var sim2 = new LS();
        sim2.importState(e1c);
        bookkeeping(T, sim2, v.name + ' after import');
        var e2 = sim2.exportState();
        T.check(e2.lattice === e1.lattice, v.name + ': lattice string changed over export->import->export');
        T.check(e2.gamma_bits === e1.gamma_bits, v.name + ': gamma_bits string changed over export->import->export');
        T.check(JSON.stringify(e2.species) === JSON.stringify(e1.species), v.name + ': species list changed');
        T.check(e2.newest_species === e1.newest_species && e2.rows === e1.rows && e2.cols === e1.cols, v.name + ': newest_species/rows/cols changed');
        T.check(Math.abs(e2.t - e1.t) < 1e-6, v.name + ': t changed ' + e1.t + ' -> ' + e2.t);
        T.check(e2.gamma === e1.gamma && e2.alpha === e1.alpha && e2.max_forbidden_cycle_length === e1.max_forbidden_cycle_length, v.name + ': gamma/alpha/cycle limit changed');
        var why = sameByIds(sim, sim2);
        T.check(!why, v.name + ': imported sim differs from the original by species id: ' + why);
        T.check(sim2.A === sim.A, v.name + ': A after import ' + sim2.A + ' != ' + sim.A);
        var sim3 = fresh(LS, { rows: 20, cols: 20, D: 3, seed: 5 });
        sim3.importState(JSON.parse(j1));
        var e3 = sim3.exportState();
        T.check(e3.lattice === e1.lattice && e3.gamma_bits === e1.gamma_bits, v.name + ': import into an already used instance gives a different export');
        // the imported sim keeps running correctly
        sim2.advance(10, BIG);
        bookkeeping(T, sim2, v.name + ' after running the imported sim');
        T.info(v.name + ': D=' + D + ', JSON ' + (j1.length / 1024).toFixed(1) + ' kB, round trip identical');
      });
    });

    // ------------------------------------------------------------- report
    var total = Math.round(now() - tStart);
    emit((allPass ? 'ALL PASS' : 'SOME FAILED') + '  (' + total + ' ms' + (quick ? ', quick mode' : '') + ')');
    var result = { pass: allPass, lines: lines, ms: total };
    if (isBrowser) {
      var pre = document.getElementById('selftest');
      if (!pre) { pre = document.createElement('pre'); pre.id = 'selftest'; (document.body || document.documentElement).appendChild(pre); }
      pre.textContent = lines.join('\n');
      document.title = 'selftest: ' + (allPass ? 'PASS' : 'FAIL');
    }
    return result;
  }

  G.runSelfTests = runSelfTests;

  // ------------------------------------------------------------ Node entry
  if (typeof module !== 'undefined' && typeof require !== 'undefined' && require.main === module) {
    var path = require('path');
    var mod = require(path.join(__dirname, 'sim.js'));
    var LS = G.LatticeSim || (mod && (mod.LatticeSim || (typeof mod === 'function' ? mod : null)));
    if (!LS) { console.error('sim.js did not define LatticeSim'); process.exit(2); }
    var argv = process.argv.slice(2), o = { quick: argv.indexOf('--quick') >= 0 };
    argv.forEach(function (a) { if (a.indexOf('--only=') === 0) o.only = a.slice(7).split(','); if (a.indexOf('--seed=') === 0) o.seed = +a.slice(7); if (a.indexOf('--seeds=') === 0) o.seeds = +a.slice(8); });
    if (argv.indexOf('--quiet') < 0) o.log = function (l) { require('fs').writeSync(1, l + String.fromCharCode(10)); };
    var res = runSelfTests(LS, o);
    if (argv.indexOf('--quiet') >= 0) console.log(res.lines.join('\n'));
    process.exit(res.pass ? 0 : 1);
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = { runSelfTests: runSelfTests };
}());

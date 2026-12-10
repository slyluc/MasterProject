/* Lattice explorer: simulation core.
 *
 * A port of the lattice ecosystem kernel in sim_modules.py (the model of Mitarai, Mathiesen and
 * Sneppen 2012, extended with blocked sites and rejection of short directed cycles).
 *
 * The kernel makes N = rows*cols invasion attempts per time unit and follows every attempt with a
 * Bernoulli(alpha*gamma/N) arrival trial. This file reproduces the same process in distribution with
 * a rejection-free scheme: it keeps the set of directed bonds that would succeed if attempted, and
 * draws the number of attempts until the next success from a geometric distribution. It is not
 * bit-exact with NumPy's random stream.
 *
 * Classic script, no imports and no DOM. Defines globalThis.LatticeSim; also a CommonJS export.
 *
 * Internal lattice values: slot >= 0 is a species, -1 is an empty usable site, -2 is blocked.
 * (The JSON state format uses the opposite sentinels: -1 blocked, -2 empty.)
 */
(function (root) {
  'use strict';

  const TWO32 = 4294967296;
  const INV53 = 1 / 9007199254740992;
  const NEVER = -1e9;
  const GLOW_REBASE_TU = 1e5; // move t0 forward once t − t0 exceeds this

  /** The kernel draws at most one arrival per attempt, so α·γ/N must not exceed 1 (Python raises too). */
  function checkArrivalRate(alpha, gamma, N) {
    if (N > 0 && alpha * gamma > N) {
      throw new Error('α·γ = ' + (alpha * gamma) + ' is larger than the number of sites (' + N +
        '); the model allows at most one arrival per attempt. Lower α.');
    }
  }
  const EVENT_CAP = 10000;
  const LOGQ_TABLE_MAX = (1 << 22) + 1; // lazily filled table of log1p(-A/4N), used up to 1024x1024
  const REBASE_ATTEMPTS = 1125899906842624; // 2^50
  const FORMAT = 'lattice-explorer/1';
  const SPARSE_GAMMA = 0.125; // below this, newcomer links are drawn by geometric gaps

  const now = (typeof performance !== 'undefined' && performance && typeof performance.now === 'function')
    ? function () { return performance.now(); }
    : function () { return Date.now(); };

  const DEFAULTS = {
    rows: 200, cols: 200, p: 0, largestClusterOnly: false, D: 1, seed: 1,
    gamma: 0.07, alpha: 0.0125, cycleK: 0, redrawLimit: 1000000,
    naturalArrivals: true, populateFirst100: false, skipFrozen: false, percolation: true,
  };

  // ---------------------------------------------------------------- base64 (browser and Node)

  const B64_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const B64_LOOKUP = new Int16Array(256).fill(-1);
  for (let i = 0; i < 64; i++) B64_LOOKUP[B64_CHARS.charCodeAt(i)] = i;
  B64_LOOKUP[45] = 62; // '-' (URL-safe alphabet)
  B64_LOOKUP[95] = 63; // '_'

  function b64encode(bytes) {
    const n = bytes.length;
    const parts = [];
    const chunk = new Array(4096);
    let k = 0;
    for (let i = 0; i < n; i += 3) {
      const b0 = bytes[i];
      const b1 = i + 1 < n ? bytes[i + 1] : 0;
      const b2 = i + 2 < n ? bytes[i + 2] : 0;
      chunk[k++] = B64_CHARS[b0 >> 2];
      chunk[k++] = B64_CHARS[((b0 & 3) << 4) | (b1 >> 4)];
      chunk[k++] = i + 1 < n ? B64_CHARS[((b1 & 15) << 2) | (b2 >> 6)] : '=';
      chunk[k++] = i + 2 < n ? B64_CHARS[b2 & 63] : '=';
      if (k === 4096) { parts.push(chunk.join('')); k = 0; }
    }
    if (k) parts.push(chunk.slice(0, k).join(''));
    return parts.join('');
  }

  function b64decode(text) {
    const str = String(text);
    const len = str.length;
    let symbols = 0;
    for (let i = 0; i < len; i++) {
      const c = str.charCodeAt(i);
      if (c < 256 && B64_LOOKUP[c] >= 0) symbols++;
    }
    const out = new Uint8Array(Math.floor(symbols * 3 / 4));
    let acc = 0, bits = 0, o = 0;
    for (let i = 0; i < len; i++) {
      const c = str.charCodeAt(i);
      const v = c < 256 ? B64_LOOKUP[c] : -1;
      if (v < 0) continue; // padding, whitespace
      acc = ((acc << 6) | v) & 0xFFFFFF;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        if (o < out.length) out[o++] = (acc >> bits) & 255;
      }
    }
    return out;
  }

  // ---------------------------------------------------------------- small helpers

  function toInt(value, fallback) {
    const v = Math.floor(Number(value));
    return Number.isFinite(v) ? v : fallback;
  }

  function clamp(value, lo, hi) {
    return value < lo ? lo : value > hi ? hi : value;
  }

  /** 1000000 -> "1,000,000" (without Intl, whose first use costs tens of milliseconds). */
  function withThousands(value) {
    return String(value).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  }

  function refusalMessage(K, limit) {
    return 'No links without a cycle of length ≤ ' + K + ' in ' + withThousands(limit) +
      ' draws. Lower γ or the cycle limit.';
  }

  function freshSeed() {
    return ((Math.random() * TWO32) ^ (Date.now() & 0xFFFFFFFF) ^ (Math.floor(now() * 1000) & 0xFFFFFFFF)) >>> 0;
  }

  /** Literal port of _has_forbidden_directed_cycle for a dense n x n matrix. */
  function hasForbiddenCycle(G, n, K, scratchQueue, scratchDist) {
    if (K < 2) return false;
    const queue = scratchQueue || new Int32Array(n);
    const dist = scratchDist || new Int32Array(n);
    for (let source = 0; source < n; source++) {
      dist.fill(-1);
      dist[source] = 0;
      queue[0] = source;
      let qs = 0, qe = 1;
      while (qs < qe) {
        const current = queue[qs++];
        const nd = dist[current] + 1;
        const row = current * n;
        for (let target = 0; target < n; target++) {
          if (target === current || G[row + target] === 0) continue;
          if (target === source) {
            if (nd >= 2 && nd <= K) return true;
          } else if (nd < K && dist[target] === -1) {
            dist[target] = nd;
            queue[qe++] = target;
          }
        }
      }
    }
    return false;
  }

  /** Literal port of _largest_usable_cluster_mask. usable: Uint8Array N. Returns Uint8Array N. */
  function largestClusterMask(usable, rows, cols) {
    const N = rows * cols;
    const parent = new Int32Array(N);
    const sizes = new Int32Array(N);
    for (let i = 0; i < N; i++) { parent[i] = i; sizes[i] = 1; }
    const find = function (site) {
      while (parent[site] !== site) {
        parent[site] = parent[parent[site]];
        site = parent[site];
      }
      return site;
    };
    const merge = function (first, second) {
      let a = find(first), b = find(second);
      if (a === b) return;
      if (sizes[a] < sizes[b]) { const tmp = a; a = b; b = tmp; }
      parent[b] = a;
      sizes[a] += sizes[b];
    };
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const site = r * cols + c;
        if (!usable[site]) continue;
        const right = r * cols + (c + 1) % cols;
        const down = ((r + 1) % rows) * cols + c;
        if (usable[right]) merge(site, right);
        if (usable[down]) merge(site, down);
      }
    }
    let bestRoot = -1, bestSize = 0;
    for (let site = 0; site < N; site++) {
      if (!usable[site]) continue;
      const r = find(site);
      if (sizes[r] > bestSize) { bestRoot = r; bestSize = sizes[r]; }
    }
    const selected = new Uint8Array(N);
    for (let site = 0; site < N; site++) {
      if (usable[site] && find(site) === bestRoot) selected[site] = 1;
    }
    return selected;
  }

  function buildNeighbours(rows, cols) {
    const N = rows * cols;
    const nbr = new Int32Array(4 * N);
    for (let r = 0; r < rows; r++) {
      const up = (r === 0 ? rows - 1 : r - 1) * cols;
      const down = (r + 1 === rows ? 0 : r + 1) * cols;
      for (let c = 0; c < cols; c++) {
        const base = (r * cols + c) << 2;
        nbr[base] = up + c;
        nbr[base + 1] = r * cols + (c + 1 === cols ? 0 : c + 1);
        nbr[base + 2] = down + c;
        nbr[base + 3] = r * cols + (c === 0 ? cols - 1 : c - 1);
      }
    }
    return nbr;
  }

  // ---------------------------------------------------------------- the simulation

  class LatticeSim {
    constructor(params) {
      this.rows = 0; this.cols = 0; this.N = 0;
      this.t = 0; this.t0 = 0; this.A = 0; this.newestId = 0;
      this.params = Object.assign({}, DEFAULTS, { effectiveP: 0 });
      this.lat = new Int32Array(0);
      this.changedAt = new Float32Array(0);
      this.nbr = new Int32Array(0);
      this._edge = new Uint8Array(0);
      this._dirOffset = new Int32Array(4);
      this._dirWrap = new Int32Array(4);
      this.usable = new Int32Array(0);
      this.usableCount = 0;
      this.blockedCount = 0;
      this.cap = 4;
      this.gamma = new Uint8Array(16);
      this.slotId = new Int32Array(4).fill(-1);
      this.counts = new Int32Array(4);
      this.arrivedAt = new Float64Array(4).fill(NaN);
      this.live = new Int32Array(4);
      this.livePos = new Int32Array(4).fill(-1);
      this.liveCount = 0;
      this.freeStack = new Int32Array(4);
      this.freeCount = 0;
      this.nextUnused = 0;
      this.activeList = new Int32Array(0);
      this.posInList = new Int32Array(0);
      this.latVersion = 0; this.gammaVersion = 0; this.speciesVersion = 0;
      this.lastError = null;
      this.eventsDropped = 0;
      this.source = null;

      this._tBase = 0; this._att = 0; this._frac = 0;
      this._nextInv = Infinity; this._nextArr = Infinity; this._nextForced = Infinity;
      this._qArr = 0;
      this._ra = 0; this._rb = 0; this._rc = 0; this._rd = 1;
      this._logq = null;
      this._events = [];
      this._bfsDist = new Int32Array(4);
      this._bfsQueue = new Int32Array(4);
      this._mark = new Int32Array(0); this._markStamp = 0;
      this._outPos = new Int32Array(0); this._inPos = new Int32Array(0);
      this._reach = null; this._reachStamp = new Int32Array(0); this._reachEpoch = 0;
      this._adj = null; this._adjStamp = new Int32Array(0); this._adjCount = new Int32Array(0);
      this._ufParent = null; this._ufSize = null;
      this._stamp = null; this._stampId = 0; this._stack = null;
      this._rTake = 0; this._rArr = 0; this._rBudget = false; this._rSkipped = false;
      this._rRefused = false; this._rEvents = 0; this._rArrived = false;
      this._seedRng(1);
      if (params) this.newLattice(params);
    }

    // ------------------------------------------------------------ random numbers (sfc32)

    _seedRng(seed) {
      let s = Number(seed);
      if (!Number.isFinite(s)) s = 0;
      s = Math.floor(Math.abs(s));
      this._ra = (s % TWO32) | 0;
      this._rb = (Math.floor(s / TWO32) % TWO32) | 0;
      this._rc = 0x9E3779B9 | 0;
      this._rd = 1;
      for (let i = 0; i < 20; i++) this._u32();
    }

    _u32() {
      const a = this._ra, b = this._rb, d = this._rd;
      let c = this._rc;
      const t = (((a + b) | 0) + d) | 0;
      this._rd = (d + 1) | 0;
      this._ra = b ^ (b >>> 9);
      this._rb = (c + (c << 3)) | 0;
      c = (c << 21) | (c >>> 11);
      this._rc = (c + t) | 0;
      return t >>> 0;
    }

    /** Uniform on [0, 1) with 53 random bits. */
    _rand() {
      const hi = this._u32() >>> 6;
      const lo = this._u32() >>> 5;
      return (hi * 134217728 + lo) * INV53;
    }

    /** Unbiased integer on [0, n) for 1 <= n <= 2^32 (Lemire's method). */
    _randInt(n) {
      let m = this._u32() * n;
      let hi = Math.floor(m / TWO32);
      let lo = m - hi * TWO32;
      if (lo < n) {
        const threshold = TWO32 % n;
        while (lo < threshold) {
          m = this._u32() * n;
          hi = Math.floor(m / TWO32);
          lo = m - hi * TWO32;
        }
      }
      return hi;
    }

    /** Attempts up to and including the first success, for success probability q per attempt. */
    _geom(q) {
      if (!(q > 0)) return Infinity;
      if (q >= 1) return 1;
      const hi = this._u32() >>> 6;
      const lo = this._u32() >>> 5;
      const u = (hi * 134217728 + lo + 1) * INV53; // (0, 1]
      return 1 + Math.floor(Math.log(u) / Math.log1p(-q));
    }

    _rngState() {
      return [this._ra >>> 0, this._rb >>> 0, this._rc >>> 0, this._rd >>> 0];
    }

    _setRngState(state) {
      this._ra = state[0] | 0; this._rb = state[1] | 0; this._rc = state[2] | 0; this._rd = state[3] | 0;
    }

    // ------------------------------------------------------------ parameters

    _normaliseRunParams(prm) {
      let gamma = Number(prm.gamma);
      if (!Number.isFinite(gamma)) gamma = DEFAULTS.gamma;
      prm.gamma = clamp(gamma, 0, 1);
      let alpha = Number(prm.alpha);
      if (!Number.isFinite(alpha) || alpha < 0) alpha = 0;
      prm.alpha = alpha;
      let K = toInt(prm.cycleK, 0);
      if (K < 2) K = 0;
      prm.cycleK = K;
      let limit = toInt(prm.redrawLimit, DEFAULTS.redrawLimit);
      if (limit < 1) limit = 1;
      prm.redrawLimit = limit;
      prm.naturalArrivals = !!prm.naturalArrivals;
      prm.populateFirst100 = !!prm.populateFirst100;
      prm.skipFrozen = !!prm.skipFrozen;
      return prm;
    }

    _arrivalProbability() {
      const p = this.params;
      if (!p.naturalArrivals || this.usableCount === 0 || this.N === 0) return 0;
      const q = p.alpha * p.gamma / this.N;
      return q > 1 ? 1 : q;
    }

    /** Smallest forced-arrival attempt index (1-based, local) greater than att, or Infinity. */
    _forcedAfter(att) {
      if (!this.params.populateFirst100 || this.usableCount === 0) return Infinity;
      const N = this.N, tb = this._tBase;
      const T0 = Math.ceil(tb);
      if (T0 > 99) return Infinity;
      const offset = Math.round((T0 - tb) * N);
      let k = Math.floor((att - 1 - offset) / N) + 1;
      if (k < 0) k = 0;
      if (T0 + k > 99) return Infinity;
      return offset + k * N + 1;
    }

    _redrawInvasionClock() {
      this._nextInv = this.A > 0 ? this._att + this._geom(this.A / (4 * this.N)) : Infinity;
    }

    _redrawArrivalClock() {
      this._qArr = this._arrivalProbability();
      this._nextArr = this._qArr > 0 ? this._att + this._geom(this._qArr) : Infinity;
    }

    setParams(partial) {
      if (!partial) return;
      const p = this.params;
      const nextAlpha = Number.isFinite(Number(partial.alpha)) && partial.alpha !== null ? Number(partial.alpha) : p.alpha;
      const nextGamma = Number.isFinite(Number(partial.gamma)) && partial.gamma !== null ? Number(partial.gamma) : p.gamma;
      checkArrivalRate(nextAlpha, nextGamma, this.N);
      const before = { gamma: p.gamma, alpha: p.alpha, natural: p.naturalArrivals, populate: p.populateFirst100 };
      const keys = ['gamma', 'alpha', 'cycleK', 'redrawLimit', 'naturalArrivals', 'populateFirst100', 'skipFrozen'];
      for (let i = 0; i < keys.length; i++) {
        const key = keys[i];
        if (partial[key] === undefined || partial[key] === null) continue;
        if ((key === 'gamma' || key === 'alpha') && !Number.isFinite(Number(partial[key]))) continue;
        p[key] = partial[key];
      }
      this._normaliseRunParams(p);
      if (p.gamma !== before.gamma || p.alpha !== before.alpha || p.naturalArrivals !== before.natural) {
        this._redrawArrivalClock();
      }
      if (p.populateFirst100 !== before.populate) this._nextForced = this._forcedAfter(this._att);
    }

    // ------------------------------------------------------------ building a state

    newLattice(p) {
      const prm = Object.assign({}, DEFAULTS, this.params);
      if (p) for (const key in p) if (p[key] !== undefined) prm[key] = p[key];
      delete prm.effectiveP;
      const rows = clamp(toInt(prm.rows, DEFAULTS.rows), 1, 4096);
      const cols = clamp(toInt(prm.cols, DEFAULTS.cols), 1, 4096);
      const N = rows * cols;
      if (N > 16777216) throw new Error('Lattice too large: at most 16,777,216 sites.');
      checkArrivalRate(Number(prm.alpha), Number(prm.gamma), N);
      prm.rows = rows; prm.cols = cols;
      let pBlock = Number(prm.p);
      if (!Number.isFinite(pBlock)) pBlock = 0;
      pBlock = clamp(pBlock, 0, 1);
      prm.p = pBlock;
      prm.percolation = true;
      prm.largestClusterOnly = !!prm.largestClusterOnly;
      if (prm.seed === null || prm.seed === undefined || !Number.isFinite(Number(prm.seed))) prm.seed = freshSeed();
      prm.seed = Number(prm.seed);
      this._normaliseRunParams(prm);
      const K = prm.cycleK, g = prm.gamma;

      const savedRng = this._rngState();
      try {
        this._seedRng(prm.seed);

        // Blocked sites, then optionally only the largest usable cluster (percolation_simulation).
        let usableMask = new Uint8Array(N).fill(1);
        if (pBlock > 0) {
          for (let i = 0; i < N; i++) if (this._rand() < pBlock) usableMask[i] = 0;
          if (prm.largestClusterOnly) usableMask = largestClusterMask(usableMask, rows, cols);
        }
        let usableCount = 0;
        for (let i = 0; i < N; i++) usableCount += usableMask[i];

        // Every initial species gets one usable site, the rest are random, then shuffled.
        let D = toInt(prm.D, 1);
        if (D > usableCount) D = usableCount;
        if (D < 1) D = usableCount > 0 ? 1 : 0;
        if (D > 32767) D = 32767;
        prm.D = D;
        const values = new Int32Array(usableCount);
        for (let i = 0; i < usableCount; i++) values[i] = i < D ? i : this._randInt(D);
        for (let i = usableCount - 1; i > 0; i--) {
          const j = this._randInt(i + 1);
          const tmp = values[i]; values[i] = values[j]; values[j] = tmp;
        }
        const lat = new Int32Array(N);
        for (let i = 0, k = 0; i < N; i++) lat[i] = usableMask[i] ? values[k++] : -2;

        // Initial links: the whole matrix is redrawn until it has no forbidden cycle (update_Gamma).
        const G = new Uint8Array(D * D);
        if (K && g >= 1 && D > 1) {
          throw new Error('γ = 1 cannot give initial links without a directed cycle. Lower γ.');
        }
        // Candidates are drawn in row-major order with the same 53-bit Bernoulli comparison as in
        // _arrive. A candidate is abandoned at the first 2-cycle, since it would be rejected
        // whatever the remaining draws are; this leaves the accepted matrix's distribution unchanged.
        let accepted = false;
        const g53 = g * 9007199254740992;
        const top = Math.floor(g53 / 2097152);
        const reject2 = K >= 2;
        const scratchQueue = new Int32Array(D), scratchDist = new Int32Array(D);
        let ra = this._ra, rb = this._rb, rc = this._rc, rd = this._rd;
        let x = 0, u = 0;
        for (let attempt = 0; attempt < prm.redrawLimit && !accepted; attempt++) {
          let twoCycle = false;
          for (let i = 0; i < D && !twoCycle; i++) {
            const row = i * D;
            for (let j = 0; j < D; j++) {
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              u = x >>> 0;
              let bit = 0;
              if (u < top) bit = 1;
              else if (u === top) {
                x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
                rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
                bit = top * 2097152 + (x >>> 11) < g53 ? 1 : 0;
              }
              if (i === j) bit = 0;
              G[row + j] = bit;
              if (reject2 && bit === 1 && j < i && G[j * D + i] === 1) { twoCycle = true; break; }
            }
          }
          if (twoCycle) continue;
          if (!K || D < 2 || !hasForbiddenCycle(G, D, K, scratchQueue, scratchDist)) accepted = true;
        }
        this._ra = ra; this._rb = rb; this._rc = rc; this._rd = rd;
        if (!accepted) {
          throw new Error('No initial links without a cycle of length ≤ ' + K + ' in ' +
            withThousands(prm.redrawLimit) + ' draws. Lower γ, D or the cycle limit.');
        }

        const ids = new Array(D);
        const arrived = new Array(D);
        for (let i = 0; i < D; i++) { ids[i] = i + 1; arrived[i] = 0; }
        this.source = null;
        this._install(rows, cols, lat, ids, G, arrived, 0, D, prm);
      } catch (error) {
        this._setRngState(savedRng);
        this.lastError = error.message;
        throw error;
      }
    }

    /** Commit a complete state. lat holds compact slots 0..S-1; G is a dense S x S matrix. */
    _install(rows, cols, lat, ids, G, arrived, t, newestId, prm) {
      const N = rows * cols;
      const S = ids.length;
      this.rows = rows; this.cols = cols; this.N = N;
      this.lat = lat;
      this.nbr = buildNeighbours(rows, cols);
      this._buildEdges();
      this.changedAt = new Float32Array(N).fill(NEVER);

      let cap = 4;
      while (cap < S) cap *= 2;
      this.cap = cap;
      this.gamma = new Uint8Array(cap * cap);
      for (let i = 0; i < S; i++) {
        for (let j = 0; j < S; j++) this.gamma[i * cap + j] = G[i * S + j] ? 1 : 0;
      }
      this.slotId = new Int32Array(cap).fill(-1);
      this.counts = new Int32Array(cap);
      this.arrivedAt = new Float64Array(cap).fill(NaN);
      this.live = new Int32Array(cap);
      this.livePos = new Int32Array(cap).fill(-1);
      this.freeStack = new Int32Array(cap);
      this.freeCount = 0;
      this.nextUnused = S;
      this.liveCount = S;
      for (let i = 0; i < S; i++) {
        this.slotId[i] = ids[i];
        this.live[i] = i;
        this.livePos[i] = i;
        const at = arrived ? arrived[i] : null;
        this.arrivedAt[i] = (at === null || at === undefined || !Number.isFinite(Number(at))) ? NaN : Number(at);
      }
      this.newestId = newestId;
      this._bfsDist = new Int32Array(cap);
      this._bfsQueue = new Int32Array(cap);

      this.usable = new Int32Array(N);
      this._rescanLattice();

      this.activeList = new Int32Array(4 * N);
      this.posInList = new Int32Array(4 * N);
      this._rebuildActive();
      this._logq = (4 * N + 1 <= LOGQ_TABLE_MAX) ? new Float64Array(4 * N + 1) : null;
      this._ufParent = null; this._ufSize = null; this._stamp = null; this._stack = null; this._stampId = 0;

      prm.effectiveP = N ? this.blockedCount / N : 0;
      this.params = prm;
      this._tBase = t; this._att = 0; this._frac = 0;
      this.t = t; this.t0 = t;
      this._nextForced = this._forcedAfter(0);
      this._redrawArrivalClock();
      this._redrawInvasionClock();
      this._events.length = 0;
      this.lastError = null;
      this.latVersion++; this.gammaVersion++; this.speciesVersion++;
    }

    /**
     * Wrap flags per site (bit d set if the neighbour in direction d wraps around), so the event
     * loop can find neighbours by arithmetic instead of reading the 4N neighbour table.
     */
    _buildEdges() {
      const rows = this.rows, cols = this.cols, N = this.N;
      const edge = new Uint8Array(N);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          edge[r * cols + c] = (r === 0 ? 1 : 0) | (c === cols - 1 ? 2 : 0) | (r === rows - 1 ? 4 : 0) | (c === 0 ? 8 : 0);
        }
      }
      this._edge = edge;
      this._dirOffset = new Int32Array([-cols, 1, cols, -1]);
      this._dirWrap = new Int32Array([N, -cols, -N, cols]);
    }

    /** Recount usable sites and species counts from the lattice. */
    _rescanLattice() {
      const lat = this.lat, N = this.N, counts = this.counts, usable = this.usable;
      counts.fill(0);
      let u = 0;
      for (let i = 0; i < N; i++) {
        const s = lat[i];
        if (s === -2) continue;
        usable[u++] = i;
        if (s >= 0) counts[s]++;
      }
      this.usableCount = u;
      this.blockedCount = N - u;
    }

    _growStorage() {
      const oldCap = this.cap;
      const cap = Math.max(4, oldCap * 2);
      const gamma = new Uint8Array(cap * cap);
      for (let i = 0; i < oldCap; i++) {
        gamma.set(this.gamma.subarray(i * oldCap, (i + 1) * oldCap), i * cap);
      }
      const slotId = new Int32Array(cap).fill(-1); slotId.set(this.slotId);
      const counts = new Int32Array(cap); counts.set(this.counts);
      const arrivedAt = new Float64Array(cap).fill(NaN); arrivedAt.set(this.arrivedAt);
      const live = new Int32Array(cap); live.set(this.live);
      const livePos = new Int32Array(cap).fill(-1); livePos.set(this.livePos);
      const freeStack = new Int32Array(cap); freeStack.set(this.freeStack);
      this.cap = cap; this.gamma = gamma; this.slotId = slotId; this.counts = counts;
      this.arrivedAt = arrivedAt; this.live = live; this.livePos = livePos; this.freeStack = freeStack;
      this._bfsDist = new Int32Array(cap);
      this._bfsQueue = new Int32Array(cap);
      this.gammaVersion++;
    }

    // ------------------------------------------------------------ active directed bonds

    /** Would the attempt with this code (4*site + dir) succeed right now? */
    _isActive(code) {
      const s = this.lat[code >> 2];
      if (s < 0) return false;
      const ts = this.lat[this.nbr[code]];
      if (ts === -1) return true;
      return ts >= 0 && ts !== s && this.gamma[s * this.cap + ts] !== 0;
    }

    _setActive(code, on) {
      const pos = this.posInList, act = this.activeList;
      const p = pos[code];
      if (on) {
        if (p < 0) { pos[code] = this.A; act[this.A++] = code; }
      } else if (p >= 0) {
        const last = act[--this.A];
        act[p] = last;
        pos[last] = p;
        pos[code] = -1;
      }
    }

    /** Re-evaluate the 4 outgoing and 4 incoming directed bonds of a site. */
    _refreshSite(site) {
      const nbr = this.nbr, base = site << 2;
      for (let d = 0; d < 4; d++) {
        const out = base + d;
        this._setActive(out, this._isActive(out));
        const inc = (nbr[out] << 2) | ((d + 2) & 3);
        this._setActive(inc, this._isActive(inc));
      }
    }

    _rebuildActive() {
      const total = 4 * this.N, pos = this.posInList, act = this.activeList;
      pos.fill(-1);
      let A = 0;
      for (let code = 0; code < total; code++) {
        if (this._isActive(code)) { pos[code] = A; act[A++] = code; }
      }
      this.A = A;
    }

    // ------------------------------------------------------------ events

    _pushEvent(type, t, id, slot, site, manual, residentId, byId) {
      const events = this._events;
      if (events.length >= EVENT_CAP) {
        events.splice(0, EVENT_CAP >> 1);
        this.eventsDropped += EVENT_CAP >> 1;
      }
      events.push({ type: type, t: t, id: id, slot: slot, site: site, manual: manual, residentId: residentId, byId: byId });
    }

    drainEvents() {
      const out = this._events;
      this._events = [];
      return out;
    }

    /** A species lost its last site: swap-remove from the live list and free the slot. */
    _extinct(slot, site, t, manual, byId) {
      const position = this.livePos[slot];
      const last = this.live[this.liveCount - 1];
      this.live[position] = last;
      this.livePos[last] = position;
      this.liveCount--;
      this.livePos[slot] = -1;
      const id = this.slotId[slot];
      this.slotId[slot] = -1;
      this.arrivedAt[slot] = NaN;
      this.freeStack[this.freeCount++] = slot;
      this.speciesVersion++;
      this._pushEvent('extinction', t, id, slot, site, manual, null, byId);
    }

    // ------------------------------------------------------------ arrivals

    /**
     * Which live species can be reached from the one at live position `position` along 1 to K-2
     * links between live species. Rows are computed on demand and cached for the current arrival,
     * during which the links between the species already present do not change. The search reads
     * each species' links from a list that is built from its row of gamma the first time it is
     * expanded, and cached in the same way.
     */
    _reachRow(position) {
      const cap = this.cap, offset = position * cap, epoch = this._reachEpoch;
      if (this._reachStamp[position] === epoch) return offset;
      const n = this.liveCount, live = this.live, g = this.gamma, reach = this._reach;
      const adj = this._adj, adjCount = this._adjCount, adjStamp = this._adjStamp;
      const dist = this._bfsDist, queue = this._bfsQueue;
      const maxDepth = this.params.cycleK - 2;
      for (let j = 0; j < n; j++) { dist[j] = -1; reach[offset + j] = 0; }
      dist[position] = 0;
      queue[0] = position;
      let qs = 0, qe = 1;
      while (qs < qe) {
        const current = queue[qs++];
        const nd = dist[current] + 1;
        if (nd > maxDepth) continue;
        const base = current * cap;
        if (adjStamp[current] !== epoch) {
          const row = live[current] * cap;
          let count = 0;
          for (let j = 0; j < n; j++) if (g[row + live[j]] !== 0) adj[base + count++] = j;
          adjCount[current] = count;
          adjStamp[current] = epoch;
        }
        const end = base + adjCount[current];
        for (let k = base; k < end; k++) {
          const j = adj[k];
          if (dist[j] !== -1) continue;
          dist[j] = nd;
          reach[offset + j] = 1;
          queue[qe++] = j;
        }
      }
      this._reachStamp[position] = epoch;
      return offset;
    }

    /**
     * The rule of _new_species_closes_forbidden_cycle for a candidate newcomer, given the live
     * positions it would invade (outPos) and be invaded by (inPos). A forbidden cycle
     * newcomer -> o -> ... -> i -> newcomer exists iff o = i (length 2), or some i is reachable
     * from some o along 1 to K-2 links. This is the kernel's breadth-first search from all o at
     * once, split by source so that the searches can be reused across redraws.
     */
    _candidateClosesCycle(outPos, nOut, inPos, nIn) {
      const K = this.params.cycleK;
      if (K < 2 || nOut === 0 || nIn === 0) return false;
      const mark = this._mark;
      if (this._markStamp >= 2147483646) { mark.fill(0); this._markStamp = 0; }
      const stamp = ++this._markStamp;
      for (let a = 0; a < nOut; a++) mark[outPos[a]] = stamp;
      for (let b = 0; b < nIn; b++) if (mark[inPos[b]] === stamp) return true;
      if (K === 2) return false;
      const reach = this._reach;
      for (let a = 0; a < nOut; a++) {
        const offset = this._reachRow(outPos[a]);
        for (let b = 0; b < nIn; b++) if (reach[offset + inPos[b]] !== 0) return true;
      }
      return false;
    }

    /**
     * One arrival at the current time. site < 0 draws a uniform usable site (natural arrival).
     * Returns {ok, slot, id, residentSlot, residentId, message}.
     */
    _arrive(site, manual) {
      const prm = this.params;
      if (this.usableCount === 0) return { ok: false, message: 'No usable sites.' };
      if (site < 0) site = this.usable[this._randInt(this.usableCount)];
      const resident = this.lat[site];
      if (resident === -2) return { ok: false, message: 'Blocked site.' };
      const residentId = resident >= 0 ? this.slotId[resident] : null;
      const K = prm.cycleK, gam = prm.gamma, limit = prm.redrawLimit;
      if (K && gam >= 1 && this.liveCount > 0) {
        // Every draw would link both ways with every live species.
        return {
          ok: false, slot: -1, id: -1, residentSlot: resident, residentId: residentId,
          message: refusalMessage(K, limit),
        };
      }

      let fromFree = false;
      let slot;
      if (this.freeCount) {
        slot = this.freeStack[--this.freeCount];
        fromFree = true;
      } else {
        if (this.nextUnused === this.cap) this._growStorage();
        slot = this.nextUnused++;
      }
      const g = this.gamma, cap = this.cap, live = this.live, n = this.liveCount;
      const newRow = slot * cap;
      const residentPos = resident >= 0 ? this.livePos[resident] : -1;
      if (this._mark.length !== cap) {
        this._mark = new Int32Array(cap);
        this._markStamp = 0;
        this._outPos = new Int32Array(cap + 1);
        this._inPos = new Int32Array(cap);
        this._reachStamp = new Int32Array(cap);
        this._adjStamp = new Int32Array(cap);
        this._adjCount = new Int32Array(cap);
        this._reachEpoch = 0;
        this._reach = null;
        this._adj = null;
      }
      if (K > 2) {
        if (this._reach === null) {
          this._reach = new Uint8Array(cap * cap);
          this._adj = new Uint16Array(cap * cap);
        }
        if (this._reachEpoch >= 2147483646) {
          this._reachStamp.fill(0); this._adjStamp.fill(0); this._reachEpoch = 0;
        }
        this._reachEpoch++; // links between live species may have changed since the last arrival
      }
      const outPos = this._outPos, inPos = this._inPos;

      // Row (newcomer -> live), then column (live -> newcomer), each Bernoulli(gamma); the forced
      // link to the resident is applied after the draws. The whole candidate is redrawn on rejection.
      // The candidate is held as two lists of live positions and written to gamma once accepted.
      //
      // Two samplers give the same distribution. For small gamma the positions of the links are
      // drawn directly: the gap to the next link in a row of Bernoulli(gamma) trials is geometric.
      // Otherwise every trial is drawn: a 53-bit uniform is compared with gamma, where the top 32
      // bits decide unless they equal the top 32 bits of gamma, so one generator call is almost
      // always enough.
      const sparse = gam < SPARSE_GAMMA;
      const logKeep = Math.log1p(-gam);
      const g53 = gam * 9007199254740992;
      const top = Math.floor(g53 / 2097152);
      let ra = this._ra, rb = this._rb, rc = this._rc, rd = this._rd;
      let x = 0, u = 0, bit = false;
      let nOut = 0, nIn = 0, hasResident = false;
      let draws = 0, accepted = false;
      for (;;) {
        nOut = 0; nIn = 0; hasResident = false;
        if (sparse) {
          if (gam > 0) {
            let i = -1, hi = 0;
            for (;;) {
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              hi = x >>> 6;
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              i += 1 + Math.floor(Math.log((hi * 134217728 + (x >>> 5) + 1) * INV53) / logKeep);
              if (i >= n) break;
              outPos[nOut++] = i;
              if (i === residentPos) hasResident = true;
            }
            i = -1;
            for (;;) {
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              hi = x >>> 6;
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              i += 1 + Math.floor(Math.log((hi * 134217728 + (x >>> 5) + 1) * INV53) / logKeep);
              if (i >= n) break;
              inPos[nIn++] = i;
            }
          }
        } else {
          for (let i = 0; i < n; i++) {
            x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
            rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
            u = x >>> 0;
            if (u < top) bit = true;
            else if (u > top) bit = false;
            else {
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              bit = top * 2097152 + (x >>> 11) < g53;
            }
            if (bit) { outPos[nOut++] = i; if (i === residentPos) hasResident = true; }
          }
          for (let i = 0; i < n; i++) {
            x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
            rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
            u = x >>> 0;
            if (u < top) bit = true;
            else if (u > top) bit = false;
            else {
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              bit = top * 2097152 + (x >>> 11) < g53;
            }
            if (bit) inPos[nIn++] = i;
          }
        }
        if (residentPos >= 0 && !hasResident) outPos[nOut++] = residentPos;
        if (!K || !this._candidateClosesCycle(outPos, nOut, inPos, nIn)) { accepted = true; break; }
        draws++;
        if (draws >= limit) break;
      }
      this._ra = ra; this._rb = rb; this._rc = rc; this._rd = rd;
      if (!accepted) {
        if (fromFree) this.freeStack[this.freeCount++] = slot; else this.nextUnused--;
        return {
          ok: false, slot: -1, id: -1, residentSlot: resident, residentId: residentId,
          message: refusalMessage(K, limit),
        };
      }
      for (let i = 0; i < n; i++) { g[newRow + live[i]] = 0; g[live[i] * cap + slot] = 0; }
      g[newRow + slot] = 0;
      for (let a = 0; a < nOut; a++) g[newRow + live[outPos[a]]] = 1;
      for (let b = 0; b < nIn; b++) g[live[inPos[b]] * cap + slot] = 1;
      this.gammaVersion++;

      const id = ++this.newestId;
      const t = this.t;
      this.slotId[slot] = id;
      this.counts[slot] = 1;
      this.arrivedAt[slot] = t;
      this.live[n] = slot;
      this.livePos[slot] = n;
      this.liveCount = n + 1;
      this.lat[site] = slot;
      this.changedAt[site] = t - this.t0;
      this.speciesVersion++;
      this.latVersion++;
      this._pushEvent('arrival', t, id, slot, site, manual, residentId, null);
      if (resident >= 0 && --this.counts[resident] === 0) this._extinct(resident, site, t, manual, id);
      this._refreshSite(site);
      return { ok: true, slot: slot, id: id, residentSlot: resident, residentId: residentId, message: '' };
    }

    introduceAt(site) {
      site = toInt(site, -1);
      if (!(site >= 0 && site < this.N)) return { ok: false, message: 'No such site.' };
      if (this.lat[site] === -2) return { ok: false, message: 'Blocked site.' };
      const result = this._arrive(site, true);
      if (result.ok) this._redrawInvasionClock();
      else this.lastError = result.message;
      return result;
    }

    plantAt(site, slot) {
      site = toInt(site, -1);
      slot = toInt(slot, -1);
      if (!(site >= 0 && site < this.N)) return false;
      if (!(slot >= 0 && slot < this.cap) || this.slotId[slot] < 0) return false;
      const resident = this.lat[site];
      if (resident === -2 || resident === slot) return false;
      this.lat[site] = slot;
      this.counts[slot]++;
      this.changedAt[site] = this.t - this.t0;
      if (resident >= 0 && --this.counts[resident] === 0) {
        this._extinct(resident, site, this.t, true, this.slotId[slot]);
      }
      this._refreshSite(site);
      this._redrawInvasionClock();
      this.latVersion++;
      return true;
    }

    // ------------------------------------------------------------ the event loop

    /**
     * Run events in attempt order up to the local attempt index `target` (inclusive).
     * Results are left in this._r* fields. The loop keeps its state in locals and only writes it
     * back around the rare arrivals and at the end. The time budget is checked every 256 events.
     */
    _run(target, budgetMs, maxEvents, stopOnArrival, allowSkip) {
      const N = this.N, fourN = 4 * N;
      const lat = this.lat, act = this.activeList, pos = this.posInList;
      const changedAt = this.changedAt, logq = this._logq;
      const cols = this.cols, edge = this._edge, dirOffset = this._dirOffset, dirWrap = this._dirWrap;
      const invN = 1 / N, tBase = this._tBase, relBase = tBase - this.t0;
      let gamma = this.gamma, cap = this.cap, counts = this.counts;
      let A = this.A, att = this._att;
      let nextInv = this._nextInv, nextArr = this._nextArr, nextForced = this._nextForced;
      let ra = this._ra, rb = this._rb, rc = this._rc, rd = this._rd;
      let takeovers = 0, arrivals = 0, events = 0;
      let hitBudget = false, skipped = false, refused = false, arrived = false, stop = false;
      const timed = budgetMs < Infinity;
      const start = timed ? now() : 0;
      let x = 0;

      for (;;) {
        let next = nextInv < nextArr ? nextInv : nextArr;
        if (nextForced < next) next = nextForced;
        if (next === Infinity) {
          if (target !== Infinity) att = target;
          break;
        }
        if (next > target) {
          if (allowSkip && A === 0 && !skipped) {
            // Frozen lattice: nothing can happen before the next arrival, so jump to it.
            skipped = true;
            stop = true;
          } else {
            att = target;
            break;
          }
        }
        att = next;

        if (nextInv === next) {
          // A uniform pick among the active directed bonds (unbiased, Lemire's method).
          x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
          rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
          let m = (x >>> 0) * A;
          let index = Math.floor(m / TWO32);
          let low = m - index * TWO32;
          if (low < A) {
            const threshold = TWO32 % A;
            while (low < threshold) {
              x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
              rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
              m = (x >>> 0) * A;
              index = Math.floor(m / TWO32);
              low = m - index * TWO32;
            }
          }
          const code = act[index];
          const src = code >> 2, dir = code & 3;
          let tgt = src + dirOffset[dir];
          if (edge[src] & (1 << dir)) tgt += dirWrap[dir];
          const s = lat[src];
          const ts = lat[tgt];
          lat[tgt] = s;
          counts[s]++;
          changedAt[tgt] = relBase + att * invN;
          if (ts >= 0 && --counts[ts] === 0) {
            this._extinct(ts, tgt, tBase + att * invN, false, this.slotId[s]);
          }

          // Re-evaluate the 4 outgoing and 4 incoming directed bonds of the changed site.
          const base = tgt << 2;
          const srow = s * cap;
          let n0 = tgt - cols, n1 = tgt + 1, n2 = tgt + cols, n3 = tgt - 1;
          const e = edge[tgt];
          if (e !== 0) {
            if (e & 1) n0 += N;
            if (e & 2) n1 -= cols;
            if (e & 4) n2 -= N;
            if (e & 8) n3 += cols;
          }
          let ns = 0, p = 0, last = 0, inc = 0;

          ns = lat[n0];
          p = pos[base];
          if (ns === -1 || (ns >= 0 && ns !== s && gamma[srow + ns] !== 0)) {
            if (p < 0) { pos[base] = A; act[A++] = base; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[base] = -1; }
          inc = (n0 << 2) | 2;
          p = pos[inc];
          if (ns >= 0 && ns !== s && gamma[ns * cap + s] !== 0) {
            if (p < 0) { pos[inc] = A; act[A++] = inc; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[inc] = -1; }

          ns = lat[n1];
          p = pos[base + 1];
          if (ns === -1 || (ns >= 0 && ns !== s && gamma[srow + ns] !== 0)) {
            if (p < 0) { pos[base + 1] = A; act[A++] = base + 1; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[base + 1] = -1; }
          inc = (n1 << 2) | 3;
          p = pos[inc];
          if (ns >= 0 && ns !== s && gamma[ns * cap + s] !== 0) {
            if (p < 0) { pos[inc] = A; act[A++] = inc; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[inc] = -1; }

          ns = lat[n2];
          p = pos[base + 2];
          if (ns === -1 || (ns >= 0 && ns !== s && gamma[srow + ns] !== 0)) {
            if (p < 0) { pos[base + 2] = A; act[A++] = base + 2; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[base + 2] = -1; }
          inc = n2 << 2;
          p = pos[inc];
          if (ns >= 0 && ns !== s && gamma[ns * cap + s] !== 0) {
            if (p < 0) { pos[inc] = A; act[A++] = inc; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[inc] = -1; }

          ns = lat[n3];
          p = pos[base + 3];
          if (ns === -1 || (ns >= 0 && ns !== s && gamma[srow + ns] !== 0)) {
            if (p < 0) { pos[base + 3] = A; act[A++] = base + 3; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[base + 3] = -1; }
          inc = (n3 << 2) | 1;
          p = pos[inc];
          if (ns >= 0 && ns !== s && gamma[ns * cap + s] !== 0) {
            if (p < 0) { pos[inc] = A; act[A++] = inc; }
          } else if (p >= 0) { last = act[--A]; act[p] = last; pos[last] = p; pos[inc] = -1; }
          takeovers++;
        }

        if (nextArr === next || nextForced === next) {
          // The arrival trial follows the invasion of the same attempt.
          this._ra = ra; this._rb = rb; this._rc = rc; this._rd = rd;
          this.A = A; this._att = att; this.t = tBase + att * invN;
          const result = this._arrive(-1, false);
          if (nextArr === next) nextArr = this._qArr > 0 ? att + this._geom(this._qArr) : Infinity;
          if (nextForced === next) nextForced = this._forcedAfter(att);
          ra = this._ra; rb = this._rb; rc = this._rc; rd = this._rd;
          A = this.A; gamma = this.gamma; cap = this.cap; counts = this.counts;
          arrived = true;
          if (result.ok) arrivals++;
          else { refused = true; stop = true; this.lastError = result.message; }
          if (stopOnArrival) stop = true;
        }

        // The invasion clock is memoryless, so it is redrawn after every event.
        if (A > 0) {
          x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
          rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
          const hi = x >>> 6;
          x = (((ra + rb) | 0) + rd) | 0; rd = (rd + 1) | 0; ra = rb ^ (rb >>> 9);
          rb = (rc + (rc << 3)) | 0; rc = (rc << 21) | (rc >>> 11); rc = (rc + x) | 0;
          const u = (hi * 134217728 + (x >>> 5) + 1) * INV53;
          let lq;
          if (logq !== null) {
            lq = logq[A];
            if (lq === 0) lq = logq[A] = Math.log1p(-A / fourN);
          } else {
            lq = Math.log1p(-A / fourN);
          }
          nextInv = att + 1 + Math.floor(Math.log(u) / lq);
        } else {
          nextInv = Infinity;
        }

        events++;
        if (stop || events >= maxEvents) break;
        if (timed && (events & 255) === 0 && now() - start >= budgetMs) { hitBudget = true; break; }
      }

      this._ra = ra; this._rb = rb; this._rc = rc; this._rd = rd;
      this.A = A; this._att = att;
      this._nextInv = nextInv; this._nextArr = nextArr; this._nextForced = nextForced;
      this.t = tBase + att * invN;
      if (takeovers) this.latVersion++;
      this._rTake = takeovers; this._rArr = arrivals; this._rEvents = events;
      this._rBudget = hitBudget; this._rSkipped = skipped; this._rRefused = refused; this._rArrived = arrived;
    }

    /**
     * Keep changedAt (float32, stored as t − t0) precise: once t0 lags far behind t, move t0 up to t
     * and shift every recorded change by the same amount. Float32 resolves about 0.01 tu below 1e5.
     */
    _maybeRebaseGlow() {
      const shift = this.t - this.t0;
      if (!(shift > GLOW_REBASE_TU)) return;
      const ca = this.changedAt;
      for (let i = 0; i < ca.length; i++) {
        if (ca[i] > NEVER) ca[i] = Math.max(NEVER, ca[i] - shift);
      }
      this.t0 += shift;
      this.latVersion++;
    }

    /** Keep the attempt counter far below 2^53 on very long sessions. */
    _maybeRebase() {
      this._maybeRebaseGlow();
      if (this._att < REBASE_ATTEMPTS || this.t < 100) return;
      const att = this._att;
      this._tBase = this._tBase + att / this.N;
      this._att = 0;
      this._nextInv -= att;
      this._nextArr -= att;
      this._nextForced = Infinity;
      this.t = this._tBase;
    }

    advance(dtTu, budgetMs) {
      const result = { advancedTu: 0, takeovers: 0, arrivals: 0, hitBudget: false, skippedFrozen: false };
      const N = this.N;
      dtTu = Number(dtTu);
      if (N === 0 || !(dtTu > 0)) return result;
      const budget = (budgetMs === undefined || budgetMs === null || !(budgetMs >= 0)) ? Infinity : Number(budgetMs);
      const exact = dtTu * N + this._frac;
      const whole = Math.floor(exact);
      this._frac = exact - whole;
      const before = this._att;
      this._run(before + whole, budget, Infinity, false, this.params.skipFrozen);
      result.advancedTu = (this._att - before) / N;
      result.takeovers = this._rTake;
      result.arrivals = this._rArr;
      result.hitBudget = this._rBudget;
      result.skippedFrozen = this._rSkipped;
      if (this._rBudget || this._rSkipped || this._rRefused) this._frac = 0;
      if (this._rRefused) { result.refused = true; result.message = this.lastError; }
      this._maybeRebase();
      return result;
    }

    /** The next single event: one invasion, or the arrival if its clock fires first. */
    stepTakeover() {
      if (this.N === 0) return false;
      const next = Math.min(this._nextInv, this._nextArr, this._nextForced);
      if (next === Infinity) return false;
      this._frac = 0;
      this._run(Infinity, Infinity, 1, false, false);
      this._maybeRebase();
      return this._rEvents > 0;
    }

    /** Run until the next natural (or forced) arrival has happened. Optional time budget in ms. */
    toNextArrival(budgetMs) {
      if (this.N === 0) return false;
      if (this._nextArr === Infinity && this._nextForced === Infinity) return false;
      const budget = (budgetMs === undefined || budgetMs === null || !(budgetMs >= 0)) ? Infinity : Number(budgetMs);
      this._frac = 0;
      this._run(Infinity, budget, Infinity, true, false);
      this._maybeRebase();
      return this._rArrived && !this._rRefused;
    }

    /** How the last advance / stepTakeover / toNextArrival call ended. */
    get lastRun() {
      return { arrived: !!this._rArrived, refused: !!this._rRefused, hitBudget: !!this._rBudget };
    }

    // ------------------------------------------------------------ snapshots

    snapshot() {
      return {
        rows: this.rows, cols: this.cols,
        lat: this.lat.slice(), changedAt: this.changedAt.slice(),
        cap: this.cap, gamma: this.gamma.slice(),
        slotId: this.slotId.slice(), counts: this.counts.slice(), arrivedAt: this.arrivedAt.slice(),
        live: this.live.slice(), livePos: this.livePos.slice(), liveCount: this.liveCount,
        freeStack: this.freeStack.slice(), freeCount: this.freeCount, nextUnused: this.nextUnused,
        newestId: this.newestId,
        A: this.A, active: this.activeList.slice(0, this.A),
        tBase: this._tBase, att: this._att, frac: this._frac, t: this.t, t0: this.t0,
        nextInv: this._nextInv, nextArr: this._nextArr, nextForced: this._nextForced, qArr: this._qArr,
        rng: this._rngState(),
        params: Object.assign({}, this.params),
        source: this.source,
      };
    }

    restore(snap, options) {
      if (!snap || !snap.lat) return false;
      const reseed = options ? options.reseed : false;
      const rows = snap.rows, cols = snap.cols, N = rows * cols;
      if (rows !== this.rows || cols !== this.cols || this.activeList.length !== 4 * N) {
        this.rows = rows; this.cols = cols; this.N = N;
        this.nbr = buildNeighbours(rows, cols);
        this._buildEdges();
        this.activeList = new Int32Array(4 * N);
        this.posInList = new Int32Array(4 * N);
        this.usable = new Int32Array(N);
        this._logq = (4 * N + 1 <= LOGQ_TABLE_MAX) ? new Float64Array(4 * N + 1) : null;
        this._ufParent = null; this._ufSize = null; this._stamp = null; this._stack = null; this._stampId = 0;
      }
      this.lat = snap.lat.slice();
      this.changedAt = snap.changedAt.slice();
      this.cap = snap.cap;
      this.gamma = snap.gamma.slice();
      this.slotId = snap.slotId.slice();
      this.counts = snap.counts.slice();
      this.arrivedAt = snap.arrivedAt.slice();
      this.live = snap.live.slice();
      this.livePos = snap.livePos.slice();
      this.liveCount = snap.liveCount;
      this.freeStack = snap.freeStack.slice();
      this.freeCount = snap.freeCount;
      this.nextUnused = snap.nextUnused;
      this.newestId = snap.newestId;
      this._bfsDist = new Int32Array(this.cap);
      this._bfsQueue = new Int32Array(this.cap);

      // Usable sites follow from the lattice; the active list is restored in its saved order so
      // that the same random numbers pick the same bonds.
      let u = 0;
      for (let i = 0; i < N; i++) if (this.lat[i] !== -2) this.usable[u++] = i;
      this.usableCount = u;
      this.blockedCount = N - u;
      this.posInList.fill(-1);
      this.activeList.set(snap.active);
      this.A = snap.A;
      for (let i = 0; i < snap.A; i++) this.posInList[snap.active[i]] = i;

      this.params = Object.assign({}, snap.params);
      this.source = snap.source || null;
      this._tBase = snap.tBase; this._att = snap.att; this._frac = snap.frac;
      this.t = snap.t; this.t0 = snap.t0;
      this._nextInv = snap.nextInv; this._nextArr = snap.nextArr; this._nextForced = snap.nextForced;
      this._qArr = snap.qArr;
      this._setRngState(snap.rng);
      if (reseed !== false && reseed !== undefined && reseed !== null) {
        // New luck: a new random stream, and both memoryless clocks drawn again from it.
        this._seedRng(typeof reseed === 'number' ? reseed : freshSeed());
        this._redrawArrivalClock();
        this._redrawInvasionClock();
      }
      this._events.length = 0;
      this.lastError = null;
      this.latVersion++; this.gammaVersion++; this.speciesVersion++;
      return true;
    }

    // ------------------------------------------------------------ readouts

    /** S, patches, and undirected bond classes (count_patches and count_boundaries). */
    stats() {
      const N = this.N, lat = this.lat, nbr = this.nbr, gamma = this.gamma, cap = this.cap;
      if (!this._ufParent || this._ufParent.length !== N) {
        this._ufParent = new Int32Array(N);
        this._ufSize = new Int32Array(N);
      }
      const parent = this._ufParent, sizes = this._ufSize;
      for (let i = 0; i < N; i++) { parent[i] = i; sizes[i] = 1; }
      let P = 0, contact = 0, active = 0, largest = 0;
      for (let site = 0; site < N; site++) {
        const s = lat[site];
        if (s < 0) continue;
        P++;
        if (largest === 0) largest = 1;
        for (let d = 1; d <= 2; d++) {
          const nb = nbr[(site << 2) + d];
          const ns = lat[nb];
          if (ns === s) {
            let a = site, b = nb;
            while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; }
            while (parent[b] !== b) { parent[b] = parent[parent[b]]; b = parent[b]; }
            if (a !== b) {
              if (sizes[a] < sizes[b]) { const tmp = a; a = b; b = tmp; }
              parent[b] = a;
              sizes[a] += sizes[b];
              if (sizes[a] > largest) largest = sizes[a];
              P--;
            }
          } else if (ns >= 0) {
            contact++;
            if (gamma[s * cap + ns] !== 0 || gamma[ns * cap + s] !== 0) active++;
          }
        }
      }
      const S = this.liveCount;
      return {
        S: S, P: P, F: S > 0 ? P / S : 0,
        largestShare: this.usableCount > 0 ? largest / this.usableCount : 0,
        active: active, frozen: contact - active, contact: contact,
        usable: this.usableCount, largestPatch: largest,
      };
    }

    _isLive(slot) {
      return slot >= 0 && slot < this.cap && this.slotId[slot] >= 0;
    }

    /** Slot of a live species by permanent id, or -1. */
    slotOfId(id) {
      const live = this.live, slotId = this.slotId;
      for (let i = 0; i < this.liveCount; i++) if (slotId[live[i]] === id) return live[i];
      return -1;
    }

    preyOf(slot) {
      if (!this._isLive(slot)) return new Int32Array(0);
      const n = this.liveCount, live = this.live, g = this.gamma, row = slot * this.cap;
      const out = new Int32Array(n);
      let k = 0;
      for (let i = 0; i < n; i++) {
        const other = live[i];
        if (other !== slot && g[row + other] !== 0) out[k++] = other;
      }
      return out.slice(0, k);
    }

    predatorsOf(slot) {
      if (!this._isLive(slot)) return new Int32Array(0);
      const n = this.liveCount, live = this.live, g = this.gamma, cap = this.cap;
      const out = new Int32Array(n);
      let k = 0;
      for (let i = 0; i < n; i++) {
        const other = live[i];
        if (other !== slot && g[other * cap + slot] !== 0) out[k++] = other;
      }
      return out.slice(0, k);
    }

    speciesInfo(slot) {
      if (!this._isLive(slot)) return null;
      const N = this.N, lat = this.lat, nbr = this.nbr;
      if (!this._stamp || this._stamp.length !== N) {
        this._stamp = new Int32Array(N);
        this._stack = new Int32Array(N);
        this._stampId = 0;
      }
      if (this._stampId >= 2147483646) { this._stamp.fill(0); this._stampId = 0; }
      const stamp = this._stamp, stack = this._stack, mark = ++this._stampId;
      let patches = 0, sites = 0;
      for (let start = 0; start < N; start++) {
        if (lat[start] !== slot || stamp[start] === mark) continue;
        patches++;
        let top = 0;
        stack[top++] = start;
        stamp[start] = mark;
        while (top > 0) {
          const site = stack[--top];
          sites++;
          const base = site << 2;
          for (let d = 0; d < 4; d++) {
            const nb = nbr[base + d];
            if (lat[nb] === slot && stamp[nb] !== mark) { stamp[nb] = mark; stack[top++] = nb; }
          }
        }
      }
      const n = this.liveCount, live = this.live, g = this.gamma, cap = this.cap;
      let prey = 0, predators = 0;
      for (let i = 0; i < n; i++) {
        const other = live[i];
        if (other === slot) continue;
        if (g[slot * cap + other] !== 0) prey++;
        if (g[other * cap + slot] !== 0) predators++;
      }
      const at = this.arrivedAt[slot];
      return {
        slot: slot, id: this.slotId[slot], arrivedAt: Number.isFinite(at) ? at : null,
        sites: sites, patches: patches, preyCount: prey, predatorCount: predators,
      };
    }

    // ------------------------------------------------------------ JSON state ("lattice-explorer/1")

    exportState() {
      const S = this.liveCount, N = this.N, cap = this.cap;
      if (S > 32766) throw new Error('Too many species to save: the file format holds at most 32,766.');
      const order = Array.from(this.live.subarray(0, S)).sort(function (a, b) { return a - b; });
      const index = new Int32Array(cap).fill(-1);
      for (let i = 0; i < S; i++) index[order[i]] = i;

      const latBytes = new Uint8Array(2 * N);
      const view = new DataView(latBytes.buffer);
      for (let i = 0; i < N; i++) {
        const s = this.lat[i];
        view.setInt16(2 * i, s >= 0 ? index[s] : (s === -2 ? -1 : -2), true);
      }
      const rowBytes = (S + 7) >> 3;
      const bits = new Uint8Array(S * rowBytes);
      for (let i = 0; i < S; i++) {
        const row = order[i] * cap;
        for (let j = 0; j < S; j++) {
          if (this.gamma[row + order[j]] !== 0) bits[i * rowBytes + (j >> 3)] |= 0x80 >> (j & 7);
        }
      }
      const prm = this.params;
      const hasGeometry = prm.percolation !== false;
      const species = new Array(S), arrived = new Array(S);
      for (let i = 0; i < S; i++) {
        species[i] = this.slotId[order[i]];
        const at = this.arrivedAt[order[i]];
        arrived[i] = Number.isFinite(at) ? at : null;
      }
      const state = {
        format: FORMAT,
        rows: this.rows, cols: this.cols, t: this.t,
        gamma: prm.gamma, alpha: prm.alpha,
        p: hasGeometry ? prm.p : null,
        effective_p: hasGeometry ? (N ? this.blockedCount / N : 0) : null,
        largest_cluster_only: hasGeometry ? !!prm.largestClusterOnly : null,
        max_forbidden_cycle_length: prm.cycleK >= 2 ? prm.cycleK : 0,
        max_cycle_rejection_attempts: prm.redrawLimit,
        species: species,
        newest_species: this.newestId,
        lattice: b64encode(latBytes),
        gamma_bits: b64encode(bits),
        app: {
          t0: this.t0,
          rng: this._rngState(),
          seed: prm.seed === undefined ? null : prm.seed,
          arrived_at: arrived,
          params: {
            naturalArrivals: prm.naturalArrivals, populateFirst100: prm.populateFirst100,
            skipFrozen: prm.skipFrozen, D: prm.D,
          },
        },
      };
      if (this.source) state.source = this.source;
      return state;
    }

    importState(obj) {
      try {
        if (typeof obj === 'string') obj = JSON.parse(obj);
        if (!obj || obj.format !== FORMAT) throw new Error('Not a ' + FORMAT + ' state file.');
        const rows = toInt(obj.rows, 0), cols = toInt(obj.cols, 0);
        if (rows < 1 || cols < 1) throw new Error('State file has no valid lattice size.');
        const N = rows * cols;
        if (N > 16777216) throw new Error('Lattice too large: at most 16,777,216 sites.');
        if (!Array.isArray(obj.species)) throw new Error('State file has no species list.');
        const S = obj.species.length;
        if (S > 32767) throw new Error('State file has too many species.');
        const ids = new Array(S);
        const idSet = new Set();
        let maxId = 0;
        for (let i = 0; i < S; i++) {
          ids[i] = toInt(obj.species[i], -1);
          if (ids[i] < 0) throw new Error('State file has an invalid species id.');
          if (idSet.has(ids[i])) throw new Error('State file lists species ' + ids[i] + ' twice.');
          idSet.add(ids[i]);
          if (ids[i] > maxId) maxId = ids[i];
        }

        const latBytes = b64decode(obj.lattice || '');
        if (latBytes.length !== 2 * N) {
          throw new Error('Lattice data has ' + latBytes.length + ' bytes; expected ' + (2 * N) + '.');
        }
        const view = new DataView(latBytes.buffer, latBytes.byteOffset, latBytes.byteLength);
        const lat = new Int32Array(N);
        const seen = new Int32Array(S);
        for (let i = 0; i < N; i++) {
          const v = view.getInt16(2 * i, true);
          if (v >= 0) {
            if (v >= S) throw new Error('Lattice refers to a species that is not in the list.');
            lat[i] = v;
            seen[v]++;
          } else if (v === -1) {
            lat[i] = -2; // blocked
          } else if (v === -2) {
            lat[i] = -1; // empty usable
          } else {
            throw new Error('Lattice data has an invalid value.');
          }
        }
        for (let i = 0; i < S; i++) {
          if (seen[i] === 0) throw new Error('Species ' + ids[i] + ' is listed but holds no site.');
        }

        const rowBytes = (S + 7) >> 3;
        const bits = b64decode(obj.gamma_bits || '');
        if (bits.length !== S * rowBytes) {
          throw new Error('Link data has ' + bits.length + ' bytes; expected ' + (S * rowBytes) + '.');
        }
        const G = new Uint8Array(S * S);
        for (let i = 0; i < S; i++) {
          for (let j = 0; j < S; j++) {
            if (i !== j && (bits[i * rowBytes + (j >> 3)] & (0x80 >> (j & 7)))) G[i * S + j] = 1;
          }
        }

        const app = (obj.app && typeof obj.app === 'object') ? obj.app : {};
        const appParams = (app.params && typeof app.params === 'object') ? app.params : {};
        const cur = this.params;
        const prm = {
          rows: rows, cols: cols,
          // p stays numeric for the UI; `percolation` remembers whether the file had geometry data.
          p: (obj.p === null || obj.p === undefined || !Number.isFinite(Number(obj.p))) ? 0 : Number(obj.p),
          percolation: !(obj.p === null || obj.p === undefined),
          largestClusterOnly: !!obj.largest_cluster_only,
          D: toInt(appParams.D, S) >= 1 ? toInt(appParams.D, S) : S,
          seed: (app.seed === null || app.seed === undefined) ? null : Number(app.seed),
          gamma: Number.isFinite(Number(obj.gamma)) && obj.gamma !== null ? Number(obj.gamma) : cur.gamma,
          alpha: Number.isFinite(Number(obj.alpha)) && obj.alpha !== null ? Number(obj.alpha) : cur.alpha,
          cycleK: toInt(obj.max_forbidden_cycle_length, 0),
          redrawLimit: toInt(obj.max_cycle_rejection_attempts, DEFAULTS.redrawLimit),
          naturalArrivals: appParams.naturalArrivals === undefined ? cur.naturalArrivals : appParams.naturalArrivals,
          populateFirst100: appParams.populateFirst100 === undefined ? cur.populateFirst100 : appParams.populateFirst100,
          skipFrozen: appParams.skipFrozen === undefined ? cur.skipFrozen : appParams.skipFrozen,
        };
        this._normaliseRunParams(prm);
        checkArrivalRate(prm.alpha, prm.gamma, N);

        let t = Number(obj.t);
        if (!Number.isFinite(t)) t = 0;
        let newest = toInt(obj.newest_species, maxId);
        if (newest < maxId) newest = maxId;
        const arrived = Array.isArray(app.arrived_at) && app.arrived_at.length === S ? app.arrived_at : null;

        let rng = null;
        if (Array.isArray(app.rng) && app.rng.length === 4) {
          rng = app.rng.map(Number);
          for (let i = 0; i < 4; i++) if (!Number.isFinite(rng[i])) rng = null;
        }

        // Everything parsed: commit.
        if (rng) this._setRngState(rng);
        else this._seedRng(prm.seed === null ? freshSeed() : prm.seed);
        this.source = obj.source === undefined ? null : obj.source;
        this._install(rows, cols, lat, ids, G, arrived, t, newest, prm);
      } catch (error) {
        this.lastError = error.message;
        throw error;
      }
    }
  }

  LatticeSim.DEFAULTS = Object.freeze(Object.assign({}, DEFAULTS));
  LatticeSim.FORMAT = FORMAT;
  LatticeSim.NEVER = NEVER;
  LatticeSim.base64Encode = b64encode;
  LatticeSim.base64Decode = b64decode;
  LatticeSim.hasForbiddenCycle = hasForbiddenCycle;
  LatticeSim.largestClusterMask = largestClusterMask;

  root.LatticeSim = LatticeSim;
  if (typeof module !== 'undefined' && module.exports) module.exports = LatticeSim;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof window !== 'undefined' ? window : this));

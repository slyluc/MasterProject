/* Lattice explorer: rail, controls, keys, readouts, sparklines, Placed list and the main loop.
   Classic script; depends on the globals LatticeSim, LichenPalette and LatticeRenderer. */
(function () {
  'use strict';

  const doc = document;
  const $ = (id) => doc.getElementById(id);
  const MINUS = '−';
  const nfInt = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
  const nf1 = new Intl.NumberFormat('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });

  // ---------------------------------------------------------------- formatting

  const fmtInt = (n) => nfInt.format(Math.round(n));
  const fmtT = (t) => (Math.abs(t) < 1000 ? nf1.format(t) : fmtInt(Math.floor(t)));
  const fmtDur = (d) => (d < 10 ? nf1.format(d) : fmtInt(d));
  const fmtSigned = (n) => (n === 0 ? '0' : (n > 0 ? '+' : MINUS) + fmtInt(Math.abs(n)));
  const fmtPct = (x) => {
    const v = 100 * (x || 0);
    return (v > 0 && v < 10 ? nf1.format(v) : fmtInt(v)) + '%';
  };
  const plural = (n, one, many) => fmtInt(n) + ' ' + (n === 1 ? one : many);
  const fmtSig = (v, sig) => {
    if (v === 0) return '0';
    const s = Number(v.toPrecision(sig));
    return s >= 1000 ? fmtInt(s) : String(s);
  };
  const fmtSpeed = (v) => (v < 10 ? String(Number(v.toPrecision(2))) : fmtInt(v));
  const fmtF = (f) => (f || 0).toFixed(2);
  const roundSig = (v, sig) => (v === 0 ? 0 : Number(v.toPrecision(sig)));
  const parseNum = (s) => {
    const clean = String(s).replace(/[,\s_]/g, '').replace(/−/g, '-').replace(/[^0-9eE.+-]/g, '');
    return clean === '' ? NaN : Number(clean);
  };

  function capture(el, id) { try { el.setPointerCapture(id); } catch (e) { /* synthetic or stale pointer */ } }
  function release(el, id) { try { if (el.hasPointerCapture(id)) el.releasePointerCapture(id); } catch (e) { /* ignore */ } }

  // Browser storage holds only per-viewer view preferences; every access is guarded.
  const store = {
    get(key, fallback) {
      try {
        const v = localStorage.getItem('lattice-explorer.' + key);
        return v == null ? fallback : JSON.parse(v);
      } catch (e) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem('lattice-explorer.' + key, JSON.stringify(value)); } catch (e) { /* ignore */ }
    },
  };

  // ---------------------------------------------------------------- parameters

  const DEFAULTS = {
    rows: 200, cols: 200, p: 0.3, largestClusterOnly: true, D: 1, seed: 7,
    gamma: 0.03, alpha: 0.0125, cycleK: 6, redrawLimit: 1000000,
    naturalArrivals: true, populateFirst100: false, skipFrozen: true,
  };

  const PRESETS = {
    paper: { name: 'Paper Fig. 3', p: 0, largestClusterOnly: false, gamma: 0.07, alpha: 0.0125, cycleK: 0 },
    capture: { name: 'Capture setting', p: 0.3, largestClusterOnly: true, gamma: 0.03, alpha: 0.0125, cycleK: 6 },
  };

  const HABITAT_KEYS = ['rows', 'cols', 'p', 'largestClusterOnly', 'D', 'seed'];

  const P = Object.assign({}, DEFAULTS); // current field values
  let rejectK = 6;                         // K kept while cycles are allowed
  let applied = {};                        // habitat used by the current lattice

  const SPEED_MIN = 0.5;
  const SPEED_MAX = 5000;
  const SPEED_STEPS = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
  const RING = 20;
  const PLACED_MAX = 8;
  const SPARK_SAMPLES = 300; // about 60 s of readout ticks

  // ---------------------------------------------------------------- state

  const ui = {
    running: false,
    speed: 120,
    tool: 'spawn',
    altHeld: false,
    view: Object.assign({ colour: 'age', glow: true, tau: 30, rims: true, liveBonds: false, theme: 'auto' }, store.get('view', {})),
    pinned: null,          // {slot, id}
    pointerIn: false,
    px: 0, py: 0,
    hoverSite: -1,
    hoverSlot: -1,
    markers: [],           // sites placed while paused, shown as rings until Play
    snaps: [],             // ring of {snap, t, stats, placed, markers}
    atSnap: -1,            // index of the snapshot equal to the current state, or -1
    since: null,           // {t, stats} at the last Play
    placed: [],            // newest first: {id, slot, residentId, site, t, extinctT, sites, patches}
    samples: [],           // {t, S, F}
    ticks: [],             // {t, manual}
    lastStats: null,
    wasFrozen: false,
  };

  let sim = null;
  let renderer = null;
  let palette = null;
  let paletteVersion = 0;
  let paletteKey = '';
  let overlay = null;
  let overlayKey = '';
  let forceReadout = true;
  let drawFailed = false;

  const reducedMotionMq = window.matchMedia('(prefers-reduced-motion: reduce)');
  const darkMq = window.matchMedia('(prefers-color-scheme: dark)');

  // ---------------------------------------------------------------- status line

  const statusEl = $('status');
  let statusTimer = 0;

  function say(msg, opts) {
    const alert = !!(opts && opts.alert);
    clearTimeout(statusTimer);
    statusEl.textContent = msg;
    statusEl.title = msg;
    if (alert) {
      statusEl.dataset.tone = 'alert';
      statusEl.removeAttribute('data-nudge');
      void statusEl.offsetWidth;
      statusEl.setAttribute('data-nudge', '');
    } else {
      delete statusEl.dataset.tone;
      statusEl.removeAttribute('data-nudge');
    }
    if (!(opts && opts.sticky)) {
      statusTimer = setTimeout(() => {
        statusEl.textContent = '';
        statusEl.title = '';
        delete statusEl.dataset.tone;
      }, alert ? 10000 : 6000);
    }
  }

  // ---------------------------------------------------------------- scrub field

  /* A compact number you drag horizontally to change (Shift fine, Ctrl coarse), click to type
     (Enter commits, Esc reverts) and step with the arrow keys. */
  class ScrubField {
    constructor(el, o) {
      this.el = el;
      this.o = Object.assign({ step: 1, decimals: 0, pxPerStep: 5, log: false, sig: 3 }, o);
      this.value = this.normalise(o.value);
      this.editing = null;
      el.classList.add('scrub');
      if (o.narrow) el.classList.add('narrow');
      el.tabIndex = 0;
      el.setAttribute('role', 'spinbutton');
      el.setAttribute('aria-label', o.label);
      el.setAttribute('aria-valuemin', String(o.min));
      el.setAttribute('aria-valuemax', String(o.max));
      el.title = o.label + ': drag sideways to change (Shift fine, Ctrl coarse), click to type';
      el.addEventListener('pointerdown', (e) => this.onDown(e));
      el.addEventListener('pointermove', (e) => this.onMove(e));
      el.addEventListener('pointerup', (e) => this.onUp(e));
      el.addEventListener('pointercancel', () => this.endDrag());
      el.addEventListener('keydown', (e) => this.onKey(e));
      this.render();
    }

    normalise(v) {
      const o = this.o;
      if (!Number.isFinite(v)) v = o.min;
      v = Math.min(o.max, Math.max(o.min, v));
      if (o.log) v = roundSig(v, o.sig);
      if (o.integer) v = Math.round(v);
      else if (!o.log) v = Number(v.toFixed(o.decimals));
      return Math.min(o.max, Math.max(o.min, v));
    }

    text(v) {
      const o = this.o;
      if (o.format) return o.format(v);
      if (o.integer) return fmtInt(v);
      if (o.log) return fmtSig(v, o.sig);
      return v.toFixed(o.decimals);
    }

    render() {
      const t = this.text(this.value);
      this.el.textContent = t;
      this.el.setAttribute('aria-valuenow', String(this.value));
      this.el.setAttribute('aria-valuetext', t);
    }

    set(v, silent) {
      const nv = this.normalise(v);
      const changed = nv !== this.value;
      this.value = nv;
      this.render();
      if (changed && !silent && this.o.onChange) this.o.onChange(nv);
    }

    offset(v, steps) {
      const o = this.o;
      if (o.log) return v * Math.pow(10, steps * o.logStep);
      return v + steps * o.step;
    }

    stepBy(n, e) {
      const mod = e && e.shiftKey ? 0.1 : e && (e.ctrlKey || e.metaKey) ? 10 : 1;
      let steps = n * mod;
      if (this.o.integer && !this.o.log && Math.abs(steps) < 1) steps = Math.sign(steps);
      let next = this.normalise(this.offset(this.value, steps));
      if (next === this.value && this.o.integer) next = this.normalise(this.value + Math.sign(n));
      this.set(next);
    }

    onDown(e) {
      if (e.button !== 0 || this.editing) return;
      e.preventDefault();
      this.el.focus({ preventScroll: true });
      capture(this.el, e.pointerId);
      this.drag = { x0: e.clientX, last: e.clientX, acc: 0, start: this.value, moved: false };
    }

    onMove(e) {
      const d = this.drag;
      if (!d) return;
      if (!d.moved && Math.abs(e.clientX - d.x0) < 3) return;
      if (!d.moved) { d.moved = true; d.last = e.clientX; this.el.setAttribute('data-dragging', ''); }
      const mod = e.shiftKey ? 0.1 : (e.ctrlKey || e.metaKey) ? 10 : 1;
      d.acc += (e.clientX - d.last) * mod;
      d.last = e.clientX;
      const steps = d.acc / this.o.pxPerStep;
      this.set(this.offset(d.start, this.o.integer && !this.o.log ? Math.trunc(steps) : steps));
    }

    onUp(e) {
      const d = this.drag;
      if (!d) return;
      const click = !d.moved;
      this.endDrag();
      release(this.el, e.pointerId);
      if (click) this.beginEdit();
    }

    endDrag() {
      this.drag = null;
      this.el.removeAttribute('data-dragging');
    }

    onKey(e) {
      if (this.editing) return;
      const k = e.key;
      let handled = true;
      if (k === 'ArrowUp' || k === 'ArrowRight') this.stepBy(1, e);
      else if (k === 'ArrowDown' || k === 'ArrowLeft') this.stepBy(-1, e);
      else if (k === 'PageUp') this.stepBy(10, null);
      else if (k === 'PageDown') this.stepBy(-10, null);
      else if (k === 'Home') this.set(this.o.min);
      else if (k === 'End') this.set(this.o.max);
      else if (k === 'Enter' || k === 'F2') this.beginEdit();
      else if (/^[0-9.]$/.test(k) && !e.ctrlKey && !e.altKey && !e.metaKey) this.beginEdit(k);
      else handled = false;
      if (handled) { e.preventDefault(); e.stopPropagation(); }
    }

    beginEdit(initial) {
      if (this.editing) return;
      const input = doc.createElement('input');
      input.type = 'text';
      input.inputMode = 'decimal';
      input.className = 'scrub-input' + (this.o.narrow ? ' narrow' : '');
      input.setAttribute('aria-label', this.o.label);
      input.value = initial != null ? initial : String(this.value);
      this.editing = input;
      this.el.hidden = true;
      this.el.after(input);
      input.focus();
      if (initial == null) input.select();
      let done = false;
      const finish = (commit, refocus) => {
        if (done) return;
        done = true;
        if (commit) {
          const v = parseNum(input.value);
          if (Number.isFinite(v)) this.set(v);
          else say(this.o.label + ' needs a number. Kept ' + this.text(this.value) + '.');
        }
        input.remove();
        this.editing = null;
        this.el.hidden = false;
        if (refocus) this.el.focus({ preventScroll: true });
      };
      input.addEventListener('keydown', (e) => {
        e.stopPropagation();
        if (e.key === 'Enter') { e.preventDefault(); finish(true, true); }
        else if (e.key === 'Escape') { e.preventDefault(); finish(false, true); }
      });
      input.addEventListener('blur', () => finish(true, false));
    }
  }

  // ---------------------------------------------------------------- fields

  const F = {};

  function makeFields() {
    F.rows = new ScrubField($('fRows'), { label: 'Rows', value: P.rows, min: 8, max: 512, integer: true, pxPerStep: 5, narrow: true, onChange: (v) => setHabitat('rows', v) });
    F.cols = new ScrubField($('fCols'), { label: 'Columns', value: P.cols, min: 8, max: 512, integer: true, pxPerStep: 5, narrow: true, onChange: (v) => setHabitat('cols', v) });
    F.p = new ScrubField($('fP'), { label: 'Rock fraction p', value: P.p, min: 0, max: 0.95, step: 0.01, decimals: 2, pxPerStep: 4, onChange: (v) => setHabitat('p', v) });
    F.D = new ScrubField($('fD'), { label: 'Initial species D', value: P.D, min: 1, max: 5000, integer: true, pxPerStep: 5, onChange: (v) => setHabitat('D', v) });
    F.seed = new ScrubField($('fSeed'), { label: 'Seed', value: P.seed, min: 0, max: 2147483647, integer: true, pxPerStep: 6, onChange: (v) => setHabitat('seed', v) });
    F.gamma = new ScrubField($('fGamma'), { label: 'Link chance γ', value: P.gamma, min: 0.001, max: 1, step: 0.001, decimals: 3, pxPerStep: 3, onChange: (v) => setLive({ gamma: v }) });
    F.K = new ScrubField($('fK'), { label: 'Longest rejected cycle K', value: rejectK, min: 2, max: 30, integer: true, pxPerStep: 12, narrow: true, onChange: (v) => { rejectK = v; setLive({ cycleK: v }); } });
    F.redraw = new ScrubField($('fRedraw'), { label: 'Redraw limit', value: P.redrawLimit, min: 1, max: 100000000, integer: true, log: true, logStep: 0.1, sig: 2, pxPerStep: 6, onChange: (v) => setLive({ redrawLimit: v }) });
    F.alpha = new ScrubField($('fAlpha'), { label: 'Arrival rate α', value: P.alpha, min: 0.0001, max: 1, log: true, logStep: 0.025, sig: 3, pxPerStep: 4, onChange: (v) => setLive({ alpha: v }) });
    F.tau = new ScrubField($('fTau'), { label: 'Glow time τ', value: ui.view.tau, min: 1, max: 5000, log: true, logStep: 0.025, sig: 2, pxPerStep: 4, format: (v) => (v < 10 ? nf1.format(v) : fmtInt(v)) + ' tu', onChange: (v) => setView('tau', v) });

    $('fLargest').checked = P.largestClusterOnly;
    $('fLargest').addEventListener('change', (e) => setHabitat('largestClusterOnly', e.target.checked));
    $('fNatural').checked = P.naturalArrivals;
    $('fNatural').addEventListener('change', (e) => setLive({ naturalArrivals: e.target.checked }));
    $('fFirst100').checked = P.populateFirst100;
    $('fFirst100').addEventListener('change', (e) => setLive({ populateFirst100: e.target.checked }));
    $('skipFrozen').checked = P.skipFrozen;
    $('skipFrozen').addEventListener('change', (e) => setLive({ skipFrozen: e.target.checked }));

    $('cyclesAll').addEventListener('click', () => setLive({ cycleK: 0 }));
    $('cyclesReject').addEventListener('click', () => setLive({ cycleK: rejectK }));

    $('presetPaper').addEventListener('click', () => applyPreset('paper'));
    $('presetCapture').addEventListener('click', () => applyPreset('capture'));
    $('btnNew').addEventListener('click', () => newLattice());

    // View
    const seg = (ids, key, values) => ids.forEach((id, i) => $(id).addEventListener('click', () => setView(key, values[i])));
    seg(['colourAge', 'colourId'], 'colour', ['age', 'id']);
    seg(['themeAuto', 'themeLight', 'themeDark'], 'theme', ['auto', 'light', 'dark']);
    const chk = (id, key) => { $(id).checked = !!ui.view[key]; $(id).addEventListener('change', (e) => setView(key, e.target.checked)); };
    chk('fGlow', 'glow');
    chk('fRims', 'rims');
    chk('fLive', 'liveBonds');

    // State
    $('btnLoad').addEventListener('click', () => $('fileInput').click());
    $('fileInput').addEventListener('change', (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) loadFile(f);
      e.target.value = '';
    });
    $('btnSave').addEventListener('click', saveState);

    // Remember which rail sections are open (a per-viewer convenience).
    const open = store.get('open', null);
    doc.querySelectorAll('details.sec').forEach((d) => {
      if (open && d.id in open) d.open = !!open[d.id];
      d.addEventListener('toggle', () => {
        const o = store.get('open', {}) || {};
        o[d.id] = d.open;
        store.set('open', o);
      });
    });
  }

  function setHabitat(key, v) {
    P[key] = v;
    syncParamUi();
  }

  function setLive(partial) {
    Object.assign(P, partial);
    if (sim) {
      try { sim.setParams(partial); } catch (e) { say('Could not apply that setting: ' + e.message, { alert: true }); }
    }
    syncParamUi();
  }

  function applyPreset(key) {
    const pr = PRESETS[key];
    P.p = pr.p;
    P.largestClusterOnly = pr.largestClusterOnly;
    F.p.set(pr.p, true);
    $('fLargest').checked = pr.largestClusterOnly;
    if (pr.cycleK > 0) { rejectK = pr.cycleK; F.K.set(rejectK, true); }
    F.gamma.set(pr.gamma, true);
    F.alpha.set(pr.alpha, true);
    setLive({ gamma: pr.gamma, alpha: pr.alpha, cycleK: pr.cycleK });
    const pending = pendingKeys().length > 0;
    say(pr.name + ' set. Links and arrivals apply now' + (pending ? '; the habitat applies on New lattice.' : '.'));
  }

  function pendingKeys() {
    return HABITAT_KEYS.filter((k) => applied[k] !== undefined && applied[k] !== P[k]);
  }

  function syncParamUi() {
    // Pending habitat edits.
    const pend = new Set(pendingKeys());
    const mark = (field, on) => {
      const row = doc.querySelector('[data-field="' + field + '"]');
      if (row) row.classList.toggle('pending', on);
    };
    mark('size', pend.has('rows') || pend.has('cols'));
    mark('p', pend.has('p'));
    mark('largest', pend.has('largestClusterOnly'));
    mark('D', pend.has('D'));
    mark('seed', pend.has('seed'));
    const n = pend.size;
    $('pendingHint').textContent = n ? 'Pending until New lattice' : '';
    $('btnNew').classList.toggle('btn-primary', n > 0);

    // Cycles.
    const reject = P.cycleK > 0;
    $('cyclesAll').setAttribute('aria-pressed', String(!reject));
    $('cyclesReject').setAttribute('aria-pressed', String(reject));
    $('rowK').hidden = !reject;

    // Arrival hint: the arrival rate is alpha * gamma per time unit.
    const rate = P.alpha * P.gamma;
    $('alphaHint').textContent = !P.naturalArrivals
      ? 'Natural arrivals are off; click a site to add newcomers.'
      : rate > 0 ? 'About one every ' + fmtInt(1 / rate) + ' tu' : 'No natural arrivals at this rate';

    // Presets light up when the current settings match.
    for (const [key, id] of [['paper', 'presetPaper'], ['capture', 'presetCapture']]) {
      const pr = PRESETS[key];
      const match = Math.abs(P.p - pr.p) < 1e-9 && (pr.p === 0 || P.largestClusterOnly === pr.largestClusterOnly) &&
        Math.abs(P.gamma - pr.gamma) < 1e-9 && Math.abs(P.alpha - pr.alpha) < 1e-12 && P.cycleK === pr.cycleK;
      $(id).setAttribute('aria-pressed', String(match));
    }

    // Notes shown on collapsed sections.
    $('habitatNote').textContent = P.rows + ' × ' + P.cols + ', p ' + P.p.toFixed(2);
    $('habitatNote').toggleAttribute('data-closed-only', n === 0);
    if (n) $('habitatNote').textContent = n === 1 ? '1 pending' : n + ' pending';
    $('linksNote').textContent = 'γ ' + P.gamma.toFixed(3) + ', ' + (reject ? 'reject 2 to ' + P.cycleK : 'all cycles');
    $('linksNote').setAttribute('data-closed-only', '');
    $('arrivalsNote').textContent = P.naturalArrivals ? 'α ' + fmtSig(P.alpha, 3) : 'off';
    $('arrivalsNote').setAttribute('data-closed-only', '');
  }

  function setView(key, v) {
    ui.view[key] = v;
    store.set('view', ui.view);
    syncViewUi();
  }

  function resolvedTheme() {
    if (ui.view.theme === 'light' || ui.view.theme === 'dark') return ui.view.theme;
    return darkMq.matches ? 'dark' : 'light';
  }

  function syncViewUi() {
    const v = ui.view;
    $('colourAge').setAttribute('aria-pressed', String(v.colour === 'age'));
    $('colourId').setAttribute('aria-pressed', String(v.colour === 'id'));
    $('themeAuto').setAttribute('aria-pressed', String(v.theme === 'auto'));
    $('themeLight').setAttribute('aria-pressed', String(v.theme === 'light'));
    $('themeDark').setAttribute('aria-pressed', String(v.theme === 'dark'));
    $('rowTau').hidden = !v.glow;
    if (v.theme === 'auto') doc.documentElement.removeAttribute('data-theme');
    else doc.documentElement.setAttribute('data-theme', v.theme);
    const bits = [v.colour === 'age' ? 'age' : 'id'];
    if (v.glow) bits.push('glow');
    if (v.rims) bits.push('rims');
    if (v.liveBonds) bits.push('live bonds');
    $('viewNote').textContent = bits.join(', ');
    $('viewNote').setAttribute('data-closed-only', '');
    colours = null;
    drawSparks();
  }

  function syncFieldsFromSim() {
    const sp = (sim && sim.params) || {};
    const take = (k) => (sp[k] !== undefined && sp[k] !== null ? sp[k] : P[k]);
    P.rows = sim.rows || take('rows');
    P.cols = sim.cols || take('cols');
    for (const k of ['p', 'largestClusterOnly', 'D', 'seed', 'gamma', 'alpha', 'cycleK', 'redrawLimit', 'naturalArrivals', 'populateFirst100', 'skipFrozen']) {
      P[k] = take(k);
    }
    P.cycleK = Number(P.cycleK) || 0;
    if (P.cycleK > 0) rejectK = P.cycleK;
    F.rows.set(P.rows, true); F.cols.set(P.cols, true);
    F.p.set(P.p, true); F.D.set(P.D, true); F.seed.set(P.seed, true);
    F.gamma.set(P.gamma, true); F.alpha.set(P.alpha, true);
    F.K.set(rejectK, true); F.redraw.set(P.redrawLimit, true);
    // Keep the field values exactly as the fields show them.
    P.p = F.p.value; P.gamma = F.gamma.value; P.alpha = F.alpha.value; P.redrawLimit = F.redraw.value;
    P.D = F.D.value; P.seed = F.seed.value; P.rows = F.rows.value; P.cols = F.cols.value;
    $('fLargest').checked = !!P.largestClusterOnly;
    $('fNatural').checked = !!P.naturalArrivals;
    $('fFirst100').checked = !!P.populateFirst100;
    $('skipFrozen').checked = !!P.skipFrozen;
  }

  // ---------------------------------------------------------------- speed

  const speedEl = $('speed');
  const speedOut = $('speedValue');
  const LMIN = Math.log10(SPEED_MIN);
  const LMAX = Math.log10(SPEED_MAX);
  const posToSpeed = (pos) => Math.pow(10, LMIN + (pos / 1000) * (LMAX - LMIN));
  const speedToPos = (v) => Math.round(((Math.log10(v) - LMIN) / (LMAX - LMIN)) * 1000);

  function setSpeed(v, fromSlider) {
    v = Math.min(SPEED_MAX, Math.max(SPEED_MIN, roundSig(v, 2)));
    ui.speed = v;
    if (!fromSlider) speedEl.value = String(speedToPos(v));
    speedEl.style.setProperty('--fill', (speedEl.value / 10) + '%');
    speedEl.setAttribute('aria-valuetext', fmtSpeed(v) + ' time units per second');
    rate.reset();
    updateSpeedReadout();
  }

  function nudgeSpeed(dir) {
    const v = ui.speed;
    let next = v;
    if (dir > 0) next = SPEED_STEPS.find((s) => s > v * 1.0001) || SPEED_MAX;
    else next = SPEED_STEPS.slice().reverse().find((s) => s < v * 0.9999) || SPEED_MIN;
    setSpeed(next, false);
  }

  // Achieved rate over the last second of running.
  const rate = {
    buf: [],
    reset() { this.buf = []; },
    push(dt, tu, takeovers, hit) {
      this.buf.push({ dt, tu, takeovers, hit });
      let total = 0;
      for (let i = this.buf.length - 1; i >= 0; i--) {
        total += this.buf[i].dt;
        if (total > 1) { this.buf.splice(0, i); break; }
      }
    },
    summary() {
      let dt = 0, tu = 0, tk = 0, hit = false;
      for (const b of this.buf) { dt += b.dt; tu += b.tu; tk += b.takeovers; hit = hit || b.hit; }
      return { dt, tuPerS: dt > 0 ? tu / dt : 0, takeoversPerS: dt > 0 ? tk / dt : 0, hit };
    },
  };

  function updateSpeedReadout() {
    const s = rate.summary();
    const short = ui.running && s.hit && s.dt > 0.4 && s.tuPerS < 0.95 * ui.speed;
    if (short) {
      speedOut.textContent = fmtSpeed(Math.max(0, s.tuPerS)) + ' of ' + fmtSpeed(ui.speed) + ' tu/s';
      speedOut.setAttribute('data-short', '');
      speedOut.title = 'The browser reaches ' + fmtSpeed(s.tuPerS) + ' of the requested ' + fmtSpeed(ui.speed) + ' time units per second';
    } else {
      speedOut.textContent = fmtSpeed(ui.speed) + ' tu/s';
      speedOut.removeAttribute('data-short');
      speedOut.title = '';
    }
  }

  // ---------------------------------------------------------------- run control

  function guardSim() {
    if (sim) return true;
    say('The simulation is not loaded, so this does nothing. Keep sim.js next to lattice_explorer.html.', { alert: true });
    return false;
  }

  function markTouched() { ui.atSnap = -1; }

  function play() {
    if (ui.running || !guardSim()) return;
    try {
      if (ui.atSnap >= 0) {
        ui.snaps.length = ui.atSnap + 1; // drop rewind points from the abandoned future
      } else {
        ui.snaps.push({
          snap: sim.snapshot(),
          t: sim.t,
          stats: sim.stats(),
          placed: ui.placed.map((p) => Object.assign({}, p)),
          markers: ui.markers.slice(),
        });
        if (ui.snaps.length > RING) ui.snaps.shift();
        ui.atSnap = ui.snaps.length - 1;
      }
    } catch (e) {
      say('Could not save a rewind point: ' + e.message + '. Playing anyway.', { alert: true });
    }
    const top = ui.snaps[ui.atSnap >= 0 ? ui.atSnap : ui.snaps.length - 1];
    if (top) ui.since = { t: top.t, stats: top.stats };
    ui.markers = [];
    ui.running = true;
    ui.wasFrozen = false;
    rate.reset();
    forceReadout = true;
    syncTransport();
  }

  function pause() {
    if (!ui.running) return;
    ui.running = false;
    rate.reset();
    forceReadout = true;
    syncTransport();
  }

  function togglePlay() { if (ui.running) pause(); else play(); }

  function afterManualAdvance() {
    ui.markers = [];
    markTouched();
    forceReadout = true;
  }

  function stepTu() {
    if (!guardSim()) return;
    pause();
    try {
      const r = sim.advance(1, 1000);
      if (r && r.refused) say(r.message || 'The arrival was refused.', { alert: true, sticky: true });
      else if (r && r.advancedTu === 0 && r.takeovers === 0 && r.arrivals === 0) say('Nothing moved in one time unit.');
    } catch (e) { say(e.message, { alert: true }); }
    afterManualAdvance();
  }

  function stepTakeover() {
    if (!guardSim()) return;
    pause();
    let ok = false;
    try { ok = sim.stepTakeover(); } catch (e) { say(e.message, { alert: true }); return; }
    if (!ok) {
      say(P.naturalArrivals
        ? 'Nothing can move right now. Press N to run to the next arrival, or click a site.'
        : 'Nothing can move. Click a site to introduce a newcomer, or turn on natural arrivals.');
    }
    afterManualAdvance();
  }

  function nextArrival() {
    if (!guardSim()) return;
    pause();
    const t0 = sim.t;
    let ok = false;
    try { ok = sim.toNextArrival(1500); } catch (e) { say(e.message, { alert: true }); return; }
    const run = sim.lastRun || {};
    if (ok) say('Ran ' + fmtDur(sim.t - t0) + ' tu to the next arrival, at t ' + fmtT(sim.t) + '.');
    else if (!P.naturalArrivals || !(P.alpha > 0)) say('Natural arrivals are off. Turn them on under Arrivals, or click a site to add a newcomer.');
    else if (run.refused) say(sim.lastError || 'The arrival was refused.', { alert: true, sticky: true });
    else if (run.hitBudget) say('Ran ' + fmtDur(sim.t - t0) + ' tu without an arrival yet. Press N again to keep going.');
    else say('No arrival came. Press N again, or click a site to add a newcomer.');
    afterManualAdvance();
  }

  function rewind(newLuck) {
    if (!guardSim()) return;
    if (!ui.snaps.length) {
      say('Nothing to rewind to yet. Each press of Play saves a rewind point.');
      return;
    }
    let idx;
    if (newLuck) idx = ui.atSnap >= 0 ? ui.atSnap : ui.snaps.length - 1;
    else idx = ui.atSnap >= 0 ? ui.atSnap - 1 : ui.snaps.length - 1;
    if (idx < 0) {
      say('Already at the earliest rewind point (t ' + fmtT(ui.snaps[0].t) + ').');
      return;
    }
    pause();
    const s = ui.snaps[idx];
    try {
      sim.restore(s.snap, { reseed: !!newLuck });
    } catch (e) {
      say('Could not rewind: ' + e.message, { alert: true });
      return;
    }
    sim.drainEvents();
    ui.atSnap = newLuck ? -1 : idx;
    ui.placed = s.placed.map((p) => Object.assign({}, p));
    ui.markers = s.markers.slice();
    ui.since = { t: s.t, stats: s.stats };
    ui.samples = ui.samples.filter((x) => x.t <= s.t);
    ui.ticks = ui.ticks.filter((x) => x.t <= s.t);
    if (ui.pinned && sim.slotId[ui.pinned.slot] !== ui.pinned.id) ui.pinned = null;
    forceReadout = true;
    const back = idx < ui.snaps.length - 1 && !newLuck ? ' (' + (ui.snaps.length - idx) + ' rewind points back)' : '';
    say('Rewound to t ' + fmtT(s.t) + (newLuck ? ' with new luck.' : back + '.'));
  }

  function syncTransport() {
    const b = $('btnPlay');
    b.textContent = ui.running ? 'Pause' : 'Play';
    const label = ui.running ? 'Pause (Space)' : 'Play (Space)';
    b.setAttribute('aria-label', label);
    b.title = label + (ui.running ? '' : '. Each Play saves a rewind point.');
  }

  // ---------------------------------------------------------------- habitat and session

  function fullParams() {
    return {
      rows: P.rows, cols: P.cols, p: P.p, largestClusterOnly: P.largestClusterOnly, D: P.D, seed: P.seed,
      gamma: P.gamma, alpha: P.alpha, cycleK: P.cycleK, redrawLimit: P.redrawLimit,
      naturalArrivals: P.naturalArrivals, populateFirst100: P.populateFirst100, skipFrozen: P.skipFrozen,
    };
  }

  function resetSession() {
    ui.snaps = [];
    ui.atSnap = -1;
    ui.since = null;
    ui.placed = [];
    ui.markers = [];
    ui.pinned = null;
    ui.samples = [];
    ui.ticks = [];
    ui.wasFrozen = false;
    paletteKey = '';
    overlayKey = '';
    forceReadout = true;
    try { sim.drainEvents(); } catch (e) { /* ignore */ }
    if (renderer) renderer.resetView();
  }

  function newLattice(quiet) {
    if (!guardSim()) return false;
    pause();
    const p = fullParams();
    try {
      sim.newLattice(p);
    } catch (e) {
      say('Could not build the lattice: ' + e.message, { alert: true });
      return false;
    }
    applied = {};
    for (const k of HABITAT_KEYS) applied[k] = P[k];
    resetSession();
    syncParamUi();
    if (!quiet) say('New lattice: ' + p.rows + ' × ' + p.cols + ', p ' + p.p.toFixed(2) + ', D ' + p.D + ', seed ' + p.seed + '.');
    return true;
  }

  // ---------------------------------------------------------------- placements

  function residentText(id) {
    return id === null || id === undefined || id < 0 ? 'an empty site' : '#' + id;
  }

  function addPlaced(entry) {
    if (ui.placed.some((p) => p.id === entry.id)) return;
    ui.placed.unshift(entry);
    if (ui.placed.length > PLACED_MAX) ui.placed.length = PLACED_MAX;
  }

  function spawnAt(site) {
    const v = sim.lat[site];
    if (v === -2) return; // rock: nothing to do
    let r;
    try { r = sim.introduceAt(site); } catch (e) { say(e.message, { alert: true }); return; }
    if (!r || !r.ok) {
      say((r && r.message) || 'The newcomer was refused.', { alert: true });
      return;
    }
    addPlaced({ id: r.id, slot: r.slot, residentId: r.residentId, site, t: sim.t, extinctT: null, sites: 1, patches: 1 });
    if (!ui.running) ui.markers.push(site);
    markTouched();
    forceReadout = true;
    say('Introduced #' + r.id + ' on ' + residentText(r.residentId) + '.');
  }

  function plantCandidate() {
    if (ui.pinned && sim && sim.slotId[ui.pinned.slot] === ui.pinned.id) return ui.pinned;
    for (const p of ui.placed) {
      if (p.extinctT == null && sim && sim.slotId[p.slot] === p.id) return { slot: p.slot, id: p.id };
    }
    return null;
  }

  function plantAt(site) {
    const c = plantCandidate();
    if (!c) {
      say('Pick a species first: press I and click one, then Shift + click to plant it.');
      return;
    }
    if (sim.lat[site] === -2) return;
    let ok = false;
    try { ok = sim.plantAt(site, c.slot); } catch (e) { say(e.message, { alert: true }); return; }
    if (!ok) { say('Could not plant #' + c.id + ' there. Choose a site that is not rock.'); return; }
    if (!ui.running) ui.markers.push(site);
    markTouched();
    forceReadout = true;
    say('Planted #' + c.id + ' at ' + siteText(site) + '.');
  }

  function pinAt(site) {
    const slot = sim.lat[site];
    if (slot < 0) { ui.pinned = null; return; }
    if (ui.pinned && ui.pinned.slot === slot) { ui.pinned = null; return; }
    ui.pinned = { slot, id: sim.slotId[slot] };
    forceReadout = true;
  }

  function pinSpecies(entry) {
    if (!sim || sim.slotId[entry.slot] !== entry.id) {
      say('#' + entry.id + ' is extinct, so there is nothing to inspect.');
      return;
    }
    ui.pinned = { slot: entry.slot, id: entry.id };
    forceReadout = true;
  }

  function siteText(site) {
    const r = Math.floor(site / sim.cols);
    const c = site - r * sim.cols;
    return 'row ' + r + ', col ' + c;
  }

  // ---------------------------------------------------------------- events from the simulation

  function handleEvents() {
    let evs;
    try { evs = sim.drainEvents(); } catch (e) { return; }
    if (!evs || !evs.length) return;
    for (const e of evs) {
      if (e.type === 'arrival') {
        ui.ticks.push({ t: e.t, manual: !!e.manual });
        if (e.manual) {
          const p = ui.placed.find((x) => x.id === e.id);
          if (p) p.t = e.t;
          else addPlaced({ id: e.id, slot: e.slot, residentId: e.residentId, site: e.site, t: e.t, extinctT: null, sites: 1, patches: 1 });
        }
      } else if (e.type === 'extinction') {
        const p = ui.placed.find((x) => x.id === e.id && x.extinctT == null);
        if (p) p.extinctT = e.t;
        if (ui.pinned && ui.pinned.id === e.id) ui.pinned = null;
      }
    }
    forceReadout = true;
  }

  // ---------------------------------------------------------------- readouts

  const out = {};
  ['oS', 'oP', 'oF', 'oLargest', 'oActive', 'oFrozen', 'oContact', 'dS', 'dP', 'dLargest',
    'hSite', 'hSpecies', 'hArrived', 'hSites', 'hPatches', 'hPrey', 'hPred'].forEach((id) => { out[id] = $(id); });

  function setText(el, s) { if (el.textContent !== s) el.textContent = s; }

  function tickReadouts() {
    let st;
    try { st = sim.stats(); } catch (e) { return; }
    ui.lastStats = st;
    setText(out.oS, fmtInt(st.S));
    setText(out.oP, fmtInt(st.P));
    setText(out.oF, fmtF(st.F));
    setText(out.oLargest, fmtPct(st.largestShare));
    setText(out.oActive, fmtInt(st.active));
    setText(out.oFrozen, fmtInt(st.frozen));
    setText(out.oContact, fmtInt(st.contact));
    setText($('usableNote'), plural(st.usable, 'usable site', 'usable sites'));

    // Sparkline samples over a sliding window of simulation time.
    const lastS = ui.samples[ui.samples.length - 1];
    if (!lastS || lastS.t !== sim.t || lastS.S !== st.S || lastS.F !== st.F) {
      ui.samples.push({ t: sim.t, S: st.S, F: st.F });
      if (ui.samples.length > SPARK_SAMPLES) ui.samples.splice(0, ui.samples.length - SPARK_SAMPLES);
    }
    const tStart = ui.samples.length ? ui.samples[0].t : sim.t;
    if (ui.ticks.length && ui.ticks[0].t < tStart) ui.ticks = ui.ticks.filter((x) => x.t >= tStart);

    // Since Play.
    if (ui.since) {
      $('sinceEmpty').hidden = true;
      $('sinceStats').hidden = false;
      const s0 = ui.since.stats;
      setText(out.dS, fmtSigned(st.S - s0.S));
      setText(out.dP, fmtSigned(st.P - s0.P));
      setText(out.dLargest, fmtPct(s0.largestShare) + ' then, ' + fmtPct(st.largestShare) + ' now');
      setText($('sinceNote'), 'from t ' + fmtT(ui.since.t));
    } else {
      $('sinceEmpty').hidden = false;
      $('sinceStats').hidden = true;
      setText($('sinceNote'), '');
    }

    updatePlaced();
    updateHover(true);
    drawSparks();
    updateSpeedReadout();
    updateDebug();
  }

  // Placed list: persistent rows so hover and focus survive updates.
  const placedList = $('placedList');
  const placedRows = [];

  function placedRow(i) {
    if (placedRows[i]) return placedRows[i];
    const li = doc.createElement('li');
    const b = doc.createElement('button');
    b.type = 'button';
    const sw = doc.createElement('span'); sw.className = 'swatch';
    const who = doc.createElement('span'); who.className = 'who';
    const when = doc.createElement('span'); when.className = 'when';
    const fate = doc.createElement('span'); fate.className = 'fate';
    b.append(sw, who, when, fate);
    li.append(b);
    b.addEventListener('click', () => { const e = ui.placed[i]; if (e) pinSpecies(e); });
    const row = { li, b, sw, who, when, fate };
    placedRows[i] = row;
    return row;
  }

  function updatePlaced() {
    $('placedEmpty').hidden = ui.placed.length > 0;
    for (let i = 0; i < Math.max(ui.placed.length, placedRows.length); i++) {
      const e = ui.placed[i];
      if (!e) { if (placedRows[i]) placedRows[i].li.hidden = true; continue; }
      const row = placedRow(i);
      if (!row.li.parentNode) placedList.append(row.li);
      row.li.hidden = false;
      const alive = e.extinctT == null && sim.slotId[e.slot] === e.id;
      if (e.extinctT == null && !alive) e.extinctT = sim.t; // missed event: fall back to now
      if (alive) {
        try {
          const info = sim.speciesInfo(e.slot);
          e.sites = info.sites;
          e.patches = info.patches;
        } catch (err) { /* keep last values */ }
      }
      const whoHtml = '#' + e.id + ' <span class="on">on ' + (e.residentId == null || e.residentId < 0 ? 'empty' : '#' + e.residentId) + '</span>';
      if (row.who.innerHTML !== whoHtml) row.who.innerHTML = whoHtml;
      setText(row.when, 't ' + fmtT(e.t));
      const fate = alive
        ? 'alive, ' + plural(e.sites, 'site', 'sites') + ', ' + plural(e.patches, 'patch', 'patches')
        : 'extinct after ' + fmtDur(Math.max(0, e.extinctT - e.t)) + ' tu';
      setText(row.fate, fate);
      row.fate.toggleAttribute('data-alive', alive);
      row.sw.style.background = alive && palette ? LichenPalette.css(palette, e.slot) : '';
      row.sw.classList.toggle('swatch-empty', !alive);
      const pinned = !!(ui.pinned && ui.pinned.id === e.id);
      row.b.setAttribute('aria-pressed', String(pinned));
      row.b.title = alive ? 'Inspect #' + e.id : '#' + e.id + ' is extinct';
    }
  }

  // Hover readout.
  let hoverKey = '';

  function updateHover(force) {
    const site = ui.pointerIn ? ui.hoverSite : -1;
    const pinnedOk = ui.pinned && sim.slotId[ui.pinned.slot] === ui.pinned.id;
    let slot = -1;
    let mode = 'none';
    if (site >= 0) { mode = 'site'; slot = sim.lat[site]; }
    else if (pinnedOk) { mode = 'pinned'; slot = ui.pinned.slot; }
    const key = mode + '|' + site + '|' + slot + '|' + sim.speciesVersion;
    if (!force && key === hoverKey) return;
    hoverKey = key;

    $('hoverTitle').textContent = mode === 'pinned' ? 'Pinned species' : 'Under the cursor';
    $('hoverEmpty').hidden = mode !== 'none';
    $('hoverStats').hidden = mode === 'none';
    if (mode === 'none') return;

    const siteRow = out.hSite.parentNode;
    siteRow.hidden = mode !== 'site';
    if (mode === 'site') setText(out.hSite, siteText(site));

    const spRows = $('hoverStats').querySelectorAll('[data-sp]');
    if (slot < 0) {
      setText(out.hSpecies, slot === -2 ? 'rock' : 'empty');
      spRows.forEach((r) => { r.hidden = true; });
      return;
    }
    spRows.forEach((r) => { r.hidden = false; });
    let info = null;
    try { info = sim.speciesInfo(slot); } catch (e) { info = null; }
    if (!info) return;
    const sw = palette ? '<span class="swatch" style="background:' + LichenPalette.css(palette, slot) + '"></span>' : '';
    const html = '<span class="species-cell">' + sw + '#' + info.id + '</span>';
    if (out.hSpecies.innerHTML !== html) out.hSpecies.innerHTML = html;
    setText(out.hArrived, info.arrivedAt == null ? 'before load' : 't ' + fmtT(info.arrivedAt));
    setText(out.hSites, fmtInt(info.sites));
    setText(out.hPatches, fmtInt(info.patches));
    setText(out.hPrey, plural(info.preyCount, 'species', 'species'));
    setText(out.hPred, plural(info.predatorCount, 'species', 'species'));
  }

  // Sparklines.
  let colours = null;

  function readColours() {
    const cs = getComputedStyle(doc.documentElement);
    colours = {
      ink: cs.getPropertyValue('--ink').trim() || '#262A27',
      soft: cs.getPropertyValue('--ink-soft').trim() || '#5D625E',
      focus: cs.getPropertyValue('--focus').trim() || '#3C5A78',
    };
    return colours;
  }

  function drawSpark(canvas, key) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    const c = colours;
    const s = ui.samples;
    const tickH = Math.round(8 * dpr);
    const top = Math.round(3 * dpr);
    const bottom = h - tickH - Math.round(3 * dpr);
    // Baseline of stone.
    ctx.globalAlpha = 0.18;
    ctx.fillStyle = c.ink;
    ctx.fillRect(0, h - Math.max(1, Math.round(dpr)), w, Math.max(1, Math.round(dpr)));
    ctx.globalAlpha = 1;
    if (!s.length) return;
    const t0 = s[0].t;
    const t1 = Math.max(s[s.length - 1].t, t0 + 1e-9);
    const span = t1 - t0;
    const xOf = (t) => (s.length < 2 ? w - 3 * dpr : ((t - t0) / span) * (w - 3 * dpr));
    let lo = Infinity, hi = -Infinity;
    for (const p of s) { lo = Math.min(lo, p[key]); hi = Math.max(hi, p[key]); }
    if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
    const yOf = (v) => bottom - ((v - lo) / (hi - lo)) * (bottom - top);

    // Arrival ticks along the bottom: natural in ink, manual in the focus tone.
    for (const tk of ui.ticks) {
      if (tk.t < t0 || tk.t > t1 + 1e-9) continue;
      const x = Math.round(xOf(tk.t));
      if (tk.manual) { ctx.globalAlpha = 1; ctx.fillStyle = c.focus; ctx.fillRect(x, h - tickH, Math.max(2, Math.round(1.5 * dpr)), tickH); }
      else { ctx.globalAlpha = 0.5; ctx.fillStyle = c.ink; ctx.fillRect(x, h - Math.round(tickH * 0.6), Math.max(1, Math.round(dpr)), Math.round(tickH * 0.6)); }
    }
    ctx.globalAlpha = 1;

    // Step line (S and F change in jumps).
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 1.25 * dpr;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let px = xOf(s[0].t);
    let py = yOf(s[0][key]);
    ctx.moveTo(px, py);
    for (let i = 1; i < s.length; i++) {
      const x = xOf(s[i].t);
      const y = yOf(s[i][key]);
      ctx.lineTo(x, py);
      ctx.lineTo(x, y);
      px = x; py = y;
    }
    ctx.stroke();
    ctx.fillStyle = c.ink;
    ctx.beginPath();
    ctx.arc(px, py, 2.2 * dpr, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawSparks() {
    if (!sim) return;
    readColours();
    drawSpark($('sparkS'), 'S');
    drawSpark($('sparkF'), 'F');
    const s = ui.samples;
    const span = s.length > 1 ? s[s.length - 1].t - s[0].t : 0;
    setText($('sparkSpan'), span > 0 ? 'last ' + fmtDur(span) + ' tu' : 'No history yet');
  }

  // ---------------------------------------------------------------- head (over the lattice)

  const timeEl = $('timeValue');
  const runStateEl = $('runState');
  const toolHintEl = $('toolHint');
  const legendEl = $('inspectLegend');
  let headKey = '';

  function updateHead() {
    setText(timeEl, fmtT(sim.t));
    const frozen = sim.A === 0;
    const state = !ui.running ? 'paused' : frozen ? 'frozen' : 'running';
    const label = state === 'paused' ? 'Paused' : state === 'frozen' ? 'Frozen' : 'Running';
    runStateEl.dataset.state = state;
    setText(runStateEl, label);
    if (ui.running && frozen && !ui.wasFrozen && !P.naturalArrivals) {
      say('Frozen: nothing can move. Click a site to introduce a newcomer, or turn on natural arrivals.', { sticky: true });
    }
    ui.wasFrozen = ui.running && frozen;

    const inspecting = ui.tool === 'inspect' || ui.altHeld;
    const ins = inspectSlot();
    const cand = plantCandidate();
    const waiting = ui.running ? 0 : ui.markers.length;
    const key = [inspecting, ins, ins >= 0 ? sim.slotId[ins] : -1, ui.pinned ? 1 : 0, cand ? cand.id : -1, waiting].join('|');
    if (key === headKey) return;
    headKey = key;

    // Over the lattice: the inspect legend, only while an overlay is showing.
    if (ins >= 0) {
      const id = sim.slotId[ins];
      legendEl.innerHTML =
        '<span class="lg"><span class="swatch" style="background:var(--sel)"></span>#' + id + '</span>' +
        '<span class="lg"><span class="swatch" style="background:var(--prey)"></span>it invades</span>' +
        '<span class="lg"><span class="swatch" style="background:var(--pred)"></span>invades it</span>';
      legendEl.hidden = false;
    } else {
      legendEl.hidden = true;
    }

    // Under the controls: what a click does now (shown while the status line is quiet).
    let hint;
    if (inspecting) hint = ui.pinned ? 'Click another species to pin it, Esc clears' : 'Hover to see relations, click to pin, Esc clears';
    else if (waiting) hint = plural(waiting, 'placement waits', 'placements wait') + ' for Play' + (cand ? '. Shift + click plants #' + cand.id : '');
    else if (cand) hint = 'Click a site to introduce a newcomer, Shift + click to plant #' + cand.id;
    else hint = 'Click a site to introduce a newcomer';
    setText(toolHintEl, hint);
    toolHintEl.title = hint;
    $('latticeWrap').dataset.tool = inspecting ? 'inspect' : 'spawn';
  }

  function setTool(t) {
    ui.tool = t;
    $('toolSpawn').setAttribute('aria-pressed', String(t === 'spawn'));
    $('toolInspect').setAttribute('aria-pressed', String(t === 'inspect'));
    headKey = '';
  }

  // ---------------------------------------------------------------- palette and overlay

  function inspectSlot() {
    if (ui.pinned && sim.slotId[ui.pinned.slot] === ui.pinned.id) return ui.pinned.slot;
    if ((ui.tool === 'inspect' || ui.altHeld) && ui.pointerIn && ui.hoverSlot >= 0) return ui.hoverSlot;
    return -1;
  }

  function refreshPalette() {
    const key = sim.speciesVersion + '|' + ui.view.colour + '|' + sim.cap;
    if (key === paletteKey) return;
    paletteKey = key;
    try {
      palette = LichenPalette.build(sim, ui.view.colour);
      paletteVersion++;
    } catch (e) {
      palette = null;
    }
    forceReadout = true;
  }

  function refreshOverlay() {
    if (ui.pinned && sim.slotId[ui.pinned.slot] !== ui.pinned.id) ui.pinned = null;
    const s = inspectSlot();
    const key = s < 0 ? '' : s + '|' + sim.speciesVersion + '|' + sim.gammaVersion;
    if (key === overlayKey) return;
    overlayKey = key;
    try { overlay = s < 0 ? null : LichenPalette.overlay(sim, s); } catch (e) { overlay = null; }
  }

  // ---------------------------------------------------------------- debug overlay (#debug)

  const perf = { fps: 0, last: 0 };

  function updateDebug() {
    const el = $('debug');
    if (el.hidden) return;
    const s = rate.summary();
    el.textContent =
      fmtInt(perf.fps) + ' fps\n' +
      fmtSpeed(Math.max(0, s.tuPerS)) + ' tu/s achieved\n' +
      fmtInt(s.takeoversPerS) + ' takeovers/s\n' +
      'A ' + fmtInt(sim.A) + (renderer ? ', cell ' + (renderer.cellSizePx || 0).toFixed(1) + ' px' : '');
  }

  // ---------------------------------------------------------------- main loop

  let lastFrame = performance.now();
  let lastReadout = 0;

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, Math.max(0, (now - lastFrame) / 1000));
    lastFrame = now;
    if (dt > 0) perf.fps = perf.fps ? perf.fps * 0.92 + (1 / dt) * 0.08 : 1 / dt;
    if (!sim) return;

    if (ui.running) {
      let r = null;
      try {
        r = sim.advance(ui.speed * dt, 8);
      } catch (e) {
        pause();
        say(e.message || String(e), { alert: true, sticky: true });
      }
      if (r) {
        rate.push(dt, r.advancedTu || 0, r.takeovers || 0, !!r.hitBudget);
        if (r.advancedTu > 0 || r.takeovers > 0 || r.arrivals > 0) markTouched();
        const msg = r.error || ((r.paused || r.refused) && r.message);
        if (msg) { pause(); say(String(msg), { alert: true, sticky: true }); }
      }
    }

    handleEvents();

    if (renderer && ui.pointerIn) {
      ui.hoverSite = renderer.siteAt(ui.px, ui.py);
      ui.hoverSlot = ui.hoverSite >= 0 ? sim.lat[ui.hoverSite] : -1;
    } else {
      ui.hoverSite = -1;
      ui.hoverSlot = -1;
    }

    refreshPalette();
    refreshOverlay();
    updateHead();

    if (forceReadout || now - lastReadout > 200) {
      forceReadout = false;
      lastReadout = now;
      tickReadouts();
    } else {
      updateHover(false);
    }

    if (renderer && !drawFailed) {
      try {
        renderer.draw(sim, {
          palette,
          paletteVersion,
          overlay,
          glow: !!ui.view.glow,
          tau: ui.view.tau,
          rims: !!ui.view.rims,
          liveBonds: !!ui.view.liveBonds,
          reducedMotion: reducedMotionMq.matches,
          theme: resolvedTheme(),
          markers: ui.markers,
        });
      } catch (e) {
        drawFailed = true;
        showGlError('Drawing failed: ' + (e.message || e));
      }
    }
  }

  // ---------------------------------------------------------------- lattice pointer input

  const canvas = $('lattice');
  const wrap = $('latticeWrap');
  let down = null;
  let panning = null;

  function initPointer() {
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('mousedown', (e) => { if (e.button === 1) e.preventDefault(); });

    canvas.addEventListener('pointerdown', (e) => {
      canvas.focus({ preventScroll: true });
      if (e.button === 1 || e.button === 2) {
        e.preventDefault();
        panning = { x: e.clientX, y: e.clientY };
        capture(canvas, e.pointerId);
        wrap.setAttribute('data-panning', '');
        return;
      }
      if (e.button !== 0) return;
      down = { x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, moved: false };
      capture(canvas, e.pointerId);
    });

    canvas.addEventListener('pointermove', (e) => {
      ui.pointerIn = true;
      ui.px = e.clientX;
      ui.py = e.clientY;
      if (panning && renderer) {
        renderer.panBy(e.clientX - panning.x, e.clientY - panning.y);
        panning.x = e.clientX; panning.y = e.clientY;
        return;
      }
      if (down) {
        if (!down.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) {
          down.moved = true;
          wrap.setAttribute('data-panning', '');
        }
        if (down.moved && renderer) renderer.panBy(e.clientX - down.lastX, e.clientY - down.lastY);
        down.lastX = e.clientX; down.lastY = e.clientY;
      }
    });

    const end = (e) => {
      release(canvas, e.pointerId);
      wrap.removeAttribute('data-panning');
      if (panning) { panning = null; return; }
      const d = down;
      down = null;
      if (!d || d.moved || e.type === 'pointercancel') return;
      clickAt(e);
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('pointerleave', () => { if (!down && !panning) ui.pointerIn = false; });

    canvas.addEventListener('wheel', (e) => {
      if (!renderer) return;
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
      const factor = Math.exp(-e.deltaY * unit * 0.0015);
      renderer.zoomAt(e.clientX, e.clientY, factor);
    }, { passive: false });
  }

  function clickAt(e) {
    if (!sim || !renderer) return;
    const site = renderer.siteAt(e.clientX, e.clientY);
    if (site < 0) return;
    if (e.shiftKey) plantAt(site);
    else if (ui.tool === 'inspect' || e.altKey || ui.altHeld) pinAt(site);
    else spawnAt(site);
    headKey = '';
  }

  // ---------------------------------------------------------------- keys

  function isTextEntry(el) {
    if (!el) return false;
    if (el.isContentEditable) return true;
    if (el.tagName === 'TEXTAREA') return true;
    if (el.tagName === 'INPUT') return !['checkbox', 'range', 'button', 'radio', 'file'].includes(el.type);
    return false;
  }

  function onKeyDown(e) {
    if (e.key === 'Alt') {
      e.preventDefault();
      if (!ui.altHeld) { ui.altHeld = true; headKey = ''; }
      return;
    }
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (isTextEntry(t)) return;
    const keyboardControl = t && t !== doc.body && t.matches && t.matches(':focus-visible') &&
      (t.tagName === 'BUTTON' || t.tagName === 'SUMMARY' || (t.tagName === 'INPUT' && t.type === 'checkbox'));

    switch (e.code) {
      case 'Space':
        if (keyboardControl) return;
        e.preventDefault();
        if (!e.repeat) togglePlay();
        break;
      case 'Period': case 'NumpadDecimal':
        e.preventDefault(); stepTu(); break;
      case 'Comma':
        e.preventDefault(); stepTakeover(); break;
      case 'KeyN':
        e.preventDefault(); nextArrival(); break;
      case 'KeyR':
        e.preventDefault(); if (!e.repeat) rewind(e.shiftKey); break;
      case 'KeyI':
        e.preventDefault(); setTool(ui.tool === 'inspect' ? 'spawn' : 'inspect'); break;
      case 'BracketLeft':
        e.preventDefault(); nudgeSpeed(-1); break;
      case 'BracketRight':
        e.preventDefault(); nudgeSpeed(1); break;
      case 'Digit0': case 'Numpad0':
        e.preventDefault(); if (renderer) renderer.resetView(); break;
      case 'Escape':
        if (ui.pinned) { ui.pinned = null; headKey = ''; forceReadout = true; }
        break;
      default:
        break;
    }
  }

  function onKeyUp(e) {
    if (e.key === 'Alt') {
      e.preventDefault();
      ui.altHeld = false;
      headKey = '';
    }
  }

  // ---------------------------------------------------------------- load and save

  function loadFile(file) {
    if (!guardSim()) return;
    const fr = new FileReader();
    fr.onerror = () => say('Could not read ' + file.name + '. Try choosing it again.', { alert: true });
    fr.onload = () => {
      let obj;
      try {
        obj = JSON.parse(fr.result);
      } catch (e) {
        say('Could not load ' + file.name + ': it is not valid JSON. Choose a file saved here or written by tools/export_explorer_state.py.', { alert: true });
        return;
      }
      pause();
      try {
        sim.importState(obj);
      } catch (e) {
        say('Could not load ' + file.name + ': ' + e.message, { alert: true });
        return;
      }
      syncFieldsFromSim();
      applied = {};
      for (const k of HABITAT_KEYS) applied[k] = P[k];
      resetSession();
      syncParamUi();
      let S = '';
      try { S = ', S ' + fmtInt(sim.stats().S); } catch (e) { /* ignore */ }
      say('Loaded ' + file.name + ': ' + sim.rows + ' × ' + sim.cols + S + ', t ' + fmtT(sim.t) + '.');
    };
    fr.readAsText(file);
  }

  function saveState() {
    if (!guardSim()) return;
    let obj;
    try { obj = sim.exportState(); } catch (e) { say('Could not save the state: ' + e.message, { alert: true }); return; }
    const name = 'lattice-' + sim.rows + 'x' + sim.cols + '-t' + Math.floor(sim.t) + '.json';
    const blob = new Blob([JSON.stringify(obj)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = doc.createElement('a');
    a.href = url;
    a.download = name;
    doc.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    say('Saved ' + name + '.');
  }

  function initDrop() {
    const veil = $('dropVeil');
    let depth = 0;
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
    // Keep a stray drop from navigating the page away.
    window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
    window.addEventListener('drop', (e) => { if (hasFiles(e)) e.preventDefault(); });
    wrap.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth++; veil.hidden = false; });
    wrap.addEventListener('dragover', (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
    wrap.addEventListener('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) veil.hidden = true; });
    wrap.addEventListener('drop', (e) => {
      e.preventDefault();
      depth = 0;
      veil.hidden = true;
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) loadFile(f);
    });
  }

  // ---------------------------------------------------------------- layout

  const stage = $('stage');
  let lastLat = 0;

  const side = $('stageSide');
  const readouts = $('readouts');
  const rail = $('rail');
  const SIDE_W = 272;
  const SIDE_GAP = 40;

  function placeReadouts(wide) {
    if (wide && readouts.parentNode !== side) { side.append(readouts); side.hidden = false; stage.setAttribute('data-wide', ''); }
    else if (!wide && readouts.parentNode !== rail) { rail.append(readouts); side.hidden = true; stage.removeAttribute('data-wide'); }
  }

  function layout() {
    const narrow = window.innerWidth < 900;
    const cs = getComputedStyle(stage);
    const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
    const padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
    const gap = parseFloat(cs.rowGap || cs.gap) || 10;
    const head = stage.querySelector('.stage-head');
    const controls = stage.querySelector('.controls');
    let lat = lastLat || 600;
    for (let pass = 0; pass < 2; pass++) {
      const availW = stage.clientWidth - padX;
      const totalH = narrow ? window.innerHeight : stage.clientHeight;
      const availH = totalH - padY - head.offsetHeight - controls.offsetHeight - statusEl.offsetHeight - 3 * gap;
      const wide = !narrow && availW - availH >= SIDE_W + SIDE_GAP;
      lat = Math.floor(Math.min(availW, narrow ? Math.max(availH, Math.min(availW, 320)) : availH));
      lat = Math.max(200, lat);
      stage.style.setProperty('--lat', lat + 'px');
      placeReadouts(wide);
      if (wide) side.style.maxHeight = (lat + controls.offsetHeight + statusEl.offsetHeight + 2 * gap) + 'px';
    }
    if (lat !== lastLat) {
      lastLat = lat;
      if (renderer) { try { renderer.resize(); } catch (e) { /* ignore */ } }
      drawSparks();
    }
  }

  function watchDpr() {
    const mq = window.matchMedia('(resolution: ' + (window.devicePixelRatio || 1) + 'dppx)');
    const onChange = () => {
      if (renderer) { try { renderer.resize(); } catch (e) { /* ignore */ } }
      drawSparks();
      watchDpr();
    };
    if (mq.addEventListener) mq.addEventListener('change', onChange, { once: true });
  }

  function showGlError(msg) {
    canvas.hidden = true;
    $('glErrorText').textContent = msg;
    $('glError').hidden = false;
  }

  // ---------------------------------------------------------------- self-tests (#selftest)

  let selftestRunning = false;

  function runSelftestsFromHash() {
    if (!/selftest/.test(location.hash) || selftestRunning) return;
    const panel = $('selftestPanel');
    const pre = $('selftest');
    const full = /full/.test(location.hash);
    panel.hidden = false;
    panel.removeAttribute('data-pass');
    pre.textContent = 'Running self-tests' + (full ? ' (full run, this takes a while)' : ' (quick mode)') + '…';
    selftestRunning = true;
    const report = (r) => {
      selftestRunning = false;
      panel.dataset.pass = String(!!(r && r.pass));
      const lines = (r && r.lines) || [];
      pre.textContent = (r && r.pass ? 'All self-tests passed.' : 'Some self-tests failed.') + '\n\n' + lines.join('\n');
    };
    const fail = (msg) => { selftestRunning = false; panel.dataset.pass = 'false'; pre.textContent = msg; };
    // The tests run synchronously: let the "Running" message paint first.
    const run = () => requestAnimationFrame(() => setTimeout(() => {
      if (typeof window.runSelfTests !== 'function' || typeof window.LatticeSim !== 'function') {
        fail('The self-tests need sim.js and selftest.js next to lattice_explorer.html.');
        return;
      }
      try {
        const r = window.runSelfTests(window.LatticeSim, { quick: !full });
        if (r && typeof r.then === 'function') r.then(report, (e) => report({ pass: false, lines: ['Stopped with an error: ' + (e && e.message)] }));
        else report(r);
      } catch (e) {
        report({ pass: false, lines: ['Stopped with an error: ' + e.message] });
      }
    }, 0));
    if (typeof window.runSelfTests === 'function') { run(); return; }
    const sc = doc.createElement('script');
    sc.src = 'selftest.js';
    sc.onload = run;
    sc.onerror = () => fail('Could not load selftest.js. Keep it next to lattice_explorer.html.');
    doc.body.append(sc);
  }

  function applyHash() {
    $('debug').hidden = !/debug/.test(location.hash);
    if (/debug/.test(location.hash)) window.latticeExplorerDebug = { ui, get sim() { return sim; }, get renderer() { return renderer; } };
    runSelftestsFromHash();
  }

  // ---------------------------------------------------------------- start

  function init() {
    makeFields();
    syncViewUi();
    syncParamUi();
    syncTransport();
    setTool('spawn');

    speedEl.addEventListener('input', () => setSpeed(posToSpeed(Number(speedEl.value)), true));
    setSpeed(ui.speed, false);

    $('selftestClose').addEventListener('click', () => { $('selftestPanel').hidden = true; });
    $('btnPlay').addEventListener('click', togglePlay);
    $('btnStep').addEventListener('click', stepTu);
    $('btnTakeover').addEventListener('click', stepTakeover);
    $('btnNext').addEventListener('click', nextArrival);
    $('btnRewind').addEventListener('click', (e) => rewind(e.shiftKey));
    $('toolSpawn').addEventListener('click', () => setTool('spawn'));
    $('toolInspect').addEventListener('click', () => setTool('inspect'));

    // Pointer clicks should not leave focus on a button, so Space keeps meaning Play.
    doc.addEventListener('click', (e) => {
      const b = e.target.closest && e.target.closest('button, summary');
      if (b && e.detail > 0) b.blur();
    });
    doc.addEventListener('keydown', onKeyDown);
    doc.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', () => { ui.altHeld = false; headKey = ''; });

    initPointer();
    initDrop();

    darkMq.addEventListener && darkMq.addEventListener('change', () => { colours = null; drawSparks(); });
    window.addEventListener('resize', layout);
    if (window.ResizeObserver) new ResizeObserver(layout).observe(stage);
    watchDpr();
    window.addEventListener('hashchange', applyHash);

    if (typeof window.LatticeSim !== 'function') {
      showGlError('sim.js did not load, so there is no lattice to show.');
      $('glErrorText').nextElementSibling.textContent = 'Keep lattice_explorer.html in the explorer folder, next to sim.js, palette.js and render.js, then reload.';
      say('sim.js did not load. Keep it next to lattice_explorer.html and reload.', { alert: true, sticky: true });
      layout();
      applyHash();
      return;
    }
    sim = new window.LatticeSim();

    if (typeof window.LatticeRenderer !== 'function' || !window.LichenPalette) {
      showGlError((typeof window.LatticeRenderer !== 'function' ? 'render.js' : 'palette.js') + ' did not load, so the lattice cannot be drawn.');
    } else {
      try {
        renderer = new window.LatticeRenderer(canvas);
      } catch (e) {
        renderer = null;
        showGlError(e.message || String(e));
      }
    }

    layout();
    if (newLattice(true)) say('Press Space to play, or click a site to introduce a newcomer.');
    applyHash();
    requestAnimationFrame((t) => { lastFrame = t; frame(t); });
  }

  init();
})();

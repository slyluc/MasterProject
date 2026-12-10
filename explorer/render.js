/* Lattice explorer: WebGL2 renderer, view transform and picking.
 *
 * Classic script, no imports. Attaches globalThis.LatticeRenderer.
 *
 *   const r = new LatticeRenderer(canvas)   // throws Error if WebGL2 is missing
 *   r.resize()                              // drawing buffer = client size x devicePixelRatio
 *   r.draw(sim, {palette, paletteVersion, overlay, glow, tau, rims, liveBonds,
 *                reducedMotion, theme: 'light'|'dark', markers: [site, ...]})
 *   r.resetView(); r.zoomAt(clientX, clientY, factor); r.panBy(dxCss, dyCss)
 *   r.siteAt(clientX, clientY) -> site index, or -1 outside the lattice
 *   r.cellSizePx                            // device px per cell
 *
 * One full-screen triangle; the fragment shader draws everything at device-pixel resolution
 * from five textures read with texelFetch: lattice slots (R16UI, 0xFFFF blocked, 0xFFFE empty),
 * changedAt (R32F), Γ (R8UI cap x cap), palette (RGBA8) and overlay (R8UI). The palette and
 * overlay are packed width x 1, wrapping to more rows only if cap exceeds MAX_TEXTURE_SIZE.
 * Textures are uploaded only when the sim's version counters, the array identities or
 * paletteVersion change.
 */
(function () {
  'use strict';

  const MAX_CELL = 64;      // device px per cell at the deepest zoom
  const RIM_MIN_CELL = 6;   // rims and hairlines from this cell size up
  const MAX_MARKERS = 32;
  const BLOCKED = 0xFFFF, EMPTY = 0xFFFE;

  function hex(h) {
    const n = parseInt(h.slice(1), 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }

  // Chrome colours per theme (plan §3), plus the renderer's own tones.
  const THEMES = {
    light: {
      // Rock is dark granite (OKLCH L ~0.43 light theme, ~0.36 dark), always darker than any
      // species (palette L >= 0.52), so lichen reads as lying on stone.
      ground: hex('#E4E5E0'), rock: hex('#52554F'), rim: hex('#1C1E1B'), focus: hex('#3C5A78'),
      empty: hex('#F3F3EE'),    // usable but bare substrate: pale and flat
      stone: hex('#C9CBC5'),    // what faded species fade toward in the inspect overlay
      warm: hex('#FFF4DA'),     // front glow
      hair: hex('#FFFFFF'),     // live-bond hairlines
      halo: hex('#F4F5F1'),     // contrast edge around marker rings
    },
    dark: {
      ground: hex('#232725'), rock: hex('#3A3E3B'), rim: hex('#0E0F0E'), focus: hex('#8FB0CF'),
      empty: hex('#B4B8B1'),
      stone: hex('#666B67'),
      warm: hex('#FFF0CC'),
      hair: hex('#FFF8E6'),
      halo: hex('#141614'),
    },
  };
  const SEL = hex('#D63FB0'), PREY = hex('#2BB3C9'), PRED = hex('#D93A3A');

  const VERT = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  const FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;

uniform usampler2D uLat;
uniform sampler2D uChg;
uniform usampler2D uGam;
uniform sampler2D uPal;
uniform usampler2D uOv;

uniform ivec2 uDim;       // cols, rows
uniform int uPalW;        // palette / overlay texture width
uniform vec2 uRes;        // drawing buffer size
uniform vec2 uOff;        // lattice origin, device px from the top left
uniform float uCell;      // device px per cell
uniform float uNow, uTau;
uniform bool uGlow, uRims, uLive, uReduced, uHasOv;
uniform vec3 uGround, uRock, uRim, uFocus, uEmpty, uStone, uWarm, uHair, uHalo;
uniform vec3 uSel, uPrey, uPred;
uniform vec2 uMarkers[${MAX_MARKERS}];
uniform int uMarkerCount;

out vec4 outColor;

const uint BLOCKED = 65535u;
const uint EMPTY = 65534u;

uint hashu(uint x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16; return x;
}
float hash2(ivec2 c, uint salt) {
  return float(hashu(uint(c.x) * 0x9E3779B1u ^ hashu(uint(c.y) + salt))) * (1.0 / 4294967296.0);
}

ivec2 wrapCell(ivec2 c) {
  if (c.x < 0) c.x += uDim.x; else if (c.x >= uDim.x) c.x -= uDim.x;
  if (c.y < 0) c.y += uDim.y; else if (c.y >= uDim.y) c.y -= uDim.y;
  return c;
}
uint latAt(ivec2 c) { return texelFetch(uLat, wrapCell(c), 0).r; }

// Inspect-overlay code of a slot; 0 for rock, empty sites, or when nothing is selected.
uint ovOf(uint s) {
  if (!uHasOv || s >= EMPTY) return 0u;
  int si = int(s);
  return texelFetch(uOv, ivec2(si % uPalW, si / uPalW), 0).r;
}

bool invades(uint a, uint b) { return texelFetch(uGam, ivec2(int(b), int(a)), 0).r != 0u; }

// Kind of the edge between two sites: 0 none, 1 against rock, 2 contact, 3 active bond.
int edgeKind(uint a, uint b) {
  if (a == b) return 0;
  if (a == BLOCKED || b == BLOCKED) return 1;
  if (a == EMPTY || b == EMPTY) return 3;  // one side empty, the other occupied
  return (invades(a, b) || invades(b, a)) ? 3 : 2;
}

// Granite: a stable speckle per site, and when zoomed in, a field of interlocking crystals
// (quartz, feldspar, mica) laid out in lattice space so neighbouring rock sites read as one stone.
vec3 granite(ivec2 c, vec2 q) {
  float h = hash2(c, 17u);
  float grainAmt = smoothstep(7.0, 18.0, uCell);
  vec3 col = uRock * (0.95 + 0.10 * h);
  // Sparse brighter sites at low zoom: quartz (pale grey) and feldspar (warm), and a few darker
  // mica sites. They fade out as the sub-cell crystals take over.
  float h2 = hash2(c, 101u);
  vec3 site = col;
  if (h2 < 0.04) site = col * 0.84;
  else if (h2 > 0.955) site = vec3(dot(col, vec3(0.333))) * 1.28;
  else if (h2 > 0.925) site = col * vec3(1.20, 1.12, 1.04);
  col = mix(site, col, 0.7 * grainAmt);
  if (grainAmt <= 0.0) return col;

  vec2 g = q * 3.2;
  vec2 gi = floor(g);
  float f1 = 9.0, f2 = 9.0;
  ivec2 best = ivec2(0);
  vec2 bestPt = vec2(0.0);
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      ivec2 n = ivec2(gi) + ivec2(i, j);
      vec2 pt = vec2(n) + 0.15 + 0.7 * vec2(hash2(n, 3u), hash2(n, 7u));
      float d = distance(g, pt);
      if (d < f1) { f2 = f1; f1 = d; best = n; bestPt = pt; }
      else if (d < f2) { f2 = d; }
    }
  }
  float m = hash2(best, 11u);
  vec3 mineral = col;
  if (m < 0.10) {
    // Mica: small dark flecks near the crystal's seed, stretched along a per-crystal direction.
    float ang = 6.2831853 * hash2(best, 29u);
    vec2 dir = vec2(cos(ang), sin(ang));
    vec2 dv = g - bestPt;
    float e = length(vec2(dot(dv, dir) * 0.55, dot(dv, vec2(-dir.y, dir.x)) * 1.6));
    float fleck = 1.0 - smoothstep(0.12, 0.2, e);
    mineral = mix(col, col * 0.6, fleck);
  } else if (m < 0.27) {
    mineral = col * vec3(1.22, 1.13, 1.05);      // feldspar, warm
  } else if (m < 0.40) {
    mineral = vec3(dot(col, vec3(0.333))) * 1.36; // quartz, pale grey
  } else {
    mineral = col * (0.94 + 0.10 * hash2(best, 23u));
  }
  float boundary = 1.0 - smoothstep(0.0, 0.06, f2 - f1);
  mineral *= 1.0 - 0.07 * boundary;
  return mix(col, mineral, grainAmt * 0.72);
}

void main() {
  vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);  // device px, top-left origin
  vec2 lp = p - uOff;
  vec2 q = lp / uCell;
  vec3 col = uGround;

  if (q.x >= 0.0 && q.y >= 0.0 && q.x < float(uDim.x) && q.y < float(uDim.y)) {
    ivec2 c = min(ivec2(floor(q)), uDim - 1);
    vec2 inC = lp - vec2(c) * uCell;                         // device px inside the cell
    uint s = texelFetch(uLat, c, 0).r;

    if (s == BLOCKED) {
      col = granite(c, q);
    } else {
      if (s == EMPTY) {
        col = uEmpty;
      } else {
        int si = int(s);
        ivec2 pc = ivec2(si % uPalW, si / uPalW);
        col = texelFetch(uPal, pc, 0).rgb;
        if (uHasOv) {
          uint ov = texelFetch(uOv, pc, 0).r;
          if (ov == 1u) col = uSel;
          else if (ov == 2u) col = uPrey;
          else if (ov == 3u) col = uPred;
          else if (ov == 4u) col = mix(col, uStone, 0.8);
        }
      }

      if (uGlow) {
        float ch = texelFetch(uChg, c, 0).r;
        float age = uNow - ch;
        if (ch > -1.0e8 && age >= 0.0) {
          if (uReduced) {
            if (age < uTau) col = mix(col, uWarm, 0.35);
          } else {
            col = mix(col, uWarm, 0.75 * exp(-age / max(uTau, 1e-6)));
          }
        }
      }

      if (uLive && uCell < ${RIM_MIN_CELL}.0) {
        // Zoomed out: cells on no active bond recede.
        bool any = edgeKind(s, latAt(c + ivec2(-1, 0))) == 3
                || edgeKind(s, latAt(c + ivec2(1, 0))) == 3
                || edgeKind(s, latAt(c + ivec2(0, -1))) == 3
                || edgeKind(s, latAt(c + ivec2(0, 1))) == 3;
        if (!any) col = mix(col, uGround, 0.35);
      }
    }

    if ((uRims || uLive) && uCell >= ${RIM_MIN_CELL}.0) {
      // Each edge is drawn once, one device px wide, by the cell on its right or below;
      // the last column and row also draw their far edges.
      int kind = 0;
      bool soft = true;   // every rim this pixel is on lies between two faded species
      bool fadedHere = ovOf(s) == 4u;
      uint nb;
      if (inC.x < 1.0) {
        nb = latAt(c + ivec2(-1, 0)); int k = edgeKind(s, nb);
        if (k > 0) { kind = max(kind, k); soft = soft && fadedHere && ovOf(nb) == 4u; }
      }
      if (inC.y < 1.0) {
        nb = latAt(c + ivec2(0, -1)); int k = edgeKind(s, nb);
        if (k > 0) { kind = max(kind, k); soft = soft && fadedHere && ovOf(nb) == 4u; }
      }
      if (c.x == uDim.x - 1 && inC.x >= uCell - 1.0) {
        nb = latAt(c + ivec2(1, 0)); int k = edgeKind(s, nb);
        if (k > 0) { kind = max(kind, k); soft = soft && fadedHere && ovOf(nb) == 4u; }
      }
      if (c.y == uDim.y - 1 && inC.y >= uCell - 1.0) {
        nb = latAt(c + ivec2(0, 1)); int k = edgeKind(s, nb);
        if (k > 0) { kind = max(kind, k); soft = soft && fadedHere && ovOf(nb) == 4u; }
      }
      bool hair = uLive && kind == 3;
      if (uLive && !hair && uCell >= 12.0) {
        // From 12 px up, active hairlines are 2 px: the cell on the other side adds its half.
        if (inC.x >= uCell - 1.0 && edgeKind(s, latAt(c + ivec2(1, 0))) == 3) hair = true;
        if (inC.y >= uCell - 1.0 && edgeKind(s, latAt(c + ivec2(0, 1))) == 3) hair = true;
      }
      float a = 0.6 + 0.35 * smoothstep(6.0, 14.0, uCell);
      if (soft && kind > 0) a *= 0.45;  // rims between faded species step back with them
      if (hair) col = mix(col, uHair, 0.92);
      else if (kind >= 2 && uRims) col = mix(col, uRim, a);
      else if (kind == 1 && uRims) col = mix(col, uRim, a * 0.45);
    }
  }

  // Marker rings, visible at every zoom.
  if (uMarkerCount > 0) {
    float r = max(0.4 * uCell, 7.0);
    float w = clamp(0.12 * uCell, 2.0, 4.0);
    for (int i = 0; i < ${MAX_MARKERS}; i++) {
      if (i >= uMarkerCount) break;
      vec2 ctr = uOff + (uMarkers[i] + 0.5) * uCell;
      float d = abs(distance(p, ctr) - r);
      float halo = 1.0 - smoothstep(w * 0.5 + 0.6, w * 0.5 + 1.6, d);
      float ring = 1.0 - smoothstep(w * 0.5 - 0.5, w * 0.5 + 0.5, d);
      col = mix(col, uHalo, halo * 0.85);
      col = mix(col, uFocus, ring);
    }
  }

  outColor = vec4(col, 1.0);
}`;

  function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('Lattice shader failed to compile: ' + log);
    }
    return sh;
  }

  class LatticeRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext('webgl2', {
        antialias: false, alpha: false, depth: false, stencil: false,
        preserveDrawingBuffer: false, powerPreference: 'high-performance',
      });
      if (!gl) {
        throw new Error('This browser has no WebGL2, which the lattice view needs. ' +
          'Use a recent Edge, Chrome or Firefox, and check that hardware acceleration is on.');
      }
      this.gl = gl;
      // View: lattice origin and cell size, in device px.
      this._offX = 0; this._offY = 0; this._cell = 1;
      this._fitted = true;       // follow the fit on resize until the user zooms or pans
      this._cols = 0; this._rows = 0;
      this._lost = false;
      canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this._lost = true; });
      canvas.addEventListener('webglcontextrestored', () => { this._lost = false; this._init(); });
      this._init();
    }

    _init() {
      const gl = this.gl;
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error('Lattice shader failed to link: ' + gl.getProgramInfoLog(prog));
      }
      this._prog = prog;
      this._vao = gl.createVertexArray();
      const names = ['uLat', 'uChg', 'uGam', 'uPal', 'uOv', 'uDim', 'uPalW', 'uRes', 'uOff',
        'uCell', 'uNow', 'uTau', 'uGlow', 'uRims', 'uLive', 'uReduced', 'uHasOv', 'uGround',
        'uRock', 'uRim', 'uFocus', 'uEmpty', 'uStone', 'uWarm', 'uHair', 'uHalo', 'uSel',
        'uPrey', 'uPred', 'uMarkers', 'uMarkerCount'];
      this._u = {};
      for (const n of names) this._u[n] = gl.getUniformLocation(prog, n);
      gl.useProgram(prog);
      ['uLat', 'uChg', 'uGam', 'uPal', 'uOv'].forEach((n, i) => gl.uniform1i(this._u[n], i));
      gl.uniform3fv(this._u.uSel, SEL);
      gl.uniform3fv(this._u.uPrey, PREY);
      gl.uniform3fv(this._u.uPred, PRED);
      this._maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      this._tex = {};
      for (const n of ['lat', 'chg', 'gam', 'pal', 'ov']) this._tex[n] = this._makeTex();
      this._texSize = {};
      this._latBuf = null;
      this._markerBuf = new Float32Array(MAX_MARKERS * 2);
      this._seen = {};             // what is on the GPU: sim identity, versions, array identities
      // A 1x1 overlay stands in when nothing is selected.
      this._upload('ov', 4, gl.R8UI, gl.RED_INTEGER, gl.UNSIGNED_BYTE, 1, 1, new Uint8Array(1));
      this._upload('pal', 3, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, 1, 1, new Uint8Array(4));
      gl.uniform1i(this._u.uPalW, 1);
    }

    _makeTex() {
      const gl = this.gl, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    }

    _upload(name, unit, ifmt, fmt, type, w, h, data) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, this._tex[name]);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      const size = this._texSize[name];
      if (!size || size[0] !== w || size[1] !== h) {
        gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, data);
        this._texSize[name] = [w, h];
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, fmt, type, data);
      }
    }

    /** Packs a per-slot array (stride values per slot) into width x height, wrapping if needed. */
    _packed(src, cap, stride) {
      const w = Math.max(1, Math.min(cap, this._maxTex));
      const h = Math.max(1, Math.ceil(cap / w));
      const need = w * h * stride;
      if (src.length === need) return { w, h, data: src };
      const data = new Uint8Array(need);
      data.set(src.length > need ? src.subarray(0, need) : src);
      return { w, h, data };
    }

    resize() {
      const c = this.canvas;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(c.clientWidth * dpr));
      const h = Math.max(1, Math.round(c.clientHeight * dpr));
      if (c.width === w && c.height === h) return;
      const oldW = c.width, oldH = c.height;
      c.width = w; c.height = h;
      if (!this._cols) return;
      if (this._fitted) { this.resetView(); return; }
      // Keep the lattice point at the centre of the view where it was.
      const qx = (oldW / 2 - this._offX) / this._cell, qy = (oldH / 2 - this._offY) / this._cell;
      this._cell = Math.min(Math.max(this._cell, this._fitCell()), this._maxCell());
      this._offX = w / 2 - qx * this._cell;
      this._offY = h / 2 - qy * this._cell;
      this._clampView();
    }

    _fitCell() {
      const f = Math.min(this.canvas.width / this._cols, this.canvas.height / this._rows);
      return f >= 4 ? Math.floor(f) : f; // whole device px when there is room, for even cells
    }
    _maxCell() { return Math.max(MAX_CELL, this._fitCell()); }

    _clampView() {
      const W = this.canvas.width, H = this.canvas.height;
      const lw = this._cols * this._cell, lh = this._rows * this._cell;
      this._offX = lw <= W ? Math.round((W - lw) / 2) : Math.min(0, Math.max(W - lw, this._offX));
      this._offY = lh <= H ? Math.round((H - lh) / 2) : Math.min(0, Math.max(H - lh, this._offY));
    }

    resetView() {
      this._fitted = true;
      if (!this._cols) return;
      this._cell = this._fitCell();
      this._clampView();
    }

    _toDevice(clientX, clientY) {
      const rect = this.canvas.getBoundingClientRect();
      const sx = rect.width > 0 ? this.canvas.width / rect.width : 1;
      const sy = rect.height > 0 ? this.canvas.height / rect.height : 1;
      return [(clientX - rect.left) * sx, (clientY - rect.top) * sy];
    }

    zoomAt(clientX, clientY, factor) {
      if (!this._cols || !(factor > 0)) return;
      const p = this._toDevice(clientX, clientY);
      const qx = (p[0] - this._offX) / this._cell, qy = (p[1] - this._offY) / this._cell;
      const fit = this._fitCell();
      const cell = Math.min(Math.max(this._cell * factor, fit), this._maxCell());
      this._cell = cell;
      this._offX = p[0] - qx * cell;
      this._offY = p[1] - qy * cell;
      this._fitted = cell <= fit;
      this._clampView();
    }

    panBy(dxCss, dyCss) {
      if (!this._cols) return;
      const rect = this.canvas.getBoundingClientRect();
      const s = rect.width > 0 ? this.canvas.width / rect.width : (window.devicePixelRatio || 1);
      this._offX += dxCss * s;
      this._offY += dyCss * s;
      this._fitted = false;
      this._clampView();
    }

    siteAt(clientX, clientY) {
      if (!this._cols) return -1;
      const p = this._toDevice(clientX, clientY);
      if (p[0] < 0 || p[1] < 0 || p[0] >= this.canvas.width || p[1] >= this.canvas.height) return -1;
      const cx = Math.floor((p[0] - this._offX) / this._cell);
      const cy = Math.floor((p[1] - this._offY) / this._cell);
      if (cx < 0 || cy < 0 || cx >= this._cols || cy >= this._rows) return -1;
      return cy * this._cols + cx;
    }

    get cellSizePx() { return this._cell; }

    draw(sim, opts) {
      const gl = this.gl;
      if (this._lost || gl.isContextLost()) return;
      opts = opts || {};
      const theme = THEMES[opts.theme === 'dark' ? 'dark' : 'light'];
      const W = this.canvas.width, H = this.canvas.height;
      gl.viewport(0, 0, W, H);
      if (!sim || !sim.rows || !sim.cols) {
        gl.clearColor(theme.ground[0], theme.ground[1], theme.ground[2], 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        return;
      }
      const seen = this._seen;
      const newSim = seen.sim !== sim || seen.rows !== sim.rows || seen.cols !== sim.cols;
      if (newSim) {
        const dimsChanged = this._cols !== sim.cols || this._rows !== sim.rows;
        this._cols = sim.cols; this._rows = sim.rows;
        if (dimsChanged || this._fitted) this.resetView();
        this._seen = {sim: sim, rows: sim.rows, cols: sim.cols};
      }
      gl.useProgram(this._prog);
      this._uploadSim(sim, opts);

      const u = this._u;
      gl.uniform2i(u.uDim, sim.cols, sim.rows);
      gl.uniform2f(u.uRes, W, H);
      gl.uniform2f(u.uOff, this._offX, this._offY);
      gl.uniform1f(u.uCell, this._cell);
      gl.uniform1f(u.uNow, sim.t - sim.t0);
      gl.uniform1f(u.uTau, opts.tau > 0 ? opts.tau : 30);
      gl.uniform1i(u.uGlow, opts.glow ? 1 : 0);
      gl.uniform1i(u.uRims, opts.rims ? 1 : 0);
      gl.uniform1i(u.uLive, opts.liveBonds ? 1 : 0);
      gl.uniform1i(u.uReduced, opts.reducedMotion ? 1 : 0);
      gl.uniform1i(u.uHasOv, opts.overlay ? 1 : 0);
      gl.uniform3fv(u.uGround, theme.ground);
      gl.uniform3fv(u.uRock, theme.rock);
      gl.uniform3fv(u.uRim, theme.rim);
      gl.uniform3fv(u.uFocus, theme.focus);
      gl.uniform3fv(u.uEmpty, theme.empty);
      gl.uniform3fv(u.uStone, theme.stone);
      gl.uniform3fv(u.uWarm, theme.warm);
      gl.uniform3fv(u.uHair, theme.hair);
      gl.uniform3fv(u.uHalo, theme.halo);

      const markers = opts.markers || [];
      let m = 0;
      for (let i = 0; i < markers.length && m < MAX_MARKERS; i++) {
        const site = markers[i];
        if (!(site >= 0 && site < sim.N)) continue;
        this._markerBuf[2 * m] = site % sim.cols;
        this._markerBuf[2 * m + 1] = Math.floor(site / sim.cols);
        m++;
      }
      gl.uniform2fv(u.uMarkers, this._markerBuf);
      gl.uniform1i(u.uMarkerCount, m);

      gl.bindVertexArray(this._vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    }

    _uploadSim(sim, opts) {
      const gl = this.gl, seen = this._seen;
      const N = sim.rows * sim.cols;

      if (seen.latVersion !== sim.latVersion || seen.lat !== sim.lat) {
        if (!this._latBuf || this._latBuf.length !== N) this._latBuf = new Uint16Array(N);
        const src = sim.lat, dst = this._latBuf;
        for (let i = 0; i < N; i++) {
          const v = src[i];
          dst[i] = v >= 0 ? v : (v === -2 ? BLOCKED : EMPTY);
        }
        this._upload('lat', 0, gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, sim.cols, sim.rows, dst);
        const chg = sim.changedAt.length === N ? sim.changedAt : sim.changedAt.subarray(0, N);
        this._upload('chg', 1, gl.R32F, gl.RED, gl.FLOAT, sim.cols, sim.rows, chg);
        seen.latVersion = sim.latVersion;
        seen.lat = sim.lat;
      }

      const cap = sim.cap | 0;
      if (seen.gammaVersion !== sim.gammaVersion || seen.cap !== cap || seen.gamma !== sim.gamma) {
        const g = sim.gamma.length === cap * cap ? sim.gamma : sim.gamma.subarray(0, cap * cap);
        this._upload('gam', 2, gl.R8UI, gl.RED_INTEGER, gl.UNSIGNED_BYTE, cap, cap, g);
        seen.gammaVersion = sim.gammaVersion;
        seen.gamma = sim.gamma;
        seen.cap = cap;
      }

      const pal = opts.palette;
      if (pal && (seen.palette !== pal || seen.paletteVersion !== opts.paletteVersion ||
                  seen.palCap !== cap)) {
        const pk = this._packed(pal, cap, 4);
        this._upload('pal', 3, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, pk.w, pk.h, pk.data);
        gl.uniform1i(this._u.uPalW, pk.w);
        seen.palette = pal;
        seen.paletteVersion = opts.paletteVersion;
        seen.palCap = cap;
        seen.ov = undefined; // the overlay shares the palette's packing
      }

      const ov = opts.overlay;
      if (ov && (seen.ov !== ov || seen.ovVersion !== opts.paletteVersion)) {
        const pk = this._packed(ov, cap, 1);
        this._upload('ov', 4, gl.R8UI, gl.RED_INTEGER, gl.UNSIGNED_BYTE, pk.w, pk.h, pk.data);
        seen.ov = ov;
        seen.ovVersion = opts.paletteVersion;
      }
    }
  }

  globalThis.LatticeRenderer = LatticeRenderer;
})();

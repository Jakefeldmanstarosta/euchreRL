// Euchre engine, network and search, ported from the Python training code (engine.py, agents.py, search.py).
(function (root) {
const PASS = 24, ORDER = 25, ORDER_ALONE = 26, NAME = 27, NAME_ALONE = 31, N_ACT = 35, OBS_DIM = 321;
const J = 2;
const suit = c => Math.floor(c / 6), rank = c => c % 6;
function effSuit(c, t) { return (t !== null && rank(c) === J && suit(c) === 3 - t) ? t : suit(c); }
function power(c, t, led) {
  const s = suit(c), r = rank(c);
  if (r === J && s === t) return 100;
  if (r === J && s === 3 - t) return 99;
  if (s === t) return 50 + r;
  if (effSuit(c, t) === led) return 10 + r;
  return 0;
}
function makePerm(ref) {
  const others = [0, 1, 2, 3].filter(s => s !== ref && s !== 3 - ref);
  const p = [0, 0, 0, 0]; p[ref] = 0; p[3 - ref] = 1; p[others[0]] = 2; p[others[1]] = 3;
  const inv = [0, 0, 0, 0]; for (let s = 0; s < 4; s++) inv[p[s]] = s;
  return [p, inv];
}
const PERMS = [0, 1, 2, 3].map(makePerm);
const CPERM = [0, 1, 2, 3].map(r => Array.from({ length: 24 }, (_, c) => PERMS[r][0][suit(c)] * 6 + rank(c)));
const CINV = [0, 1, 2, 3].map(r => Array.from({ length: 24 }, (_, c) => PERMS[r][1][suit(c)] * 6 + rank(c)));
function canonToRaw(a, ref) {
  if (a < 24) return CINV[ref][a];
  const inv = PERMS[ref][1];
  if (a >= NAME_ALONE) return NAME_ALONE + inv[a - NAME_ALONE];
  if (a >= NAME) return NAME + inv[a - NAME];
  return a;
}
function rawToCanon(a, ref) {
  if (a < 24) return CPERM[ref][a];
  const p = PERMS[ref][0];
  if (a >= NAME_ALONE) return NAME_ALONE + p[a - NAME_ALONE];
  if (a >= NAME) return NAME + p[a - NAME];
  return a;
}
function mulberry(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function shuffle(arr, rnd) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; }

class Game {
  // one hand at a time; scores carry between hands until a team reaches 10
  constructor(dealer, scores) { this.dealer = dealer; this.scores = scores ? scores.slice() : [0, 0]; }
  deal(deck) {
    this.hands = [0, 1, 2, 3].map(i => deck.slice(i * 5, i * 5 + 5).sort((a, b) => a - b));
    this.upcard = deck[20]; this.kitty = deck.slice(21);
    this.phase = 0; this.toAct = (this.dealer + 1) % 4;
    this.r1 = [0, 0, 0, 0]; this.r2 = [0, 0, 0, 0];
    this.trump = null; this.maker = null; this.alone = false; this.out = null; this.round = null;
    this.pickedUp = false; this.turnedDown = false; this.discard = null;
    this.trick = []; this.leader = null; this.tricks = [0, 0]; this.trickNo = 0;
    this.played = [[], [], [], []]; this.voids = [0, 1, 2, 3].map(() => [0, 0, 0, 0]);
    this.history = []; this.done = null; this.lastTrick = null;
    return this;
  }
  legal() {
    const s = this.toAct;
    if (this.phase === 0) return s === (this.dealer + 2) % 4 ? [PASS, ORDER_ALONE] : [PASS, ORDER, ORDER_ALONE];
    if (this.phase === 1) return this.hands[s].slice();
    if (this.phase === 2) {
      const up = suit(this.upcard); const a = s === this.dealer ? [] : [PASS];
      for (let x = 0; x < 4; x++) if (x !== up) a.push(NAME + x);
      for (let x = 0; x < 4; x++) if (x !== up) a.push(NAME_ALONE + x);
      return a;
    }
    const h = this.hands[s];
    if (this.trick.length) {
      const led = effSuit(this.trick[0][1], this.trump);
      const f = h.filter(c => effSuit(c, this.trump) === led);
      if (f.length) return f;
    }
    return h.slice();
  }
  nextActive(s) { s = (s + 1) % 4; if (s === this.out) s = (s + 1) % 4; return s; }
  setTrump(seat, t, alone, rnd) { this.trump = t; this.maker = seat; this.alone = alone; this.round = rnd; if (alone) this.out = (seat + 2) % 4; }
  startPlay() { this.phase = 3; this.leader = this.nextActive(this.dealer); this.toAct = this.leader; }
  removeCard(s, c) { const h = this.hands[s]; const i = h.indexOf(c); if (i < 0) throw new Error('card not in hand'); h.splice(i, 1); }
  step(a) {
    const s = this.toAct; this.history.push([s, a, this.phase]);
    if (this.phase === 0) {
      if (a === PASS) {
        this.r1[s] = 1;
        if (s === this.dealer) { this.phase = 2; this.turnedDown = true; this.toAct = (this.dealer + 1) % 4; }
        else this.toAct = (s + 1) % 4;
        return null;
      }
      const alone = a === ORDER_ALONE || s === (this.dealer + 2) % 4;
      this.setTrump(s, suit(this.upcard), alone, 1);
      if (this.out === this.dealer) { this.turnedDown = false; this.pickedUp = false; this.startPlay(); }
      else { this.hands[this.dealer].push(this.upcard); this.hands[this.dealer].sort((x, y) => x - y); this.pickedUp = true; this.phase = 1; this.toAct = this.dealer; }
      return null;
    }
    if (this.phase === 1) { this.removeCard(s, a); this.discard = a; this.startPlay(); return null; }
    if (this.phase === 2) {
      if (a === PASS) { this.r2[s] = 1; this.toAct = (s + 1) % 4; return null; }
      if (a >= NAME_ALONE) this.setTrump(s, a - NAME_ALONE, true, 2); else this.setTrump(s, a - NAME, false, 2);
      this.startPlay(); return null;
    }
    const t = this.trump;
    if (this.trick.length) { const led = effSuit(this.trick[0][1], t); if (effSuit(a, t) !== led) this.voids[s][led] = 1; }
    this.removeCard(s, a); this.trick.push([s, a]);
    const nActive = this.out !== null ? 3 : 4;
    if (this.trick.length < nActive) { this.toAct = this.nextActive(s); return null; }
    const led = effSuit(this.trick[0][1], t);
    let win = this.trick[0]; for (const x of this.trick) if (power(x[1], t, led) > power(win[1], t, led)) win = x;
    const w = win[0];
    for (const [p, c] of this.trick) this.played[p].push(c);
    this.lastTrick = { cards: this.trick.slice(), winner: w };
    this.tricks[w % 2] += 1; this.trick = []; this.trickNo += 1;
    if (this.trickNo < 5) { this.leader = w; this.toAct = w; return null; }
    const mt = this.maker % 2, m = this.tricks[mt]; const pts = [0, 0];
    if (m === 5) pts[mt] = this.alone ? 4 : 2; else if (m >= 3) pts[mt] = 1; else pts[1 - mt] = 2;
    this.done = pts; this.phase = 4;
    return pts;
  }
  observe() {
    const s = this.toAct;
    const ref = this.trump !== null ? this.trump : suit(this.upcard);
    const cp = CPERM[ref], perm = PERMS[ref][0];
    const o = new Float32Array(OBS_DIM); const rel = x => ((x - s) % 4 + 4) % 4;
    o[this.phase] = 1;
    for (const c of this.hands[s]) o[4 + cp[c]] = 1;
    o[28 + cp[this.upcard]] = 1;
    o[52 + rel(this.dealer)] = 1;
    for (let p = 0; p < 4; p++) { if (this.r1[p]) o[56 + rel(p)] = 1; if (this.r2[p]) o[60 + rel(p)] = 1; }
    if (this.trump !== null) {
      o[64] = 1; o[65 + rel(this.maker)] = 1; o[69] = this.alone ? 1 : 0;
      if (this.out !== null) o[70 + rel(this.out)] = 1;
    }
    o[74] = this.pickedUp ? 1 : 0; o[75] = this.turnedDown ? 1 : 0;
    if (this.discard !== null && s === this.dealer) o[76 + cp[this.discard]] = 1;
    for (let p = 0; p < 4; p++) { const b = 100 + 24 * rel(p); for (const c of this.played[p]) o[b + cp[c]] = 1; }
    for (let p = 0; p < 4; p++) for (let x = 0; x < 4; x++) if (this.voids[p][x]) o[292 + 4 * rel(p) + perm[x]] = 1;
    for (const [p, c] of this.trick) o[196 + 24 * rel(p) + cp[c]] = 1;
    if (this.phase === 3) {
      o[308 + this.trickNo] = 1; o[313 + rel(this.leader)] = 1;
      o[317] = this.tricks[s % 2] / 5; o[318] = this.tricks[1 - s % 2] / 5;
    }
    o[319] = this.scores[s % 2] / 10; o[320] = this.scores[1 - s % 2] / 10;
    const mask = new Uint8Array(N_ACT);
    for (const a of this.legal()) mask[rawToCanon(a, ref)] = 1;
    return { o, mask, ref };
  }
  clone() {
    const c = Object.create(Game.prototype);
    for (const k of ['dealer', 'upcard', 'phase', 'toAct', 'trump', 'maker', 'alone', 'out', 'round', 'pickedUp', 'turnedDown', 'discard', 'leader', 'trickNo', 'done', 'lastTrick']) c[k] = this[k];
    c.scores = this.scores.slice(); c.hands = this.hands.map(h => h.slice()); c.kitty = this.kitty.slice();
    c.r1 = this.r1.slice(); c.r2 = this.r2.slice(); c.trick = this.trick.map(x => x.slice()); c.tricks = this.tricks.slice();
    c.played = this.played.map(p => p.slice()); c.voids = this.voids.map(v => v.slice()); c.history = this.history.slice();
    return c;
  }
}

class Net {
  constructor(w) {
    // w.buf: the raw float32 bytes (from the page's cache); w.b64: the same bytes as base64 text
    let f;
    if (w.buf) f = new Float32Array(w.buf);
    else {
      let bytes;
      if (typeof atob === 'function') { const t = atob(w.b64); bytes = new Uint8Array(t.length); for (let i = 0; i < t.length; i++) bytes[i] = t.charCodeAt(i); }
      else bytes = new Uint8Array(Buffer.from(w.b64, 'base64'));
      f = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    }
    this.buf = f.buffer; this.meta = w.meta;
    let off = 0; this.p = {};
    for (const [k, shape] of w.meta) { const n = shape.reduce((a, b) => a * b, 1); this.p[k] = { d: f.subarray(off, off + n), shape }; off += n; }
  }
  lin(x, wk, bk, relu) {
    const W = this.p[wk], b = this.p[bk].d; const [out, inn] = W.shape; const y = new Float32Array(out); const d = W.d;
    for (let i = 0; i < out; i++) { let s = b[i]; const r = i * inn; for (let j = 0; j < inn; j++) { const xj = x[j]; if (xj !== 0) s += d[r + j] * xj; } y[i] = relu && s < 0 ? 0 : s; }
    return y;
  }
  forward(o, mask) {
    let z = this.lin(o, 'body.0.weight', 'body.0.bias', true);
    z = this.lin(z, 'body.2.weight', 'body.2.bias', true);
    z = this.lin(z, 'body.4.weight', 'body.4.bias', true);
    const lg = this.lin(z, 'pi.weight', 'pi.bias', false); const v = this.lin(z, 'v.weight', 'v.bias', false)[0];
    for (let i = 0; i < N_ACT; i++) if (!mask[i]) lg[i] = -1e9;
    return { logits: lg, value: v };
  }
  // greedy action plus the probability of every legal action
  analyse(g) {
    const { o, mask, ref } = g.observe(); const { logits, value } = this.forward(o, mask);
    let mx = -Infinity, best = -1; for (let i = 0; i < N_ACT; i++) if (mask[i] && logits[i] > mx) { mx = logits[i]; best = i; }
    let z = 0; const pr = {}; for (let i = 0; i < N_ACT; i++) if (mask[i]) z += Math.exp(logits[i] - mx);
    for (let i = 0; i < N_ACT; i++) if (mask[i]) pr[canonToRaw(i, ref)] = Math.exp(logits[i] - mx) / z;
    return { action: canonToRaw(best, ref), probs: pr, value };
  }
  act(g) { const { o, mask, ref } = g.observe(); const { logits } = this.forward(o, mask); let mx = -Infinity, best = -1; for (let i = 0; i < N_ACT; i++) if (mask[i] && logits[i] > mx) { mx = logits[i]; best = i; } return canonToRaw(best, ref); }
}

// sample the hidden cards consistently with what player `me` knows
function sampleWorld(g, me, rnd) {
  const c = g.clone();
  const known = new Set(g.hands[me]);
  for (const p of g.played) for (const x of p) known.add(x);
  for (const [, x] of g.trick) known.add(x);
  if (me === g.dealer && g.discard !== null) known.add(g.discard);
  const fixed = [[], [], [], []];
  if (g.pickedUp) { if (me !== g.dealer && !known.has(g.upcard)) fixed[g.dealer].push(g.upcard); known.add(g.upcard); }
  else known.add(g.upcard);
  const pool = []; for (let x = 0; x < 24; x++) if (!known.has(x)) pool.push(x);
  const others = [0, 1, 2, 3].filter(p => p !== me);
  const need = {}; for (const p of others) need[p] = g.hands[p].length - fixed[p].length;
  const t = g.trump;
  const allowed = x => t === null ? others : others.filter(p => !g.voids[p][effSuit(x, t)]);
  let hands, kitty, ok = false;
  for (let attempt = 0; attempt < 30 && !ok; attempt++) {
    shuffle(pool, rnd);
    hands = {}; for (const p of others) hands[p] = fixed[p].slice();
    const left = Object.assign({}, need); kitty = [];
    const kitNeed = pool.length - others.reduce((a, p) => a + need[p], 0);
    const order = pool.slice().sort((a, b) => allowed(a).length - allowed(b).length);
    ok = true;
    for (const x of order) {
      const cand = allowed(x).filter(p => left[p] > 0); const w = cand.map(p => left[p]);
      if (kitty.length < kitNeed) { cand.push('k'); w.push(kitNeed - kitty.length); }
      if (!cand.length) { ok = false; break; }
      let r = rnd() * w.reduce((a, b) => a + b, 0), k = 0; while (r >= w[k]) { r -= w[k]; k++; }
      const p = cand[Math.min(k, cand.length - 1)];
      if (p === 'k') kitty.push(x); else { hands[p].push(x); left[p]--; }
    }
  }
  if (!ok) {
    shuffle(pool, rnd); let i = 0; hands = {};
    for (const p of others) { hands[p] = fixed[p].concat(pool.slice(i, i + need[p])); i += need[p]; }
    kitty = pool.slice(i);
  }
  for (const p of others) c.hands[p] = hands[p].sort((a, b) => a - b);
  if (g.pickedUp && me !== g.dealer && g.discard !== null) c.discard = kitty.splice(Math.floor(rnd() * kitty.length), 1)[0];
  c.kitty = kitty;
  return c;
}
function rollout(net, w) { let r = null; while (r === null) r = w.step(net.act(w)); return r; }

// Play-time search: K sampled deals, every legal action tried in each, rest of the hand
// played by the network. Keeps the network's pick unless another action is better by `margin`.
async function search(net, g, K, margin, rnd, onProgress) {
  const legal = g.legal(); const me = g.toAct; const t = me % 2;
  const tot = {}; legal.forEach(a => tot[a] = 0);
  for (let k = 0; k < K; k++) {
    const w = sampleWorld(g, me, rnd);
    for (const a of legal) { const c = w.clone(); let r = c.step(a); if (r === null) r = rollout(net, c); tot[a] += r[t] - r[1 - t]; }
    if (onProgress && k % 4 === 3) { onProgress((k + 1) / K); await new Promise(res => setTimeout(res, 0)); }
  }
  const means = {}; legal.forEach(a => means[a] = tot[a] / K);
  const prior = net.act(g);
  let best = legal[0]; for (const a of legal) if (means[a] > means[best]) best = a;
  const pick = means[best] > means[prior] + margin ? best : prior;
  return { means, pick, prior, overrode: pick !== prior };
}

const api = { PASS, ORDER, ORDER_ALONE, NAME, NAME_ALONE, N_ACT, OBS_DIM, suit, rank, effSuit, power, Game, Net, sampleWorld, search, mulberry, shuffle, canonToRaw, rawToCanon };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Euchre = api;
})(typeof self !== 'undefined' ? self : this);

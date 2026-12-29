"""Vectorized (NumPy) copy of engine.Game for one hand at a time, scores fixed at 0-0.
B games advance in lock step; each game's own seat to act moves. Mirrors engine.py rules
and engine.Game.observe exactly (checked by check_vengine.py)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import (PASS, ORDER, ORDER_ALONE, NAME, NAME_ALONE, N_ACT, OBS_DIM, J,
                    CPERM, CINV, PERMS, eff_suit, power)

CP = np.array(CPERM)            # (ref, raw card) -> canonical card
CI = np.array(CINV)             # (ref, canonical card) -> raw card
SP = np.array([PERMS[r][0] for r in range(4)])   # (ref, raw suit) -> canonical suit
SI = np.array([PERMS[r][1] for r in range(4)])   # (ref, canonical suit) -> raw suit
EFF = np.array([[eff_suit(c, t) for c in range(24)] for t in range(4)])            # (trump, card)
POW = np.array([[[power(c, t, l) for c in range(24)] for l in range(4)] for t in range(4)])  # (t, led, card)
SUIT = np.arange(24) // 6


class VGame:
    def __init__(self, hands, upcard, dealer):
        """hands (B,4,24) bool, upcard (B,), dealer (B,)"""
        B = len(upcard); self.B = B
        self.ar = np.arange(B)
        self.hands = hands.astype(bool).copy()
        self.upcard = np.asarray(upcard).astype(np.int64)
        self.dealer = np.asarray(dealer).astype(np.int64)
        self.phase = np.zeros(B, np.int64)
        self.to_act = (self.dealer + 1) % 4
        self.r1 = np.zeros((B, 4), bool); self.r2 = np.zeros((B, 4), bool)
        self.trump = np.full(B, -1); self.maker = np.full(B, -1)
        self.alone = np.zeros(B, bool); self.out = np.full(B, -1)
        self.picked = np.zeros(B, bool); self.turned = np.zeros(B, bool)
        self.discard = np.full(B, -1)
        self.trick = np.full((B, 4), -1); self.ntrick = np.zeros(B, np.int64)
        self.leader = np.full(B, -1)
        self.tricks = np.zeros((B, 2), np.int64); self.trick_no = np.zeros(B, np.int64)
        self.played = np.zeros((B, 4, 24), bool)
        self.voids = np.zeros((B, 4, 4), bool)
        self.pts = np.zeros((B, 2), np.int64)

    def take(self, idx):
        """new VGame holding copies of games idx (with repeats allowed)"""
        g = VGame.__new__(VGame)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray) and k != 'ar': setattr(g, k, v[idx].copy())
        g.B = len(idx); g.ar = np.arange(g.B)
        return g

    def ref(self):
        return np.where(self.trump >= 0, self.trump, self.upcard // 6)

    def observe(self, idx):
        """canonical obs and legal mask for games idx (all must have phase < 4)"""
        n = len(idx); ar = np.arange(n)
        s = self.to_act[idx]; ref = self.ref()[idx]; ph = self.phase[idx]
        ci = CI[ref]                         # (n,24) raw card for each canonical slot
        o = np.zeros((n, OBS_DIM), np.float32)
        o[ar, ph] = 1
        hs = self.hands[idx, s]              # (n,24) raw
        o[:, 4:28] = np.take_along_axis(hs, ci, 1)
        o[ar, 28 + CP[ref, self.upcard[idx]]] = 1
        rel = lambda p: (p - s) % 4
        o[ar, 52 + rel(self.dealer[idx])] = 1
        for k in range(4):                   # relative seat k = absolute seat (s+k)%4
            p = (s + k) % 4
            o[:, 56 + k] = self.r1[idx, p]; o[:, 60 + k] = self.r2[idx, p]
            o[:, 100 + 24 * k:124 + 24 * k] = np.take_along_axis(self.played[idx, p], ci, 1)
            vp = self.voids[idx, p]          # (n,4) raw suits
            o[:, 292 + 4 * k:296 + 4 * k] = np.take_along_axis(vp, SI[ref], 1)
            tc = self.trick[idx, p]
            has = tc >= 0
            o[ar[has], 196 + 24 * k + CP[ref[has], tc[has]]] = 1
        tr = self.trump[idx] >= 0
        a = ar[tr]
        o[a, 64] = 1
        o[a, 65 + rel(self.maker[idx])[tr]] = 1
        o[a, 69] = self.alone[idx][tr]
        ou = self.out[idx] >= 0
        b = ar[ou]
        o[b, 70 + rel(self.out[idx])[ou]] = 1
        o[:, 74] = self.picked[idx]; o[:, 75] = self.turned[idx]
        dd = (self.discard[idx] >= 0) & (s == self.dealer[idx])
        o[ar[dd], 76 + CP[ref[dd], self.discard[idx][dd]]] = 1
        p3 = ph == 3
        c = ar[p3]
        o[c, 308 + self.trick_no[idx][p3]] = 1
        o[c, 313 + rel(self.leader[idx])[p3]] = 1
        tm = s % 2
        o[c, 317] = self.tricks[idx, tm][p3] / 5
        o[c, 318] = self.tricks[idx, 1 - tm][p3] / 5
        # legal mask (canonical)
        m = np.zeros((n, N_ACT), bool)
        p0 = ph == 0
        m[p0, PASS] = True; m[p0, ORDER_ALONE] = True
        m[p0, ORDER] = s[p0] != (self.dealer[idx][p0] + 2) % 4
        p1 = ph == 1
        m[p1, :24] = o[p1, 4:28] > 0
        p2 = ph == 2
        if p2.any():
            m[p2, PASS] = s[p2] != self.dealer[idx][p2]
            # canonical suit of the turned-down suit is 0, so names 1..3 are legal
            m[p2, NAME + 1:NAME + 4] = True; m[p2, NAME_ALONE + 1:NAME_ALONE + 4] = True
        if p3.any():
            i3 = idx[p3]; t3 = self.trump[i3]
            hr = hs[p3]                                # raw hand
            lead_raw = self.trick[i3, self.leader[i3]]
            led = np.where(self.ntrick[i3] > 0, EFF[t3, np.maximum(lead_raw, 0)], -1)
            fol = hr & (EFF[t3] == led[:, None])
            legal = np.where(fol.any(1)[:, None], fol, hr)
            m[p3, :24] = np.take_along_axis(legal, ci[p3], 1)
        return o, m, ref

    def step(self, idx, a):
        """apply raw actions a to games idx"""
        a = np.asarray(a); s = self.to_act[idx]; ph = self.phase[idx]
        # ---- round 1 bidding
        w = ph == 0
        if w.any():
            i, si, ai = idx[w], s[w], a[w]
            ps = ai == PASS
            j, sj = i[ps], si[ps]
            self.r1[j, sj] = True
            dl = sj == self.dealer[j]
            self.phase[j[dl]] = 2; self.turned[j[dl]] = True
            self.to_act[j] = (sj + 1) % 4          # dealer+1 when dealer passes too
            j, sj, aj = i[~ps], si[~ps], ai[~ps]
            if len(j):
                al = (aj == ORDER_ALONE) | (sj == (self.dealer[j] + 2) % 4)
                self._set(j, sj, self.upcard[j] // 6, al)
                dout = self.out[j] == self.dealer[j]
                k = j[dout]; self._start(k)
                k = j[~dout]
                self.hands[k, self.dealer[k], self.upcard[k]] = True; self.picked[k] = True
                self.phase[k] = 1; self.to_act[k] = self.dealer[k]
        w = ph == 1
        if w.any():
            i, si, ai = idx[w], s[w], a[w]
            self.hands[i, si, ai] = False; self.discard[i] = ai; self._start(i)
        w = ph == 2
        if w.any():
            i, si, ai = idx[w], s[w], a[w]
            ps = ai == PASS
            self.r2[i[ps], si[ps]] = True; self.to_act[i[ps]] = (si[ps] + 1) % 4
            j, sj, aj = i[~ps], si[~ps], ai[~ps]
            if len(j):
                al = aj >= NAME_ALONE
                t = np.where(al, aj - NAME_ALONE, aj - NAME)
                self._set(j, sj, t, al); self._start(j)
        w = ph == 3
        if w.any():
            self._play(idx[w], s[w], a[w])

    def _set(self, j, sj, t, al):
        self.trump[j] = t; self.maker[j] = sj; self.alone[j] = al
        self.out[j] = np.where(al, (sj + 2) % 4, -1)

    def _next_active(self, j, s):
        n = (s + 1) % 4
        return np.where(n == self.out[j], (n + 1) % 4, n)

    def _start(self, j):
        self.phase[j] = 3
        self.leader[j] = self._next_active(j, self.dealer[j]); self.to_act[j] = self.leader[j]

    def _play(self, i, s, a):
        t = self.trump[i]
        started = self.ntrick[i] > 0
        lead_card = self.trick[i, self.leader[i]]
        led = EFF[t, np.maximum(lead_card, 0)]
        e = EFF[t, a]
        v = started & (e != led)
        self.voids[i[v], s[v], led[v]] = True
        self.hands[i, s, a] = False
        self.trick[i, s] = a; self.ntrick[i] += 1
        nact = np.where(self.out[i] >= 0, 3, 4)
        done = self.ntrick[i] >= nact
        k = i[~done]; self.to_act[k] = self._next_active(k, s[~done])
        k = i[done]
        if len(k):
            tk = self.trump[k]; tc = self.trick[k]           # (n,4)
            ld = EFF[tk, self.trick[k, self.leader[k]]]
            pw = np.where(tc >= 0, POW[tk[:, None], ld[:, None], np.maximum(tc, 0)], -1)
            win = pw.argmax(1)
            for p in range(4):
                h = tc[:, p] >= 0
                self.played[k[h], p, tc[h, p]] = True
            self.tricks[k, win % 2] += 1
            self.trick[k] = -1; self.ntrick[k] = 0; self.trick_no[k] += 1
            # the hand's points are settled once defenders take 3, or makers have 3 and
            # defenders 1 (no march possible); stop there, same points as playing it out
            mt0 = self.maker[k] % 2
            mk = self.tricks[k, mt0]; df = self.tricks[k, 1 - mt0]
            fin = (self.trick_no[k] >= 5) | (df >= 3) | ((mk >= 3) & (df >= 1))
            kk = k[~fin]; self.leader[kk] = win[~fin]; self.to_act[kk] = win[~fin]
            kk = k[fin]
            if len(kk):
                mt = self.maker[kk] % 2
                m = self.tricks[kk, mt]
                d = self.tricks[kk, 1 - mt]
                gain = np.where(m == 5, np.where(self.alone[kk], 4, 2), np.where(m >= 3, 1, 0))
                self.pts[kk, mt] += gain
                self.pts[kk, 1 - mt] += np.where(d >= 3, 2, 0)
                self.phase[kk] = 4


def canon_to_raw_v(a, ref):
    a = np.asarray(a); out = a.copy()
    c = a < 24
    out[c] = CI[ref[c], a[c]]
    na = a >= NAME_ALONE
    out[na] = NAME_ALONE + SI[ref[na], a[na] - NAME_ALONE]
    nm = (a >= NAME) & ~na
    out[nm] = NAME + SI[ref[nm], a[nm] - NAME]
    return out


def net_step(net, g, idx):
    """greedy net action for games idx; returns raw actions"""
    o, m, ref = g.observe(idx)
    logits, _ = net(o, m)
    return canon_to_raw_v(logits.argmax(-1), ref)

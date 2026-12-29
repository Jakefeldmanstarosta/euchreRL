"""Bidding lookup table: every canonical bidding spot, every legal action, expected hand points
by sampling hidden deals consistent with what the bidder knows and playing the hand out with
the final net (greedy). Usage: build_table.py NET WORKER N_WORKERS OUT_DIR [MAX_CHUNKS]

Canonical spot: dealer is seat 0, bidder is seat `pos` (0 dealer, 1 left of dealer, 2 dealer's
partner, 3 right of dealer), round 1 or 2, the bidder's 5 cards and the up card's rank.
Suits are canonical: 0 = T (up card suit), 1 = O (same color), 2 = X, 3 = Y (the other two,
X chosen as the longer/stronger holding so the two off suits are folded together).
Hidden cards: the 18 unseen cards are dealt at random and the bidding before the bidder is
played by the net; deals where anyone called before the bidder's turn are rejected, so the
sample matches what the bidder knows (everyone before them passed). For round 2 the bidder's
own round-1 action is forced to pass.
Actions (slots): 0 pass, 1 order up, 2 order up alone, 3/4/5 name O/X/Y, 6/7/8 name O/X/Y alone.
After the bidder's action the net plays everything else (later bids, discard, all card play).
Sampling races the actions: 100 deals each, then 200, then 300 total for actions still within
2.5 standard errors of the best (paired differences on the same deals). Alone versions are
tried (from the next stage on) whenever the plain version averages >= ALONE_GATE points.
Who passes before the bidder is tabulated once per possible hand (build_pass_table), so
the rejection step needs no replays."""
import sys, os, itertools, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import PASS, ORDER, ORDER_ALONE, NAME, NAME_ALONE
from npnet import NPNet
from vengine import VGame, CI, SP, canon_to_raw_v

STAGES = [100, 200, 300]
Z = 2.5
ALONE_GATE = 0.8
CHUNK = 1024
SUB = 16384
NSLOT = 9
SLOT_NAMES = ['pass', 'order', 'order_alone', 'name_O', 'name_X', 'name_Y',
              'alone_O', 'alone_X', 'alone_Y']


def enumerate_keys():
    """(up rank, 5 canonical cards, multiplicity) with X/Y folded"""
    keys = []
    for u in range(6):
        rest = [c for c in range(24) if c != u]
        for hand in itertools.combinations(rest, 5):
            m = [0, 0, 0, 0]
            for c in hand: m[c // 6] |= 1 << (c % 6)
            k2 = (bin(m[2]).count('1'), m[2]); k3 = (bin(m[3]).count('1'), m[3])
            if k2 < k3: continue
            keys.append((u, hand, 1 if k2 == k3 else 2))
    return keys


def all_spots():
    keys = enumerate_keys()
    spots = []
    for rnd in (1, 2):
        for pos in (1, 2, 3, 0):
            for k, (u, hand, mult) in enumerate(keys):
                spots.append((rnd, pos, u, hand, mult, k))
    return spots


def slot_raw(slot):
    if slot == 0: return PASS
    if slot == 1: return ORDER
    if slot == 2: return ORDER_ALONE
    c = (slot - 3) % 3 + 1            # canonical suit 1..3
    raw = int(SI0[c])
    return (NAME if slot < 6 else NAME_ALONE) + raw
SI0 = np.argsort(SP[0])               # canonical suit -> raw suit for ref 0
SLOT_RAW = np.array([slot_raw(s) for s in range(NSLOT)])


def raw_to_slot(a):
    if a == PASS: return 0
    if a == ORDER: return 1
    if a == ORDER_ALONE: return 2
    if a >= NAME_ALONE: return 6 + SP[0][a - NAME_ALONE] - 1
    return 3 + SP[0][a - NAME] - 1


def run_net(net, g, idx):
    """play games idx to the end with the net"""
    idx = np.asarray(idx)
    while True:
        a = idx[g.phase[idx] < 4]
        if not len(a): return
        for k in range(0, len(a), SUB):
            sl = a[k:k + SUB]
            o, m, ref = g.observe(sl)
            lg, _ = net(o, m)
            g.step(sl, canon_to_raw_v(lg.argmax(-1), ref))


# ---- who passes: a seat's bid before the bidder depends only on its own 5 cards (everything
# else it sees is fixed: dealer seat 0, everyone before it passed, score 0-0), so the net's
# pass/call choice is tabulated once for every possible hand instead of replaying each deal.
from math import comb
BIN = np.array([[comb(n, k) for k in range(6)] for n in range(25)])

def hand_rank(cards):
    """cards (n,5) raw, any order -> combinadic index in [0, C(24,5))"""
    c = np.sort(cards, 1)
    return sum(BIN[c[:, i], i + 1] for i in range(5))

def build_pass_table(net):
    allh = np.array(list(itertools.combinations(range(24), 5)))
    rk = hand_rank(allh)
    assert len(np.unique(rk)) == len(allh) and rk.max() == len(allh) - 1
    P = np.zeros((2, 4, 6, len(allh)), bool)
    for rnd in (1, 2):
        for pos in range(4):
            for u in range(6):
                B = len(allh)
                h = np.zeros((B, 4, 24), bool); h[np.arange(B)[:, None], pos, allh] = True
                g = VGame(h, np.full(B, u), np.zeros(B, np.int64))
                tph = 0 if rnd == 1 else 2
                while not ((g.phase == tph) & (g.to_act == pos)).all():
                    g.step(np.arange(B), np.full(B, PASS))
                for k in range(0, B, SUB):
                    sl = np.arange(k, min(B, k + SUB))
                    o, m, ref = g.observe(sl)
                    lg, _ = net(o, m)
                    P[rnd - 1, pos, u, rk[sl]] = canon_to_raw_v(lg.argmax(-1), ref) == PASS
    return P


class Chunk:
    def __init__(self, net, spots, seed, P):
        self.net = net; self.P = P; self.n = len(spots)
        self.rnd = np.array([s[0] for s in spots]); self.pos = np.array([s[1] for s in spots])
        self.up = np.array([s[2] for s in spots])          # raw up card = canonical (ref suit 0 = clubs)
        self.hand = CI[0][np.array([s[3] for s in spots])]  # raw cards (n,5)
        self.rng = np.random.default_rng(seed)
        known = np.zeros((self.n, 24), bool)
        known[np.arange(self.n)[:, None], self.hand] = True; known[np.arange(self.n), self.up] = True
        self.unknown = np.array([np.flatnonzero(~k) for k in known])   # (n,18)
        self.cand = np.zeros(self.n, np.int64); self.acc = np.zeros(self.n, np.int64)
        self.net_slot = np.full(self.n, -1)

    def deals(self, sp, reps):
        """VGame with reps[i] random deals for spot sp[i]"""
        si = np.repeat(sp, reps); B = len(si)
        perm = np.argsort(self.rng.random((B, 18)), 1)
        cards = np.take_along_axis(self.unknown[si], perm, 1)
        hands = np.zeros((B, 4, 24), bool)
        pos = self.pos[si]; ar = np.arange(B)
        hands[ar[:, None], pos[:, None], self.hand[si]] = True
        k = 0
        for off in (1, 2, 3):
            seat = (pos + off) % 4
            hands[ar[:, None], seat[:, None], cards[:, 5 * k:5 * k + 5]] = True; k += 1
        return VGame(hands, self.up[si], np.zeros(B, np.int64)), si

    def prefix(self, g, si):
        """advance to the bidder's decision; returns mask of accepted deals"""
        pos = self.pos[si]; rnd = self.rnd[si]
        tphase = np.where(rnd == 1, 0, 2)
        alive = np.ones(g.B, bool)
        while True:
            at = (g.phase == tphase) & (g.to_act == pos)
            alive &= g.maker < 0
            mv = np.flatnonzero(alive & ~at)
            if not len(mv): return alive & at
            forced = (g.phase[mv] == 0) & (g.to_act[mv] == pos[mv])   # round-2 spot: bidder passes round 1
            f = mv[forced]
            if len(f): g.step(f, np.full(len(f), PASS))
            r = mv[~forced]
            for k in range(0, len(r), SUB):
                sl = r[k:k + SUB]
                o, m, ref = g.observe(sl)
                lg, _ = self.net(o, m)
                g.step(sl, canon_to_raw_v(lg.argmax(-1), ref))

    def sample(self, sp, q):
        """q deals per spot in sp consistent with everyone before the bidder passing;
        returns VGame advanced to the bidder's decision, and the spot index of each state"""
        need = np.full(len(sp), q); got_h, got_s = [], []
        P = self.P
        for attempt in range(60):
            live = np.flatnonzero(need > 0)
            if not len(live): break
            spl = sp[live]
            rate = (self.acc[spl] + 1) / (self.cand[spl] + 2)
            reps = np.minimum(np.ceil(need[live] / rate * 1.3).astype(int) + 8, 200000)
            # cap one attempt's total size
            while reps.sum() > 3_000_000: reps = np.maximum(reps // 2, 8)
            for lo_ in range(0, len(live), 64):
                li = live[lo_:lo_ + 64]; rp = reps[lo_:lo_ + 64]
                si = np.repeat(sp[li], rp); loc = np.repeat(li, rp)
                cards = np.take_along_axis(self.unknown[si],
                                           np.argsort(self.rng.random((len(si), 18)), 1), 1)
                pos = self.pos[si]; rnd = self.rnd[si]; up = self.up[si]
                ok = np.ones(len(si), bool)
                order_b = (pos - 1) % 4
                for off in (1, 2, 3):
                    seat = (pos + off) % 4
                    r = hand_rank(cards[:, 5 * (off - 1):5 * off])
                    before = (seat - 1) % 4 < order_b
                    p1 = P[0, seat, up, r]; p2 = P[1, seat, up, r]
                    ok &= np.where(rnd == 1, ~before | p1, p1 & (~before | p2))
                np.add.at(self.cand, si, 1); np.add.at(self.acc, si[ok], 1)
                idx = np.flatnonzero(ok)
                if not len(idx): continue
                l = loc[idx]
                first = np.r_[0, np.flatnonzero(np.diff(l)) + 1]
                rank_in = np.arange(len(l)) - np.repeat(first, np.diff(np.r_[first, len(l)]))
                keep = rank_in < need[l]
                idx, l = idx[keep], l[keep]
                got_h.append(cards[idx]); got_s.append(sp[l])
                np.subtract.at(need, l, 1)
        if not got_h: return None, np.array([], int)
        cards = np.concatenate(got_h); si = np.concatenate(got_s)
        B = len(si); ar = np.arange(B); pos = self.pos[si]
        hands = np.zeros((B, 4, 24), bool)
        hands[ar[:, None], pos[:, None], self.hand[si]] = True
        for off in (1, 2, 3):
            hands[ar[:, None], ((pos + off) % 4)[:, None], cards[:, 5 * (off - 1):5 * off]] = True
        g = VGame(hands, self.up[si], np.zeros(B, np.int64))
        tph = np.where(self.rnd[si] == 1, 0, 2)
        while True:
            mv = np.flatnonzero(~((g.phase == tph) & (g.to_act == pos)))
            if not len(mv): break
            g.step(mv, np.full(len(mv), PASS))
        return g, si

    def run(self):
        n = self.n; T = STAGES[-1]
        res = np.full((n, NSLOT, T), -128, np.int16)
        legal = np.zeros((n, NSLOT), bool)
        r1 = self.rnd == 1; r2 = ~r1
        legal[r1, 0] = True; legal[r1 & (self.pos != 2), 1] = True; legal[r1, 2] = True
        legal[r2 & (self.pos != 0), 0] = True; legal[r2, 3:9] = True
        active = legal.copy()
        active[r1 & (self.pos != 2), 2] = False; active[r2, 6:9] = False   # alone gated
        tried = active.copy()
        lo = 0
        for st, hi in enumerate(STAGES):
            sp = np.flatnonzero(active.sum(1) >= (1 if st == 0 else 2))
            if not len(sp): break
            g, si = self.sample(sp, hi - lo)
            if g is None: break
            # deal index within spot for this stage
            order = np.argsort(si, kind='stable')
            g = g.take(order); si = si[order]
            first = np.r_[0, np.flatnonzero(np.diff(si)) + 1]
            didx = lo + np.arange(len(si)) - np.repeat(first, np.diff(np.r_[first, len(si)]))
            if st == 0:   # the net's own choice at this spot (same observation for every deal)
                o, m, ref = g.observe(first)
                lg, _ = self.net(o, m)
                ra = canon_to_raw_v(lg.argmax(-1), ref)
                self.net_slot[si[first]] = [raw_to_slot(int(x)) for x in ra]
            # replicate each state for each active slot
            rows, slots = np.nonzero(active[si])
            gg = g.take(rows)
            gg.step(np.arange(gg.B), SLOT_RAW[slots])
            run_net(self.net, gg, np.arange(gg.B))
            bidder = self.pos[si[rows]] % 2
            pts = gg.pts[np.arange(gg.B), bidder] - gg.pts[np.arange(gg.B), 1 - bidder]
            res[si[rows], slots, didx[rows]] = pts
            lo = hi
            # race
            have = res > -128
            cnt = have.sum(2)
            mean = np.where(cnt > 0, np.where(have, res, 0).sum(2) / np.maximum(cnt, 1), -9)
            for i in sp:
                act = np.flatnonzero(active[i])
                b = act[np.argmax(mean[i, act])]
                for a in act:
                    if a == b: continue
                    c = have[i, b] & have[i, a]
                    d = (res[i, b, c] - res[i, a, c]).astype(float)
                    if len(d) < 2: continue
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    if d.mean() > Z * se and d.mean() > 0: active[i, a] = False
                # alone gate
                if st < len(STAGES) - 1:
                    for plain, al in ((1, 2), (3, 6), (4, 7), (5, 8)):
                        if legal[i, al] and not tried[i, al] and cnt[i, plain] > 0 and mean[i, plain] >= ALONE_GATE:
                            active[i, al] = True; tried[i, al] = True
        have = res > -128; cnt = have.sum(2)
        s1 = np.where(have, res, 0).sum(2); s2 = np.where(have, res.astype(float) ** 2, 0).sum(2)
        mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), np.nan)
        var = np.where(cnt > 1, (s2 - s1 ** 2 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1), np.nan)
        se = np.sqrt(var / np.maximum(cnt, 1))
        best = np.full(n, -1); runner = np.full(n, -1)
        margin = np.full(n, np.nan); margin_se = np.full(n, np.nan)
        net_gap = np.full(n, np.nan); net_gap_se = np.full(n, np.nan)
        for i in range(n):
            ev = np.where(cnt[i] > 0, mean[i], -np.inf)
            surv = np.flatnonzero(active[i] & (cnt[i] > 0))
            if not len(surv): continue
            b = surv[np.argmax(ev[surv])]; best[i] = b
            others = [a for a in np.flatnonzero(cnt[i] > 0) if a != b]
            def gap(a):
                c = have[i, b] & have[i, a]
                d = (res[i, b, c] - res[i, a, c]).astype(float)
                return d.mean(), (d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan)
            if others:
                r = max(others, key=lambda a: ev[a]); runner[i] = r
                margin[i], margin_se[i] = gap(r)
            ns = self.net_slot[i]
            if ns >= 0 and ns != b and cnt[i, ns] > 0: net_gap[i], net_gap_se[i] = gap(ns)
            elif ns == b: net_gap[i] = 0.0
        return dict(mean=mean, se=se, cnt=cnt, best=best, runner=runner, margin=margin,
                    margin_se=margin_se, net_slot=self.net_slot, net_gap=net_gap,
                    net_gap_se=net_gap_se, cand=self.cand, acc=self.acc, legal=legal)


if __name__ == "__main__":
    netp, wid, nw, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    maxc = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
    os.makedirs(out, exist_ok=True)
    net = NPNet(netp); spots = all_spots(); P = build_pass_table(net)
    nch = (len(spots) + CHUNK - 1) // CHUNK
    done = 0
    for c in range(nch):
        if c % nw != wid: continue
        f = os.path.join(out, f"chunk_{c:04d}.npz")
        if os.path.exists(f): continue
        if done >= maxc: break
        t = time.time()
        r = Chunk(net, spots[c * CHUNK:(c + 1) * CHUNK], seed=1000 + c, P=P).run()
        np.savez_compressed(f + ".tmp.npz", lo=c * CHUNK, **r); os.replace(f + ".tmp.npz", f)
        done += 1
        print(f"chunk {c}/{nch} {time.time() - t:.0f}s", flush=True)

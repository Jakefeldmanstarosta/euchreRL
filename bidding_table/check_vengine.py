"""Check vengine against engine.Game: same deals, greedy net, compare every observation,
legal mask and final points."""
import sys, os, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import Game, canon_to_raw
from npnet import NPNet
from vengine import VGame, net_step, canon_to_raw_v

def pygame(hands, up, dealer):
    g = Game.__new__(Game); g.rng = random.Random(0); g.record = False
    g.scores = [0, 0]; g.dealer = dealer; g.hand_log = []; g.games_finished = []
    Game.new_hand(g)
    g.hands = [set(np.flatnonzero(h)) for h in hands]; g.upcard = up
    return g

if __name__ == "__main__":
    net = NPNet(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rng = np.random.default_rng(1)
    perm = np.argsort(rng.random((N, 24)), 1)
    hands = np.zeros((N, 4, 24), bool)
    for p in range(4): hands[np.arange(N)[:, None], p, perm[:, 5 * p:5 * p + 5]] = True
    up = perm[:, 20]; dealer = rng.integers(0, 4, N)
    vg = VGame(hands, up, dealer)
    pg = [pygame(hands[i], int(up[i]), int(dealer[i])) for i in range(N)]
    pres = [None] * N; bad = 0; steps = 0
    while True:
        act = np.array([i for i in range(N) if pres[i] is None])
        if not len(act): break
        live = vg.phase[act] < 4
        o, m, ref = vg.observe(act[live]) if live.any() else (None, None, None)
        po_all = [pg[i].observe(True) for i in act]
        lv = np.flatnonzero(live)
        for k, i in zip(range(len(lv)), act[live]):
            po, pm, pr = po_all[lv[k]]
            if not (np.array_equal(po, o[k]) and np.array_equal(pm, m[k]) and pr == ref[k]):
                bad += 1
                if bad < 5:
                    d = np.flatnonzero(po != o[k]); print("obs mismatch game", i, "phase", pg[i].phase, d, np.flatnonzero(pm != m[k]))
        X = np.stack([p[0] for p in po_all]); M = np.stack([p[1] for p in po_all]); R = np.array([p[2] for p in po_all])
        logits, _ = net(X, M)
        a = canon_to_raw_v(logits.argmax(-1), R)
        for k, i in enumerate(act):
            r = pg[i].step(int(a[k]))
            if r is not None: pres[i] = r
        va = act[vg.phase[act] < 4]
        vg.step(va, a[vg.phase[act] < 4]); steps += len(act)
    ok = sum(1 for i in range(N) if tuple(vg.pts[i]) == tuple(pres[i]))
    print(f"{N} hands, {steps} steps, obs mismatches {bad}, points match {ok}/{N}")

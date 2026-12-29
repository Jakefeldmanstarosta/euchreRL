import random
import numpy as np
import torch, torch.nn as nn
from engine import *

class Net(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS_DIM, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                  nn.Linear(h, h), nn.ReLU())
        self.pi = nn.Linear(h, N_ACT); self.v = nn.Linear(h, 1)
    def forward(self, x, mask):
        z = self.body(x)
        logits = self.pi(z).masked_fill(~mask, -1e9)
        return logits, self.v(z).squeeze(-1)

def random_act(g):
    return random.choice(g.legal_raw())

TV = {5: 2.0, 4: 1.7, 3: 1.5, 1: 1.2, 0: 1.0}   # trump A,K,Q,10,9
def hand_strength(cards, t):
    sc = 0.0
    for c in cards:
        s, r = suit(c), rank(c)
        if r == J and s == t: sc += 3.1
        elif r == J and s == 3 - t: sc += 2.6
        elif s == t: sc += TV[r]
        elif r == 5: sc += 0.9
    return sc

def heuristic_act(g):
    s = g.to_act; h = g.hands[s]; legal = g.legal_raw()
    if g.phase == 0:
        t = suit(g.upcard); cards = set(h)
        if s == g.dealer:
            best = max(hand_strength((cards | {g.upcard}) - {c}, t) for c in cards)
            sc = best
        else:
            sc = hand_strength(cards, t)
            sc += 0.6 if (s % 2 == g.dealer % 2) else -0.6
        if s == (g.dealer + 2) % 4:
            return ORDER_ALONE if sc >= 9.5 else PASS
        if sc >= 9.5: return ORDER_ALONE
        return ORDER if sc >= 6.2 else PASS
    if g.phase == 1:
        t = g.trump
        non = [c for c in h if eff_suit(c, t) != t]
        if not non: return min(h, key=lambda c: power(c, t, t))
        cnt = {}
        for c in non: cnt[suit(c)] = cnt.get(suit(c), 0) + 1
        return min(non, key=lambda c: (rank(c) == 5, cnt[suit(c)], rank(c)))
    if g.phase == 2:
        up = suit(g.upcard)
        best = max((x for x in range(4) if x != up), key=lambda x: hand_strength(h, x))
        sc = hand_strength(h, best)
        if sc >= 9.5: return NAME_ALONE + best
        if sc >= 6.2 or s == g.dealer: return NAME + best
        return PASS
    t = g.trump
    if not g.trick:
        mine = g.team(g.maker) == g.team(s)
        trumps = [c for c in legal if eff_suit(c, t) == t]
        if mine and trumps and len(trumps) >= 2:
            return max(trumps, key=lambda c: power(c, t, t))
        aces = [c for c in legal if rank(c) == 5 and eff_suit(c, t) != t]
        if aces: return aces[0]
        return min(legal, key=lambda c: power(c, t, eff_suit(c, t)) + (100 if eff_suit(c, t) == t else 0))
    led = eff_suit(g.trick[0][1], t)
    cur = max(g.trick, key=lambda x: power(x[1], t, led))
    lowest = min(legal, key=lambda c: power(c, t, led) + (0 if power(c, t, led) else rank(c) * 0.01))
    if g.team(cur[0]) == g.team(s) and (len(g.trick) >= 2):
        return lowest
    curp = power(cur[1], t, led)
    winners = [c for c in legal if power(c, t, led) > curp]
    if winners: return min(winners, key=lambda c: power(c, t, led))
    return lowest

def nn_act_batch(net, games, memory=True, greedy=False):
    obs, masks, refs = zip(*[g.observe(memory) for g in games])
    x = torch.from_numpy(np.stack(obs)); m = torch.from_numpy(np.stack(masks))
    with torch.no_grad():
        logits, v = net(x, m)
    if greedy: a = logits.argmax(-1)
    else: a = torch.distributions.Categorical(logits=logits).sample()
    return a.numpy(), x, m, logits, v, refs

"""For every bidding decision in the logged games, replay the hand to that decision, swap
the action (call -> pass, pass -> the bot's own best call), and play the rest of the hand out
with the same network. Self-play is greedy and deterministic, so the actual hand is one branch
and the rollout is the exact other branch on the same deal. Output: one row per decision."""
import sys, os, random, pickle, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import *

TV = {5: 2.0, 4: 1.7, 3: 1.5, 1: 1.2, 0: 1.0}   # same scoring as agents.hand_strength
def hand_strength(cards, t):
    sc = 0.0
    for c in cards:
        s, r = suit(c), rank(c)
        if r == J and s == t: sc += 3.1
        elif r == J and s == 3 - t: sc += 2.6
        elif s == t: sc += TV[r]
        elif r == 5: sc += 0.9
    return sc
from npnet import NPNet, nn_act_batch

def replay(h, j):
    g = Game.__new__(Game); g.rng = random.Random(0); g.record = False
    g.scores = list(h['init']['scores']); g.dealer = h['init']['dealer']
    g.hand_log = []; g.games_finished = []
    Game.new_hand(g)
    g.hands = [set(x) for x in h['init']['hands']]; g.upcard = h['init']['upcard']
    g.kitty = list(h['init']['kitty'])
    for (s, a) in h['history'][:j]: g.step(a)
    return g

def best_call(net, g):
    """the net's preferred calling action (not alone, unless alone is forced)"""
    o, m, ref = g.observe(True)
    logits, _ = net(o[None], m[None]); lg = logits[0].copy()
    lg[PASS] = -1e9
    if g.phase == 0 and g.to_act != (g.dealer + 2) % 4: lg[ORDER_ALONE] = -1e9
    if g.phase == 2: lg[NAME_ALONE:NAME_ALONE + 4] = -1e9
    return canon_to_raw(int(lg.argmax()), ref)

def rollout(net, games):
    res = [None] * len(games); maker = [None] * len(games); alone = [None] * len(games)
    active = list(range(len(games)))
    while active:
        a, _, _, refs = nn_act_batch(net, [games[i] for i in active])
        nxt = []
        for i, ai, ref in zip(active, a, refs):
            g = games[i]
            if g.maker is not None: maker[i] = g.maker; alone[i] = g.alone
            r = g.step(canon_to_raw(int(ai), ref))
            if r is None: nxt.append(i)
            else: res[i] = r
        active = nxt
    return res, maker, alone

def feats(cards, t):
    tr = sorted([c for c in cards if eff_suit(c, t) == t], key=lambda c: -power(c, t, t))
    right = any(rank(c) == J and suit(c) == t for c in cards)
    left = any(rank(c) == J and suit(c) == 3 - t for c in cards)
    aces = sum(1 for c in cards if rank(c) == 5 and eff_suit(c, t) != t)
    voids = sum(1 for s in range(4) if s != t and not any(eff_suit(c, t) == s for c in cards))
    top = power(tr[0], t, t) if tr else 0
    return len(tr), int(right) + int(left), aces, voids, top, [cname(c) for c in tr]

def outcome(pts, maker, me):
    """result from me's team view: points diff, and who called / how it went"""
    t = me % 2
    d = pts[t] - pts[1 - t]
    if maker is None: who = 'none'
    else: who = 'us' if maker % 2 == t else 'them'
    return d, who

if __name__ == "__main__":
    model, inp, out = sys.argv[1], sys.argv[2], sys.argv[3]
    check = int(os.environ.get("CHECK", 300))
    net = NPNet(model); H = pickle.load(open(inp, "rb"))
    rows, alt_games = [], []
    chk_games, chk_expect = [], []
    t0 = time.time()
    for hi, h in enumerate(H):
        d = h['init']['dealer']; up = h['init']['upcard']
        g = replay(h, 0)
        j = 0
        for (s, a) in h['history']:
            if g.phase not in (0, 2): break
            legal = g.legal_raw()
            pos = (s - d) % 4; rnd = 1 if g.phase == 0 else 2
            if PASS in legal:
                called = a != PASS
                alt = PASS if called else best_call(net, g)
                callact = a if called else alt
                if rnd == 1:
                    t = suit(up); cards = sorted(g.hands[s])
                    if pos == 0:   # dealer: hand after picking up and dropping the weakest card
                        cards = max(([c for c in cards if c != x] + [up] for x in cards),
                                    key=lambda cs: hand_strength(cs, t))
                else:
                    t = (callact - NAME_ALONE) if callact >= NAME_ALONE else (callact - NAME)
                    cards = sorted(g.hands[s])
                ntr, nbow, aces, voids, top, trumps = feats(cards, t)
                alone = callact == ORDER_ALONE or callact >= NAME_ALONE or (rnd == 1 and pos == 2)
                ad, awho = outcome(h['pts'], h['maker'], s)
                rows.append(dict(hand=hi, seat=s, pos=pos, rnd=rnd, called=called, alone=alone,
                                 ntr=ntr, nbow=nbow, aces=aces, voids=voids, top=top, trumps=trumps,
                                 strength=round(hand_strength(cards, t), 2),
                                 cards=[cname(c) for c in sorted(g.hands[s])], upcard=cname(up),
                                 trump=SUITS[t], score_us=h['init']['scores'][s % 2],
                                 score_them=h['init']['scores'][1 - s % 2],
                                 actual_diff=ad, actual_who=awho,
                                 maker_tricks=(h['maker_tricks'] if called else None)))
                c = replay(h, j); c.step(alt); alt_games.append((len(rows) - 1, c))
                if len(chk_games) < check:
                    cc = replay(h, j); cc.step(a); chk_games.append(cc); chk_expect.append((h['pts'], s))
            g.step(a); j += 1
    # roll out in chunks
    B = 4096
    for k in range(0, len(alt_games), B):
        chunk = alt_games[k:k + B]
        res, mk, al = rollout(net, [c for _, c in chunk])
        for (ri, _), r, m, aa in zip(chunk, res, mk, al):
            row = rows[ri]; dd, who = outcome(r, m, row['seat'])
            row['alt_diff'] = dd; row['alt_who'] = who
    res, _, _ = rollout(net, chk_games)
    ok = sum(1 for r, (p, s) in zip(res, chk_expect) if tuple(r) == tuple(p))
    json.dump(dict(check_ok=ok, check_n=len(chk_games)), open(out + ".check.json", "w"))
    pickle.dump(rows, open(out, "wb"))
    print(len(rows), "decisions", f"determinism check {ok}/{len(chk_games)}", round(time.time() - t0), "s", flush=True)

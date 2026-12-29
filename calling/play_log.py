"""Self-play with the final network (greedy, as in the earlier 12,000-game logs), recording
every hand's full deal and action history so any bidding decision can be replayed."""
import sys, os, random, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import *
from npnet import NPNet, nn_act_batch

class RGame(Game):
    def new_hand(self):
        super().new_hand()
        self.init = dict(hands=[sorted(h) for h in self.hands], upcard=self.upcard,
                         kitty=list(self.kitty), dealer=self.dealer, scores=list(self.scores))
    def _score(self):
        init, hist = self.init, list(self.history)
        n0 = len(self.hand_log)
        res = super()._score()
        rec = self.hand_log[n0]; rec['init'] = init; rec['history'] = hist
        return res

def play(net, n_games, seed, n_par=256):
    rng = random.Random(seed)
    games = [RGame(random.Random(rng.random()), record=True) for _ in range(n_par)]
    while sum(len(g.games_finished) for g in games) < n_games:
        a, _, _, refs = nn_act_batch(net, games)
        for g, ai, ref in zip(games, a, refs): g.step(canon_to_raw(int(ai), ref))
    return [h for g in games for h in g.hand_log]

if __name__ == "__main__":
    model, n_games, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    net = NPNet(model); t = time.time()
    H = play(net, n_games, seed)
    for h in H: h.pop('tricks', None)
    pickle.dump(H, open(out, "wb"))
    print(len(H), "hands", round(time.time() - t), "s", flush=True)

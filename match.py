"""Play matches between agent types. agent spec: ('random',), ('heur',), ('nn', net, memory)"""
import random, time
import numpy as np, torch
from engine import *
from agents import *

def play_match(team_agents, n_games, n_par=256, seed=0, record=False):
    """team_agents[0] plays seats 0,2; team_agents[1] seats 1,3. Returns team0 win rate, games."""
    rng = random.Random(seed)
    games = [Game(random.Random(rng.random()), record=record) for _ in range(n_par)]
    done = 0
    while sum(len(g.games_finished) for g in games) < n_games:
        groups = {0: [], 1: []}
        for g in games: groups[g.to_act % 2].append(g)
        for t in (0, 1):
            ag = team_agents[t]; gs = groups[t]
            if not gs: continue
            if ag[0] == 'nn':
                a, *_r, refs = nn_act_batch(ag[1], gs, memory=ag[2], greedy=True)
                for g, ai, ref in zip(gs, a, refs): g.step(canon_to_raw(int(ai), ref))
            else:
                f = random_act if ag[0] == 'random' else heuristic_act
                for g in gs: g.step(f(g))
    res = [w for g in games for w in g.games_finished]
    return 1 - np.mean(res), games

if __name__ == "__main__":
    t = time.time()
    wr, games = play_match([('heur',), ('random',)], 2000)
    print("heur vs random win rate", wr, time.time() - t)

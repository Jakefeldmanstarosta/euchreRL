"""Benchmark: net_it2 vs random and rules-based agents. Usage: python3 bench.py 2000"""
import sys, types, random, time
import numpy as np
t=types.ModuleType('torch'); nn=types.ModuleType('torch.nn'); nn.Module=object; t.nn=nn
sys.modules['torch']=t; sys.modules['torch.nn']=nn
sys.path.insert(0,'.')
from engine import *
import agents
from npnet import NPNet, nn_act_batch
net=NPNet('./net_it2.pt')
def match(a0,a1,n,seed,npar=256):
    rng=random.Random(seed); gs=[Game(random.Random(rng.random())) for _ in range(npar)]
    ag=[a0,a1]
    while sum(len(g.games_finished) for g in gs)<n:
        for tm in (0,1):
            grp=[g for g in gs if g.to_act%2==tm]
            if not grp: continue
            if ag[tm]=='nn':
                a,_,_,refs=nn_act_batch(net,grp,True)
                for g,ai,r in zip(grp,a,refs): g.step(canon_to_raw(int(ai),r))
            else:
                f=agents.random_act if ag[tm]=='random' else agents.heuristic_act
                for g in grp: g.step(f(g))
    res=[w for g in gs for w in g.games_finished]
    return 1-np.mean(res), len(res)
N=int(sys.argv[1]); t0=time.time()
for a0,a1 in [('nn','random'),('nn','heur'),('heur','random')]:
    wr,n=match(a0,a1,N,7); se=(wr*(1-wr)/n)**.5
    print(f"{a0} vs {a1}: {wr:.3f} +- {1.96*se:.3f} over {n} games", round(time.time()-t0))

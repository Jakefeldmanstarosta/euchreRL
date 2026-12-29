"""Fresh-deal check of disagreements: the table's best bid was picked as the top of noisy
averages, which flatters it. Replay a random sample of spots where the net disagrees on new
deals, best vs net choice only, to get an unbiased size of the net's loss.
Usage: verify.py NET TABLE WORKER N_WORKERS N_SPOTS OUT"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import build_table as b
from npnet import NPNet

ACT = ['pass', 'order', 'order_alone', 'name_opp', 'name_off1', 'name_off2',
       'alone_opp', 'alone_off1', 'alone_off2']
if __name__ == "__main__":
    netp, tab, wid, nw, nsp, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    d = pd.read_csv(tab, dtype={'up': str}, usecols=['round', 'seat', 'best', 'net_choice', 'net_agrees', 'freq_weight', 'close'])
    dis = d[~d.net_agrees]
    pick = dis.sample(nsp, weights='freq_weight', random_state=7, replace=False).index.values
    pick = np.sort(pick)[wid::nw]
    net = NPNet(netp); P = b.build_pass_table(net); spots = b.all_spots()
    ch = b.Chunk(net, [spots[i] for i in pick], seed=99 + wid, P=P)
    g, si = ch.sample(np.arange(len(pick)), 300)
    best = np.array([ACT.index(x) for x in d.best.values[pick]])
    netc = np.array([ACT.index(x) for x in d.net_choice.values[pick]])
    res = {}
    for name, slots in (('best', best), ('net', netc)):
        gg = g.take(np.arange(g.B))
        gg.step(np.arange(gg.B), b.SLOT_RAW[slots[si]])
        b.run_net(net, gg, np.arange(gg.B))
        bid = ch.pos[si] % 2
        res[name] = gg.pts[np.arange(gg.B), bid] - gg.pts[np.arange(gg.B), 1 - bid]
    diff = res['best'] - res['net']
    per = pd.DataFrame(dict(row=pick[si], diff=diff)).groupby('row')['diff'].agg(['mean', 'std', 'count'])
    per.to_csv(out)
    print(len(per), 'spots, mean fresh gain', per['mean'].mean().round(3))

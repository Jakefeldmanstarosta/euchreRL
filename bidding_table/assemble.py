"""Join the chunk files from build_table.py into bidding_table.csv.gz (one row per spot)."""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_table as b

RANKS = ['9', 'T', 'J', 'Q', 'K', 'A']
SEAT = {0: 'dealer', 1: 'left', 2: 'partner', 3: 'right'}
ACT = ['pass', 'order', 'order_alone', 'name_opp', 'name_off1', 'name_off2',
       'alone_opp', 'alone_off1', 'alone_off2']
SUITCOL = ['up_suit', 'opp', 'off1', 'off2']


def holding(hand, s):
    return ''.join(RANKS[c % 6] for c in sorted(hand, key=lambda c: -(c % 6)) if c // 6 == s) or '-'


def main(chunk_dir, out):
    spots = b.all_spots()
    parts = []
    for f in sorted(glob.glob(os.path.join(chunk_dir, 'chunk_*.npz'))):
        r = np.load(f); lo = int(r['lo']); n = len(r['best'])
        sp = spots[lo:lo + n]
        d = pd.DataFrame(dict(
            round=[s[0] for s in sp], seat=[SEAT[s[1]] for s in sp],
            up=[RANKS[s[2]] for s in sp]))
        for k, col in enumerate(SUITCOL):
            d[col] = [holding(s[3], k) for s in sp]
        # trump count if the up suit is trump (round 1) incl. left bower; bowers held
        d['n_up_trump'] = [sum(1 for c in s[3] if c // 6 == 0 or c == 6 + 2) for s in sp]
        for k, a in enumerate(ACT):
            ok = r['cnt'][:, k] > 0
            d['ev_' + a] = np.where(ok, r['mean'][:, k], np.nan).round(3)
        for k, a in enumerate(ACT):
            ok = r['cnt'][:, k] > 0
            d['se_' + a] = np.where(ok, r['se'][:, k], np.nan).round(3)
        for k, a in enumerate(ACT):
            d['n_' + a] = r['cnt'][:, k]
        d['best'] = [ACT[x] for x in r['best']]
        d['runner_up'] = [ACT[x] if x >= 0 else '' for x in r['runner']]
        d['margin'] = r['margin'].round(3); d['margin_se'] = r['margin_se'].round(3)
        d['close'] = d.margin < 2 * d.margin_se
        d['net_choice'] = [ACT[x] for x in r['net_slot']]
        d['net_agrees'] = d.best == d.net_choice
        d['net_loss'] = r['net_gap'].round(3); d['net_loss_se'] = r['net_gap_se'].round(3)
        d['reach_rate'] = (r['acc'] / np.maximum(r['cand'], 1)).round(4)
        d['mult'] = [s[4] for s in sp]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df['freq_weight'] = (df.mult * df.reach_rate).round(4)
    df.to_csv(out, index=False, compression='gzip')
    print(len(df), 'rows ->', out)
    return df


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

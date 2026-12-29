"""Summaries of bidding_table.csv.gz for the results doc. Spots are weighted by freq_weight
(how often the spot comes up in self-play: suit-fold multiplicity x chance the bidding reaches it)."""
import sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1], dtype={'up': str})
w = d.freq_weight
CALLS1 = {'order', 'order_alone'}
d['tbl_call'] = d.best != 'pass'
d['net_call'] = d.net_choice != 'pass'
d['tbl_alone'] = d.best.str.contains('alone')
d['net_alone'] = d.net_choice.str.contains('alone')
SEATS = ['left', 'partner', 'right', 'dealer']

def wmean(x, wt): return (x * wt).sum() / wt.sum() if wt.sum() > 0 else np.nan

def trumps_named(r):
    """round 2: trumps held in the suit the table names (incl. left bower)"""
    if not r.best.startswith(('name', 'alone')): return np.nan
    s = r.best.split('_')[1]
    col = {'opp': 'opp', 'off1': 'off1', 'off2': 'off2'}[s]
    h = r[col] if r[col] != '-' else ''
    # left bower = jack of the same color suit: opp<->up_suit, off1<->off2
    partner = {'opp': 'up_suit', 'off1': 'off2', 'off2': 'off1'}[s]
    return len(h) + ('J' in str(r[partner]))

def best_suit_trumps(r):
    """round 2: most trumps the hand would hold in any nameable suit"""
    best = 0
    for s, p in (('opp', 'up_suit'), ('off1', 'off2'), ('off2', 'off1')):
        h = r[s] if r[s] != '-' else ''
        best = max(best, len(h) + ('J' in str(r[p])))
    return best

r1 = d[d['round'] == 1].copy(); r2 = d[d['round'] == 2].copy()
r1['tr'] = r1.n_up_trump + np.where(r1.seat == 'dealer', 1, 0)   # dealer counts the up card
r1['right'] = r1.up_suit.str.contains('J') | ((r1.seat == 'dealer') & (r1.up == 'J'))
r1['left'] = r1.opp.str.contains('J')
r1['aces'] = sum((r1[c] != '-') & r1[c].str.startswith('A') for c in ('off1', 'off2')) + \
    (r1.opp.str.startswith('A'))
r2['tr'] = r2.apply(best_suit_trumps, axis=1) if len(r2) else []

print("=== Round 1: share of hands where the table orders up, by seat and trumps held"
      " (dealer counts the up card) ===")
t = r1.groupby(['seat', 'tr']).apply(lambda g: pd.Series(dict(call=wmean(g.tbl_call, g.freq_weight),
                                                              net=wmean(g.net_call, g.freq_weight),
                                                              alone=wmean(g.tbl_alone, g.freq_weight),
                                                              n=len(g))))
print((t[['call', 'net', 'alone']] * 100).round(0).unstack(0).reindex(columns=SEATS, level=1).to_string())

print("\n=== Round 1, 2 trumps: order-up share by top trump and off aces ===")
x = r1[r1.tr == 2].copy()
x['top'] = np.where(x.right, 'right', np.where(x.left, 'left', 'no bower'))
t = x.groupby(['seat', 'top', 'aces']).apply(lambda g: wmean(g.tbl_call, g.freq_weight) * 100)
print(t.round(0).unstack([1, 2]).reindex(SEATS).to_string())

print("\n=== Round 1, 3 trumps: order-up share by top trump and off aces ===")
x = r1[r1.tr == 3].copy()
x['top'] = np.where(x.right, 'right', np.where(x.left, 'left', 'no bower'))
t = x.groupby(['seat', 'top', 'aces']).apply(lambda g: wmean(g.tbl_call, g.freq_weight) * 100)
print(t.round(0).unstack([1, 2]).reindex(SEATS).to_string())

if len(r2):
  print("\n=== Round 2: share where the table names a suit, by seat and most trumps in any nameable suit ===")
  t = r2.groupby(['seat', 'tr']).apply(lambda g: pd.Series(dict(call=wmean(g.tbl_call, g.freq_weight),
                                                              net=wmean(g.net_call, g.freq_weight),
                                                              alone=wmean(g.tbl_alone, g.freq_weight))))
  print((t * 100).round(0).unstack(0).reindex(columns=SEATS, level=1).to_string())
  named = r2[r2.best.str.startswith(('name', 'alone'))]
  print("round 2 named suit, weighted share:",
      (named.groupby(named.best.str.split('_').str[1]).freq_weight.sum() / named.freq_weight.sum()).round(3).to_dict())

print("\n=== Net vs table ===")
for (rnd, seat), g in d.groupby(['round', 'seat']):
    dis = ~g.net_agrees
    real = dis & ~g.close
    print(f"r{rnd} {seat:8s} spots {len(g):6d} agree {wmean(g.net_agrees, g.freq_weight)*100:5.1f}%"
          f"  clear disagreements {wmean(real, g.freq_weight)*100:5.1f}%"
          f"  net loss/decision {wmean(g.net_loss.fillna(0), g.freq_weight):.3f}")
print(f"all: agree {wmean(d.net_agrees, w)*100:.1f}%, clear disagreements {wmean(~d.net_agrees & ~d.close, w)*100:.1f}%,"
      f" net loss/decision {wmean(d.net_loss.fillna(0), w):.3f}")
def kind(r):
    if r.net_agrees: return 'agree'
    if r.best == 'pass': return 'net calls, table passes'
    if r.net_choice == 'pass': return 'net passes, table calls'
    if r.tbl_alone and not r.net_alone: return 'table goes alone, net does not'
    if r.net_alone and not r.tbl_alone: return 'net goes alone, table does not'
    return 'different suit'
d['kind'] = d.apply(kind, axis=1)
dd = d[d.kind != 'agree']
t = dd.groupby(['round', 'kind']).apply(lambda g: pd.Series(dict(
    share_of_decisions=g.freq_weight.sum() / d[d['round'] == g.name[0]].freq_weight.sum() * 100,
    clear_share=(g.freq_weight * ~g.close).sum() / d[d['round'] == g.name[0]].freq_weight.sum() * 100,
    avg_loss=wmean(g.net_loss.fillna(0), g.freq_weight))))
print(t.round(2).to_string())
print("\nbiggest clear net mistakes (most common first):")
m = d[~d.net_agrees & ~d.close & (d.net_loss > 0.3)].sort_values('freq_weight', ascending=False)
print(m[['round', 'seat', 'up', 'up_suit', 'opp', 'off1', 'off2', 'best', 'net_choice', 'net_loss', 'net_loss_se']].head(15).to_string())
print("\nprecision: margin_se median", d.margin_se.median().round(3), "close share", wmean(d.close, w).round(3),
      "min samples per evaluated action", d[[c for c in d.columns if c.startswith("n_") and c != "n_up_trump"]].replace(0, np.nan).min().min())

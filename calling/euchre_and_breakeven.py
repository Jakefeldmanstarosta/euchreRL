import pandas as pd, numpy as np
pd.set_option('display.width',250)
df=pd.read_pickle('/mnt/project-files/euchre/calling/decisions.pkl')
calls=df[df.called].copy()
calls['light']=calls.ntr<=2
print('light share of calls', calls.light.mean().round(3))
for nm,d in [('all',calls),('light',calls[calls.light]),('3+',calls[~calls.light])]:
    print(nm, len(d), 'make',d.made.mean().round(3),'euch',d.euch.mean().round(3),'gain',d.gain.mean().round(3),'+-',(d.gain.std()/np.sqrt(len(d))).round(3))
# euchre by ntr and seat
print(pd.crosstab(calls.ntr, calls.seat, values=calls.euch, aggfunc='mean').round(3)*100)
print(pd.crosstab(calls.ntr, calls.seat).to_string())
# light calls by seat: make, euch, avg pts when made, ev_pass, breakeven
for seat,d in calls[calls.light].groupby('seat'):
    if len(d)<300: continue
    W=d[d.made].actual_diff.mean(); P=d.ev_pass.mean()
    be=(P+2)/(W+2)
    print(f"{seat:22s} n={len(d):6d} make={d.made.mean():.3f} W={W:.2f} evPass={P:.2f} breakeven={be:.3f} evCall={d.ev_call.mean():.2f} gain={d.gain.mean():.2f}+-{d.gain.std()/np.sqrt(len(d)):.2f}")
# euchred light calls: what would passing have given
e=calls[calls.light & calls.euch]
print('euchred light calls', len(e), 'mean pass-branch result', e.ev_pass.mean().round(2), 'share where passing would also lose points', (e.ev_pass<0).mean().round(3), 'share where passing gives -2 or worse',(e.ev_pass<=-2).mean().round(3))
print(e.alt_who.value_counts(normalize=True).round(3))
# pass branch for light calls: who calls and outcome
l=calls[calls.light]
print('light calls, if they had passed: who named trump'); print(l.alt_who.value_counts(normalize=True).round(3))
print(l.groupby('alt_who').ev_pass.mean().round(2))
# by seat
for seat,d in l.groupby('seat'):
    if len(d)<300: continue
    vc=d.alt_who.value_counts(normalize=True)
    print(seat, {k:round(v,3) for k,v in vc.items()}, 'them-call pass result', round(d[d.alt_who=='them'].ev_pass.mean(),2))

import pandas as pd, numpy as np
pd.set_option('display.width',250)
df=pd.read_pickle('/mnt/project-files/euchre/calling/decisions.pkl')
def tab(d, keys, minn=150):
    g=d.groupby(keys)
    out=pd.DataFrame({'n':g.size(),'call%':100*g.called.mean(),
      'evC':g.ev_call.mean(),'evP':g.ev_pass.mean()})
    c=d[d.called].groupby(keys)
    out['calls']=c.size(); out['make%']=100*c.made.mean(); out['euch%']=100*c.euch.mean()
    out['gain|called']=c.gain.mean()
    p=d[~d.called].groupby(keys); out['gain|passed']=p.gain.mean()
    out['gain']=out.evC-out.evP
    return out[out.n>=minn].round(2)
for seat in ['dealer r1','left of dealer r2',"dealer's partner r2",'right of dealer r2','left of dealer r1',"dealer's partner r1",'right of dealer r1']:
    print('=====',seat)
    print(tab(df[df.seat==seat],['ntr','nbow','aces']).to_string())

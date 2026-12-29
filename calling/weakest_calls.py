import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
df=pd.read_pickle('/mnt/project-files/euchre/calling/decisions.pkl')
calls=df[df.called]
# weakest calls by trump signature + aces, per seat, min 80 calls
g=calls.groupby(['seat','tsig','aces'])
t=pd.DataFrame({'calls':g.size(),'make%':100*g.made.mean(),'euch%':100*g.euch.mean(),'str':g.strength.mean(),'gain':g.gain.mean(),'gse':g.gain.std()/np.sqrt(g.size()),'alone%':100*g.alone.mean()})
allg=df.groupby(['seat','tsig','aces']).called.agg(['size','mean'])
t=t.join(allg.rename(columns={'size':'n','mean':'callrate'}))
t=t[t.calls>=80].sort_values('str')
for seat in t.index.get_level_values(0).unique():
    s=t.loc[seat]
    print('====',seat); print(s.head(14).round(2).to_string())

import pickle, pandas as pd, numpy as np
import glob
rows=[r for f in sorted(glob.glob('/tmp/cf_*.pkl')) for r in pickle.load(open(f,'rb'))]  # outputs of counterfactual.py
df=pd.DataFrame(rows)
df['ev_call']=np.where(df.called, df.actual_diff, df.alt_diff)
df['ev_pass']=np.where(df.called, df.alt_diff, df.actual_diff)
df['gain']=df.ev_call-df.ev_pass
POS={1:'left of dealer',2:"dealer's partner",3:'right of dealer',0:'dealer'}
df['seat']=df.pos.map(POS)+' r'+df.rnd.astype(str)
df['made']=df.maker_tricks>=3
df['euch']=df.maker_tricks<3
df['march']=df.maker_tricks==5
def sig(r):
    m={'J':None}
    out=[]
    for i,c in enumerate(r['trumps']):
        rk=c[:-1]; s=c[-1]
        if rk=='J': out.append('R' if s==r['trump'] else 'L')
        else: out.append(rk)
    return ' '.join(out) if out else '-'
df['tsig']=df.apply(sig,axis=1)
df.to_pickle('/mnt/project-files/euchre/calling/decisions.pkl')
print(len(df))
calls=df[df.called]
print('calls',len(calls), 'euch %',round(100*calls.euch.mean(),1), 'march%', round(100*calls.march.mean(),1))
g=df.groupby('seat').agg(n=('called','size'),call=('called','mean'))
gc=calls.groupby('seat').agg(calls=('called','size'),made=('made','mean'),euch=('euch','mean'),march=('march','mean'),ev_call=('ev_call','mean'),ev_pass=('ev_pass','mean'),gain=('gain','mean'),alone=('alone','mean'))
print(g.join(gc).round(3).to_string())
# pass value by seat (all decisions)
print(df.groupby('seat').agg(ev_pass_all=('ev_pass','mean'),ev_call_all=('ev_call','mean')).round(3))

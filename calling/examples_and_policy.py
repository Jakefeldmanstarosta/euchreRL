import pandas as pd, numpy as np, random
pd.set_option('display.width',250)
df=pd.read_pickle('/mnt/project-files/euchre/calling/decisions.pkl')
SY={'C':'♣','D':'♦','H':'♥','S':'♠'}
def pc(c): return c[:-1]+SY[c[-1]]
picks=[('dealer r1','10 9',1),('dealer r1','Q 9',1),('left of dealer r2','10 9',1),('left of dealer r2','L 9',0),("dealer's partner r2",'Q 9',1),('left of dealer r1','R 10 9',0),("dealer's partner r1",'R A 10',0),('right of dealer r1','R Q 10',0)]
rng=random.Random(7)
for seat,ts,ac in picks:
    d=df[(df.seat==seat)&(df.tsig==ts)&(df.aces==ac)&df.called&df.made]
    idx=rng.sample(list(d.index),2)
    for i in idx:
        r=df.loc[i]
        print(seat,'|',ts,'+',ac,'ace |',' '.join(pc(c) for c in r.cards),'| up',pc(r.upcard),'| trump',SY[r.trump],'| tricks',r.maker_tricks,'| pass would give',r.ev_pass, '| alone',r.alone)
# score context: light call rate dealer r1 & left r2 by opponent score
d=df[(df.ntr==2)&(df.nbow==0)]
d=d.assign(opp=pd.cut(d.score_them,[-1,5,7,8,9],labels=['0-5','6-7','8','9']), own=pd.cut(d.score_us,[-1,5,7,8,9],labels=['0-5','6-7','8','9']))
for seat in ['dealer r1','left of dealer r2']:
    s=d[d.seat==seat]
    print(seat,'2 trump no bower call rate by opponent score', s.groupby('opp',observed=True).called.mean().round(3).to_dict(), 'by own score', s.groupby('own',observed=True).called.mean().round(3).to_dict())
# bot policy vs bucket oracle
keys=['seat','ntr','nbow','aces']
g=df.groupby(keys)
b=pd.DataFrame({'evC':g.ev_call.mean(),'evP':g.ev_pass.mean(),'n':g.size()})
b['best']=b[['evC','evP']].max(axis=1)
df2=df.join(b[['best']],on=keys)
df2['bot']=np.where(df2.called,df2.ev_call,df2.ev_pass)
print('bot value per decision',df2.bot.mean().round(4),'bucket-rule value',df2.best.mean().round(4),'always pass',df2.ev_pass.mean().round(4))
for seat,s in df2.groupby('seat'): print(seat, round(s.bot.mean()-s.best.mean(),3))

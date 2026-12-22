"""Frozen-policy block bootstrap, shuffled-pair test, and ensemble ablation."""
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as ap
from scipy.special import expit,logit
d=np.load('pairs.npz')
Y,ids=d['Y'],d['ids']
p=pd.read_csv('predictions.csv')
s=pd.read_csv('settings.csv')
rng=np.random.default_rng(274)
rows=[];st=[];ab=[]
for f in range(5):
    a=p[p.fold==f]
    z=[np.load(f'block{f}_{k}.npz') for k in [13,31,73]]
    t=np.mean([m['t'] for m in z],0)
    i=z[0]['te']
    assert np.array_equal(ids[i],a.id)
    y=Y[i]
    def loss(x):return ((x-y)**2).mean(1)
    for rate in [0,.1,.25,.5,.75,1]:
        for k in range(20 if rate else 1):
            ix=rng.permutation(len(i))[:round(rate*len(i))]
            h=t[:,1].copy()
            h[ix]=h[np.roll(ix,1)]
            r=(t[:,0]+h)/2
            st.append([f,rate,k,loss(r).mean(),ap(y,r)])
    for rate in [.1,.25,.5,.75]:
        n=round(rate*len(i))
        def mask(key):
            m=np.zeros(len(i));m[np.argsort(-a[key].values)[:n]]=1
            return m
        g=a.gain.values
        for key in ['Post','Gain','Entropy','Disagree','Texture']:
            for other in ['Random','Entropy','Disagree']:
                v=(mask(key)-(n/len(i) if other=='Random' else mask(other)))*g
                for block in np.unique(ids[i]//50):
                    sel=ids[i]//50==block
                    rows.append([f,rate,key,other,block,v[sel].sum(),sel.sum()])
    for k in ['rgb','tac','equal','tuned']:
        h={'rgb':t[:,0],'tac':t[:,1],'equal':t.mean(1),'tuned':a.filter(regex='^fused_').values}[k]
        for j in np.unique(ids[i]//50):
            use=ids[i]//50==j
            ab.append([f,k,j,loss(h)[use].sum(),use.sum()])
stress=pd.DataFrame(st,columns='fold fraction rep Brier mAP'.split())
stress.to_csv('mismatch.csv',index=False)
print(stress.groupby('fraction')[['Brier','mAP']].mean())
rng=np.random.default_rng(2026)
def interval(a):
    draws=[]
    for f,x in a.groupby('fold'):
        n=x.n.values;v=x.val.values
        idx=rng.integers(0,len(n),size=(5000,len(n)))
        draws.append(v[idx].sum(1)/n[idx].sum(1))
    return [np.mean([x.val.sum()/x.n.sum() for _,x in a.groupby('fold')]),*np.quantile(np.mean(draws,0),[.025,.975])]
r=pd.DataFrame(rows,columns='fold budget policy ref block val n'.split())
b=pd.DataFrame([[*k,*interval(x)] for k,x in r.groupby(['budget','policy','ref'])],columns='budget policy ref delta lo hi'.split())
b.to_csv('intervals.csv',index=False)
print(b[(b.policy.isin(['Post','Gain']))&(b.budget==.25)].round(6))
q=pd.DataFrame(ab,columns='fold model block val n'.split())
for name in ['rgb','tac','tuned']:
    base=q[q.model==name].copy()
    base.val-=q[q.model=='equal'].val.values
    print(name,interval(base))
print('negative',np.mean(p.gain<0))
print(pd.read_csv('ap.csv').groupby('model').mean().loc[['Vision','Touch','Equal']].T.round(3))
print(pd.read_csv('routes.csv').query('budget==.25').pivot(index='fold',columns='policy',values='Brier').round(5))

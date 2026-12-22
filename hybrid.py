"""Exploratory follow-up. Cross-model reliability and per-label gain regression."""
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import average_precision_score as ap,roc_auc_score,f1_score
from scipy.stats import spearmanr
d=np.load('pairs.npz')
Y=d['Y'];ids=d['ids']
out=[];scores=[];preds=[];diagnostics=[]
for f in range(5):
    et=np.load(f'base{f}.npz')
    nets=[np.load(f'block{f}_{s}.npz') for s in (13,31,73)]
    va,te=nets[0]['va'],nets[0]['te']
    def inputs(key):
        a=np.stack([n[key] for n in nets])
        r=a[:,:,0].mean(0)
        tree=et['ExtraTrees_visual'+('_v' if key=='v' else '')]
        full=et['ExtraTrees_both'+('_v' if key=='v' else '')]
        before=(r+tree)/2
        after=(full+a.mean((0,2)))/2
        return before,after,np.c_[before,before*(1-before),a[:,:,0].std(0),abs(tree-r)]
    v,u,x=inputs('v')
    t,h,z=inputs('t')
    def loss(p):return ((Y[te]-p)**2).mean(1)
    for k,p,q in [('BlendRGB',v,t),('BlendFull',u,h)]:
        grid=np.arange(.05,1,.05)
        cut=grid[np.argmax([f1_score(Y[va],p>=c,average=None) for c in grid],axis=0)]
        scores.append([f,k,ap(Y[te],q),roc_auc_score(Y[te],q),f1_score(Y[te],q>=cut,average='macro'),loss(q).mean()])
    g=(Y[va]-v)**2-(Y[va]-u)**2
    actual=loss(t)-loss(h)
    def fit(x,z,y):
        model=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=15,max_features=.7,random_state=24).fit(x,y)
        a=model.predict(z)
        return a.mean(1) if a.ndim==2 else a
    policies={'Global':fit(x,z,g.mean(1)),'Vector':fit(x,z,g),'NoGap':fit(x[:,:30],z[:,:30],g),
              'Gap':z[:,30:].mean(1),'Entropy':-(t*np.log(t)+(1-t)*np.log(1-t)).mean(1),'Oracle':actual}
    for j,i in enumerate(te):preds.append([ids[i],f,loss(t)[j],actual[j],*[p[j] for p in policies.values()]])
    for k,p in policies.items():
        diagnostics.append([f,k,spearmanr(p,actual).statistic])
        for rate in [0,.1,.25,.5,.75,1]:
            n=round(rate*len(te));idx=np.argsort(-p)[:n]
            q=t.copy();q[idx]=h[idx]
            out.append([f,k,rate,loss(q).mean(),ap(Y[te],q)])
    for rate in [0,.1,.25,.5,.75,1]:
        out.append([f,'Random',rate,loss(t).mean()-round(rate*len(te))/len(te)*actual.mean(),np.nan])
m=pd.DataFrame(scores,columns='fold model mAP AUROC F1 Brier'.split())
m.to_csv('blend.csv',index=False)
print(m.groupby('model').mean())
b=pd.DataFrame(out,columns='fold policy budget Brier mAP'.split())
b.to_csv('blend_routes.csv',index=False)
print(b.pivot_table(index='policy',columns='budget',values='Brier').round(6))
a=pd.DataFrame(preds,columns=['id','fold','loss','gain',*policies])
a.to_csv('blend_predictions.csv',index=False)
print(pd.DataFrame(diagnostics,columns=['fold','policy','rho']).groupby('policy').mean())
rng=np.random.default_rng(445)
rows=[]
for rate in [.1,.25,.5,.75]:
 for key in ['Vector','Global','NoGap']:
    for ref in ['Random','Gap','Entropy','NoGap','Global']:
        dif=[];boots=[]
        for f,x in a.groupby('fold'):
            n=round(rate*len(x))
            def select(k):
                mask=np.zeros(len(x));mask[np.argsort(-x[k].values)[:n]]=1
                return mask
            e=(select(key)-(n/len(x) if ref=='Random' else select(ref)))*x.gain.values
            dif.append(e.mean())
            group=pd.DataFrame(dict(v=e,g=x.id.values//50)).groupby('g').v.agg(['sum','size'])
            ix=rng.integers(len(group),size=(5000,len(group)))
            boots.append(group['sum'].values[ix].sum(1)/group['size'].values[ix].sum(1))
        rows.append([rate,key,ref,np.mean(dif),*np.quantile(np.mean(boots,0),[.025,.975]),*dif])
c=pd.DataFrame(rows,columns='budget policy ref delta lo hi d0 d1 d2 d3 d4'.split())
c.to_csv('blend_ci.csv',index=False)
print(c.query('budget==.25 and policy=="Vector"').round(6).to_string(index=False))

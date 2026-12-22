"""All tuning uses the rotating validation fold. Test labels score policies only."""
import numpy as np,pandas as pd,optuna
from sklearn.metrics import average_precision_score as ap,f1_score,roc_auc_score
from sklearn.ensemble import ExtraTreesRegressor
from scipy.special import expit,logit
from scipy.stats import spearmanr
from pathlib import Path
from time import perf_counter
optuna.logging.set_verbosity(optuna.logging.WARNING)
d=np.load('pairs.npz')
Y,ids,labels=[d[k] for k in ['Y','ids','labels']]
X=np.load('features.npy')
seeds=[13,31,73]
metrics=[];results=[];tuning=[];params=[];individual=[];truth=[];thresholds=[]
def err(p,y):return ((p-y)**2).mean(1)
def score(f,k,te,va,v,t):
    grid=np.arange(.05,.96,.05)
    z=np.stack([f1_score(Y[va],v>=h,average=None,zero_division=0) for h in grid])
    cut=grid[z.argmax(0)]
    thresholds.append([f,k,*cut])
    metrics.append([f,k,ap(Y[te],t),roc_auc_score(Y[te],t),f1_score(Y[te],t>=cut,average='macro'),err(t,Y[te]).mean()])
    individual.append([f,k,*ap(Y[te],t,average=None)])
def feats(a):
    p=a.mean(0)[:,0].clip(1e-6,1-1e-6)
    h=-p*np.log(p)-(1-p)*np.log(1-p)
    u=a[:,:,0].std(0)
    return np.c_[p,h,u,h.mean(1),u.mean(1)]
for f in range(5):
    base=np.load(f'base{f}.npz')
    for mode in ['random','block']:
        z=np.load(f'{mode}{f}_13.npz')
        tr,va,te=[z[k] for k in ['tr','va','te']]
        for j,name in enumerate(['RGB','Tac']):
            score(f,mode+name,te,va,z['v'][:,j],z['t'][:,j])
    assert not set(ids[tr]//50)&set(ids[te]//50)
    for key in base.files:
        if key.endswith('_p'):
            k=key[:-2]
            score(f,k,te,va,base[k+'_v'],base[k])
    models=[np.load(f'block{f}_{s}.npz') for s in seeds]
    V,T=[np.stack([m[n] for m in models]) for n in ['v','t']]
    v,t=V.mean(0),T.mean(0)
    for j,name in enumerate(['Vision','Touch']):
        score(f,name,te,va,v[:,j],t[:,j])
    score(f,'Equal',te,va,v.mean(1),t.mean(1))
    def fuse(x,w,temp):
        return expit(logit(np.clip(x[:,0]*(1-w)+x[:,1]*w,1e-6,1-1e-6))/temp)
    def objective(trial):
        w=trial.suggest_float('w',0,1)
        temp=trial.suggest_float('temp',.6,1.6)
        return err(fuse(v,w,temp),Y[va]).mean()
    study=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=24+f))
    study.enqueue_trial(dict(w=.5,temp=1.))
    study.optimize(objective,n_trials=60)
    for r in study.trials:tuning.append([f,r.number,*r.params.values(),r.value])
    w,temp=study.best_params.values()
    vf,tf=fuse(v,w,temp),fuse(t,w,temp)
    score(f,'Tuned',te,va,vf,tf)
    score(f,'NoTemp',te,va,fuse(v,w,1),fuse(t,w,1))
    # A free, temperature-calibrated RGB baseline prevents attributing calibration to contact.
    grid=np.linspace(.6,1.6,101)
    tc=min(grid,key=lambda q:err(fuse(v,0,q),Y[va]).mean())
    vr,rgb=fuse(v,0,tc),fuse(t,0,tc)
    score(f,'CalRGB',te,va,vr,rgb)
    gain=err(vr,Y[va])-err(vf,Y[va])
    actual=err(rgb,Y[te])-err(tf,Y[te])
    FV,FT=feats(V),feats(T)
    start=perf_counter()
    def reg(a,b):
        m=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=15,max_features=.7,random_state=24).fit(a,gain)
        return m.predict(b)
    a=reg(FV,FT)
    b=reg(np.c_[FV,X[va,0]],np.c_[FT,X[te,0]])
    c=reg(X[va,0],X[te,0])
    params.append([f,len(tr),len(va),len(te),w,temp,tc,spearmanr(b,actual).statistic,perf_counter()-start])
    policies={'Entropy':FT[:,-2],'Disagree':FT[:,-1],'Post':a,'Texture':c,'Gain':b,'Oracle':actual}
    for ix,i in enumerate(te):
        truth.append([ids[i],f,err(rgb[ix:ix+1],Y[i:i+1])[0],actual[ix],*[p[ix] for p in policies.values()],*Y[i],*rgb[ix],*tf[ix]])
    for rate in [0,.1,.25,.5,.75,1]:
        n=round(rate*len(te))
        for key,p in policies.items():
            use=np.argsort(-p)[:n]
            r=rgb.copy()
            r[use]=tf[use]
            results.append([f,key,rate,n,err(r,Y[te]).mean(),ap(Y[te],r)])
        results.append([f,'Random',rate,n,err(rgb,Y[te]).mean()-n/len(te)*actual.mean(),np.nan])
def save(n,rows,cols):
    df=pd.DataFrame(rows,columns=cols)
    df.to_csv(n+'.csv',index=False)
    return df
m=save('metrics',metrics,'fold model mAP AUROC F1 Brier'.split())
print(m.groupby('model').mean().round(5))
r=save('routes',results,'fold policy budget count Brier mAP'.split())
print(r.pivot_table(index='policy',columns='budget',values='Brier').round(6))
print(save('settings',params,'fold train val test w temp rgb_temp rho fit_seconds'.split()).round(4))
save('search',tuning,'fold trial w temp Brier'.split())
save('ap',individual,['fold','model',*labels])
save('thresholds',thresholds,['fold','model',*labels])
save('predictions',truth,['id','fold','rgb_loss','gain',*policies,*labels,*['rgb_'+k for k in labels],*['fused_'+k for k in labels]])

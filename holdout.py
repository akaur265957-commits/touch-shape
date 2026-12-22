"""Single, fixed replication on the 46 release test pairs. Do not use to select a model."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler
import cv2,torch
from torch import nn
# reuse the exact feature and training functions from sibling scripts
from common import read,features,fit
root=Path(sys.argv[1])
a=pd.read_csv(root/'test.csv')
a['tactile']=a.url.str.replace('rgb','tac')
data=np.load('pairs.npz')
labels=data['labels']
ids=a.url.str.extract(r'(\d+)').astype(int).values.ravel()
assert len(set(ids)&set(data['ids']))==0 and len(ids)==46
X=np.array([read(row,root) for row in a[['url','tactile']].values])
H=np.array([[features(img) for img in pair] for pair in X])
H=np.concatenate([np.load('features.npy'),H])
images=np.concatenate([data['X'],X])
y=np.array([[int(k in [w.strip() for w in c.split(',')]) for k in labels] for c in a.caption])
Y=np.r_[data['Y'],y]
te=np.arange(len(Y)-46,len(Y))
fold=np.load('block0_13.npz')
va=fold['va']
tr=np.setdiff1d(np.arange(len(Y)-46),va)
Z=[fit(tr,va,te,seed,images,Y) for seed in (13,31,73)]
def tree(j,key):
    x=H[:,0] if j==0 else H.reshape(len(Y),-1)
    x=StandardScaler().fit(x[tr]).transform(x)
    leaf=int(np.load('base0.npz')['ExtraTrees_'+key+'_p'])
    model=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=leaf,random_state=24,n_jobs=4).fit(x[tr],Y[tr])
    return [np.stack([t[:,1] for t in model.predict_proba(x[ix])],1) for ix in (va,te)]
tv=tree(0,'visual')
tf=tree(1,'both')
def inputs(j):
    p=np.stack([z[j] for z in Z])
    r=p[:,:,0].mean(0)
    b=(tv[j]+r)/2
    h=(tf[j]+p.mean((0,2)))/2
    return b,h,np.c_[b,b*(1-b),p[:,:,0].std(0),abs(tv[j]-r)]
v,u,x=inputs(0)
b,h,z=inputs(1)
model=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=15,max_features=.7,random_state=24).fit(x,(Y[va]-v)**2-(Y[va]-u)**2)
g=model.predict(z).mean(1)
def loss(q):return ((q-y)**2).mean(1)
r=b.copy()
idx=np.argsort(-g)[:12]
r[idx]=h[idx]
print('counts',y.sum(0))
for k,q in [('RGB',b),('Full',h),('Vector',r)]:
    print(k,ap(y,q),loss(q).mean())
print('random',loss(b).mean()+12/46*(loss(h).mean()-loss(b).mean()))
pd.DataFrame(dict(id=ids,RGB=loss(b),Full=loss(h),Vector=loss(r),score=g,selected=np.isin(np.arange(46),idx))).to_csv('holdout.csv',index=False)

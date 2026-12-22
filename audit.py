"""Test ID dependence, transfer, and repeatability. No changes to fitted models."""
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as ap
from scipy.spatial.distance import cdist
from scipy.special import logit,expit
d=np.load('pairs.npz')
Y,ids,L=d['Y'],d['ids'],d['labels']
X=np.load('features.npy')
print('all negative',sum(Y.sum(1)==0),'counts',Y.sum(0),'mean',Y.sum(1).mean())
rng=np.random.default_rng(24)
def jac(a,b):return (a*b).sum(1)/np.maximum(1,np.maximum(a,b).sum(1))
print('Jaccard',jac(Y[1:],Y[:-1]).mean(),jac(Y,Y[rng.permutation(len(Y))]).mean())
print('corr extremes')
r=np.corrcoef(Y.T);print([(L[i],L[j],round(r[i,j],3)) for i,j in zip(*np.where(np.triu(abs(r),1)>.25))])
rows=[]
for mode,seeds in [('block',[13,31,73]),('random',[13])]:
 for seed in seeds:
    for f in range(5):
        z=np.load(f'{mode}{f}_{seed}.npz')
        tr,te=z['tr'],z['te']
        closest=np.min(abs(ids[te,None]-ids[tr]),1)
        a=X[:,0]
        b=(a-a[tr].mean(0))/a[tr].std(0)
        dist=cdist(b[te],b[tr]).min(1)
        rows.append([mode,seed,f,ap(Y[te],z['t'][:,0]),ap(Y[te],z['t'][:,1]),ap(Y[te],z['t'].mean(1)),np.mean(closest==1),np.median(dist),z['seconds'],z['h'].argmin()+1,*z['h']])
df=pd.DataFrame(rows,columns='mode seed fold rgb tac equal adjacent distance seconds epoch'.split()+[f'e{i+1}' for i in range(15)])
df.to_csv('seeds.csv',index=False)
print(df.groupby(['mode','seed']).mean().iloc[:,:8].round(4).to_string())
print('seconds',df.seconds.sum())
print('per fold')
print(df[df.seed==13].iloc[:,:8].round(4).to_string(index=False))
print('top labels count by fold')
print([Y[np.load(f'block{f}_13.npz')['te']].sum(0).tolist() for f in range(5)])

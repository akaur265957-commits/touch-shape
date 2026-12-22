"""Generate data, tune on validation objects and evaluate frozen policies."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation
import csv, itertools
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
rng=np.random.default_rng(6312)
N=362
i=np.arange(N)
z=1-(2*i+1)/N
a=i*np.pi*(3-np.sqrt(5))
U=np.c_[np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z]
F=ConvexHull(U).simplices
dot=np.clip(U@U.T,-1,1)
dist=np.arccos(dot)
def shape(k):
    v=U@Rotation.random(random_state=rng).as_matrix()
    axes=rng.uniform(.68,1.32,3)
    p=[2,5,2,2][k]
    r=np.sum(abs(v/axes)**p,axis=1)**(-1/p)
    if k==2:
        r*=1+.15*np.cos(3*np.arctan2(v[:,1],v[:,0]))*(1-v[:,2]**2)
    if k==3:
        for j in range(4):
            r*=1+(-1)**j*.32*np.exp((dot[rng.integers(N)]-1)/.045)
    return r/r.mean()
groups=np.r_[np.tile(np.arange(3),200),np.tile(np.arange(3),16),np.tile(np.arange(4),40)]
Y=np.array([shape(k) for k in groups])
noise=rng.normal(size=Y.shape)
np.savez_compressed('data.npz',directions=U,faces=F,radius=Y,family=groups,noise=noise)
mu=Y[:600].mean(0)
E=np.cov(Y[:600].T)
def prior(w,l):
    return (1-w)*E+w*np.trace(E)/N*np.exp((dot-1)/l**2)
def trial(idx,K,mode,lam=0,s=.02):
    y=Y[idx]
    C=K.copy()
    m=mu.copy()
    path=[]
    travel=0
    gen=np.random.default_rng(idx)
    near=np.full(N,4.)
    for t in range(32):
        if t==0: j=0
        elif mode=='random': j=gen.choice(np.flatnonzero(near>1e-6))
        else:
            if mode=='fps': score=near.copy()
            elif mode=='var': score=C.diagonal().copy()
            else:
                score=np.einsum('ij,ij->i',C,C)/(C.diagonal()+s*s)
                score/=1+lam*dist[path[-1]]
            score[path]=-1
            j=score.argmax()
        if t: travel+=dist[path[-1],j]
        path.append(int(j))
        near=np.minimum(near,dist[j])
        col=C[j].copy()
        gain=col/(col[j]+s*s)
        m+=gain*(y[j]+s*noise[idx,j]-m[j])
        C-=np.outer(gain,col)
        if t+1 in (4,8,16,24,32):
            yield t+1,np.sqrt(np.mean((m-y)**2)),travel,m.copy(),path.copy(),np.sqrt(C.diagonal().clip(0))
def chamfer(x,y):
    A=x[:,None]*U
    B=y[:,None]*U
    return .5*(cKDTree(A).query(B)[0].mean()+cKDTree(B).query(A)[0].mean())
def tune():
    grid=[]
    for w,l in [(0,.5)]+list(itertools.product([.05,.2,.5,1],[.22,.45,.8])):
        K=prior(w,l)
        vals=np.array([[r[1] for r in trial(i,K,'ivr')] for i in range(600,648)])
        grid.append([w,l,vals.mean(),*vals.mean(0)])
    np.savetxt('grid.csv',grid,delimiter=',',header='weight,length,mean,b4,b8,b16,b24,b32',comments='')
    return min(grid[1:-3],key=lambda x:x[2])[:2],min(grid[-3:],key=lambda x:x[2])[:2]
def main():
    mix,rbf=tune()
    print(mix,rbf,flush=True)
    methods={'Random':(*mix,'random',0),'FPS':(*mix,'fps',0),'Variance':(*mix,'var',0),
             'RBF':(*rbf,'ivr',0),'Empirical':(0,.5,'ivr',0),'Hybrid':(*mix,'ivr',0),
             'Cost025':(*mix,'ivr',.25),'Cost1':(*mix,'ivr',1),'Cost4':(*mix,'ivr',4)}
    with open('results.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow('method,id,family,sigma,budget,rmse,travel,chamfer,coverage,path'.split(','))
        for name,(w,l,mode,lam) in methods.items():
            K=prior(w,l)
            for s in [.02,.005,.06]:
                for i in range(648,len(Y)):
                    for b,e,d,m,path,std in trial(i,K,mode,lam,s):
                        out.writerow([name,i,groups[i],s,b,e,d,chamfer(m,Y[i]),np.mean(abs(m-Y[i])<=1.96*std),' '.join(map(str,path))])
            print(name,flush=True)
if __name__=='__main__': main()

"""Sequential Bayesian model averaging with and without adaptive routing."""
from run import *
from scipy.special import softmax
train=[Y[:600][groups[:600]==k] for k in range(3)]
means=np.array([x.mean(0) for x in train])
cov=np.array([.95*np.cov(x.T)+.05*prior(1,.22) for x in train])
def adapt(i,s,route,lam=0):
    M,C=means.copy(),cov.copy()
    logp=np.zeros(3)
    travel=0
    path=[]
    for t in range(32):
        p=softmax(logp)
        if t==0: j=0
        elif route is not None: j=route[t]
        else:
            delta=M-p@M
            H=np.einsum('k,kij->ij',p,C)+(delta.T*p)@delta
            score=np.einsum('ij,ij->i',H,H)/(H.diagonal()+s*s)
            score/=1+lam*dist[path[-1]]
            score[path]=-1
            j=int(score.argmax())
        if t: travel+=dist[path[-1],j]
        path.append(j)
        v=C[:,j,j]+s*s
        err=Y[i,j]+s*noise[i,j]-M[:,j]
        logp-=.5*(np.log(v)+err**2/v)
        col=C[:,j].copy()
        g=col/v[:,None]
        M+=g*err[:,None]
        C-=g[:,:,None]*col[:,None,:]
        p=softmax(logp)
        m=p@M
        std=np.sqrt(p@(C.diagonal(axis1=1,axis2=2)+(M-m)**2))
        yield t+1,np.sqrt(np.mean((m-Y[i])**2)),travel,m,path.copy(),std,p
if __name__=='__main__':
    with open('adaptive.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow('method,id,family,sigma,budget,rmse,travel,chamfer,coverage,path,p0,p1,p2'.split(','))
        for s in [.02,.005,.06]:
            fixed=list(trial(648,prior(.05,.22),'ivr',0,s))[-1][4]
            for name,route,lam in [('Fixed',fixed,0),('Adaptive',None,0),('Short',None,1)]:
                for i in range(648,len(Y)):
                    for b,e,d,m,path,std,p in adapt(i,s,route,lam):
                        if b in (4,8,16,24,32):
                            out.writerow([name,i,groups[i],s,b,e,d,chamfer(m,Y[i]),np.mean(abs(m-Y[i])<=1.96*std),' '.join(map(str,path)),*p])
                print(name,s,flush=True)

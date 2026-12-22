import numpy as np,cv2,time
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score as ap
from scipy.special import expit
from threadpoolctl import threadpool_limits
threadpool_limits(1)
d=np.load('pairs.npz')
Y=d['Y']
def features(x):
    g=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(float)/255
    f=[]
    for a in [*np.moveaxis(x/255,2,0),g]:
        f.extend(np.percentile(a,[5,25,50,75,95]))
        f.extend([a.mean(),a.std()])
    for k in (1,2,4,8,16):
        a=g.reshape(64//k,k,64//k,k).mean((1,3))
        for axis in (0,1):
            b=np.abs(np.diff(a,axis=axis))
            f.extend([b.mean(),b.std(),np.percentile(b,90)])
    return f
X=np.array([[features(x) for x in pair] for pair in d['X']])
np.save('features.npy',X)
for f in range(5):
    z=np.load(f'block{f}_13.npz')
    tr,va,te=[z[k] for k in ('tr','va','te')]
    results={}
    for j,name in [(0,'visual'),(1,'touch'),(2,'both')]:
        x=X[:,j] if j<2 else X.reshape(len(Y),-1)
        x=StandardScaler().fit(x[tr]).transform(x)
        for method,params in [('ExtraTrees',[5,1]),('SVM',[1,10])]:
            best=-1
            for p in params:
                if method=='SVM':
                    m=OneVsRestClassifier(SVC(C=p,cache_size=500)).fit(x[tr],Y[tr])
                    pred=lambda a:expit(m.decision_function(a))
                else:
                    m=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=p,random_state=24,n_jobs=4).fit(x[tr],Y[tr])
                    pred=lambda a:np.stack([r[:,1] for r in m.predict_proba(a)],1)
                v=pred(x[va])
                score=ap(Y[va],v)
                key=method+'_'+name
                results[key+str(p)]=score
                if score>best:
                    best=score
                    results[key]=pred(x[te])
                    results[key+'_v']=v
                    results[key+'_p']=p
            print(f,key,best,flush=True)
    np.savez(f'base{f}.npz',**results)

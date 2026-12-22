"""Supervised mining of fixed-route signatures and missing-value evaluation."""
from run import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
D=pd.read_csv('adaptive.csv')
rows=[]
for b in (4,8,16,24,32):
    q=D[(D.method=='Fixed')&(D.budget==b)&(D.sigma==.02)&(D.family!=3)]
    path=list(map(int,q.path.iloc[0].split()))
    X=(Y+.02*noise)[:,path]
    def fit(name,c):
        clf=make_pipeline(StandardScaler(),SVC(C=c)) if name=='SVM' else RandomForestClassifier(n_estimators=150,max_depth=c,random_state=42)
        return clf.fit(X[:600],groups[:600])
    test=q.id.to_numpy()
    preds={'Mixture':q[['p0','p1','p2']].values.argmax(1)}
    for name,grid in [('SVM',[.1,1,10,100]),('RF',[3,6,12,None])]:
        models=[fit(name,c) for c in grid]
        vals=[f1_score(groups[600:648],m.predict(X[600:648]),average='macro') for m in models]
        j=np.argmax(vals)
        preds[name]=models[j].predict(X[test])
        print(b,name,grid[j],np.round(vals,3))
    for name,pred in preds.items():
        y=groups[test]
        rows.append([b,name,accuracy_score(y,pred),f1_score(y,pred,average='macro'),*confusion_matrix(y,pred).ravel()])
out=pd.DataFrame(rows,columns=['budget','model','accuracy','macroF1']+[f'n{i}{j}' for i in range(3) for j in range(3)])
print(out.round(4).to_string(index=False))
out.to_csv('classification.csv',index=False)
from adaptive import adapt
fixed=list(trial(648,prior(.05,.22),'ivr'))[-1][4]
rows=[]
for i in range(648,808):
    for name,seq in [('Adaptive',adapt(i,.02,None)),('Fixed',adapt(i,.02,fixed)),('Short',adapt(i,.02,None,1)),('FPS',trial(i,prior(.05,.22),'fps'))]:
        for b,e,d,m,path,*_ in seq:
            if b in (8,16,32):
                residual=np.delete(m-Y[i],path)
                rows.append([i,name,b,np.sqrt(np.mean(residual**2))])
df=pd.DataFrame(rows,columns=['id','method','budget','missing_rmse'])
df.to_csv('missing.csv',index=False)
print(df.pivot_table(index='method',columns='budget',values='missing_rmse'))

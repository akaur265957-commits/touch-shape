import numpy as np,pandas as pd
d=np.load('pairs.npz')
X=np.load('features.npy')
a=pd.DataFrame(X.reshape(len(X),-1),columns=[m+str(i) for m in ['v','t'] for i in range(58)])
b=pd.DataFrame(d['Y'].astype(int),columns=d['labels'])
b.insert(0,'id',d['ids'])
pd.concat([b,a],axis=1).to_csv('SSVTP_features.csv',index=False,float_format='%.9g')
np.savez('targets.npz',ids=d['ids'],labels=d['labels'],Y=d['Y'])
print('shape',a.shape)
for f in range(5):
    base=np.load(f'base{f}.npz')
    print(f,{k:int(base[k]) for k in base.files if k.endswith('_p')})

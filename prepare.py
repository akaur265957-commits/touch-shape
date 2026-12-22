"""Extract paired RGB and tactile arrays from the TVL SSVTP release."""
import sys,cv2,pandas as pd,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
root=Path(sys.argv[1])
d=pd.read_csv(root/'train_clean.csv').dropna().copy()
d['id']=d.url.str.extract(r'(\d+)').astype(int)
d=d.sort_values('id')
labels=['fabric','lined','hard','smooth','flat','soft','grainy','patterned','deformable','woven']
Y=np.array([[int(k in set(w.strip() for w in s.split(','))) for k in labels] for s in d.caption],np.float32)
cv2.setNumThreads(1)
def read(row):
    out=[]
    for j,name in enumerate(row):
        x=cv2.imread(str(root/name),cv2.IMREAD_REDUCED_COLOR_4 if not j else cv2.IMREAD_COLOR)
        assert x is not None,name
        h,w=x.shape[:2]
        # retain all pixels, fixed aspect ratio per modality
        out.append(cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA)[:,:,::-1])
    return out
with ThreadPoolExecutor(6) as pool:
    X=np.array(list(pool.map(read,d[['url','tactile']].values)))
np.savez('pairs.npz',X=X,Y=Y,ids=d.id.values,labels=labels)
print(X.shape,Y.sum(0),flush=True)
print([np.unique(X[:,j].reshape(len(X),-1),axis=0).shape for j in range(2)])

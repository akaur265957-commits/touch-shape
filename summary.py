import pandas as pd, numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
d=pd.concat([pd.read_csv(f+'.csv') for f in ['results','adaptive']])
a=d[d.sigma==.02]
b=a[a.budget==32]
print(a.pivot_table(index='method',columns='budget',values='rmse').round(4))
print(b.groupby('method')[['travel','chamfer','coverage']].mean().round(4))
print(b.pivot_table(index='method',columns='family',values='rmse').round(4))
print(d[d.budget==32].pivot_table(index='method',columns='sigma',values='rmse').round(4))
rng=np.random.default_rng(42)
for t in (8,16,32):
 p=a[a.budget==t].pivot(index='id',columns='method',values='rmse')
 for x,y in [('Adaptive','Fixed'),('Short','Adaptive'),('Adaptive','Empirical'),('Hybrid','FPS')]:
    v=(p[x]-p[y]).values
    print(t,x,y,np.round([v.mean(),*np.percentile(rng.choice(v,(5000,len(v))).mean(1),[2.5,97.5]),(v<0).mean()],5))
print(b[b.method=='Short'].groupby('family')[['coverage','p0','p1','p2']].mean())
print(b.groupby('method').path.nunique())

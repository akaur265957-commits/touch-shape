"""Run from project folder. Reconstruct key metrics without images, GPU or fitting."""
import numpy as np,pandas as pd
d=pd.read_csv('SSVTP_features.csv')
p=pd.read_csv('blend_predictions.csv')
r=pd.read_csv('blend_routes.csv')
assert d.shape==(4537,127) and d.id.is_unique and not d.isna().any().any()
assert sorted(p.id)==sorted(d.id)
assert p.groupby(p.id//50).fold.nunique().max()==1
for row in r.itertuples():
    a=p[p.fold==row.fold]
    n=round(row.budget*len(a))
    gain=a.gain.mean()*n if row.policy=='Random' else a.nlargest(n,row.policy).gain.sum()
    assert abs(row.Brier-(a.loss.mean()-gain/len(a)))<1e-6
print(r.pivot_table(index='policy',columns='budget',values='Brier').round(6))
s=pd.read_csv('holdout.csv')
assert set(s.id).isdisjoint(set(p.id)) and s.selected.sum()==12
assert np.allclose(np.where(s.selected,s.Full,s.RGB),s.Vector)
print('Checked all 210 fold/policy/budget scores and 46 held-out decisions.')
print(s[['RGB','Full','Vector']].mean())

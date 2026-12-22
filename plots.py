from adaptive import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
d=pd.concat([pd.read_csv(x+'.csv') for x in ['results','adaptive']])
assert len(d)==28800 and not d.duplicated(['id','method','budget','sigma']).any()
a=d[d.sigma==.02]
b=a[a.budget==32]
colors=['#007d78','#cb5230','#425988','#ae7e1b','#6c607e']
def save(n):
 plt.tight_layout(pad=.35)
 plt.savefig(n+'.png',dpi=260)
 plt.close()
def mesh(ax,r,title,path=[]):
 V=U*r[:,None]
 T=V[F]
 norm=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
 norm*=np.sign((norm*T[:,0]).sum(1))[:,None]
 norm/=np.linalg.norm(norm,axis=1)[:,None]
 order=T[:,:,2].mean(1).argsort()
 light=np.maximum(0,norm@[-.45,.5,.72])
 ax.add_collection(PolyCollection(T[order,:,:2],facecolors=(np.array([.05,.3,.4])+light[:,None]*[.5,.55,.45])[order],edgecolors='#153744',linewidths=.17))
 for j in path:
    if U[j,2]>0: ax.plot(*V[j,:2],'o',color='#f8a52c',ms=3)
 ax.set(xlim=(-1.55,1.55),ylim=(-1.55,1.55),aspect='equal')
 ax.set_title(title,fontsize=9,pad=0)
 ax.axis('off')
fig,axs=plt.subplots(1,4,figsize=(6.7,1.85))
for j,title in enumerate(['Ellipsoid','Rounded box','Three lobes','Local relief']):
 mesh(axs[j],Y[648+j],title)
save('objects')
fig,axs=plt.subplots(2,4,figsize=(6.7,3.42))
for ax,i in zip(axs,[649,775]):
 mesh(ax[0],Y[i],'Target '+str(i))
 seq=list(adapt(i,.02,None,1))
 for k,j in enumerate([8,16,32]):
    t,e,_,m,path,*_=seq[j-1]
    mesh(ax[k+1],m,f'{t} taps / {e:.3f}',path)
save('cases')
fig,axs=plt.subplots(1,2,figsize=(6.7,2.55))
for name,c in zip(['Adaptive','Short','Fixed','Hybrid','Random'],colors):
 v=a[a.method==name].groupby('budget').rmse.mean()
 axs[0].plot(v.index,v,'o-',ms=3,label=name,color=c)
axs[0].legend(frameon=False,fontsize=8)
axs[0].set(xlabel='Contacts',ylabel='Mean radial RMSE',xticks=v.index)
for k,name in enumerate(['Adaptive','Fixed','FPS','Short']):
 v=b[b.method==name].groupby('family').rmse.mean()
 axs[1].bar(np.arange(4)+.19*(k-1.5),v,width=.18,label=name,color=colors[k])
axs[1].set(xticks=range(4),xticklabels=['Ellipsoid','Box','Lobes','Relief'],ylabel='RMSE at 32 contacts')
axs[1].legend(frameon=False,fontsize=8)
save('curves')
fig,ax=plt.subplots(figsize=(3.25,2.32))
for n,x in b.groupby('method'):
 if n in ['Fixed','Variance','RBF','Random']: continue
 r=x.rmse.mean()
 h=x.travel.mean()
 ax.scatter(h,r,color=colors[0],s=20)
 ax.annotate(n,(h,r),xytext=(-12,5 if n!='Cost1' else 8),textcoords='offset points',fontsize=8)
ax.set(xlim=(10,61),ylim=(.028,.0376),ylabel='RMSE',xlabel='Cumulative angle (rad)')
save('cost')
fig,ax=plt.subplots(figsize=(3.25,2.25))
for k,n in enumerate(['Ellipsoid','Box','Lobes','Relief']):
 vals=Y[648+k::4]
 ax.scatter(vals.std(1),np.mean(abs(vals-vals[:,dot.argmin(1)]),1),s=10,alpha=.7,label=n,color=colors[k])
ax.set(xlabel='Within-object radial SD',ylabel='Opposite-ray gap')
ax.legend(frameon=False,fontsize=7,ncol=2)
save('eda')

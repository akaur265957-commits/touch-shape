"""Run from the directory containing pairs.npz. Output predictions are out of sample."""
import torch, numpy as np, time
from torch import nn
from sklearn.model_selection import GroupKFold,KFold
from pathlib import Path
torch.set_num_threads(3)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=True
device='cuda' if torch.cuda.is_available() else 'cpu'
d=np.load('pairs.npz')
X=torch.tensor(d['X'],device=device).permute(0,1,4,2,3).float()/255
Y=torch.tensor(d['Y'],device=device)
ids=d['ids']
print(device,flush=True)
def net():
    layers=[]
    c=3
    for k in (16,32,64,96):
        layers.extend([nn.Conv2d(c,k,3,2,1,bias=False),nn.BatchNorm2d(k),nn.SiLU()])
        c=k
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(c,10))
def fit(tr,va,te,seed):
    torch.manual_seed(seed)
    models=nn.ModuleList([net(),net()]).to(device)
    opt=torch.optim.AdamW(models.parameters(),lr=.003,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,15)
    tr,va,te=[torch.as_tensor(z,device=device) for z in (tr,va,te)]
    mean=X[tr].mean((0,3,4),keepdim=True)
    std=X[tr].std((0,3,4),keepdim=True)
    xx=(X-mean)/std
    def forward(ix,aug=False):
        x=xx[ix]
        if aug:
            if torch.rand(1).item()<.5:x=x.flip(4)
            if torch.rand(1).item()<.5:x=x.flip(3)
        return torch.stack([m(x[:,j]) for j,m in enumerate(models)],1)
    def loss(z,i):
        return nn.functional.binary_cross_entropy_with_logits(z,Y[i,None].expand_as(z))
    history=[]
    for epoch in range(15):
        models.train()
        for i in tr[torch.randperm(len(tr),device=device)].split(128):
            opt.zero_grad(set_to_none=True)
            l=loss(forward(i,True),i)
            l.backward()
            opt.step()
        sch.step()
        models.eval()
        with torch.no_grad():
            z=torch.cat([forward(i) for i in va.split(128)])
            history.append(loss(z,va).item())
            if history[-1]==min(history):
                pred=z.sigmoid().cpu().numpy(),torch.cat([forward(i) for i in te.split(128)]).sigmoid().cpu().numpy()
    return *pred,history
for mode in ['block','random']:
    folds=list(GroupKFold(5,shuffle=True,random_state=24).split(ids,groups=ids//50)) if mode=='block' else list(KFold(5,shuffle=True,random_state=24).split(ids))
    for f,(_,te) in enumerate(folds):
        va=folds[(f+1)%5][1]
        tr=np.setdiff1d(np.arange(len(ids)),np.r_[te,va])
        for seed in ([13,31,73] if mode=='block' else [13]):
            file=f'{mode}{f}_{seed}.npz'
            if Path(file).exists():continue
            start=time.time()
            v,t,h=fit(tr,va,te,seed)
            np.savez(file,tr=tr,va=va,te=te,v=v,t=t,h=h,seconds=time.time()-start)
            print(file,np.argmin(h)+1,round(min(h),4),round(time.time()-start,1),flush=True)

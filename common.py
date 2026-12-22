import cv2,numpy as np,torch
from torch import nn
def read(row,root):
    out=[]
    for j,name in enumerate(row):
        x=cv2.imread(str(root/name),cv2.IMREAD_REDUCED_COLOR_4 if not j else cv2.IMREAD_COLOR)
        assert x is not None,name
        h,w=x.shape[:2]
        # retain all pixels, fixed aspect ratio per modality
        out.append(cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA)[:,:,::-1])
    return out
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
torch.set_num_threads(3)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=True
device='cuda' if torch.cuda.is_available() else 'cpu'
def net():
    layers=[]
    c=3
    for k in (16,32,64,96):
        layers.extend([nn.Conv2d(c,k,3,2,1,bias=False),nn.BatchNorm2d(k),nn.SiLU()])
        c=k
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(c,10))
def fit(tr,va,te,seed,images,targets):
    X=torch.tensor(images,device=device).permute(0,1,4,2,3).float()/255
    Y=torch.tensor(targets,device=device)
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

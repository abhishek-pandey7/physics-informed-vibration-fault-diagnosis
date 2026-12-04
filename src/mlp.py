"""Tabular NN with a ring-structured label-noise layer. Same folds as LightGBM."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from gencache import folds
import torch, torch.nn as nn, torch.nn.functional as Fn
dev='cuda'; EPS=.011
RING=['healthy','imbalance','misalignment','looseness','bearing_fault']       # neighbours get swapped in the logs
Tm=np.eye(5)*(1-EPS)
for i,l in enumerate(RING):
    for d in (-1,1): Tm[LABELS.index(l),LABELS.index(RING[(i+d)%5])]+=EPS/2
Tm=torch.tensor(Tm,dtype=torch.float32,device=dev)
def prep(Z,ref=None):
    X=Z.drop(columns=['ty','bm']).astype('float64').copy(); 
    for k in range(4): X[f'ty{k}']=(Z.ty==k).astype(float)
    for k in range(6): X[f'bm{k}']=(Z.bm==k).astype(float)
    if ref is None: ref=(X.median(),X.quantile(.95)-X.quantile(.05)+1e-6)
    return np.clip(((X-ref[0])/ref[1]*3).values,-6,6).astype(np.float32),ref
class Net(nn.Module):
    def __init__(s,d,h=256,p=.25):
        super().__init__(); s.i=nn.Linear(d,h); s.b=nn.ModuleList([nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h)) for _ in range(3)]); s.o=nn.Sequential(nn.LayerNorm(h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,5)); s.din=nn.Dropout(.05)
    def forward(s,x):
        x=s.i(s.din(x))
        for b in s.b: x=x+b(x)
        return s.o(x)
def train_net(X,y,Xs,seed,epochs=40,bs=256,lr=1.5e-3,wd=3e-2):
    torch.manual_seed(seed); X=torch.tensor(X,device=dev); y=torch.tensor(y,device=dev); m=Net(X.shape[1]).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=wd)
    n=len(X); steps=epochs*(n//bs); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps,pct_start=.15)
    for e in range(epochs):
        pm=torch.randperm(n,device=dev)
        for i in range(n//bs):
            j=pm[i*bs:(i+1)*bs]; p=Fn.softmax(m(X[j]),1)@Tm; loss=-torch.log(p[torch.arange(len(j)),y[j]]+1e-9).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad(): return [Fn.softmax(m(torch.tensor(q,device=dev)),1).cpu().numpy() for q in Xs]
if __name__=='__main__':
    df,y=load_y(); Z=pd.concat([pd.read_parquet('cache/feat_train.parquet'),pd.read_parquet('cache/knock_train.parquet')],axis=1); P=np.zeros((len(y),5)); fs=[]
    for s in (0,1,2):
        p5=np.zeros((len(y),5))
        for f,(a,b) in enumerate(folds(y,s)):
            X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1); A,ref=prep(X.iloc[a]); B,_=prep(X.iloc[b],ref)
            p5[b]=sum(train_net(A,y[a],[B],s*10+k)[0] for k in range(2))/2
        fs.append(f1_score(y,p5.argmax(1),average='macro')); P+=p5/3; print(s,fs[-1],flush=True)
    q=P.argmax(1); print('MLP',np.round(fs,5),'bagged %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum()); print(confusion_matrix(y,q)); np.save('cache/oof_mlp.npy',P)
    for k in ('baseline','gen'):
        if os.path.exists(f'cache/oof_{k}.npy'): paired(y,np.load(f'cache/oof_{k}.npy'),P,'vs '+k)

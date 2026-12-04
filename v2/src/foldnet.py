"""CNN on vibration folded at each candidate fault period (outer/inner/ball): modulation phase x fault phase maps of waveform and energy."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from gencache import folds; from physfit import *; import torch.nn as nn, torch.nn.functional as Fn, time
PB,MB,UP=48,8,8
def maps(nm,D='data',C='cache',bs=200):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model'); z=np.load(f'{C}/fit_{nm}.npz')
    R=torch.tensor(z['res'].astype(np.float32),device=dev); f1=torch.tensor(df.rpm.values/60*(1+z['r']),device=dev,dtype=torch.float32); c=torch.tensor(z['c'],device=dev,dtype=torch.float32)
    B=torch.tensor(br.loc[df.bearing_model].values,device=dev,dtype=torch.float32); S=(torch.fft.rfft(R*w,dim=1).abs()**2/(w**2).sum()); s2=S[:,120:400].median(1).values/np.log(2)
    tu=(torch.arange(N*UP,device=dev)/(N*UP)-.5); out=[]
    for s in range(0,len(R),bs):
        x=R[s:s+bs]; b=len(x); F=torch.fft.fft(x,dim=1); Z=torch.zeros(b,N*UP,dtype=torch.complex64,device=dev); Z[:,400:1015]=2*F[:,400:1015]
        a=torch.fft.ifft(Z,dim=1)*UP/torch.sqrt(s2[s:s+bs,None]*615/1024); wv=a.real; en=a.abs()**2/2-1                # unit noise variance, zero-mean energy
        th=f1[s:s+bs,None]*(tu+.5*c[s:s+bs,None]*tu**2); Bb=B[s:s+bs]; ch=[]
        for o,m in ((Bb[:,0],torch.ones(b,device=dev)),(Bb[:,1],torch.ones(b,device=dev)),(2*Bb[:,2],Bb[:,3])):
            p=((o[:,None]*th)%1*PB).long().clamp(0,PB-1); q=((m[:,None]*th)%1*MB).long().clamp(0,MB-1); ix=q*PB+p; ct=torch.zeros(b,MB*PB,device=dev).scatter_add_(1,ix,torch.ones_like(wv))/UP
            for v in (wv,en): ch.append(torch.zeros(b,MB*PB,device=dev).scatter_add_(1,ix,v)/UP/torch.sqrt(ct+.25))
        out.append(torch.stack(ch,1).reshape(b,3,2,MB,PB).half().cpu())
    return torch.cat(out)
class FoldNet(nn.Module):
    def __init__(s,h=32,nt=4):
        super().__init__(); s.c=nn.ModuleList([nn.Conv2d(2,h,(3,7)),nn.Conv2d(h,h,(3,5)),nn.Conv2d(h,2*h,(3,5))]); s.n=nn.ModuleList([nn.GroupNorm(8,k) for k in (h,h,2*h)])
        s.q=nn.Parameter(torch.zeros(3,4*h)); s.o=nn.Sequential(nn.Dropout(.3),nn.Linear(4*h+nt,32),nn.SiLU(),nn.Linear(32,1))
    def forward(s,x,t):
        b=len(x); x=torch.sign(x)*torch.log1p(x.abs()); x=x.flatten(0,1)
        for i,(c,n) in enumerate(zip(s.c,s.n)):
            k=c.kernel_size; x=Fn.silu(n(c(Fn.pad(x,(k[1]//2,k[1]//2,k[0]//2,k[0]//2),mode='circular'))))
            if i<2: x=Fn.avg_pool2d(x,(1,2))
        x=torch.cat([x.mean((2,3)),x.amax((2,3))],1).reshape(b,3,-1)+s.q; return torch.logsumexp(s.o(torch.cat([x,t[:,None].expand(-1,3,-1)],2))[...,0],1)
def tab(nm,ref=None):
    Z=pd.read_parquet(f'cache/feat_{nm}.parquet'); X=np.stack([Z.mb,(Z.temperature_c-46)/7,(Z.load_pct-60)/23,(Z.rpm-1930)/840],1).astype(np.float32); return torch.tensor(X,device=dev)
def train_fold(X,T,y,Xs,seed,epochs=12,bs=256,lr=2e-3):
    torch.manual_seed(seed); m=FoldNet().to(dev); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.02); n=len(X); st=epochs*(n//bs); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=st,pct_start=.15)
    for e in range(epochs):
        pm=torch.randperm(n,device=dev)
        for i in range(n//bs):
            j=pm[i*bs:(i+1)*bs]; xb=X[j].float(); xb=torch.roll(xb,(int(torch.randint(MB,(1,))),int(torch.randint(PB,(1,)))),(3,4))
            l=Fn.binary_cross_entropy_with_logits(m(xb,T[j]),y[j]*.988+.006); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad(): return [torch.cat([m(q[i:i+2000].float(),t[i:i+2000]) for i in range(0,len(q),2000)]).cpu().numpy() for q,t in Xs]
if __name__=='__main__':
    from sklearn.metrics import roc_auc_score
    df,y=load_y(); T0=time.time(); X=maps('train').to(dev); T=tab('train'); print('maps',tuple(X.shape),'sec',round(time.time()-T0),flush=True); yb=torch.tensor((y==0).astype(np.float32),device=dev); o=np.zeros(len(y))
    for f,(a,b) in enumerate(folds(y,0)): o[b]=train_fold(X[a],T[a],yb[a],[(X[b],T[b])],f)[0]; print(f,'AUC %.5f'%roc_auc_score(y[b]==0,o[b]),'sec',round(time.time()-T0),flush=True)
    np.save('cache/foldnet_s0.npy',o); K=pd.read_parquet('cache/knock_train.parquet').mk1_best.values; P=(np.load('cache/b_lgb7.npy')+np.load('cache/b_et.npy'))/2
    m=(y==0)|(y==1); print('bearing vs healthy AUC: foldnet %.5f | matched filter %.5f | current model %.5f'%tuple(roc_auc_score(y[m]==0,v[m]) for v in (o,K,P[:,0]/(P[:,0]+P[:,1]))))
    hard=(y==0)&(P[:,0]<.9)&(P[:,3]<.5); h=(y==1)&(P[:,0]<.9); yy=np.r_[np.zeros(h.sum()),np.ones(hard.sum())]; print('hard rows AUC: foldnet %.3f | matched filter %.3f | current model %.3f'%tuple(roc_auc_score(yy,np.r_[v[h],v[hard]]) for v in (o,K,P[:,0])))

"""5-class CNN on drift-corrected order spectrum + envelope order spectrum (with fault-order markers) + Hz spectrum. Ring label-noise loss."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mlp import *; from physfit import *; import time
OR=torch.arange(0,16,1/16,device=dev)                                       # 256 orders
def spec(nm,D='data',C='cache',bs=50):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model'); z=np.load(f'{C}/fit_{nm}.npz')
    X=torch.tensor(np.load(f'{D}/{nm}_vibration.npy').astype(np.float32),device=dev); X=X-X.mean(1,keepdim=True); R=torch.tensor(z['res'].astype(np.float32),device=dev)
    f1=torch.tensor(df.rpm.values/60*(1+z['r']),device=dev,dtype=torch.float32); c=torch.tensor(z['c'],device=dev,dtype=torch.float32); B=torch.tensor(br.loc[df.bearing_model].values,device=dev,dtype=torch.float32)
    S=(torch.fft.rfft(R*w,dim=1).abs()**2/(w**2).sum()); s0=(S[:,120:400].median(1).values/np.log(2)).sqrt(); out=[]
    for s in range(0,len(X),bs):
        x=X[s:s+bs]; r=R[s:s+bs]; b=len(x); sg=s0[s:s+bs,None]; th=f1[s:s+bs,None]*(t+.5*c[s:s+bs,None]*t**2)
        E=torch.polar(torch.ones(1,device=dev),-2*np.pi*OR[None,:,None]*th[:,None])                         # b,256,N
        o=((E*(x*w)[:,None]).sum(2).abs()/w.sum()*2)/sg                                                      # amplitude / noise sigma
        F=torch.fft.fft(r,dim=1); F[:,:400]=0; F[:,1015:]=0; e=torch.fft.ifft(2*F,dim=1).abs()**2; e=e/e.mean(1,keepdim=True)-1
        v=(E*(e*w)[:,None]).sum(2).abs()/w.sum()*2
        h=torch.fft.rfft(x*w,dim=1).abs()[:,:1024]/w.sum()*2/sg; h=h.reshape(b,256,4).amax(2)
        mk=[]
        for q in (Bb:=B[s:s+bs])[:,0],Bb[:,1],2*Bb[:,2]: mk.append(sum(torch.exp(-.5*((OR[None]-k*q[:,None])/.08)**2) for k in (1,2,3)))
        out.append(torch.stack([torch.log(o+.02),torch.log(v+.02),torch.log(h+.02),*mk],1).cpu())
    return torch.cat(out)
class SpecNet(nn.Module):
    def __init__(s,nt,h=48):
        super().__init__(); L=[]; ci=6
        for k,(co,st) in enumerate([(h,1),(h,2),(2*h,2),(2*h,2),(2*h,2)]): L+=[nn.Conv1d(ci,co,5,st,2),nn.GroupNorm(8,co),nn.SiLU()]; ci=co
        s.c=nn.Sequential(*L); s.o=nn.Sequential(nn.Dropout(.4),nn.Linear(2*h*16+nt,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.4),nn.Linear(256,5))
    def forward(s,x,t): return s.o(torch.cat([s.c(x).flatten(1),t],1))
def tabs(nm):
    Z=pd.read_parquet(f'cache/feat_{nm}.parquet'); c=[Z.mb,(Z.temperature_c-46)/7,(Z.load_pct-60)/23,(Z.rpm-1930)/840,Z.floor/2+1]+[(Z.ty==k)*1. for k in range(4)]+[(Z.bm==k)*1. for k in range(6)]; return torch.tensor(np.stack(c,1).astype(np.float32),device=dev)
def fit_spec(X,T,y,Xs,seed,epochs=18,bs=256,lr=1.5e-3):
    torch.manual_seed(seed); mu,sd=X.mean((0,2),keepdim=True),X.std((0,2),keepdim=True); m=SpecNet(T.shape[1]).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.05); n=len(X); st=epochs*(n//bs); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=st,pct_start=.15)
    for e in range(epochs):
        pm=torch.randperm(n,device=dev)
        for i in range(n//bs):
            j=pm[i*bs:(i+1)*bs]; p=Fn.softmax(m((X[j]-mu)/sd,T[j]),1)@Tm; l=-torch.log(p[torch.arange(len(j)),y[j]]+1e-9).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad(): return [torch.cat([Fn.softmax(m((q[i:i+2000]-mu)/sd,tt[i:i+2000]),1) for i in range(0,len(q),2000)]).cpu().numpy() for q,tt in Xs]
if __name__=='__main__':
    df,y=load_y(); T0=time.time(); X=spec('train').to(dev); T=tabs('train'); yt=torch.tensor(y,device=dev); print('spectra',tuple(X.shape),round(time.time()-T0),'s',flush=True); ref=np.load('cache/oof_final.npy'); P=np.zeros((len(y),5)); seeds=(0,1,2)
    for s in seeds:
        p=np.zeros((len(y),5))
        for f,(a,b) in enumerate(folds(y,s)): p[b]=fit_spec(X[a],T[a],yt[a],[(X[b],T[b])],s*10+f)[0]
        P+=p/3; q=p.argmax(1); print('seed',s,'errors',(q!=y).sum(),'F1 %.5f'%f1_score(y,q,average='macro'),round(time.time()-T0),'s',flush=True)
    np.save('cache/oof_spec.npy',P)
    def rp(P,tag): q=P.argmax(1); f,_,n=clean_f1(y,q); print(f'{tag}: errors {(q!=y).sum()} clean F1 {f:.4f} real errors {n:.0f}')
    rp(ref,'submission 02'); rp(P,'spectrum CNN alone')
    for wt in (.25,.5): rp((1-wt)*ref+wt*P,f'blend {wt:.2f} CNN'); paired(y,ref,(1-wt)*ref+wt*P,f'blend {wt:.2f} vs 02')

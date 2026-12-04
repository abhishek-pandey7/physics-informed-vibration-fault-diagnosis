"""Phase-coherent matched filter for periodic bearing knocks.
Lines k*order (+-modulation sidebands) are demodulated along the fitted speed curve, summed in 32 time blocks (so small speed
corrections are cheap), then combined across k with the phase a ringing impulse train would have."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from physfit import *
KM=20; NB=32
FR=torch.arange(460.,961.,20.,device=dev); TAU=torch.tensor([.002,.004,.008],device=dev)
DR=torch.linspace(-.0006,.0006,7,device=dev); DC=torch.linspace(-.0015,.0015,5,device=dev)

BC=torch.arange(480.,941.,46.,device=dev); FF=torch.fft.fftfreq(N,1/2048.,device=dev)
def env_stat(x,th,o,sd,sg):
    """order-tracked squared-envelope evidence, normalised by the KNOWN white-noise variance of the envelope"""
    A=torch.fft.fft(x,dim=1); G=2*torch.exp(-.5*((FF-BC[:,None])/45)**2)*(FF>0); p=(G**2).sum(1)/N                # noise power gain per band
    E=(torch.fft.ifft(A[:,None]*G,dim=2).abs()**2)/(sg[:,None,None]*p[:,None]); E=E-E.mean(2,keepdim=True)
    ac=torch.fft.ifft(G**2,dim=1); rho=(ac.abs()**2/ac[:,:1].abs()**2)                                             # |autocorr|^2 of the band noise
    def psd(fr): return (rho[None]*torch.cos(2*np.pi*fr[:,None,None]*torch.arange(N,device=dev).sub(0).where(torch.arange(N,device=dev)<N//2,torch.arange(N,device=dev)-N)/2048.)).sum(2)
    tot=0
    for kk,wt in [(1,1.),(2,.6),(3,.35)]:
        for of,ws in ([(0,1.)] if sd is None else [(0,1.),(-1,.4),(1,.4)]):
            od=kk*o+(0 if sd is None else of*sd); C=(E*torch.polar(torch.ones_like(th),-2*np.pi*od[:,None]*th)[:,None]).sum(2).abs()**2/N
            tot=tot+wt*ws*C/psd(od*th[:,-1].sub(th[:,0])*2048./2047.).clamp(min=.05)
    return torch.logsumexp(.6*tot,1)-np.log(len(BC))
def knock2_feats(D,OUT,nm,bs=100,rows=None,segs=(1,)):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model'); z=np.load(f'{OUT}/fit_{nm}.npz')
    rows=np.arange(len(df)) if rows is None else rows
    R=torch.tensor(z['res'][rows].astype(np.float32),device=dev); f1=torch.tensor((df.rpm.values/60*(1+z['r']))[rows],device=dev,dtype=torch.float32); c=torch.tensor(z['c'][rows],device=dev,dtype=torch.float32)
    B=torch.tensor(br.loc[df.bearing_model.values[rows]].values,device=dev,dtype=torch.float32)
    S=(torch.fft.rfft(R*w,dim=1).abs()**2/(w**2).sum()); s2=S[:,120:400].median(1).values/np.log(2)
    tb=t.reshape(NB,-1).mean(1); out=[]
    H=lambda f:1/(1/TAU[:,None,None,None]+2j*np.pi*(f[None,None]-FR[None,:,None,None]))           # tau,fr,b,k
    t0=torch.arange(64,device=dev)/64.; k=torch.arange(1,65,device=dev).float()
    for s in range(0,len(R),bs):
        x=R[s:s+bs]; b=len(x); fb=f1[s:s+bs]; cb=c[s:s+bs]; Bb=B[s:s+bs]; sg=s2[s:s+bs]; th=fb[:,None]*(t+.5*cb[:,None]*t**2); feat=[]
        for q,(o,sd) in enumerate([(Bb[:,0],None),(Bb[:,1],torch.ones(b,device=dev)),(2*Bb[:,2],Bb[:,3])]):
            k0=torch.ceil(400/(o*fb)); ks=k0[:,None]+torch.arange(KM,device=dev)[None]                # b,K first lines in band
            fk=ks*(o*fb)[:,None]; ok=(fk<1012)
            Hk=H(fk)*ok; nrm=(Hk.abs()**2).sum(-1)+1e-12                                              # tau,fr,b
            E0=torch.polar(torch.ones(1,device=dev),2*np.pi*ks[:,:,None]*t0)                           # b,K,T0
            tot={g:0 for g in segs}
            for of,wt in ([(0,1.)] if sd is None else [(0,1.),(-1,.4),(1,.4)]):
                od=ks*o[:,None]+(0 if sd is None else of*sd[:,None])
                C=torch.zeros(b,KM,NB,dtype=torch.complex64,device=dev)
                for j in range(KM):
                    if not ok[:,j].any(): break
                    C[:,j]=(x*torch.polar(torch.ones_like(th),-2*np.pi*od[:,j:j+1]*th)).reshape(b,NB,-1).sum(-1)
                ph=od*fb[:,None]
                for g in segs:
                    if g==1:                                                                          # fully coherent, with speed refinement
                        rot=torch.polar(torch.ones(1,device=dev),-2*np.pi*ph[:,:,None,None,None]*(DR[:,None,None]*tb+.5*DC[None,:,None]*tb**2))
                        X=(C[:,:,None,None]*rot).sum(-1).flatten(2).unsqueeze(-1)                      # b,K,G,1
                    else:
                        X=C.reshape(b,KM,g,-1).sum(-1).unsqueeze(2)                                    # b,K,1,g
                    # coherent across k: tau,fr,b,T0,G,seg
                    Y=torch.einsum('afbk,bkt,bkgs->afbtgs',Hk.conj(),E0.conj().conj(),X)
                    tot[g]=tot[g]+wt*((Y.abs()**2).sum(-1)/nrm[...,None,None]/(sg[None,None,:,None,None]*N))
            v=tot[1].permute(2,0,1,3,4).flatten(1); feat.append(torch.logsumexp(.85*v,1)-np.log(v.shape[1]))
            feat.append(env_stat(x,th,o,sd,sg))
        out.append(torch.stack(feat,1).cpu())
    O=torch.cat(out).numpy(); cols=[f'{a}_{q}' for q in 'oib' for a in ('lme','env')]; F=pd.DataFrame(O,columns=cols)
    for a in ('lme','env'): F[a+'_all']=np.logaddexp.reduce([F[f'{a}_{q}'] for q in 'oib'])
    F['lme_env']=F.lme_all+F.env_all
    return F
if __name__=='__main__':
    from common import *; from sklearn.metrics import roc_auc_score
    for nm in ('train','test'): knock2_feats('data','cache',nm).to_parquet(f'cache/knock2_{nm}.parquet'); print(nm,flush=True)
    F=pd.read_parquet('cache/knock2_train.parquet'); K=pd.read_parquet('cache/knock_train.parquet'); df,y=load_y(); P=np.load('cache/oof_blend.npy')
    hard=(y==0)&(P[:,0]<.9)&(P[:,3]<.5); h=(y==1)&(P[:,0]<.9); yy=np.r_[np.zeros(h.sum()),np.ones(hard.sum())]; print('hard rows',hard.sum(),'non-finite',(~np.isfinite(F.values)).sum())
    for n,v in {'mk1_best (old)':K.mk1_best,**{c:F[c] for c in ('lme_all','env_all','lme_env')}}.items(): print(n,'AUC hard vs healthy %.3f'%roc_auc_score(yy,np.r_[v[h],v[hard]]),' easy p5 %.2f healthy p50 %.2f p99 %.2f'%(np.percentile(v[(y==0)&(P[:,0]>.95)],5),np.percentile(v[h],50),np.percentile(v[h],99)))

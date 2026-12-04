"""Phase-coherent matched filter for periodic bearing knocks.
Lines k*order (+-modulation sidebands) are demodulated along the fitted speed curve, summed in 32 time blocks (so small speed
corrections are cheap), then combined across k with the phase a ringing impulse train would have."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from physfit import *
KM=20; NB=32
FR=torch.arange(460.,961.,20.,device=dev); TAU=torch.tensor([.002,.004,.008],device=dev)
DR=torch.linspace(-.0006,.0006,7,device=dev); DC=torch.linspace(-.0015,.0015,5,device=dev)
def knock_feats(D,OUT,nm,bs=100,rows=None,segs=(1,4)):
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
            for g in segs: feat.append(tot[g].permute(2,0,1,3,4).flatten(1).amax(1))
        out.append(torch.stack(feat,1).cpu())
    O=torch.cat(out).numpy(); cols=[f'mk{g}_{q}' for q in 'oib' for g in segs]; F=pd.DataFrame(np.log(np.maximum(O,1e-2)),columns=cols)
    for g in segs: F[f'mk{g}_best']=F[[f'mk{g}_{q}' for q in 'oib']].max(axis=1)
    return F
if __name__=='__main__':
    import time; from common import *; from sklearn.metrics import roc_auc_score
    df,y=load_y(); P=np.load('cache/oof_baseline.npy'); Z=pd.read_parquet('cache/feat_train.parquet')
    hard=np.where((y==0)&(P[:,1]>.5))[0]; h=np.random.default_rng(0).choice(np.where((y==1)&(P[:,1]>.5))[0],1200,replace=False); easy=np.random.default_rng(1).choice(np.where((y==0)&(P[:,0]>.95))[0],200,replace=False)
    rows=np.r_[h,hard,easy]; T=time.time(); F=knock_feats('data','cache','train',rows=rows); print('sec',round(time.time()-T,1),'for',len(rows))
    nh,nd=len(h),len(hard); yy=np.r_[np.zeros(nh),np.ones(nd)]
    print('old comb AUC hard vs healthy %.3f'%roc_auc_score(yy,Z.comb_best.values[rows[:nh+nd]]))
    for k in F: print(k,'AUC hard %.3f'%roc_auc_score(yy,F[k][:nh+nd]),'healthy p50/99',np.percentile(F[k][:nh],[50,99]).round(2),'hard p25/50/75',np.percentile(F[k][nh:nh+nd],[25,50,75]).round(2),'easy p5',np.percentile(F[k][nh+nd:],5).round(2))

"""Coherent comb + sub-band envelope detectors for bearing knocks, in the drift-corrected angle domain."""
import numpy as np, pandas as pd, torch
from physfit import *
UP=8; NF=N*UP
def comb_feats(D,OUT,nm,bs=128):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model')
    z=np.load(f'{OUT}/fit_{nm}.npz'); R=torch.tensor(z['res'].astype(np.float32),device=dev)
    f1=torch.tensor(df.rpm.values/60*(1+z['r']),device=dev,dtype=torch.float32); c=torch.tensor(z['c'],device=dev,dtype=torch.float32)
    B=torch.tensor(br.loc[df.bearing_model].values,device=dev,dtype=torch.float32)
    S=(torch.fft.rfft(R*w,dim=1).abs()**2)/(w**2).sum(); s2=S[:,110:400].median(1).values/np.log(2)
    cen=torch.arange(460.,961.,50.,device=dev); dr=torch.linspace(-.0004,.0004,5,device=dev); dc=(-.001,-.0005,0.,.0005,.001)
    out=[]
    tq=(torch.arange(N*2,device=dev)/(N*2)-.5)                   # uniform angle grid (2x oversampled)
    for s in range(0,len(R),bs):
        x=R[s:s+bs]; b=len(x); F=torch.fft.rfft(x,dim=1); F[:,:380]=0; Fz=torch.zeros(b,NF//2+1,dtype=torch.complex64,device=dev); Fz[:,:N//2]=F[:,:N//2]
        xu=torch.fft.irfft(Fz,n=NF,dim=1)*UP; fb=f1[s:s+bs]; Bb=B[s:s+bs]; sg=s2[s:s+bs]
        best=None
        for d in dc:
            cc=c[s:s+bs]+d
            # angle u = tau+.5*c*tau^2  -> tau(u) ~ solve quadratic
            u=tq[None].expand(b,-1); cs=torch.where(cc.abs()<1e-5,torch.full_like(cc,1e-5),cc)[:,None]
            tau=(-1+torch.sqrt(1+2*cs*u))/cs
            pos=((tau+.5)*NF).clamp(0,NF-1.001); i0=pos.long(); fr=pos-i0
            y=xu.gather(1,i0)*(1-fr)+xu.gather(1,i0+1)*fr
            Y=torch.fft.rfft(y*torch.hann_window(N*2,device=dev),n=N*2*4,dim=1)      # bin = 0.25 Hz
            Pw=(Y.abs()**2)/((N*2)*.375)/sg[:,None]/2                           # ~exp(1) under white noise
            res=[]
            for q,(o,side) in enumerate([(Bb[:,0],None),(Bb[:,1],torch.ones(b,device=dev)),(2*Bb[:,2],Bb[:,3])]):
                k=torch.arange(1,90,device=dev)[None]; 
                offs=[0.] if side is None else [0.,-1.,1.]
                T=0
                for j,of in enumerate(offs):
                    od=k*o[:,None]+(0 if side is None else of*side[:,None]); fq=od*fb[:,None]     # Hz
                    g=fq[:,:,None]*(1+dr[None,None]); val=(fq>420)&(fq<1015)
                    p=Pw.gather(1,(g*4).round().long().clamp(0,Pw.shape[1]-1).reshape(b,-1)).reshape(b,90-1,-1)
                    p=torch.where(val[:,:,None],p-1,torch.zeros_like(p)); wk=torch.exp(-.5*((fq[:,:,None]-cen)/60)**2)*val[:,:,None]
                    num=torch.einsum('bkd,bkc->bdc',p,wk); den=(wk**2).sum(1)
                    if j==0: N0,D0=num,den
                    else: N0=N0+.6*num; D0=D0+.36*den
                T=(N0/torch.sqrt(D0[:,None]+.05)).amax((1,2)); res.append(T)
            T=torch.stack(res,1); best=T if best is None else torch.maximum(best,T)
        # sub-band envelope statistic
        A=torch.fft.fft(x,dim=1); ff=torch.arange(N,device=dev).float(); env=[]
        th=fb[:,None]*(t+.5*c[s:s+bs,None]*t**2)
        E=torch.zeros(b,len(cen),N,device=dev)
        for j,ce in enumerate(cen): E[:,j]=(torch.fft.ifft(A*2*torch.exp(-.5*((ff-ce)/55)**2)*(ff<1024),dim=1).abs()**2)/sg[:,None]
        E=E-E.mean(2,keepdim=True); nv=E.std(2)+1e-9; es=[]
        for q,(o,side) in enumerate([(Bb[:,0],None),(Bb[:,1],torch.ones(b,device=dev)),(2*Bb[:,2],Bb[:,3])]):
            tot=0
            for kk,wt in [(1,1.),(2,.5)]:
                for of,ws in ([(0,1.)] if side is None else [(0,1.),(-1,.5),(1,.5)]):
                    od=kk*o+(0 if side is None else of*side)
                    C=(E*torch.polar(torch.ones_like(th),-2*np.pi*od[:,None]*th)[:,None]).sum(2).abs()**2/N
                    tot=tot+wt*ws*C/nv**2
            es.append(tot.amax(1))
        out.append(torch.cat([best,torch.stack(es,1)],1).cpu())
    O=torch.cat(out).numpy(); C=pd.DataFrame(np.log(np.maximum(O,1e-2)),columns=[f'{a}_{q}' for a in ('comb','senv') for q in 'oib'])
    C['comb_best']=C[['comb_o','comb_i','comb_b']].max(axis=1); C['senv_best']=C[['senv_o','senv_i','senv_b']].max(axis=1)
    return C

import numpy as np, pandas as pd, torch
from physfit import *
ORD=[.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,11,12,13,14]; K=len(ORD)
def ratio_feats(OUT,nm,df,F):
    z=np.load(f'{OUT}/fit_{nm}.npz'); A=z['coef']
    amp=np.hypot(A[:,:K],A[:,K:2*K]); a=dict(zip(ORD,amp.T)); h50=np.hypot(A[:,2*K],A[:,2*K+2]);h100=np.hypot(A[:,2*K+1],A[:,2*K+3])
    R=torch.tensor(z['res'].astype(np.float32),device=dev); S=(torch.fft.rfft(R*w,dim=1).abs()**2)/(w**2).sum()
    ns=(S[:,10:1000].median(1).values/np.log(2)).sqrt().cpu().numpy()
    nlo=(S[:,110:400].median(1).values/np.log(2)).sqrt().cpu().numpy()     # below the knock resonance
    m=np.where(df.sensor_mount=='motor_base',1.5,1.); G={}
    sn=nlo/m
    load=np.exp(.0075*df.load_pct.values); base=df.machine_type.map({'compressor':-3.616,'conveyor_motor':-3.206,'fan':-3.06,'pump':-3.397}).values
    G['lev1']=np.log(a[1])-base-.0075*df.load_pct.values          # 1X vs typical healthy
    G['levn']=np.log(sn)-base-.0075*df.load_pct.values
    G['n_1']=np.log(sn/a[1]); G['nall_1']=np.log(ns/m/a[1]); G['nratio']=np.log(ns/nlo)
    for o in ORD:
        if o!=1: G[f'r{o}_1']=a[o]/a[1]; G[f'r{o}_n']=np.log(a[o]/sn+1e-3)
    G['h100_1']=h100/a[1]; G['h50_1']=h50/a[1]; G['h100_n']=h100/sn
    hi=np.stack([a[o] for o in [4,5,6,7,8,9,10]],1); s=np.sort(hi,1)
    G['hi_med_n']=np.log(s[:,3]/sn); G['hi_2nd_n']=np.log(s[:,-2]/sn); G['hi_wo_top_1']=np.sqrt((s[:,:-1]**2).sum(1))/a[1]
    half=np.stack([a[o] for o in [.5,1.5,2.5]],1); G['half_n']=np.log(np.sqrt((half**2).sum(1))/sn); G['half_1']=np.sqrt((half**2).sum(1))/a[1]
    # bounds on hidden level G from components that are not 1X
    lo=np.maximum.reduce([sn/.40,h100/.6,h50/.3]); G['s_hi']=np.log(a[1]/lo)
    G['s_lo']=np.log(a[1]/(sn/.12)); 
    return pd.DataFrame(G,index=F.index)

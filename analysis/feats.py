import numpy as np, pandas as pd, torch
from physfit import *
ORD=[.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,11,12,13,14]; K=len(ORD)
def features(D,OUT,nm):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model')
    z=np.load(f'{OUT}/fit_{nm}.npz'); A=z['coef']; r,c=z['r'],z['c']; f0=df.rpm.values/60
    amp=np.hypot(A[:,:K],A[:,K:2*K]); ph=np.arctan2(-A[:,K:2*K],A[:,:K])
    F={}
    for k,o in enumerate(ORD): F[f'la{o}']=np.log(amp[:,k]+1e-5)
    F['h50']=np.log(np.hypot(A[:,2*K],A[:,2*K+2])+1e-5); F['h100']=np.log(np.hypot(A[:,2*K+1],A[:,2*K+3])+1e-5)
    i1=ORD.index(1)
    for o in [2,3]:
        d=o*ph[:,i1]-ph[:,ORD.index(o)]; F[f'pc{o}']=np.cos(d);F[f'ps{o}']=np.sin(d)
    hi=[ORD.index(o) for o in [4,5,6,7,8,9,10]]; hf=[ORD.index(o) for o in [.5,1.5,2.5]]
    F['hi_sum']=np.log((amp[:,hi]**2).sum(1)+1e-9); F['hi_min3']=np.log(np.sort(amp[:,hi],1)[:,2]+1e-5); F['half']=np.log((amp[:,hf]**2).sum(1)+1e-9)
    for a,b in [(1,2),(2,3),(1,3)]: F[f'rat{a}{b}']=F[f'la{b}']-F[f'la{a}']
    R=torch.tensor(z['res'].astype(np.float32),device=dev); rt=torch.tensor(r,device=dev); ct=torch.tensor(c,device=dev); ft=torch.tensor(f0,device=dev,dtype=torch.float32)
    S=torch.fft.rfft(R,dim=1); fr=torch.arange(1025,device=dev)
    P=(S.abs()**2)
    F['res']=torch.log(R.std(1)).cpu().numpy()
    for a,b in [(5,150),(150,400),(400,550),(550,700),(700,850),(850,1020)]: F[f'b{a}']=torch.log(P[:,a:b].mean(1)).cpu().numpy()
    F['floor']=np.log(np.median(P[:,150:400].cpu().numpy(),1))
    zz=(R-R.mean(1,keepdim=True))/R.std(1,keepdim=True); F['kurt']=(zz**4).mean(1).log().cpu().numpy(); F['crest']=zz.abs().amax(1).log().cpu().numpy()
    th=ft[:,None]*(1+rt[:,None])*(t+0.5*ct[:,None]*t**2)
    for lab,(lo,hi_) in {'e1':(400,1000),'e2':(550,950)}.items():
        H=torch.zeros(len(R),N,dtype=torch.complex64,device=dev); H[:,lo:hi_]=S[:,lo:hi_]*2
        env=torch.fft.ifft(H,dim=1).abs(); F[f'{lab}_ekurt']=(((env-env.mean(1,keepdim=True))/env.std(1,keepdim=True))**4).mean(1).log().cpu().numpy()
        e=(env/env.mean(1,keepdim=True)-1); 
        bp=torch.tensor(br.loc[df.bearing_model].values,device=dev,dtype=torch.float32)
        def eo(o): return (e*torch.polar(torch.ones_like(th),-2*np.pi*o[:,None]*th)).sum(1).abs()/N*2
        for q,o in {'o':bp[:,0],'i':bp[:,1],'b':2*bp[:,2]}.items():
            v=[eo(o*k) for k in (1,2,3,4)]
            for k in range(4): F[f'{lab}_{q}{k+1}']=v[k].log().cpu().numpy()
            F[f'{lab}_{q}sum']=sum(x**2 for x in v).log().cpu().numpy()
        F[f'{lab}_i_sb']=(eo(bp[:,1]-1)**2+eo(bp[:,1]+1)**2).log().cpu().numpy()
        F[f'{lab}_b_sb']=(eo(2*bp[:,2]-bp[:,3])**2+eo(2*bp[:,2]+bp[:,3])**2).log().cpu().numpy()
        F[f'{lab}_ftf']=eo(bp[:,3]).log().cpu().numpy(); F[f'{lab}_1x']=eo(torch.ones_like(ft)).log().cpu().numpy()
        F[f'{lab}_best']=np.maximum.reduce([F[f'{lab}_{q}sum'] for q in 'oib'])
    F=pd.DataFrame(F)
    for k in ['rpm','load_pct','power_kw','age_years','temperature_c']: F[k]=df[k].values
    F['mb']=(df.sensor_mount=='motor_base').astype(int)
    F['ty']=df.machine_type.map({'pump':0,'fan':1,'compressor':2,'conveyor_motor':3}); F['bm']=df.bearing_model.map({m:i for i,m in enumerate(br.index)})
    F['f']=f0*(1+r); return F,df

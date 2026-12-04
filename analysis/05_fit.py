import sys, numpy as np, pandas as pd, torch, time
sys.path.insert(0,sys.argv[2]); from physfit import *
D=sys.argv[1]; OUT=sys.argv[3]
ORD=[.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,11,12,13,14]
for nm in ['train','test']:
    X=torch.tensor(np.load(f'{D}/{nm}_vibration.npy').astype(np.float32),device=dev); df=pd.read_csv(f'{D}/{nm}_machines.csv')
    f0=torch.tensor(df.rpm.values/60,device=dev,dtype=torch.float32)
    T=time.time(); r,c=fit_speed(X,f0); print(nm,'fit s',round(time.time()-T,1))
    A=[];RES=[]
    for s in range(0,len(X),256):
        j=slice(s,s+256); B=basis(f0[j],r[j],c[j],ORD); co=lsq(X[j],B); A.append(co)
        RES.append((X[j]-(co[:,None]@B)[:,0]))
    A=torch.cat(A).cpu().numpy(); RES=torch.cat(RES)
    np.savez(f'{OUT}/fit_{nm}.npz',r=r.cpu().numpy(),c=c.cpu().numpy(),coef=A,res=RES.half().cpu().numpy())
    print(nm,'r% pct',np.percentile(r.cpu()*100,[1,5,25,50,75,95,99]).round(3),'c%',np.percentile(c.cpu()*100,[1,5,25,50,75,95,99]).round(3))
    if nm=='train':
        K=len(ORD); amp=np.hypot(A[:,:K],A[:,K:2*K]); hum=np.hypot(A[:,2*K:2*K+2],A[:,2*K+2:2*K+4])
        d=pd.DataFrame(amp,columns=[f'{o}X' for o in ORD]); d['h50']=hum[:,0];d['h100']=hum[:,1]; d['res']=RES.std(1).cpu().numpy()
        d['label']=df.label; d['ty']=df.machine_type
        pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
        print('median amp by class'); print(d.drop(columns='ty').groupby('label').median().round(4).T)
        # goodness: ratio of leftover energy around 1X to noise floor, away from hum
        S=(torch.fft.rfft(RES*w,dim=1).abs()**2).cpu().numpy(); fb=f0.cpu().numpy()
        for l in ['healthy','imbalance','misalignment']:
            rr=[]
            for i in np.where((df.label==l)&(np.abs(fb-50)>8)&(np.abs(fb-25)>3))[0][:1500]:
                k=int(round(fb[i])); rr.append(S[i,k-2:k+3].mean()/np.median(S[i,300:]))
            print(l,'leftover 1X / noise floor (white=1.44):',np.percentile(rr,[5,50,95]).round(2))

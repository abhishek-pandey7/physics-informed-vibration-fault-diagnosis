import os,sys; sys.path.insert(0,'src')
from common import *; from physfit import *
from feats import ORD; K=20
df,y=load_y(); P=np.load('cache/oof_baseline.npy'); z=np.load('cache/fit_train.npz'); A=z['coef']; amp=np.hypot(A[:,:K],A[:,K:2*K]); a=dict(zip(ORD,amp.T))
h50=np.hypot(A[:,2*K],A[:,2*K+2]);h100=np.hypot(A[:,2*K+1],A[:,2*K+3]); R=torch.tensor(z['res'].astype(np.float32),device=dev)
m=np.where(df.sensor_mount=='motor_base',1.5,1.); H=(y==1)&(P[:,1]>.9); ty=df.machine_type.values; f0=df.rpm.values/60
S=(torch.fft.rfft(R*w,dim=1).abs()**2/(w**2).sum()).cpu().numpy()
F=torch.fft.rfft(R,dim=1); F[:,:120]=0; hp=torch.fft.irfft(F,n=N,dim=1)
print('noise colour (healthy), median power by band / 110-400:',{(p,q):round(float(np.median(np.median(S[H][:,p:q],1)/np.median(S[H][:,110:400],1))),3) for p,q in [(5,40),(110,400),(400,600),(600,800),(800,1000)]})
mn=S[:,120:1015].mean(1)**.5
est={'fmedian':np.sqrt(np.median(S[:,120:1015],1)/np.log(2)),'fmean':mn,'tMAD':(hp.abs().median(1).values/.6745).cpu().numpy()*np.sqrt(1024/904.)}
q=np.quantile(S[:,120:1015],.8,axis=1,keepdims=True); B=S[:,120:1015]; est['ftrim']=np.sqrt(np.where(B<=q,B,0).sum(1)/(B<=q).sum(1)/.5976)
for k,e in est.items():
    x=(e/m/a[1])[H]; print(k,'n/1X pct',np.percentile(x,[.2,1,2,5,50,95,98,99,99.8]).round(4))
kz=hp/hp.std(1,keepdim=True); ku=(kz**4).mean(1).cpu().numpy(); print('kurt healthy pct',np.percentile(ku[H],[5,50,75,85,90,95,99]).round(2),' frac>4:',(ku[H]>4).mean().round(3))
for l in range(5): g=(y==l)&(P[:,l]>.9); print(LABELS[l],'frac kurt>4',(ku[g]>4).mean().round(3))
c=H&(np.abs(f0-50)>3)&(np.abs(f0-25)>2)&(np.abs(f0-33.3)>2)&(np.abs(f0-16.67)>1)&(np.abs(f0-12.5)>1)&(f0<48)
hr=(h50/h100)[c&(h100/a[1]>.08)]; print('h50/h100 where hum present',np.percentile(hr,[1,5,25,50,75,95,99]).round(3)); print('hum present share',(h100/a[1]>.04)[c].mean().round(3))
print('h100/G pct where present',np.percentile((h100/a[1])[c&(h100/a[1]>.04)],[1,5,25,50,75,95,99]).round(3))
for T in np.unique(ty):
    g=H&(ty==T); r=np.stack([a[o][g]/a[1][g] for o in (2,3,4,5,6,7,8,9,10,11,12,13,14)],1); k=np.array((2,3,4,5,6,7,8,9,10,11,12,13,14))
    big=r.copy(); big[:,0]=np.where(r[:,0]>.34,r[:,0],0); big[:,1]=np.where(r[:,1]>.14,r[:,1],0); 
    top=k[big.argmax(1)]; tv=big.max(1); pr=tv>.05
    print(T,'tone order shares',{int(o):round(float((top[pr]==o).mean()),3) for o in k if (top[pr]==o).mean()>.01},'present',pr.mean().round(3),'tone/G pct',np.percentile(tv[pr],[1,5,25,50,75,95,99]).round(3))

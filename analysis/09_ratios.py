import sys, numpy as np, pandas as pd, torch
sys.path.insert(0,sys.argv[2]); from physfit import *
D,OUT=sys.argv[1],sys.argv[3]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df=pd.read_csv(f'{D}/train_machines.csv'); P=np.load(f'{OUT}/P.npy'); L=['bearing_fault','healthy','imbalance','looseness','misalignment']
z=np.load(f'{OUT}/fit_train.npz'); A=z['coef']; K=20; ORD=[.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,11,12,13,14]
amp=np.hypot(A[:,:K],A[:,K:2*K]); h50=np.hypot(A[:,2*K],A[:,2*K+2]);h100=np.hypot(A[:,2*K+1],A[:,2*K+3])
R=torch.tensor(z['res'].astype(np.float32),device=dev); S=(torch.fft.rfft(R*w,dim=1).abs()**2).cpu().numpy()/float((w**2).sum())
nsig=np.sqrt(np.median(S[:,10:1000],1)/np.log(2))    # robust broadband noise std
np.save(f'{OUT}/nsig.npy',nsig)
a=dict(zip(ORD,amp.T)); ht=df.machine_type.values; mb=(df.sensor_mount=='motor_base').values
f0=df.rpm.values/60; clean=(np.abs(f0-50)>2)&(np.abs(2*f0-50)>2)&(np.abs(2*f0-100)>2)&(np.abs(3*f0-100)>2)&(np.abs(3*f0-50)>2)
good=P.max(1)>.9; lab=df.label.values
fig,ax=plt.subplots(4,5,figsize=(26,18))
def pc(x): return np.percentile(x,[0,1,5,25,50,75,95,99,100]).round(3)
for r,l in enumerate(['healthy','imbalance','misalignment','looseness']):
    m=(lab==l)&good&clean&(P.argmax(1)==L.index(l))
    lev=np.exp(.0075*df.load_pct.values)
    print('==',l,m.sum())
    print(' 2X/1X',pc((a[2]/a[1])[m])); print(' 3X/1X',pc((a[3]/a[1])[m]))
    for q in (0,1): print(f' noise/1X mount={q}',pc((nsig/a[1])[m&(mb==q)]))
    print(' hum100/1X',pc((h100/a[1])[m])); print(' hum50/1X',pc((h50/a[1])[m]))
    ax[r,0].hist((a[2]/a[1])[m],80);ax[r,0].set_title(l+' 2X/1X'); ax[r,1].hist((a[3]/a[1])[m],80);ax[r,1].set_title('3X/1X')
    ax[r,2].hist((nsig/a[1])[m&~mb],80,alpha=.6);ax[r,2].hist((nsig/a[1])[m&mb],80,alpha=.6);ax[r,2].set_title('noise/1X by mount')
    ax[r,3].hist((h100/a[1])[m],80); ax[r,3].set_title('hum100/1X')
    for ty in np.unique(ht): ax[r,4].hist(np.log(a[1]/lev)[m&(ht==ty)],50,histtype='step',label=ty)
    ax[r,4].set_title('log(1X / load factor)')
ax[0,4].legend(); plt.tight_layout(); plt.savefig(f'{OUT}/ratios.png',dpi=45)

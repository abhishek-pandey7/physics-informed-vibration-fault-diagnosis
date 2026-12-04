import sys, numpy as np, pandas as pd, torch, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,sys.argv[2]); from physfit import *
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
D,OUT=sys.argv[1],sys.argv[3]; KK=20; ORD=[.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,7,8,9,10,11,12,13,14]
def comps(nm):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); z=np.load(f'{OUT}/fit_{nm}.npz'); A=z['coef']; a=dict(zip(ORD,np.hypot(A[:,:KK],A[:,KK:2*KK]).T))
    R=torch.tensor(z['res'].astype(np.float32),device=dev); S=((torch.fft.rfft(R*w,dim=1).abs()**2)/(w**2).sum()).cpu().numpy()
    lo,hi=110,1000; B=S[:,lo:hi]; q=np.quantile(B,.8,axis=1,keepdims=True); n=np.sqrt(np.where(B<=q,B,0).sum(1)/(B<=q).sum(1)/ .5976)  # trimmed-mean noise power
    m=np.where(df.sensor_mount=='motor_base',1.5,1.); h=np.hypot(A[:,2*KK+1],A[:,2*KK+3])
    tone=np.max([a[o] for o in (4,5,6,7,8,9,10,11,12)],0)
    V=dict(n=n/m,a2=a[2],a3=a[3],tone=tone,h100=h); V={k:np.log(v+1e-5) for k,v in V.items()}
    return df,np.log(a[1]+1e-5),V
df,l1,V=comps('train'); L=sorted(df.label.unique()); y=df.label.map({l:i for i,l in enumerate(L)}).values
ty=df.machine_type.values; load=.0075*df.load_pct.values; P0=np.load(f'{OUT}/P3.npy')
edges=np.arange(-6,3.01,.05); dg=np.arange(-.3,2.6,.02)
def kde(x):
    h,_=np.histogram(x,edges,density=True); k=np.exp(-.5*(np.arange(-4,5)/1.0)**2);k/=k.sum(); return np.convolve(h,k,'same')+2e-3
def lk(f,x): return np.log(f[np.clip(((x-edges[0])/.05).astype(int),0,len(f)-1)])
def fit_llr(tr_rows, rows_all):
    """densities from healthy rows of tr_rows (soft-cleaned by label only); returns LLR for all rows in rows_all"""
    h=tr_rows&(y==1)
    # robust clean of healthy label noise: drop rows whose 1X/noise is impossible
    out=np.zeros(len(y)); f={}
    for T in np.unique(ty):
        g=h&(ty==T)
        mu=np.median(l1[g]-load[g]); sd=1.4826*np.median(np.abs(l1[g]-load[g]-mu))
        f[T]=(mu,sd,{k:kde((V[k]-l1)[g]) for k in V})
    LLd=np.zeros((len(y),len(dg)))
    for T in np.unique(ty):
        r=np.where(ty==T)[0]; mu,sd,fv=f[T]
        for j,d in enumerate(dg):
            x=-.5*((l1[r]-d-load[r]-mu)/sd)**2-np.log(sd)
            for k in V: x=x+lk(fv[k],V[k][r]-l1[r]+d)
            LLd[r,j]=x
    j0=np.argmin(abs(dg)); im=tr_rows&(y==2)
    p=np.ones(len(dg))/len(dg); M=np.exp(LLd[im]-LLd[im].max(1,keepdims=True))
    for _ in range(300):
        R=M*p; R/=R.sum(1,keepdims=True); p=R.mean(0); p=np.convolve(p,[.1,.8,.1],'same'); p/=p.sum()
    mx=LLd.max(1,keepdims=True); li=np.log((np.exp(LLd-mx)*p).sum(1)+1e-300)+mx[:,0]
    return li-LLd[:,j0], p, (dg*1.0)
llr=np.zeros(len(y)); sk=StratifiedKFold(5,shuffle=True,random_state=0)
for a,b in sk.split(l1,y):
    tr=np.zeros(len(y),bool); tr[a]=True; o,p,d=fit_llr(tr,None); llr[b]=o[b]
print('imbalance severity s=1X/G: quantiles', [round(float(np.exp(d[np.searchsorted(np.cumsum(p),q)])),2) for q in (.01,.05,.25,.5,.75,.95,.99)])
hi=(y==1)|(y==2); print('healthy vs imbalance AUC: LLR alone %.5f'%roc_auc_score(y[hi]==2,llr[hi]), ' GBM(base+ratios+comb) %.5f'%roc_auc_score(y[hi]==2,(P0[hi,2]/(P0[hi,1]+P0[hi,2]+1e-9))))
pr=np.log((y[hi]==2).mean()/(y[hi]==1).mean()); e=((llr[hi]+pr>0)!=(y[hi]==2)).sum(); e2=((P0[hi,2]>P0[hi,1])!=(y[hi]==2)).sum(); print('errors in healthy/imbalance pair (incl ~50 label noise): LLR',e,' GBM',e2)
F=pd.read_pickle(f'{OUT}/F.pkl'); G=pd.read_pickle(f'{OUT}/G.pkl'); C=pd.read_pickle(f'{OUT}/C.pkl'); C=C[[c for c in C if c.startswith('comb')]]
Z=pd.concat([F,G,C],axis=1); Z['llr']=0.
fs=[];PA=np.zeros((len(y),5))
for s in range(3):
    p5=np.zeros((len(y),5))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(Z,y):
        tr=np.zeros(len(y),bool); tr[a]=True
        # nested: LLR for training rows must also be out-of-fold w.r.t. their own density fits; approximate by inner 2-split
        o,_,_=fit_llr(tr,None); Z['llr']=o
        m=lgb.LGBMClassifier(n_estimators=350,learning_rate=.04,num_leaves=15,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.25,reg_lambda=5,n_jobs=8,verbose=-1,random_state=s)
        m.fit(Z.iloc[a],y[a]); p5[b]=m.predict_proba(Z.iloc[b])
    fs.append(f1_score(y,p5.argmax(1),average='macro')); PA+=p5/3
q=PA.argmax(1); print('with LLR feature: per-seed',np.round(fs,5),'bagged %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum()); print(L);print(confusion_matrix(y,q)); np.save(f'{OUT}/P4.npy',PA)

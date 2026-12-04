import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from genmodel import *
from sklearn.metrics import roc_auc_score
_,y=load_y(); df,V=components('train'); z=np.load('cache/fit_train.npz'); f=df.rpm.values/60*(1+z['r'])
pair=np.where((y==1)|(y==2))[0]; yp=(y[pair]==2).astype(int)
comp=pd.DataFrame({k:V[k] for k in ('l1','n','a2','a3','t','h50','h100','base')}); comp['ty']=pd.Categorical(V['ty']).codes; comp['mb']=(df.sensor_mount=='motor_base')*1
for k in ('n','a2','a3','t','h50','h100'): comp['r_'+k]=comp[k]-comp.l1
gen=pd.read_parquet('cache/gen_full_train.parquet'); comp=pd.concat([comp,gen],axis=1)
R=z['res'][pair].astype(np.float32); w=np.hanning(2048); S=np.abs(np.fft.rfft(R*w,axis=1))**2/(w**2).sum()
l1=V['l1'][pair][:,None]
bandsHz=np.log(S[:,:1024].reshape(len(pair),64,16).mean(2))-2*l1                 # residual power in 16-Hz bands, relative to 1X
A=np.zeros((len(y),20)); od=np.r_[.25,.75,1.25,1.75,2.25,2.75,3.25,3.75,4.25,4.75,5.25,5.75,6.5,7.5,8.5,9.5,10.5,11.5,12.5,13.5]  # between-harmonic orders
Fq=np.clip(np.round(od[None]*f[pair][:,None]).astype(int),0,1024); bandsOrd=np.log(np.take_along_axis(S,Fq,1)+1e-12)-2*l1
def run(X,tag):
    p=np.zeros(len(pair))
    for s in (0,1):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(X,yp):
            p[b]+=lgb.LGBMClassifier(n_estimators=600,learning_rate=.03,num_leaves=15,min_child_samples=40,colsample_bytree=.5,subsample=.8,subsample_freq=1,verbose=-1,n_jobs=6,random_state=s).fit(X[a],yp[a]).predict_proba(X[b])[:,1]/2
    print(f'{tag}: pair errors {((p>.5)!=yp).sum()}  AUC {roc_auc_score(yp,p):.5f}',flush=True); return p
C=comp.iloc[pair].values
p0=run(C,'1X + components + likelihood features')
p1=run(np.hstack([C,bandsHz]),'  + residual spectrum (16-Hz bands, relative to 1X)')
p2=run(np.hstack([C,bandsOrd]),'  + residual between harmonics (order domain, relative to 1X)')

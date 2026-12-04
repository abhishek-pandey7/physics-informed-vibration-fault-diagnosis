"""Low-frequency fault lines: one-sided knocks put spectral lines at k x fault frequency (k=1..6) below the ringing band.
Measured on the residual along the fitted speed curve, in units of the measurement noise."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *
def low_feats(nm,bs=500):
    df=pd.read_csv(f'data/{nm}_machines.csv'); br=pd.read_csv('data/bearings.csv').set_index('bearing_model'); z=np.load(f'cache/fit_{nm}.npz')
    R=torch.tensor(z['res'].astype(np.float32),device=dev); f1=torch.tensor(df.rpm.values/60*(1+z['r']),device=dev,dtype=torch.float32); c=torch.tensor(z['c'],device=dev,dtype=torch.float32)
    B=torch.tensor(br.loc[df.bearing_model].values,device=dev,dtype=torch.float32)
    S=(torch.fft.rfft(R*w,dim=1).abs()**2/(w**2).sum()); sg=(S[:,120:400].median(1).values/np.log(2)).sqrt()     # noise sd
    out=[]
    for s in range(0,len(R),bs):
        x=R[s:s+bs]; fb=f1[s:s+bs]; th=fb[:,None]*(t+.5*c[s:s+bs,None]*t**2); Bb=B[s:s+bs]; cols=[]
        for o,side in ((Bb[:,0],None),(Bb[:,1],torch.ones_like(fb)),(2*Bb[:,2],Bb[:,3])):
            tot=0; per=[]
            for k in range(1,7):
                for of in ((0,) if side is None else (0,-1,1)):
                    od=k*o+(0 if side is None else of*side); fq=od*fb; ok=(fq>3)&(fq<1015)&(torch.min(torch.stack([(fq-hz).abs() for hz in (50.,100.)]),0).values>1.0)
                    C=(x*torch.polar(torch.ones_like(th),-2*np.pi*od[:,None]*th)).sum(1)*2/N          # complex amplitude
                    zz=(C.abs()/(sg[s:s+bs]*np.sqrt(2/N)))**2*ok; tot=tot+zz
                    if of==0: per.append(zz)
            cols+= [tot]+per[:3]
        out.append(torch.stack(cols,1).cpu())
    O=torch.cat(out).numpy(); names=[f'low_{q}_{v}' for q in 'oib' for v in ('sum','k1','k2','k3')]
    F=pd.DataFrame(np.log1p(O),columns=names); F['low_best']=F[['low_o_sum','low_i_sum','low_b_sum']].max(axis=1); return F.astype('float32')
if __name__=='__main__':
    from sklearn.metrics import roc_auc_score
    for nm in ('train','test'): low_feats(nm).to_parquet(f'cache/low_{nm}.parquet')
    _,y=load_y(); P=np.load('cache/oof_final.npy'); q=P.argmax(1); F=pd.read_parquet('cache/low_train.parquet'); K=pd.read_parquet('cache/knock_train.parquet')
    H=(y==1)&(q==1); M=(y==0)&(q==1); E=(y==0)&(P[:,0]>.95); yy=np.r_[np.zeros(H.sum()),np.ones(M.sum())]
    for c in ('low_best','low_o_sum','low_i_sum','low_b_sum'):
        v=F[c].values; print(f'{c}: AUC missed bearing vs healthy {roc_auc_score(yy,np.r_[v[H],v[M]]):.3f} | clear bearing vs healthy {roc_auc_score(np.r_[np.zeros(H.sum()),np.ones(E.sum())],np.r_[v[H],v[E]]):.3f}')
    v=K.mk1_best.values; print(f'(reference) mk1_best: AUC missed bearing vs healthy {roc_auc_score(yy,np.r_[v[H],v[M]]):.3f}')

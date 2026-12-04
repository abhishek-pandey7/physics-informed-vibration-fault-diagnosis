"""Fold-safe exact-likelihood features: fit on each fold's training rows, evaluate on all rows. Usage: exactcache.py seeds"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from exact import *; from gencache import folds
class Robust(Exact):
    def fit(s,rows_h,rows_i):
        super().fit(rows_h,rows_i); V=s.V; x=(V['l1']-V['base'])[rows_h]; t=V['ty'][rows_h]
        s.sd=pd.Series({T:1.4826*np.median(np.abs(x[t==T]-np.median(x[t==T]))) for T in TONE})
        Li=s.lik_grid(s.tens(rows_i)); W=torch.exp(Li-Li.max(1,keepdim=True).values).cpu().numpy(); p=np.ones(len(DG))/len(DG); p[DG<.05]=0; p/=p.sum(); h=.011*np.maximum(W[:,J0],1e-6)
        for _ in range(400): R=W*p*(1-.011); t_=R.sum(1)+h+1e-12; p=(R/t_[:,None]).sum(0); p/=p.sum()
        s.p=p; return s
def feats(m,rows):
    L=m.lik_grid(m.tens(rows)); lp=torch.log(tt(m.p)+1e-300); li=torch.logsumexp(L+lp[None],1)
    W=torch.softmax(L+lp[None],1); sev=(W*tt(DG)[None]).sum(1)
    return pd.DataFrame({'x_llr':(li-L[:,J0]).cpu().numpy(),'x_sev':sev.cpu().numpy(),'x_h':L[:,J0].cpu().numpy(),'x_i':li.cpu().numpy()}).clip(-500,500).astype('float32')
if __name__=='__main__':
    _,y=load_y(); dfs={}
    for nm in ('train','test'): df,V=components(nm); V['nm']=nm; dfs[nm]=prep(V,df)
    V=dfs['train']; allr=np.arange(len(y))
    for s in [int(v) for v in sys.argv[1].split(',')]:
        for f,(a,b) in enumerate(folds(y,s)):
            m=Robust(V).fit(a[y[a]==1],a[y[a]==2]); feats(m,allr).to_parquet(f'cache/exact_{s}_{f}.parquet')
        print('seed',s,flush=True)
    if 'full' in sys.argv:
        m=Robust(V).fit(np.where(y==1)[0],np.where(y==2)[0]); feats(m,allr).to_parquet('cache/exact_full_train.parquet')
        mt=Robust(dfs['test']); mt.mu,mt.sd,mt.E,mt.p=m.mu,m.sd,m.E,m.p; feats(mt,np.arange(10000)).to_parquet('cache/exact_full_test.parquet')

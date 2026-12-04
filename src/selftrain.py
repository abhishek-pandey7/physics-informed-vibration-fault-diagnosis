"""Self-training test, fold-safe. Per fold: train lgb7+ET on the training part, pseudo-label the held-out part AND the real test set,
retrain with the pseudo-labelled rows added, score the held-out part. Likelihood features for test rows fitted inside the fold."""
import os, sys, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *; from genmodel import fit, loglik, em_sev, gen_feats, components
from sklearn.ensemble import ExtraTreesClassifier
from scipy.stats import binomtest
def fit2(X,y,w,s):
    l=lgb.LGBMClassifier(**{**PARAMS,'num_leaves':7,'min_child_samples':100,'n_estimators':450,'colsample_bytree':.2},random_state=s).fit(X,y,sample_weight=w)
    e=ExtraTreesClassifier(500,min_samples_leaf=3,max_features=.3,n_jobs=6,random_state=s).fit(X,y,sample_weight=w); return l,e
def pred(m,X): return (m[0].predict_proba(X)+m[1].predict_proba(X))/2
if __name__=='__main__':
    seeds=[int(v) for v in sys.argv[1].split(',')]
    df,y=load_y(); _,V=components('train'); _,Vt=components('test'); Z=base('train'); T=base('test')
    VAR={'A_hard95':(.95,False),'B_soft70':(.70,True)}; R={k:np.zeros((len(y),5)) for k in ['base',*VAR]}
    for s in seeds:
        for f,(a,b) in enumerate(folds(y,s)):
            t0=time.time(); tr=np.zeros(len(y),bool); tr[a]=True
            G=pd.read_parquet(f'cache/gen_{s}_{f}.parquet'); M=fit(V,y,tr); ps=em_sev(loglik(M,V)[tr&(y==2)]); Gt=gen_feats(M,ps,Vt,T)
            X=pd.concat([Z,G],axis=1); Xt=pd.concat([T,Gt],axis=1)[X.columns]
            m=fit2(X.iloc[a],y[a],None,s); Pv=pred(m,X.iloc[b]); Pt=pred(m,Xt); R['base'][b]+=Pv/len(seeds)
            U=pd.concat([X.iloc[b],Xt]); Pu=np.vstack([Pv,Pt]); yu=Pu.argmax(1); cu=Pu.max(1)
            for k,(th,soft) in VAR.items():
                sel=cu>=th; XX=pd.concat([X.iloc[a],U[sel]]); yy=np.r_[y[a],yu[sel]]; ww=np.r_[np.ones(len(a)),cu[sel] if soft else np.ones(sel.sum())]
                R[k][b]+=pred(fit2(XX,yy,ww,s),X.iloc[b])/len(seeds)
            print(f'seed {s} fold {f}: {time.time()-t0:.0f}s, pseudo rows A {int((cu>=.95).sum())} B {int((cu>=.7).sum())}',flush=True)
    tag='_'.join(map(str,seeds))
    for k,P in R.items(): np.save(f'cache/st_{k}_{tag}.npy',P)
    q0=R['base'].argmax(1)
    for k,P in R.items():
        q=P.argmax(1); fcl,_,n=clean_f1(y,q); g=int(((q0!=y)&(q==y)).sum()); l=int(((q0==y)&(q!=y)).sum())
        print(f'{k}: errors {(q!=y).sum()} clean F1 {fcl:.4f} real errors {n:.0f} | vs no self-training: fixed {g} broke {l} p={binomtest(g,max(g+l,1)).pvalue:.3g}',flush=True)

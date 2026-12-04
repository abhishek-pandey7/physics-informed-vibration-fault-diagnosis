import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from gencache import folds; import torch
from sklearn.linear_model import LogisticRegression
dev='cuda'; df,y=load_y(); ref=np.load('cache/oof_final.npy')
X=np.hstack([np.load(f'cache/rocket_{t}_train.npy') for t in ('raw','ord')]).astype(np.float32); print('features',X.shape,flush=True)
Y=torch.tensor(np.eye(5)[y]*2-1,device=dev,dtype=torch.float32)
def ridge(a,b,lam):
    Xa=torch.tensor(X[a],device=dev); mu=Xa.mean(0); sd=Xa.std(0)+1e-6; Xa=(Xa-mu)/sd
    W=torch.linalg.solve(Xa.T@Xa+lam*len(a)*torch.eye(X.shape[1],device=dev),Xa.T@Y[a]); Xb=(torch.tensor(X[b],device=dev)-mu)/sd
    out=(Xb@W).cpu().numpy(); del Xa,Xb,W; torch.cuda.empty_cache(); return out
a,b=folds(y,0)[0]
pass
lam=float(sys.argv[1]) if len(sys.argv)>1 else 1.
S=np.zeros((len(y),5))
for s in (0,1,2):
    for f,(a,b) in enumerate(folds(y,s)): S[b]+=ridge(a,b,lam)/3
np.save('cache/oof_rocket.npy',S); q=S.argmax(1); f,_,n=clean_f1(y,q); print(f'MiniRocket alone: errors {(q!=y).sum()} clean F1 {f:.4f} real errors {n:.0f}')
L=np.load('cache/b_lgb7.npy'); E=np.load('cache/b_et.npy')
def nested(M,C=1.):
    P=np.zeros((len(y),5))
    for r in range(2):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+r).split(M,y):
            mu,sd=M[a].mean(0),M[a].std(0)+1e-9; P[b]+=LogisticRegression(C=C,max_iter=500,solver='newton-cg').fit((M[a]-mu)/sd,y[a]).predict_proba((M[b]-mu)/sd)/2
    return P
for nm,M in (('stack lgb7+et',np.hstack([np.log(L+1e-6),np.log(E+1e-6)])),('stack lgb7+et+MiniRocket',np.hstack([np.log(L+1e-6),np.log(E+1e-6),S]))):
    P=nested(M); q=P.argmax(1); f,_,n=clean_f1(y,q); q0=ref.argmax(1); g=int(((q0!=y)&(q==y)).sum()); l=int(((q0==y)&(q!=y)).sum())
    from scipy.stats import binomtest; print(f'{nm}: errors {(q!=y).sum()} clean F1 {f:.4f} real errors {n:.0f} | vs 02 fixed {g} broke {l} p={binomtest(g,max(g+l,1)).pvalue:.3g}')

"""Class likelihoods of (1X,2X,3X) given the hidden level G, with G integrated out. Densities are Gaussian mixtures fitted by EM on the
given training rows, per machine type and per 'process tone seen at 4X+' (one tone per machine, so then 2X/3X cannot be the tone)."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *; from sklearn.mixture import GaussianMixture
OFF=np.arange(-.9,.91,.06)                                               # grid of log G around its posterior mean
def prior_grid(M,V):
    """log p(G) + log p(noise,hum,tone | G) on a per-row grid centred on the posterior level"""
    g0,_=level(M,V); G=g0[:,None]+OFF[None]; L=np.zeros_like(G)
    for T in TONE: r=V['ty']==T; mu,sd=M[T]; L[r]=-.5*((G[r]-V['base'][r,None]-mu)/sd)**2
    L+=look(M['n'],V['n'][:,None]-G)
    for k in ('h50','h100','t'): L+=np.where(V[k+'_ok'][:,None],look(M[k],V[k][:,None]-G),0)
    return G,L
def lg(U,mu,C):
    ch=np.linalg.cholesky(C); z=np.linalg.solve(ch,(U-mu).reshape(-1,U.shape[-1]).T); return (-.5*(z**2).sum(0)-np.log(np.diag(ch)).sum()-U.shape[-1]/2*np.log(2*np.pi)).reshape(U.shape[:-1])
def em_latent(A,G,L,k=5,it=60,seed=0,out=.015):
    """mixture over u=A-G with G latent on the grid; a broad component absorbs mislabelled rows"""
    U=A[:,None,:]-G[:,:,None]; W=np.exp(L-L.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); u0=(U*W[...,None]).sum(1)
    gm=GaussianMixture(k,random_state=seed,reg_covar=2e-3).fit(u0); pi,mu,C=gm.weights_,gm.means_.copy(),gm.covariances_.copy(); m0,C0=u0.mean(0),np.cov(u0.T)*6
    for _ in range(it):
        lp=np.stack([np.log(pi[j]*(1-out)+1e-12)+lg(U,mu[j],C[j]) for j in range(k)]+[np.log(out)+lg(U,m0,C0)],2)+L[...,None]
        R=np.exp(lp-lp.max((1,2),keepdims=True)); R/=R.sum((1,2),keepdims=True); R=R[...,:k]; nk=R.sum((0,1))+1e-9; pi=nk/nk.sum()
        for j in range(k):
            mu[j]=(R[...,j,None]*U).sum((0,1))/nk[j]; d=U-mu[j]; C[j]=np.einsum('ng,nga,ngb->ab',R[...,j],d,d)/nk[j]+2e-3*np.eye(U.shape[-1])
    return pi,mu,C,m0,C0,out
def ev_latent(par,A,G,L):
    pi,mu,C,m0,C0,out=par; U=A[:,None,:]-G[:,:,None]
    lp=np.stack([np.log(pi[j]*(1-out)+1e-12)+lg(U,mu[j],C[j]) for j in range(len(pi))]+[np.log(out)+lg(U,m0,C0)],2)+L[...,None]
    return np.logaddexp.reduce(lp.reshape(len(A),-1),1)+np.log(OFF[1]-OFF[0])
def mis_feats(V,y,tr,index):
    M=fit(V,y,tr); G,L=prior_grid(M,V); A=np.stack([V['l1'],V['a2'],V['a3']],1); n=len(A); S={c:np.zeros(n) for c in ('h','i','m')}
    # healthy: G equals 1X, so evaluate the prior exactly at 1X and only model 2X/3X relative to it
    g=V['l1']; P0=look(M['n'],V['n']-g)
    for k in ('h50','h100','t'): P0=P0+np.where(V[k+'_ok'],look(M[k],V[k]-g),0)
    for T in TONE:
        mu,sd=M[T]; rT=V['ty']==T
        for tk in (True,False):
            r=rT&(V['t_ok']==tk)
            if r.sum()<60: r=rT                                          # too few rows: pool
            q=r&tr; ev=rT&(V['t_ok']==tk)
            if not ev.any(): continue
            h=q&(y==1); B=np.stack([V['a2']-g,V['a3']-g],1); gm=GaussianMixture(4,random_state=0,reg_covar=1e-3).fit(B[h]); wide=GaussianMixture(1,reg_covar=.3).fit(B[h])
            S['h'][ev]=np.logaddexp(np.log(.985)+gm.score_samples(B[ev]),np.log(.015)+wide.score_samples(B[ev]))+P0[ev]-.5*((g[ev]-V['base'][ev]-mu)/sd)**2
            for c,l in (('i',2),('m',4)):
                f=q&(y==l); S[c][ev]=ev_latent(em_latent(A[f],G[f],L[f]),A[ev],G[ev],L[ev])
    return pd.DataFrame({'q_mh':S['m']-S['h'],'q_ih':S['i']-S['h'],'q_mi':S['m']-S['i']},index=index).clip(-40,40).astype('float32')
if __name__=='__main__':
    from gencache import folds; import time
    df,V=components('train'); _,y=load_y(); Z=pd.read_parquet('cache/feat_train.parquet'); T0=time.time()
    for s in (0,1,2):
        for f,(a,b) in enumerate(folds(y,s)):
            tr=np.zeros(len(y),bool); tr[a]=True; F=mis_feats(V,y,tr,Z.index); F.to_parquet(f'cache/mis_{s}_{f}.parquet')
            if s==0 and f==0:
                P=np.load('cache/b_lgb7.npy'); m=np.isin(np.arange(len(y)),b)&np.isin(y,[1,4]); from sklearn.metrics import roc_auc_score
                print('fold sec',round(time.time()-T0),' finite',np.isfinite(F.values).all(),' misalign vs healthy AUC: likelihood %.5f  current LGBM %.5f'%(roc_auc_score(y[m]==4,F.q_mh[m]),roc_auc_score(y[m]==4,P[m,4]/(P[m,1]+P[m,4]))),flush=True)
        print('seed',s,round(time.time()-T0),flush=True)

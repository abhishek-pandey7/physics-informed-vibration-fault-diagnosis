"""Pairwise specialist refinement. The 5-class model (02) decides the pair; a specialist trained only on that pair re-splits the
probability mass of the two classes. Fold-safe: same folds/seeds as 02, likelihood features fitted inside each fold."""
import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *; from gencache import folds
from scipy.stats import binomtest
def comp_frame(nm):
    df,V=components(nm); c=pd.DataFrame({k:V[k] for k in ('l1','n','a2','a3','t','h50','h100','base')}); c['ty']=pd.Categorical(V['ty'],categories=list(TONE)).codes; c['mb']=(df.sensor_mount=='motor_base').values*1
    for k in ('n','a2','a3','t','h50','h100'): c['r_'+k]=c[k]-c.l1
    c['f']=pd.read_parquet(f'cache/feat_{nm}.parquet')['f'].values; return c
SPEC={'h_i':(1,2),'b_h':(0,1),'m_h':(4,1)}
def spec_model(s): return lgb.LGBMClassifier(n_estimators=600,learning_rate=.03,num_leaves=15,min_child_samples=40,colsample_bytree=.5,subsample=.8,subsample_freq=1,verbose=-1,n_jobs=6,random_state=s)
def refine(P,S,pair):
    """P: 5-class probs; S: specialist prob of the SECOND class of the pair... returns refined probs"""
    a,b=pair; Q=P.copy(); m=P[:,a]+P[:,b]; Q[:,a]=m*(1-S); Q[:,b]=m*S; return Q
if __name__=='__main__':
    _,y=load_y(); C=comp_frame('train'); Z=pd.concat([pd.read_parquet('cache/feat_train.parquet'),pd.read_parquet('cache/knock_train.parquet')],axis=1)
    ref=np.load('cache/oof_final.npy'); which=sys.argv[1] if len(sys.argv)>1 else 'h_i'; featset=sys.argv[2] if len(sys.argv)>2 else 'comp'
    a_,b_=SPEC[which]; S=np.zeros(len(y))
    for s in (0,1,2):
        for f,(tr,va) in enumerate(folds(y,s)):
            G=pd.read_parquet(f'cache/gen_{s}_{f}.parquet'); X=pd.concat([C,G] if featset=='comp' else [Z,G],axis=1).values
            t=tr[np.isin(y[tr],[a_,b_])]; S[va]+=spec_model(s).fit(X[t],(y[t]==b_).astype(int)).predict_proba(X[va])[:,1]/3
    np.save(f'cache/spec_{which}_{featset}.npy',S)
    Q=refine(ref,S,(a_,b_)); q0,q=ref.argmax(1),Q.argmax(1)
    for nm,P_ in (('02',ref),(f'02 + {which} specialist ({featset})',Q)):
        qq=P_.argmax(1); fcl,_,n=clean_f1(y,qq); print(f'{nm}: errors {(qq!=y).sum()} clean F1 {fcl:.4f} real errors {n:.0f}')
    g=int(((q0!=y)&(q==y)).sum()); l=int(((q0==y)&(q!=y)).sum()); print(f'  fixed {g} broke {l} p={binomtest(g,max(g+l,1)).pvalue:.3g}')

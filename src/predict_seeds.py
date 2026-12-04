"""Submission 04: exactly 02's recipe (lgb7 + ExtraTrees leaf 3, same features), averaged over 20 seeds instead of 5."""
import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from predict import *; from sklearn.ensemble import ExtraTreesClassifier
def m_et6(X,y,Xs,s): m=ExtraTreesClassifier(500,min_samples_leaf=3,max_features=.3,n_jobs=6,random_state=s).fit(X,y); out=[m.predict_proba(q) for q in Xs]; del m; return out
MODELS['et']=m_et6
n=int(sys.argv[1]) if len(sys.argv)>1 else 20
df,y=load_y(); P=final(base('train'),base('test'),y,seeds=range(n)); np.save(f'cache/test_04_02x{n}seeds.npy',P); out=f'submissions/04_02_{n}seeds.csv'; write_sub(P,out)
P2=np.load('cache/test_02_gen_knock_trees.npy'); b=pd.read_csv('submissions/02_gen_knock_trees.csv'); o=pd.read_csv(out); d=o.label!=b.label
print('rows changed vs 02:',d.sum()); print(pd.crosstab(b.label[d].rename('02 said'),o.label[d].rename('04 says')))
print('their 02 probabilities (top two classes):'); print(np.round(np.sort(P2[d.values],1)[:,-2:],3))

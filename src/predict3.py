"""Submission 03: identical to 02 except ExtraTrees min_samples_leaf=1 (3-seed CV: 7 fixed, 0 broken vs 02, p=0.016)."""
import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from predict import *; from sklearn.ensemble import ExtraTreesClassifier
def m_et1(X,y,Xs,s): m=ExtraTreesClassifier(500,min_samples_leaf=1,max_features=.3,n_jobs=6,random_state=s).fit(X,y); return [m.predict_proba(q) for q in Xs]
MODELS['et']=m_et1
df,y=load_y(); P=final(base('train'),base('test'),y); np.save('cache/test_03_et_leaf1.npy',P); write_sub(P,'submissions/03_et_leaf1.csv')
b=pd.read_csv('submissions/02_gen_knock_trees.csv'); o=pd.read_csv('submissions/03_et_leaf1.csv'); d=o.label!=b.label
print('rows changed vs 02:',d.sum()); print(pd.crosstab(b.label[d].rename('02 said'),o.label[d].rename('03 says')))

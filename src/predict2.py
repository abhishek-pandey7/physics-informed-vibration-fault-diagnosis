"""Train on all rows and predict test, with optional extra blocks. Run from the folder whose cache/ holds the features.
Usage: predict2.py OUT.csv [static_blocks] [full_blocks] [n_seeds]   (full blocks: cache/{b}_full_{train,test}.parquet)"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
out=sys.argv[1]; st=[b for b in (sys.argv[2] if len(sys.argv)>2 else '').split(',') if b]; fb=[b for b in (sys.argv[3] if len(sys.argv)>3 else '').split(',') if b]; ns=int(sys.argv[4]) if len(sys.argv)>4 else 5
df,y=load_y()
X=pd.concat([base('train')]+[pd.read_parquet(f'cache/{b}_train.parquet') for b in st]+[pd.read_parquet('cache/gen_full_train.parquet')]+[pd.read_parquet(f'cache/{b}_full_train.parquet') for b in fb],axis=1)
Q=pd.concat([base('test')]+[pd.read_parquet(f'cache/{b}_test.parquet') for b in st]+[pd.read_parquet('cache/gen_full_test.parquet')]+[pd.read_parquet(f'cache/{b}_full_test.parquet') for b in fb],axis=1)[X.columns]
P=sum(MODELS[m](X,y,[Q],s)[0] for m in ('lgb7','et') for s in range(ns))/(2*ns); np.save(out.replace('.csv','.npy'),P); write_sub(P,out)
root='..' if os.path.basename(os.getcwd())=='v2' else '.'; b=pd.read_csv(f'{root}/submissions/02_gen_knock_trees.csv'); o=pd.read_csv(out); d=o.label!=b.label
print('rows changed vs 02:',d.sum()); print(pd.crosstab(b.label[d].rename('02 said'),o.label[d].rename('new says')))

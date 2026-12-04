import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from genmodel import *
_,y=load_y(); Po=np.load('cache/oof_final.npy'); Pt=np.load('cache/test_02_gen_knock_trees.npy')
def conf_table(P,tag):
    m=P.max(1); q=P.argmax(1); print(f'{tag}: share with top probability <0.6 {np.mean(m<.6):.4f}, <0.9 {np.mean(m<.9):.4f}, <0.99 {np.mean(m<.99):.4f}')
    srt=np.sort(P,1); pairs={}
    for i in np.where(m<.9)[0]: a,b=sorted(np.argsort(-P[i])[:2]); k=f'{LABELS[a][:4]}/{LABELS[b][:4]}'; pairs[k]=pairs.get(k,0)+1
    print('   borderline (<0.9) by class pair, per 10k rows:',{k:round(v*10000/len(P)) for k,v in sorted(pairs.items(),key=lambda x:-x[1])[:6]})
conf_table(Po,'train (out-of-fold)'); conf_table(Pt,'test (02 predictions)')
# severity of imbalance: posterior 1X/G for rows predicted imbalance
G=pd.read_parquet('cache/gen_full_train.parquet'); Gt=pd.read_parquet('cache/gen_full_test.parquet')
qo,qt=Po.argmax(1),Pt.argmax(1)
for nm,g,q in (('train',G,qo),('test',Gt,qt)):
    s=np.exp(g.g_1[q==2]); print(f'{nm}: predicted-imbalance rows: 1X/G quantiles 1/5/10/25/50%:',np.quantile(s,[.01,.05,.1,.25,.5]).round(2),' share with 1X/G<2: %.3f'%np.mean(s<2))
    s=np.exp(g.g_1[q==1]); print(f'{nm}: predicted-healthy rows: 1X/G quantiles 50/90/99%:',np.quantile(s,[.5,.9,.99]).round(2),' share >1.4: %.4f'%np.mean(s>1.4))
# whole-population checks on raw quantities (no model): distribution of the hidden-level ratio and knock strength
K=pd.read_parquet('cache/knock_train.parquet'); Kt=pd.read_parquet('cache/knock_test.parquet')
from scipy.stats import ks_2samp
for c in ('mk1_best',): print(f'{c}: KS train vs test p={ks_2samp(K[c],Kt[c]).pvalue:.3f}; share above 3: train {np.mean(K[c]>3):.4f} test {np.mean(Kt[c]>3):.4f}')
for c in ('g_1','g_llr','g_2'): print(f'{c}: KS train vs test p={ks_2samp(G[c],Gt[c]).pvalue:.3f}')

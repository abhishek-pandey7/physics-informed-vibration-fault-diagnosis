import sys; sys.path.insert(0,'src')
from common import *
from sklearn.metrics import mutual_info_score
from feats import ORD; K=len(ORD)
df,y=load_y(); te=pd.read_csv('data/test_machines.csv')
# 1) does the machine ID carry the label?
d=df.id.str[2:]; print('ID prefixes train/test:',df.id.str[:2].unique(),te.id.str[:2].unique(),' lengths',d.str.len().unique())
for i in range(7): print(f' digit {i}: MI with label {mutual_info_score(d.str[i],y):.4f}',end='')
print(); n=d.astype(int)
print(' best ID-number modulus vs label:',max(((mutual_info_score(n%k,y),k) for k in range(2,60)))) ; print(' label entropy %.3f'%mutual_info_score(y,y))
# 2) does row order carry the label?
print('row order: same label as previous row %.4f (random would be %.4f)'%((y[1:]==y[:-1]).mean(),(np.bincount(y)**2).sum()/len(y)**2))
# 3) absolute phase of each order at the start of the record: random, or fixed per class?
z=np.load('cache/fit_train.npz'); A=z['coef']; f=df.rpm.values/60*(1+z['r']); c=z['c']; th0=f*(-.5+.125*c)
for k,o in enumerate(ORD[:8]):
    psi=np.arctan2(A[:,K+k],A[:,k]); ph=(2*np.pi*o*th0-psi)
    out=[]
    for l in range(5):
        m=(y==l); R=np.abs(np.mean(np.exp(1j*ph[m]))); out.append(f'{LABELS[l][:5]} {R:.3f}')
    print(f'order {o}: phase concentration at record start  '+' | '.join(out))
# 4) other generator fingerprints
X=np.load('data/train_vibration.npy')
for nm,v in (('first sample',X[:,0].astype(float)),('mean (DC)',X.astype(np.float32).mean(1)),('last sample',X[:,-1].astype(float))):
    print(f'{nm}: MI with label (20 bins) {mutual_info_score(pd.qcut(v,20,labels=False,duplicates="drop"),y):.4f}')

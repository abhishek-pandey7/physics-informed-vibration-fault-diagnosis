import sys; sys.path.insert(0,'src')
from common import *
df,y=load_y(); P=np.load('cache/oof_final.npy'); q=P.argmax(1); w=q!=y; conf=P.max(1)
Z=pd.read_parquet('cache/feat_train.parquet'); f=Z['f'].values
# distance of each low harmonic from each hum line, in Hz
def dist(hz): return np.min(np.stack([np.abs(k*f-hz) for k in (1,2,3,4)]),0)
d50,d100=dist(50),dist(100)
for nm,d in (('nearest harmonic to 50 Hz',d50),('nearest harmonic to 100 Hz',d100)):
    for lo,hi in ((0,.3),(.3,.7),(.7,1.5),(1.5,3),(3,99)):
        m=(d>=lo)&(d<hi); print(f'{nm} {lo}-{hi} Hz: rows {m.sum():5d} error {w[m].mean():.4f} soft-error {(w&(conf<.95))[m].mean():.4f}')
# which harmonic collides, error by class pair
which=lambda hz:np.argmin(np.stack([np.abs(k*f-hz) for k in (1,2,3,4)]),0)+1
c=(d50<.7)|(d100<.7)
print('collision rows',c.sum(),'error %.4f vs others %.4f'%(w[c].mean(),w[~c].mean()))
t=pd.crosstab(pd.Series(np.array(LABELS)[y][c&w],name='true'),pd.Series(np.array(LABELS)[q][c&w],name='pred')); print(t)
print('collision by harmonic (1X..4X at 50 Hz):',{k:(int(((which(50)==k)&(d50<.7)).sum()),round(float(w[(which(50)==k)&(d50<.7)].mean()),4)) for k in (1,2,3,4)})
print('collision by harmonic (1X..4X at 100 Hz):',{k:(int(((which(100)==k)&(d100<.7)).sum()),round(float(w[(which(100)==k)&(d100<.7)].mean()),4)) for k in (1,2,3,4)})
# are amplitude estimates blowing up (ill-conditioned split between harmonic and hum)?
for nm,m in (('rows with 1X within 0.3 Hz of 50',(np.abs(f-50)<.3)),('rows far from hum',(d50>3)&(d100>3))):
    print(nm,'| h50 p50/p99',np.percentile(np.exp(Z.h50[m]),[50,99]).round(4),' 1X p50/p99',np.percentile(np.exp(Z.la1[m]),[50,99]).round(4))

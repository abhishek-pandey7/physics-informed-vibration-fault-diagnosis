import sys; sys.path.insert(0,'src')
from exact import *
_,y=load_y(); P=np.load('cache/oof_final.npy'); df,V=components('train'); V['nm']='train'; V=prep(V,df)
lb=V['l1']-V['base']; ty=V['ty']
for T in TONE:
    a=lb[(y==1)&(ty==T)]; b=lb[(y==1)&(P[:,1]>.9)&(ty==T)]
    print(f'{T}: sd all-healthy-labelled {a.std():.3f} | robust (MAD) {1.4826*np.median(np.abs(a-np.median(a))):.3f} | confident rows sd {b.std():.3f}')
pair=(y==1)|(y==2); yy=y[pair]==2; H=np.where(y==1)[0]; I=np.where(y==2)[0]; pr=np.log(len(I)/len(H))
class Robust(Exact):
    def fit(s,rows_h,rows_i):
        super().fit(rows_h,rows_i)
        x=(V['l1']-V['base'])[rows_h]; t=V['ty'][rows_h]
        s.sd=pd.Series({T:1.4826*np.median(np.abs(x[t==T]-np.median(x[t==T]))) for T in TONE})
        # refit severity with the new prior
        di=s.tens(rows_i); Li=s.lik_grid(di); W=torch.exp(Li-Li.max(1,keepdim=True).values).cpu().numpy(); p=np.ones(len(DG))/len(DG); p[DG<.05]=0; p/=p.sum(); h=.011*np.maximum(W[:,J0],1e-6)
        for _ in range(400): R=W*p*(1-.011); t_=R.sum(1)+h+1e-12; p=(R/t_[:,None]).sum(0); p/=p.sum()
        s.p=p; return s
llr=np.zeros(len(y))
for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(y,y):
    m=Robust(V).fit(np.intersect1d(a,H),np.intersect1d(a,I)); llr[b]=m.llr(b)
print('REAL, robust prior: exact-likelihood alone, pair errors',((llr[pair]+pr>0)!=yy).sum(),'(was 279; final model 241)')
np.save('cache/exact_llr_robust_oof0.npy',llr)

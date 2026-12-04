"""Likelihood of non-fault components given hidden level G -> evidence for excess 1X (imbalance).
All densities are estimated from the training rows passed in."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from physfit import *
from feats import ORD
K=len(ORD); TONE={'compressor':(2,3,4),'conveyor_motor':(3,4,5,6),'fan':(4,5,6,7,8,9,10,11,12),'pump':(5,6,7)}
BW=.02; E0=-7.; NB=500                                     # log-ratio grid
DG=np.arange(-.30,2.6,.02); J0=int(np.argmin(abs(DG)))
def components(nm,D='data',C='cache'):
    df=pd.read_csv(f'{D}/{nm}_machines.csv'); z=np.load(f'{C}/fit_{nm}.npz'); A=z['coef']; amp=np.hypot(A[:,:K],A[:,K:2*K]); a=dict(zip(ORD,amp.T))
    R=torch.tensor(z['res'].astype(np.float32),device=dev); S=(torch.fft.rfft(R*w,dim=1).abs()**2/(w**2).sum()).cpu().numpy()[:,120:1015]
    q=np.quantile(S,.8,axis=1,keepdims=True); n=np.sqrt(np.where(S<=q,S,0).sum(1)/(S<=q).sum(1)/.5976)
    m=np.where(df.sensor_mount=='motor_base',1.5,1.); f=df.rpm.values/60*(1+z['r']); snr=n*np.sqrt(2/N)
    h50=np.hypot(A[:,2*K],A[:,2*K+2]);h100=np.hypot(A[:,2*K+1],A[:,2*K+3])
    near=lambda h:np.min([abs(o*f-h) for o in (1,2,3,4,5,6,7,8)],0)<1.6
    V=dict(l1=np.log(a[1]+1e-6),n=np.log(n/m),a2=np.log(a[2]+1e-6),a3=np.log(a[3]+1e-6),h50=np.log(h50+1e-6),h100=np.log(h100+1e-6))
    V['h50_ok']=(h50>5*snr)&~near(50); V['h100_ok']=(h100>5*snr)&~near(100)
    to=np.zeros(len(df)); tv=np.full(len(df),-20.)
    for T,os_ in TONE.items():
        r=(df.machine_type==T).values; os_=[o for o in os_ if o>3]; M=np.stack([a[o] for o in os_],1)
        k=M.argmax(1); to=np.where(r,np.array(os_)[k],to); tv=np.where(r,np.log(M.max(1)+1e-6),tv)
    V['t']=tv; V['t_ok']=tv>np.log(6*snr); V['base']=.0075*df.load_pct.values; V['ty']=df.machine_type.values
    return df,V
def dens(x,floor=2e-3,sm=1.0):
    h=np.histogram(x,NB,(E0,E0+NB*BW))[0].astype(float); k=np.exp(-.5*(np.arange(-4,5)/sm)**2); h=np.convolve(h,k/k.sum(),'same'); return h/h.sum()/BW+floor
def look(f,x): return np.log(f[np.clip(((x-E0)/BW).astype(int),0,NB-1)])
def fit(V,y,tr):
    """healthy rows define all ratio densities."""
    M={}; h=tr&(y==1); l=V['l1']; ex=(l-V['n'])                      # 1X/noise: impossible for healthy if > log(1/.115)
    h=h&(ex<np.log(1/.11))
    M['n']=dens((V['n']-l)[h],sm=.7)
    for k in ('h50','h100'): M[k]=dens((V[k]-l)[h&V[k+'_ok']])
    M['t']=dens((V['t']-l)[h&V['t_ok']])
    for T in TONE:
        g=h&(V['ty']==T); x=(l-V['base'])[g]; M[T]=(np.median(x),x.std()); 
        M[T,'a2']=dens((V['a2']-l)[g],sm=1.5 if T!='compressor' else 2.5); M[T,'a3']=dens((V['a3']-l)[g],sm=2.5)
    return M
def loglik(M,V):
    """rows x DG: log p(1X & other components | G=1X/exp(d))"""
    n=len(V['l1']); L=np.zeros((n,len(DG))); l=V['l1']
    for j,d in enumerate(DG):
        g=l-d; x=look(M['n'],V['n']-g)
        for k in ('h50','h100','t'): x=x+np.where(V[k+'_ok'],look(M[k],V[k]-g),0)
        for T in TONE:
            r=V['ty']==T; mu,sd=M[T]; gr=g[r]
            x[r]+=-.5*((gr-V['base'][r]-mu)/sd)**2+look(M[T,'a2'],V['a2'][r]-gr)+look(M[T,'a3'],V['a3'][r]-gr)
        L[:,j]=x
    return L
def em_sev(L,eps=.011,it=400):
    """severity density from imbalance-labelled rows, with a mislabelled-healthy spike"""
    p=np.ones(len(DG))/len(DG); p[DG<.05]=0; p/=p.sum(); mx=L.max(1,keepdims=True); W=np.exp(L-mx); h=eps*W[:,J0]
    for _ in range(it):
        R=W*p*(1-eps); s=R.sum(1)+h; p=(R/s[:,None]).sum(0); p=np.convolve(p,[.15,.7,.15],'same'); p[DG<.05]=0; p/=p.sum()
    return p
def llr(L,p):
    mx=L.max(1,keepdims=True); return np.log((np.exp(L-mx)*p).sum(1)+1e-300)+mx[:,0]-L[:,J0]
def post_level(L):
    """posterior mean/sd of log(1X/G) under a flat prior on the excess -> generic 'excess 1X' features"""
    W=np.exp(L-L.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); m=(W*DG).sum(1); return m,np.sqrt((W*DG**2).sum(1)-m**2)
GG=np.arange(-6.2,.2,.02)
def level(M,V):
    """posterior mean/sd of log G from noise, hum, tone and the machine-type prior only (no 1X-3X)"""
    n=len(V['l1']); L=np.zeros((n,len(GG))); mu=np.zeros(n); sd=np.ones(n)
    for T in TONE: r=V['ty']==T; mu[r],sd[r]=M[T]
    for j,g in enumerate(GG):
        x=-.5*((g-V['base']-mu)/sd)**2+look(M['n'],V['n']-g)
        for k in ('h50','h100','t'): x=x+np.where(V[k+'_ok'],look(M[k],V[k]-g),0)
        L[:,j]=x
    W=np.exp(L-L.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); m=(W*GG).sum(1); return m,np.sqrt(np.maximum((W*GG**2).sum(1)-m**2,0))
def gen_feats(M,p,V,Z):
    L=loglik(M,V); m,s=post_level(L); g,gs=level(M,V)
    F={'g_llr':llr(L,p),'g_ex':m,'g_exsd':s,'g_lev':g,'g_levsd':gs,'g_1':V['l1']-g,'g_2':V['a2']-g,'g_3':V['a3']-g}
    F['g_23']=np.log(np.exp(2*(V['a2']-g))+np.exp(2*(V['a3']-g)))
    for k in ('la4','la5','la6','la7','la8','la9','la10','half','hi_sum'): F['g_'+k]=Z[k].values*(.5 if k in('half','hi_sum') else 1)-g
    return pd.DataFrame(F,index=Z.index)
if __name__=='__main__':
    from sklearn.metrics import roc_auc_score
    df,V=components('train'); _,y=load_y(); pair=(y==1)|(y==2); o=np.zeros(len(y)); P=np.load('cache/oof_baseline.npy')
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(y,y):
        tr=np.zeros(len(y),bool); tr[a]=True; M=fit(V,y,tr); L=loglik(M,V); p=em_sev(L[tr&(y==2)]); o[b]=llr(L,p)[b]
    c=np.cumsum(p); print('severity s quantiles',[round(float(np.exp(DG[np.searchsorted(c,q)])),2) for q in (.01,.05,.25,.5,.75,.95,.99)])
    t=o[pair]+np.log((y==2).sum()/(y==1).sum()); yy=y[pair]==2
    print('pair AUC new LLR %.5f | baseline GBM %.5f'%(roc_auc_score(yy,t),roc_auc_score(yy,P[pair,2]/(P[pair,1]+P[pair,2]))))
    print('pair errors new LLR alone',((t>0)!=yy).sum(),' baseline GBM',((P[pair,2]>P[pair,1])!=yy).sum())

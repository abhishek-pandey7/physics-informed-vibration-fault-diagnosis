"""Exact healthy-vs-imbalance likelihood under the measured generator: every component = G * U(lo,hi), independent;
amplitudes measured with complex Gaussian noise (Rician); noise level measured to ~2.5%. Severity prior by EM."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bounds import *
import torch
DEV='cuda'; UG=torch.linspace(0,1,49,device=DEV)[:,None]                 # u-grid (mid-points), shape 49x1
CMP=('a2','a3','t','h100','h50')
def tt(x): return torch.as_tensor(np.asarray(x,dtype=np.float64),device=DEV)
def rice_log(a,nu,s):                                                        # log Rician pdf, broadcast
    x=a*nu/s**2; return torch.log(a/s**2)-(a-nu)**2/(2*s**2)+torch.log(torch.special.i0e(x))
def comp_ll(a,g,lo,hi,s):
    """log p(a | G=e^g): mean over u~U(lo,hi) of Rice(a; e^g u, s). a,s: (n,) ; g: (n,k) -> (n,k)"""
    u=lo+(hi-lo)*(UG+.5/48)[:-1]                                              # 48 points
    nu=torch.exp(g)[None]*u[:,:,None] if g.dim()==2 else None
    nu=torch.exp(g)[:,:,None]*u.T[None]                                       # n,k,48
    L=rice_log(a[:,None,None],nu,s[:,None,None]); return torch.logsumexp(L,2)-np.log(L.shape[2])
def noise_ll(n,g,lo,hi,rel=.025):
    r=n[:,None]-g; nd=torch.distributions.Normal(0.,1.)
    p=(nd.cdf((np.log(hi)-r)/rel)-nd.cdf((np.log(lo)-r)/rel)).clamp(min=1e-12)*torch.exp(r)/(hi-lo); return torch.log(p)
class Exact:
    def __init__(s,V): s.V=V
    def tens(s,rows):
        V=s.V; d={k:tt(np.exp(V[k][rows])) for k in CMP}; d['l1']=tt(V['l1'][rows]); d['n']=tt(V['n'][rows]); d['sc']=tt(V['sc'][rows])
        d['ok']={'a2':tt(V['ok2'][rows]),'a3':tt(V['ok3'][rows]),'t':tt(V['t_ok'][rows]),'h100':tt(V['h100_ok'][rows]),'h50':tt(V['h50_ok'][rows])}
        d['mu']=tt(V['base'][rows]+s.mu[V['ty'][rows]]); d['sd']=tt(s.sd[V['ty'][rows]]); return d
    def ll_given_g(s,d,g):
        L=noise_ll(d['n'],g,*s.E['n'])+(-.5*((g-d['mu'][:,None])/d['sd'][:,None])**2-torch.log(d['sd'][:,None]))
        for k in CMP: L=L+torch.where(d['ok'][k][:,None]>0,comp_ll(d[k],g,*s.E[k],d['sc']),torch.zeros((),device=DEV,dtype=g.dtype))
        return L
    def fit(s,rows_h,rows_i,y_h_clean=None):
        V=s.V; ty=V['ty']; s.mu=pd.Series({T:np.median((V['l1']-V['base'])[rows_h][ty[rows_h]==T]) for T in TONE}); s.sd=pd.Series({T:(V['l1']-V['base'])[rows_h][ty[rows_h]==T].std() for T in TONE})
        s.E={}; d=s.tens(rows_h); g=d['l1'][:,None]
        nr=np.exp(V['n'][rows_h]-V['l1'][rows_h]); s.E['n']=tuple(np.quantile(nr,[.005,.995]))
        for k in CMP:                                                           # ML edges per component, healthy rows (G = 1X)
            ok=d['ok'][k]>0; a=d[k][ok]; gg=g[ok]; sc=d['sc'][ok]; r=(a/torch.exp(gg[:,0])).cpu().numpy(); q0,q1=np.quantile(r,[.01,.99])
            best=(-np.inf,None)
            for lo in np.linspace(max(q0*.6,0),q0*1.2,13):
                for hi in np.linspace(q1*.85,q1*1.1,13):
                    if hi<=lo+1e-3: continue
                    ll=comp_ll(a,gg,lo,hi,sc)[:,0]; v=torch.clamp(ll,min=-30).sum().item()      # clamp: label-noise rows can't dominate
                    if v>best[0]: best=(v,(lo,hi))
            s.E[k]=best[1]
        best=(-np.inf,None); nn=d['n']
        for lo in np.linspace(.10,.13,13):                                      # ML noise edges, same robust clamp
            for hi in np.linspace(.38,.43,11):
                v=torch.clamp(noise_ll(nn,g,lo,hi)[:,0],min=-30).sum().item()
                if v>best[0]: best=(v,(lo,hi))
        s.E['n']=best[1]
        di=s.tens(rows_i); Li=s.lik_grid(di); p=np.ones(len(DG))/len(DG); p[DG<.05]=0; p/=p.sum(); W=torch.exp(Li-Li.max(1,keepdim=True).values).cpu().numpy(); h=.011*np.maximum(W[:,J0],1e-6)
        for _ in range(300):
            R=W*p*(1-.011); t_=R.sum(1)+h+1e-12; p=(R/t_[:,None]).sum(0); p=np.convolve(p,[.15,.7,.15],'same'); p[DG<.05]=0; p/=p.sum()
        s.p=p; return s
    def lik_grid(s,d,bs=2000):
        out=[]
        for i in range(0,len(d['l1']),bs):
            dd={k:(v[i:i+bs] if torch.is_tensor(v) else {kk:vv[i:i+bs] for kk,vv in v.items()}) for k,v in d.items()}
            out.append(s.ll_given_g(dd,dd['l1'][:,None]-tt(DG)[None]))
        return torch.cat(out)
    def llr(s,rows):
        L=s.lik_grid(s.tens(rows)); lp=torch.log(tt(s.p)+1e-300); return (torch.logsumexp(L+lp[None],1)-L[:,J0]).cpu().numpy()

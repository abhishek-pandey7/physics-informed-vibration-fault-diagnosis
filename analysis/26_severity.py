import sys; sys.path.insert(0,'src')
from exact import *
_,y=load_y(); df,V=components('train'); V['nm']='train'; V=prep(V,df)
H=np.where(y==1)[0]; I=np.where(y==2)[0]; m=Exact(V).fit(H,I)
Li=m.lik_grid(m.tens(I)); W=torch.exp(Li-Li.max(1,keepdim=True).values).cpu().numpy()
def em(smooth,it=500,eps=.011):
    p=np.ones(len(DG))/len(DG); p[DG<.0]=0; p/=p.sum(); h=eps*np.maximum(W[:,J0],1e-6)
    for _ in range(it):
        R=W*p*(1-eps); t_=R.sum(1)+h+1e-12; p=(R/t_[:,None]).sum(0)
        if smooth: p=np.convolve(p,[.15,.7,.15],'same')
        p/=p.sum()
    return p
for sm in (True,False):
    p=em(sm); c=np.cumsum(p); print('smoothed each step' if sm else 'no smoothing      ','severity 1X/G quantiles 0.5/1/2/5/10/25/50/90/99%:',[round(float(np.exp(DG[np.searchsorted(c,q)])),2) for q in (.005,.01,.02,.05,.1,.25,.5,.9,.99)])
p=em(False); s=np.exp(DG); print('unsmoothed mass by severity bin:',{f'{a}-{b}':round(float(p[(s>=a)&(s<b)].sum()),4) for a,b in ((0,1.1),(1.1,1.3),(1.3,1.4),(1.4,1.5),(1.5,1.6),(1.6,1.8),(1.8,2.2),(2.2,3),(3,5),(5,8),(8,20))})

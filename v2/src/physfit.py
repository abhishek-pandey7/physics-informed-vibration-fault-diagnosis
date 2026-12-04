"""Per-record speed+drift fit: f(t)=f_tach*(1+r)*(1+c*tau), tau in [-.5,.5].  GPU grid -> refine."""
import numpy as np, torch
dev='cuda'; N=2048
t=(torch.arange(N,device=dev,dtype=torch.float32)/2048-.5)
w=torch.hann_window(N,periodic=False,device=dev)
def noise_var(X):
    P=(torch.fft.rfft(X*w,dim=1).abs()**2)[:,5:]
    return P.median(1).values/np.log(2)/ (w**2).sum()      # sample noise variance
def energy(xw,fb,orders,R,C,tt):
    # R,C: B,G -> returns B,G energy sum
    th=fb[:,None,None]*(1+R[:,:,None])*(tt+0.5*C[:,:,None]*tt**2)
    out=0
    e=torch.polar(torch.ones_like(th),-2*np.pi*th)
    cur=torch.ones_like(e); k=0
    for o in orders:
        while k<o: cur=cur*e; k+=1
        out=out+((cur*xw[:,None]).sum(-1).abs()**2)
    return out
def fit_speed(X,f0,bs=64,sr=.0042,sc=.0050,orders2=(1,2,3,4,5,6)):
    X=X-X.mean(1,keepdim=True); s2=noise_var(X); W2=(w**2).sum()
    # decimate to 512Hz for coarse stage
    F=torch.fft.rfft(X,dim=1)[:,:257].clone(); F[:,256]=0
    Xd=torch.fft.irfft(F,n=512,dim=1)/4; td=t[::4]; wd=w[::4]
    r=torch.arange(-.016,.01601,.0008,device=dev); c=torch.arange(-.02,.0201,.0025,device=dev)
    G1,G2=torch.meshgrid(r,c,indexing='ij'); G1=G1.flatten();G2=G2.flatten()
    Rs=[];Cs=[]
    for s in range(0,len(X),bs):
        xb=Xd[s:s+bs]*wd; fb=f0[s:s+bs]; B=len(xb)
        R=G1[None].expand(B,-1); C=G2[None].expand(B,-1)
        def obj(x,R,C,o,tt,sc2):
            # log posterior: 2*|<x,e>|^2/(sum w^2 * s2) /2 ...
            return energy(x,fb,o,R,C,tt)*sc2/(W2*s2[s:s+bs,None])-R**2/(2*sr**2)-C**2/(2*sc**2)
        E=obj(xb,R,C,(1,2,3),td,16.); k=E.argmax(1,keepdim=True)
        rb=R.gather(1,k);cb=C.gather(1,k)
        hr,hc=.0008,.0025; xf=X[s:s+bs]*w
        d=torch.arange(-3,4,device=dev,dtype=torch.float32)/3
        D1,D2=torch.meshgrid(d,d,indexing='ij');D1=D1.flatten()[None];D2=D2.flatten()[None]
        for lev in range(6):
            R=rb+D1*hr; C=cb+D2*hc
            if lev<2: E=obj(xb,R,C,(1,2,3),td,16.)
            else: E=obj(xf,R,C,orders2,t,1.)
            k=E.argmax(1,keepdim=True); rb=R.gather(1,k);cb=C.gather(1,k); hr*=.5;hc*=.5
        Rs.append(rb[:,0]);Cs.append(cb[:,0])
    return torch.cat(Rs),torch.cat(Cs)
MERGE_HZ=0.5     # v2: a hum line closer than this to any modelled order is not separately resolvable in 1 s -> drop it
def basis(f0,r,c,orders,hum=(50.,100.)):
    """B,2K+2H+1,N regressors: cos/sin per order, hum, const"""
    th=f0[:,None]*(1+r[:,None])*(t+0.5*c[:,None]*t**2)
    o=torch.tensor(orders,device=dev,dtype=torch.float32)
    ph=2*np.pi*o[None,:,None]*th[:,None]
    parts=[torch.cos(ph),torch.sin(ph)]
    if len(hum):
        h=2*np.pi*torch.tensor(hum,device=dev)[:,None]*t
        fo=(f0*(1+r))[:,None]*o[None]; keep=torch.stack([(fo-hz).abs().amin(1)>=MERGE_HZ for hz in hum],1).float()[:,:,None]   # B,H,1
        parts+=[torch.cos(h)[None]*keep,torch.sin(h)[None]*keep]
    parts.append(torch.ones(len(f0),1,N,device=dev))
    return torch.cat(parts,1)
def lsq(X,Bm,ridge=1e-2):
    A=(Bm@Bm.transpose(1,2)).double()/N; b=(Bm@X[:,:,None]).double()/N
    A=A+ridge*0.01*torch.eye(A.shape[1],device=dev,dtype=torch.float64)
    return torch.linalg.solve(A,b)[:,:,0].float()

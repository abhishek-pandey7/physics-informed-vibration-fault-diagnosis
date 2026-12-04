# Fit f(t)=f1*(1+c*(t-.5)) per record by maximising harmonic energy; measure tach error & drift
import sys, numpy as np, pandas as pd, torch
D=sys.argv[1]; dev='cuda'
X=torch.tensor(np.load(f'{D}/train_vibration.npy').astype(np.float32),device=dev)
tr=pd.read_csv(f'{D}/train_machines.csv'); N=2048
t=torch.arange(N,device=dev)/2048-.5; w=torch.hann_window(N,periodic=False,device=dev)
f0=torch.tensor(tr.rpm.values/60,device=dev,dtype=torch.float32)
Xc=(X-X.mean(1,keepdim=True))*w
def energy(xb,fb,orders,r,c):  # xb B,N ; r,c grids -> B,G
    R,C=torch.meshgrid(r,c,indexing='ij'); R=R.flatten();C=C.flatten()
    th=(1+R)[:,None]*t[None]+0.5*C[:,None]*t[None]**2   # G,N turns per unit f0
    out=0
    for o in orders:
        ph=2*np.pi*o*fb[:,None,None]*th[None]
        re=(xb[:,None]*torch.cos(ph)).sum(-1); im=(xb[:,None]*torch.sin(ph)).sum(-1)
        out=out+re**2+im**2
    return out,R,C
sel=np.where(tr.label.isin(['imbalance','misalignment']).values&(np.abs(f0.cpu().numpy()-50)>4)&(X.std(1).cpu().numpy()>.1))[0][:3000]
r=torch.linspace(-.02,.02,81,device=dev); c=torch.linspace(-.02,.02,17,device=dev)
rr=[];cc=[]
for s in range(0,len(sel),16):
    i=torch.tensor(sel[s:s+16],device=dev)
    E,R,C=energy(Xc[i],f0[i],[1,2,3],r,c); k=E.argmax(1); rr.append(R[k]);cc.append(C[k])
rr=torch.cat(rr).cpu().numpy();cc=torch.cat(cc).cpu().numpy()
hz=f0.cpu().numpy()[sel]
print('n',len(sel)); print('tach err% pctl',np.percentile(rr*100,[0,1,5,25,50,75,95,99,100]).round(3),'std',rr.std()*100)
print('linear drift% pctl',np.percentile(cc*100,[0,1,5,25,50,75,95,99,100]).round(3))
print('tach err in Hz std by speed:',[(a,b,round((rr*hz)[(hz>a)&(hz<b)].std(),4)) for a,b in [(10,20),(20,30),(30,45),(50,61)]])

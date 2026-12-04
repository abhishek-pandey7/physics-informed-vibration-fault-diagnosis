import sys, numpy as np, pandas as pd
from scipy import signal
D=sys.argv[1]
X=np.load(f'{D}/train_vibration.npy').astype(np.float64)
tr=pd.read_csv(f'{D}/train_machines.csv'); N=2048;t=np.arange(N)/2048
# Use high SNR imbalance machines, 1X away from 50/100 Hz
f0=tr.rpm.values/60
idx=np.where((tr.label=='imbalance')&(np.abs(f0-50)>5)&(X.std(1)>0.1))[0][:1500]
w=np.hanning(N)
res=[]
for i in idx:
    x=X[i]-X[i].mean()
    # refine f1: maximise windowed DTFT near tach
    fs=f0[i]*(1+np.linspace(-.02,.02,401))
    E=np.abs(np.exp(-2j*np.pi*np.outer(fs,t))@(x*w))
    k=E.argmax(); f=fs[k]
    # demod -> lowpass -> instantaneous phase
    z=x*np.exp(-2j*np.pi*f*t)
    b=signal.firwin(301,6,fs=2048); zz=signal.filtfilt(b,[1],z)
    ph=np.unwrap(np.angle(zz))[300:-300]; tt=t[300:-300]
    c=np.polyfit(tt,ph,3); lin=np.polyfit(tt,ph,1)
    a=np.abs(zz)[300:-300]
    res.append((f/f0[i]-1, (k in (0,400)), (ph-np.polyval(lin,tt)).std(), np.ptp(np.gradient(ph,tt))/2/np.pi/f, a.std()/a.mean()))
R=np.array(res)
print('n',len(R),'edge hits',R[:,1].mean())
print('tach err % pctl',np.percentile(R[:,0]*100,[0,1,5,25,50,75,95,99,100]).round(3), 'std',R[:,0].std()*100)
print('phase residual std rad',np.percentile(R[:,2],[5,50,95,99]).round(3))
print('inst freq ptp rel %',np.percentile(R[:,3]*100,[5,50,95,99]).round(3))
print('1X amp modulation rel',np.percentile(R[:,4],[5,50,95,99]).round(4))

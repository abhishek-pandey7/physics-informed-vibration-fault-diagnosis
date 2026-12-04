import sys, numpy as np, pandas as pd
D,OUT=sys.argv[1],sys.argv[3]
N=2048; df=pd.read_csv(f'{D}/train_machines.csv'); P=np.load(f'{OUT}/P2.npy'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model')
z=np.load(f'{OUT}/fit_train.npz'); R=z['res'].astype(np.float32); f1=df.rpm.values/60*(1+z['r']); c=z['c']
tt=np.arange(N)/2048-.5; lab=df.label.values; B=br.loc[df.bearing_model].values
th=f1[:,None]*(tt+.5*c[:,None]*tt**2)
idx=np.where((lab=='bearing_fault')&(P[:,0]>.99))[0]
# strong outer-race: measure knock timing jitter by locating envelope peaks vs ideal comb in shaft angle
fr=np.fft.fftfreq(N,1/2048)
out=[];coh=[]
for i in idx[:1500]:
    o=B[i,0]; F=np.fft.fft(R[i]); H=np.zeros(N,complex); H[430:1010]=2*F[430:1010]; e=np.abs(np.fft.ifft(H)); e2=e**2/np.mean(e**2)
    q=np.abs(np.mean(e2*np.exp(-2j*np.pi*o*th[i])))*2
    if q<1.0: continue
    ph0=np.angle(np.mean(e2*np.exp(-2j*np.pi*o*th[i])))
    cyc=o*th[i]+(-ph0)/(2*np.pi)*-1            # knock index phase
    cyc=o*th[i]-(-ph0/(2*np.pi))*-1
    u=o*th[i]+ph0/(2*np.pi)*-1                 # peaks of cos at integer u
    k=np.round(u); off=[]
    for kk in np.unique(k)[1:-1]:
        m=np.where(k==kk)[0]
        if len(m)<4: continue
        j=m[np.argmax(np.abs(R[i][m]))]; off.append(u[j]-kk)
    per=2048/(o*f1[i]); off=np.array(off)*per   # in samples
    out.append((np.std(off-np.median(off)),1.4826*np.median(np.abs(off-np.median(off))),per))
    # coherent lines: energy of residual on k*o*theta lines in 430-1010Hz vs total energy in band
    ks=np.arange(int(np.ceil(430/(o*f1[i]))),int(1010/(o*f1[i]))+1)
    C=np.exp(-2j*np.pi*np.outer(ks*o,th[i]))@R[i]/N
    tot=np.sum(np.abs(F[430:1010])**2)/N**2
    coh.append(np.sum(np.abs(C)**2)/tot)
out=np.array(out); print('n strong outer',len(out)); print('knock timing scatter (samples): std / MAD',np.percentile(out[:,0],[10,50,90]).round(2),np.percentile(out[:,1],[10,50,90]).round(2),'period',np.median(out[:,2]).round(1))
print('fraction of 430-1010Hz energy on exact comb lines (coherent=~1, random phase=~0.02-0.1):',np.percentile(coh,[5,25,50,75,95]).round(3))

import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
df,y=load_y(); R=oof(y,base('train'),['lgb7','et']); P=(R['lgb7']+R['et'])/2; report(y,P,'FINAL MODEL'); print(LABELS); print(confusion_matrix(y,P.argmax(1)))
if os.path.exists('cache/oof_baseline.npy'): paired(y,np.load('cache/oof_baseline.npy'),P,'vs baseline')
np.save('cache/oof_final.npy',P)

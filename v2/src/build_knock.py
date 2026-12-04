import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from knock import *
for nm in ('train','test'): knock_feats('data','cache',nm).to_parquet(f'cache/knock_{nm}.parquet'); print(nm,flush=True)

"""End-to-end: raw data -> features -> cross-validation -> submission.
Run from the project root:  python src/train.py submissions/NAME.csv [--fresh]
--fresh rebuilds every cached feature from the raw files (about 10 min, needs the GPU)."""
import os, sys, subprocess
here=os.path.dirname(os.path.abspath(__file__)); out=sys.argv[1]; fresh='--fresh' in sys.argv
run=lambda *a: subprocess.run([sys.executable,'-I',os.path.join(here,a[0]),*a[1:]],check=True)
os.makedirs('cache',exist_ok=True); os.makedirs('submissions',exist_ok=True)
if fresh or not os.path.exists('cache/feat_test.parquet'): run('build.py','data','cache')
if fresh or not os.path.exists('cache/knock_test.parquet'): run('build_knock.py')
if fresh or not os.path.exists('cache/gen_full_test.parquet'): run('gencache.py')
run('cvreport.py'); run('predict.py',out)

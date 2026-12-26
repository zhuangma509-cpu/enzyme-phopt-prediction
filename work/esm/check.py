"""Audit a completed cache independently, without consulting labels."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
s=pd.read_csv(Path.home()/'下载/pHopt_data.csv',usecols=['Sequence'],keep_default_na=False).Sequence
m=json.loads((root/'metadata.json').read_text())
assert hashlib.sha256('\n'.join(s).encode()).hexdigest()==m['sequence_sha256']
x=np.load(root/'features.npy',allow_pickle=False)
assert list(x.shape)==m['shape']==[len(s),640] and x.dtype==np.float32
assert np.isfinite(x).all() and np.min(np.linalg.norm(x,axis=1))>0
assert hashlib.sha256((root/'features.npy').read_bytes()).hexdigest()==m['features_sha256']
assert hashlib.sha256((root/'extract.py').read_bytes()).hexdigest()==m['script_sha256']
ids,keys=pd.factorize(s,sort=False)
assert np.array_equal(x[~s.duplicated()][ids],x)
assert len(keys)==m['unique_sequences']
assert np.array_equal(x[~s.duplicated()], np.load(next(root.glob('unique-*.npy')),allow_pickle=False))
print('Verified row order, duplicate equality, uniqueness map, shape, finite features and hashes.')

"""Stage B only. Execute once with a separately confirmed SHA256 of lock.json."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, io, json, os, sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

D = Path(__file__).resolve().parent
M = D.parent/'models'
SOURCE_SHA = '87a0f500a73cbb3f525b48b9311411b12449d142f1ea0fc81e23cbdc74e84b20'
def timestamp():
    return datetime.now(timezone.utc).isoformat()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())
def write_once(name, value):
    with (D/name).open('x') as f:
        if isinstance(value,pd.DataFrame):
            value.to_csv(f,index=False)
        else:
            json.dump(value,f,indent=2,allow_nan=False)
            f.write('\n')
        f.flush()
        os.fsync(f.fileno())
def verify_lock(expected):
    assert sha(M/'lock.json')==expected
    lock=read(M/'lock.json')
    required={'metadata.csv','train.csv','dev_labels.csv','rules.json','audit.json','scores.csv',
              'validation.csv','traditional.npy','../esm/features.npy','../esm/metadata.json',
              'prepare.py','experiment.py','fit.py','groups.json'}
    required.update(f'M{i}.joblib' for i in range(9))
    required.update(f'M{i}.json' for i in range(10))
    assert required<=lock['files'].keys()
    for f,h in lock['files'].items():
        assert sha(M/f)==h, f
    assert lock['source_sha256']==read(M/'audit.json')['sha256']==read(M/'rules.json')['source_sha256']==SOURCE_SHA
    winner=lock['winner']
    assert lock['selected']==read(M/f'{winner}.json')['best']
    if winner=='M9':
        assert lock['selected']['params']==lock['ensemble']
    return lock

def augment(meta,sim):
    te=meta.loc[meta.Split=='Testing'].copy()
    tr=meta.loc[meta.Split=='Training','Sequence']
    assert len(te)==1971 and len(tr)==7124 and te.index.equals(sim.index)
    te['length']=te.Sequence.str.len()
    te['EC']=te['EC Number'].fillna('').str.strip().str.extract('^([1-7])',expand=False).fillna('other')
    te['train_match']=te.Sequence.isin(tr)
    te['validation_match']=te.Sequence.isin(meta.loc[meta.Split=='Validation','Sequence'])
    te['test_duplicate']=te.Sequence.duplicated(keep=False)
    te['has_X']=te.Sequence.str.contains('X')
    assert sim.jaccard.between(0,1).all() and sim.nearest_train_id.isin(tr.index).all()
    assert (sim.jaccard[te.train_match]==1).all()
    return te.drop(columns=['Split','Sequence']).join(sim,validate='one_to_one')

def read_test(data,meta):
    skip=(meta.index[meta.Split!='Testing']+1).tolist()
    result=pd.read_csv(io.BytesIO(data),skiprows=skip,usecols=['Split','Sequence','pHopt'],float_precision='round_trip')
    reference=meta.loc[meta.Split=='Testing','Sequence']
    assert result.Split.eq('Testing').all() and result.Sequence.tolist()==reference.tolist()
    assert np.isfinite(result.pHopt).all()
    return result.pHopt.to_numpy(dtype=float)

def run(expected):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    for f in ['started.json','predictions.csv','opening.json','pairs.csv','receipt.json']:
        if (D/f).exists():
            raise RuntimeError(f'Already started: {f}')
    lock=verify_lock(expected)
    sim_info=read(D/'similarity.json')
    assert sim_info['metadata_sha256']==sha(M/'metadata.csv')
    assert sim_info['similarity_sha256']==sha(D/'similarity.csv')
    meta=pd.read_csv(M/'metadata.csv',index_col='row_id')
    assert meta.index.tolist()==list(range(9855))
    sim=pd.read_csv(D/'similarity.csv',index_col='row_id',float_precision='round_trip')
    info=augment(meta,sim)
    sys.path.insert(0,str(M))
    from experiment import check, predict_locked
    check() # Validation only
    write_once('started.json',dict(utc=timestamp(),winner=lock['winner'],lock_sha256=expected,
               scripts={f:sha(D/f) for f in ['similarity.py','analyze.py','evaluate_once.py']}))
    prediction=predict_locked()
    assert prediction.row_id.tolist()==info.index.tolist() and np.isfinite(prediction.prediction).all()
    write_once('predictions.csv',prediction)
    saved=pd.read_csv(D/'predictions.csv',index_col='row_id',float_precision='round_trip')
    np.testing.assert_array_equal(saved.prediction,prediction.prediction)
    assert saved.index.equals(info.index)
    pairs=saved.join(info,validate='one_to_one')
    assert verify_lock(expected)==lock
    pred_sha=sha(D/'predictions.csv')
    write_once('opening.json',dict(utc=timestamp(),predictions_sha256=pred_sha,lock_sha256=expected))
    data=(Path.home()/'下载/pHopt_data.csv').read_bytes()
    assert hashlib.sha256(data).hexdigest()==SOURCE_SHA
    pairs.insert(0,'pHopt',read_test(data,meta))
    pairs.insert(2,'error',pairs.prediction-pairs.pHopt)
    pairs.insert(3,'abs_error',pairs.error.abs())
    write_once('pairs.csv',pairs.reset_index())
    write_once('receipt.json',dict(utc=timestamp(),n=len(pairs),winner=lock['winner'],lock_sha256=expected,
               source_sha256=SOURCE_SHA,predictions_sha256=pred_sha,pairs_sha256=sha(D/'pairs.csv')))
    print(read(D/'receipt.json'))

if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--authorized-lock-sha256':
        sys.exit('Stage B requires --authorized-lock-sha256 HASH')
    with threadpool_limits(limits=3,user_api='blas'):
        run(sys.argv[2])

"""Synthetic tests only. No input files."""
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error,mean_absolute_error,r2_score
from scipy.stats import spearmanr,pearsonr
from analyze import D,analyze,metrics
from evaluate_once import read_test
from similarity import trigrams

assert trigrams('AAAAXCCC')=={'AAA','CCC'}
example=b'Split,Sequence,pHopt\nTraining,DEF,0\nTesting,AAA,5\nValidation,ABC,0\nTesting,CCC,9\n'
meta=pd.DataFrame(dict(Split=['Training','Testing','Validation','Testing'],Sequence=['DEF','AAA','ABC','CCC']))
np.testing.assert_array_equal(read_test(example,meta),[5,9])
rng=np.random.default_rng(123)
n=1971
y=rng.choice([4,5,6,7,8,9,10],size=n).astype(float)
p=y+rng.choice([-.5,0,.5,1,1.5],size=n)
f=pd.DataFrame(dict(row_id=np.arange(n),pHopt=y,prediction=p,error=p-y,abs_error=abs(p-y),
                    EC=rng.choice(['1','3','other'],size=n),length=rng.integers(30,1000,n),
                    jaccard=rng.random(n),train_match=False,validation_match=False,has_X=False))
with tempfile.TemporaryDirectory(dir=D) as path:
    d=type(D)(path)
    a=analyze(f,d)
    g=pd.read_csv(d/'groups.csv')
    assert g[(g.kind=='pH') & (g.group=='5–9')].n.item()==((y>=5)&(y<=9)).sum()
    assert g[(g.kind=='EC') & (g.group=='2')].n.item()==0
    assert pd.read_csv(d/'bootstrap.csv').shape==(2000,7)
    assert all(c['n_valid']==2000 for c in a['ci'])
    np.testing.assert_allclose(list(a['metrics'].values()),[root_mean_squared_error(y,p),mean_absolute_error(y,p),
        r2_score(y,p),pearsonr(y,p).statistic,spearmanr(y,p).statistic,
        (abs(p-y)<=.5).mean(),(abs(p-y)<=1).mean()])
assert metrics(y,p*0)['Pearson'] is None and metrics(y,p*0)['Spearman'] is None
print('PASS synthetic read, thresholds, groups, seven metrics, 2000 paired resamples')

"""Audit literal full sequence equality separately from Jaccard, without labels."""
import pandas as pd
import json
from similarity import D,M,sha

meta=pd.read_csv(M/'metadata.csv',index_col='row_id',usecols=['row_id','Sequence','Split'])
sim=pd.read_csv(D/'similarity.csv',index_col='row_id',float_precision='round_trip')
te=meta.loc[meta.Split=='Testing','Sequence']
assert sim.index.equals(te.index)
out=dict(metadata_sha256=sha(M/'metadata.csv'),jaccard_1=int(sim.jaccard.eq(1).sum()))
for split in ['Training','Validation']:
    other=meta.loc[meta.Split==split,'Sequence']
    exact=te.isin(other)
    ids=[i for i,s in te.items() if any(s==t for t in other.values)]
    assert ids==te.index[exact].tolist()
    out[split]=dict(test_rows=len(ids),unique_sequences=len(set(te)&set(other)),test_row_ids=ids)
    if split=='Training':
        assert (sim.jaccard.loc[exact]==1).all()
        out['jaccard_1_without_exact_match']=int((sim.jaccard.eq(1)&~exact).sum())
(D/'overlap.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)

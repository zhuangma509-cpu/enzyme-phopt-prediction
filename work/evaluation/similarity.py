"""Label-free all-pairs comparison by exact integer intersection counts."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

D = Path(__file__).resolve().parent
M = D.parent/'models'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def trigrams(seq):
    return {seq[i:i+3] for i in range(len(seq)-2) if 'X' not in seq[i:i+3]}

def matrix(series):
    # 20^3 binary features, sparse. Repeated trigrams count once, no bridging X.
    vocab = {a:i for i,a in enumerate('ACDEFGHIKLMNPQRSTVWY')}
    indices, offsets = [], [0]
    for seq in series:
        ids = sorted((vocab[a]*20+vocab[b])*20+vocab[c] for a,b,c in trigrams(seq))
        if not ids:
            raise ValueError("Empty set")
        indices.extend(ids)
        offsets.append(len(indices))
    return csr_matrix((np.ones(len(indices),dtype=np.int32), indices, offsets), shape=(len(series),8000))

def main():
    if (D/'started.json').exists():
        raise RuntimeError("Evaluation started")
    meta = pd.read_csv(M/'metadata.csv', index_col='row_id')
    train = pd.read_csv(M/'train.csv', usecols=['row_id','length'],index_col='row_id')
    audit = json.loads((M/'audit.json').read_text())
    assert meta.index.tolist() == list(range(9855)) and meta.Split.value_counts().to_dict()==audit['sizes']
    assert hashlib.sha256('\n'.join(meta.Sequence).encode()).hexdigest()==audit['sequence_sha256']
    tr,te = [meta.loc[meta.Split==s,'Sequence'] for s in ['Training','Testing']]
    assert train.index.equals(tr.index) and (tr.str.len()==train.length).all()
    A,B = matrix(te),matrix(tr)
    n,m = np.diff(A.indptr),np.diff(B.indptr)
    BT = B.T.tocsr()
    out=[]
    for i in range(0,len(te),64):
        inter=(A[i:i+64]@BT).toarray()
        union=n[i:i+64,None]+m-inter
        for j,r in enumerate(inter/union):
            k=r.argmax()
            # Certify optimality inc. tied first occurrence using exact cross-multiplication.
            diff=inter[j,k]*union[j].astype('int64')-union[j,k]*inter[j].astype('int64')
            assert diff.min()==0 and diff.argmin()==k
            out.append([te.index[i+j],tr.index[k],n[i+j],m[k],inter[j,k],union[j,k],r[k],int((diff==0).sum())])
    result=pd.DataFrame(out,columns=['row_id','nearest_train_id','n_test_trigrams','n_train_trigrams',
                                      'intersection','union','jaccard','n_ties']).set_index('row_id')
    # Independent string-tuple sets via zip, direct union, direct search across all Training.
    def tuples(s):
        return {t for t in zip(s,s[1:],s[2:]) if 'X' not in t}
    samples=sorted(set(np.random.default_rng(42).choice(te.index,12,replace=False)) |
                   {te.str.len().idxmin(),te.str.len().idxmax(),result.jaccard.idxmin(),
                    result.jaccard.idxmax(),te.str.count('X').idxmax()})
    ref=list(map(tuples,tr))
    for idx in samples:
        query=tuples(te[idx])
        sim=[len(query & t)/len(query | t) for t in ref]
        row=result.loc[idx]
        assert max(sim)==row.jaccard and tr.index[sim.index(max(sim))]==row.nearest_train_id
        assert sim.count(max(sim))==row.n_ties
    result.to_csv(D/'similarity.csv')
    record=dict(metadata_sha256=sha(M/'metadata.csv'),similarity_sha256=sha(D/'similarity.csv'),
                sequence_sha256=audit['sequence_sha256'],pairs=len(te)*len(tr),
                test_unique=te.nunique(),test_overlap_rows=int(te.isin(tr).sum()),
                test_x_rows=int(te.str.contains('X').sum()),checked_ids=list(map(int,samples)),
                jaccard=result.jaccard.describe().to_dict(),length=te.str.len().describe().to_dict())
    (D/'similarity.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)
if __name__=='__main__':
    main()

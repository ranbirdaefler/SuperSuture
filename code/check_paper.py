"""Fast offline checks, including a held-out-label perturbation test with --features."""
from argparse import ArgumentParser
import json
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from paper_numbers import RESULTS, prepare, rank, signs, indices, SEED
from probes import predict, PROBES
from pathlib import Path

def main():
    p=ArgumentParser()
    p.add_argument('labels')
    p.add_argument('--features',type=Path)
    a=p.parse_args()
    ref=json.loads((RESULTS/'paper_numbers.json').read_bytes())
    d,js,tr=prepare(a.labels,a.features)
    ix=indices()
    assert np.all(ix[:,1::2]==ix[:,::2]+1)
    assert ix[:,:46].max()==45 and ix[:,46:].min()==46
    x=np.random.default_rng(SEED).integers(0,6,(5,14,4))
    np.testing.assert_array_equal(rank(x),rankdata(x,axis=1))
    for k in ['gpt','count','status_count']+(PROBES if a.features else []):
        if k.endswith('_res'):continue
        r=np.corrcoef(d.grs.iloc[:46],d[k].iloc[:46])[0,1]
        np.testing.assert_allclose(r,ref['test.'+k+'.r']['value'])
    assert ref['test.count.partial']['value'] is None
    for k in ['C','W','M','F']:
        assert d[k].count()==46
    W=json.loads((RESULTS/'editing_cut_manifest.json').read_bytes())
    assert len(W)==20
    for v in W:
        assert set(v)=={'video','T','R','NEG','POS','RAND'}
        assert np.allclose(sorted(b-a for a,b in v['NEG']),sorted(b-a for a,b in v['RAND']))
        assert not any(min(b,y)>max(a,x) for a,b in v['RAND'] for x,y in v['POS']+v['NEG'])
    assert signs(np.ones(20))==1/2**20
    if a.features:
        # Perturb both labels of a replication student. Each outer prediction
        # for that student must be identical, including inner penalty selection.
        student=d.student.iloc[46]
        changed=tr.copy()
        changed.loc[changed.student==student,'grs']+=100
        other=d.copy()
        predict(other,changed,a.features,SEED)
        mask=d.student==student
        np.testing.assert_allclose(d.loc[mask,PROBES],other.loc[mask,PROBES],atol=1e-10,rtol=0)
    print('Checks passed.')

if __name__=='__main__':
    with threadpool_limits(1):main()


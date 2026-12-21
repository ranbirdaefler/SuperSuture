"""Group-disjoint outer predictions. A single eigendecomposition evaluates all penalties."""
import numpy as np
from merge_labels import design

GRID=10.**np.arange(-1,7.01,.5)
PROBES=['last','last_res','four','four_res']

def folds(ids,seed):
    people=np.random.default_rng(seed).permutation(np.unique(ids))
    for p in np.array_split(people,5):
        mask=np.isin(ids,p)
        yield np.flatnonzero(~mask),np.flatnonzero(mask)

def predict(d,train,folder,seed):
    ids=train.student.values
    y=train.grs.values
    s=design(train)
    test=d.index[~d.ext]
    def features(v):
        with np.load(folder/f'aix_{v}.vjepa.npz') as f:
            return f['feats'].astype(float).mean(0)
    feats=np.stack([features(v) for v in list(train.index)+list(test)])
    assert feats.shape==(314,4,768)
    selected={}
    for name,X in [('last',feats[:,-1]),('four',feats.reshape(len(feats),-1))]:
        def path(tr,valid):
            m=X[tr].mean(0)
            sd=X[tr].std(0)+1e-8
            A=(X[tr]-m)/sd
            B=(X[valid]-m)/sd
            beta=np.linalg.lstsq(s[tr],y[tr],rcond=None)[0]
            Y=np.column_stack([y[tr],y[tr]-s[tr]@beta])
            w,U=np.linalg.eigh(A@A.T)
            mu=Y.mean(0)
            return (np.einsum('ik,kt,ka->ita',B@A.T@U,U.T@(Y-mu),1/(w[:,None]+GRID),optimize=True)+mu[None,:,None]), beta

        def fit(idx,valid):
            err=np.zeros((2,len(GRID)))
            for tr,va in folds(ids[idx],seed):
                tr,va=idx[tr],idx[va]
                pr,beta=path(tr,va)
                target=np.c_[y[va],y[va]-s[va]@beta]
                err+=((pr-target[:,:,None])**2).sum(0)
            best=err.argmin(1)
            pr,_=path(idx,valid)
            return pr[:,np.arange(2),best],GRID[best]

        pred=np.zeros((314,2))
        alphas=[]
        for tr,va in list(folds(ids,seed))+[(np.arange(268),np.arange(268,314))]:
            assert not set(ids[tr]) & set(ids[va[va<268]])
            pred[va],a=fit(tr,va)
            alphas.append(a)
        for k,key in enumerate([name,name+'_res']):
            table=dict(zip(list(train.index)+list(test),pred[:,k]))
            d[key]=d.index.map(table)
            selected[key]=np.array(alphas)[:,k]
    return selected


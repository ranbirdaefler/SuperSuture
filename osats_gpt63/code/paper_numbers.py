"""Offline manuscript analysis. Rows of every batch are resamples, columns are videos.
Intervals condition on fitted predictors. Test and extension are sampled independently
by student, preserving their original sizes. Within-student statistics use exact rater sums.
"""
import argparse, json, re, itertools, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from threadpoolctl import threadpool_limits
from merge_labels import ROOT, RESULTS, ITEMS, merge, design
from probes import predict, PROBES, GRID

SEED=20261219
B=10000
rng=lambda:np.random.default_rng(SEED)
rows={}
read=lambda path:json.loads(path.read_bytes())
def number(x):
    return None if x is None or not np.isfinite(x) else float(x)
def put(key,v,n,loc,desc='',p=None):
    v=np.atleast_1d(v)
    ci=[None,None]
    if len(v)>1:
        assert len(v)==B+1,key
        if np.isfinite(v[1:]).any():ci=np.nanpercentile(v[1:],[2.5,97.5])
    rows[key]=dict(value=number(v[0]),ci_low=number(ci[0]),ci_high=number(ci[1]),
        p=number(p),n=int(n),description=desc or key.replace('.',' ').replace('_',' '),
        manuscript_location=loc)
    if len(v)>1:rows[key]['valid_draws']=int(np.isfinite(v[1:]).sum())

def draws(n):
    return np.vstack([np.arange(n),rng().integers(0,n,(B,n))])

def indices():
    # Do not restart the random stream between the two disjoint cohorts.
    g=rng()
    pairs=np.vstack([np.arange(63),np.c_[g.integers(0,23,(B,23)),g.integers(23,63,(B,40))]])
    return (pairs[:,:,None]*2+[0,1]).reshape(B+1,126)

def rank(x):
    # Average tied ranks along video axis for batches of 2D or 3D arrays.
    ix=np.argsort(x,axis=1)
    sorted_x=np.take_along_axis(x,ix,axis=1)
    change=np.diff(sorted_x,axis=1)!=0
    boundary=np.ones_like(sorted_x[:,:1],bool)
    r=np.arange(1,x.shape[1]+1).reshape((1,-1)+(1,)*(x.ndim-2))
    left=np.maximum.accumulate(np.where(np.concatenate([boundary,change],1),r,0),axis=1)
    right=np.minimum.accumulate(np.where(np.concatenate([change,boundary],1),r,x.shape[1])[:,::-1],axis=1)[:,::-1]
    a=np.empty_like(x,dtype=float)
    np.put_along_axis(a,ix,(left+right)*.5,axis=1)
    return a
def center(x):return x-x.mean(1,keepdims=True)
def corr(x,y):
    x,y=center(x),center(y)
    return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
def resid(y,*cov):
    X=np.stack([np.ones_like(cov[0]),*cov],axis=2)
    return y-X@(np.linalg.pinv(X)@y)
def partial(x,y,*cov):
    v=resid(np.stack([rank(x),rank(y)],axis=2),*[rank(z) for z in cov])
    return corr(v[:,:,0],v[:,:,1])
def icc(*cols,panel=False):
    a=np.stack(cols,axis=2)
    _,n,k=a.shape
    mr=k*a.mean(2).var(1,ddof=1)
    mc=n*a.mean(1).var(1,ddof=1)
    u=center(a)
    me=((u-u.mean(2,keepdims=True))**2).sum((1,2))/((n-1)*(k-1))
    if panel:return (mr-me)/(mr+(mc-me)/n)
    return (mr-me)/(mr+(k-1)*me+k*(mc-me)/n)
def basic(y,x):
    a,b=np.digitize(y,[16,24]),np.digitize(x,[16,24])
    f=[2*((a==k)&(b==k)).sum(1)/np.maximum(1,(a==k).sum(1)+(b==k).sum(1)) for k in range(3)]
    chance=a.var(1)+b.var(1)+(a.mean(1)-b.mean(1))**2
    return dict(quadratic_kappa=1-((a-b)**2).mean(1)/chance,r=corr(y,x),rho=corr(rank(y),rank(x)),mae=abs(y-x).mean(1),
        bias=(x-y).mean(1),slope=(center(y)*center(x)).sum(1)/(center(y)**2).sum(1),
        accuracy=(a==b).mean(1),macro_f1=np.mean(f,0),f1_n=f[0],f1_i=f[1],f1_p=f[2])

def scores(j):
    return np.array([float(j['osats'][k]['score']) for k in ITEMS])
def load_outputs(d):
    js={}
    for f in sorted((ROOT/'outputs').glob('*.json')):
        if f.name.startswith('addendum_P'):continue
        j=read(f)
        if f.name.startswith('step'):
            _,_,arm,vid,_=f.stem.split('_')
        else:
            _,arm,vid,*tail=f.stem.split('_')
            if arm=='B':arm=tail[0]
        assert (arm,vid) not in js
        js[arm,vid]=j
        if arm=='main':assert d.loc[vid,'gpt']==scores(j).sum()
        else:d.loc[vid,arm]=scores(j).sum()
    assert len(js)==390
    return js

def clusters(data,student_indices,fn):
    """Batch to keep rank and regression intermediates bounded."""
    parts=[]
    for i in range(0,len(student_indices),250):
        ix=student_indices[i:i+250]
        parts.append(fn({k:v[ix] for k,v in data.items()}))
    return {k:np.concatenate([z[k] for z in parts]) for k in parts[0]}

def series(q,models,pooled,primary):
    y,s,t=q['grs'],q['sutures'],q['time']
    g=q['gpt']
    cov=[rank(s),t]+([q['ext']] if pooled else [])
    rats=[q['r'+k] for k in 'ABC']
    pair=[(rats[i-2]+rats[i-1])/2 for i in range(3)]
    names=['grs']+models+list('XYZ')+list('abc')
    Y=[y]+[q[k] for k in models]+rats+pair
    if 'four_res' in models:
        z=lambda x:center(x)/x.std(1,keepdims=True)
        names+=['ensemble']
        Y+=[z(g)+z(q['four_res'])]
    mat=np.stack(Y,axis=2)
    e=dict(zip(names,resid(rank(mat),*cov).transpose(2,0,1)))
    out={}
    avg=lambda a:np.mean(list(a),axis=0)
    delta=lambda x:x[:,1::2]-x[:,::2]
    dy=delta(sum(rats))
    ds=delta(s)
    for k in models:
        x=q[k]
        out[k+'.partial']=corr(e['grs'],e[k]) if k!='count' else np.full(len(y),np.nan)
        out[k+'.h2']=partial(dy,delta(x),ds) if k not in ('count','status_count') else np.full(len(y),np.nan)
        if not k.endswith('_res'):out[k+'.icc']=avg(icc(x,r) for r in rats)
        if k in ['gpt','status_count','count']:
            out[k+'.matched']=avg(corr(e[k],e[j]) for j in 'abc') if k!='count' else np.full(len(y),np.nan)
        if not k.endswith('_res') and (primary or k in ['gpt','status_count','count','last']):
            for key,v in basic(y,x).items():out[k+'.'+key]=v
            out[k+'.count_adjusted']=partial(y,x,s) if k!='count' else np.full(len(y),np.nan)
            for status,idx in [('pre',0),('post',1)]:
                out[k+'.'+status+'_r']=corr(y[:,idx::2],x[:,idx::2])
        if k!='gpt':
            for metric in ['r','mae','macro_f1','partial','h2']:
                if k+'.'+metric in out:out['gpt_minus_'+k+'.'+metric]=out['gpt.'+metric]-out[k+'.'+metric]
    for key in ('partial','h2'):
        for k in ('count','status_count') if key=='h2' else ('count',):
            out.pop('gpt_minus_'+k+'.'+key,None)
    combos=list(itertools.combinations('XYZ',2))
    out['rater.matched']=avg(corr(e[i],e[j]) for i,j in zip('XYZ','abc'))
    out['matched_gap']=out['gpt.matched']-out['rater.matched']
    out['gpt.single']=avg(corr(e['gpt'],e[i]) for i in 'XYZ')
    out['rater.single']=avg(corr(e[i],e[j]) for i,j in combos)
    rr=[icc(a,b) for a,b in itertools.combinations(rats,2)]
    out['rater.icc']=avg(rr)
    out['panel.icc']=icc(*rats,panel=True)
    for i,k in enumerate('ABC'):
        out['gpt.icc_'+k]=icc(g,rats[i])
        out['rater.icc_'+['AB','AC','BC'][i]]=rr[i]
        out['panel.replace_'+k]=icc(g,rats[i-2],rats[i-1],panel=True)
        out['rater.partial_'+k]=corr(e['XYZ'[i]],e[k.lower()])
    for k in models:
        if k+'.icc' in out:out[k+'.icc_gap']=out[k+'.icc']-out['rater.icc']
    if 'four_res' in models:
        out['ensemble.partial']=corr(e['grs'],e['ensemble'])
        out['residual_r']=corr(e['gpt'],e['four_res'])
        for a,b in [('gpt','four_res'),('four_res','gpt')]:
            u=resid(np.stack([e['grs'],e[a]],axis=2),e[b])
            out[a+'.given_other']=corr(u[:,:,0],u[:,:,1])
    if primary:
        for k in ['C','F','M','W']:
            out[k+'.residual_r']=corr(e[k],e['gpt'])
            out[k+'.mean_partial']=partial(y,(q[k]+g)/2,s,t)
            out[k+'.shift']=(q[k]-g).mean(1)
            out[k+'.mad']=abs(q[k]-g).mean(1)
            out[k+'.partial_diff']=-out['gpt_minus_'+k+'.partial']
    X=[s,s*s,s**3,t,s*t]+([q['ext']] if pooled else [])
    for key,extra in [('flex',[]),('arm',['arm_hmd','arm_el']),('counts',['g_started','g_completed','g_knots'])]:
        w=resid(np.stack([y,g],axis=2),*X,*[q[i] for i in extra])
        out[key]=corr(w[:,:,0],w[:,:,1])
    # Saturated cells use set, status and exact half-stitch count.
    key=(s*2+50*t+100*q['ext']).astype(int)+200*np.arange(len(s))[:,None]
    def within(x):
        r=rank(x)
        return r-np.bincount(key.ravel(),r.ravel())[key]/np.bincount(key.ravel())[key]
    out['cells']=corr(within(y),within(g))
    out['change.human']=(dy/3).mean(1)
    out['change.gpt']=delta(g).mean(1)
    out['change.bias']=(delta(g)-dy/3).mean(1)
    out['change.mae']=abs(delta(g)-dy/3).mean(1)
    out['change.pre_adjusted']=partial(dy,delta(g),ds,y[:,::2])
    out['counting.r']=corr(q['g_completed'],s)
    out['counting.mae']=abs(q['g_completed']-s).mean(1)
    return out


def permutation(d,change=False):
    """Freedman-Lane residual permutation, student blocks exchanged within set.
    Reproject permuted rank residuals on nuisance space. Requires exchangeable
    residual blocks under the null. Keep pre/post ordering within each block."""
    s,t,y,g,ext=[d[k].to_numpy(float) for k in ('sutures','time','grs','gpt','ext')]
    if change:
        delta=lambda x:x[1::2]-x[::2]
        s,y,g=delta(s),delta(np.rint(3*y)),delta(g)
        X=np.c_[np.ones(len(s)),rankdata(s)]
    else:X=np.c_[np.ones(len(s)),rankdata(s),t,ext]
    H=X@np.linalg.pinv(X)
    x,z=((np.eye(len(s))-H)@np.c_[rankdata(y),rankdata(g)]).T
    gen=rng()
    order=np.concatenate([np.argsort(gen.random((B,len(k))),axis=1)+k[0]
        for k in [np.where(ext[::2]==a)[0] for a in np.unique(ext)]],axis=1)
    if not change:order=(order[:,:,None]*2+[0,1]).reshape(B,-1)
    null=z[order]
    rv=null-null@H.T
    stat=rv@x/np.linalg.norm(rv,axis=1)
    return (1+np.sum(stat>=x@z/np.linalg.norm(z)-1e-12))/(B+1)

def core(d,ix,probes):
    data={k:d[k].to_numpy(float) for k in d.select_dtypes(include=['number','bool'])}
    base=['gpt','count','status_count']+(PROBES if probes else [])
    for name,sl in [('test',slice(0,46)),('rep',slice(46,None)),('all',slice(None))]:
        primary=name=='test'
        models=base+(['cal','own','W','C','F','M'] if primary else [])
        z=clusters(data,ix[:,sl],lambda q:series(q,models,name=='all',primary))
        D=d.iloc[sl]
        for k,val in z.items():
            loc='Table S3, L347–363'
            if k.startswith('change.') or k.endswith('.h2'):loc='L144, Table S3'
            elif k.startswith(('C.','W.','M.','F.')):loc='L148,192, Fig S3'
            elif k.endswith(('_r',)) and k!='residual_r':loc='L118,529'
            elif 'icc' in k or 'panel' in k:loc='L156, Table S3'
            elif k.startswith(('flex','arm','counts','cells','matched','rater')):loc='L133–140, Fig 2'
            elif primary:loc='Table 1, L87–90,120,397–400'
            n=len(D)//2 if ('.h2' in k or k.startswith('change.') or k.endswith(('pre_r','post_r'))) else len(D)
            p=permutation(D,k.endswith('h2')) if k in ('gpt.partial','gpt.h2') else None
            put(name+'.'+k,val,n,loc,p=p)
        if name=='all':
            v=z['gpt.icc_gap']
            lo,hi=np.percentile(v[1:],[5,95])
            for key,a in [('lower90',lo),('upper90',hi),('pass_05',lo>-.05),('pass_025',np.percentile(v[1:],2.5)>-.05)]:
                put('icc.'+key,a,126,'L156','Percentile lower bound compared with -0.05, no bootstrap p-value')
            put('reliability.approx_ceiling',np.sqrt(3*z['rater.single']/(1+2*z['rater.single'])),126,'L137,240')
        # Literal reading of P77 as a sensitivity analysis
        y,g,s,t=[D[k].to_numpy(float)[None,:] for k in ('grs','gpt','sutures','time')]
        e=resid(np.stack([rank(y),rank(g)],2),rank(s),t,D.ext.to_numpy(float)[None,:])
        put(name+'.residual_spearman',corr(rank(e[:,:,0]),rank(e[:,:,1])),len(D),'P77 sensitivity')
        if primary:
            loo=[partial(*[np.delete(u,[2*i,2*i+1],axis=1) for u in [y,g,s,t]])[0] for i in range(23)]
            put('loo.min',min(loo),23,'L133')
            put('loo.max',max(loo),23,'L133')
    for key in ['gpt.partial','gpt.matched','rater.matched']+(['four.partial','four_res.partial'] if probes else []):
        a,b=[rows[n+'.'+key]['value'] for n in ['test','rep']]
        put('fisher.'+key,np.tanh(np.average(np.arctanh([a,b]),weights=[43,77])),126,'L531','Descriptive Fisher combination with n-3 weights')

def paired_data(q):
    out={}
    y=q['grs']
    for k in ['gpt','glass_cv']:
        a=basic(y,q[k])
        a['count_adjusted']=partial(y,q[k],q['sutures'])
        a['partial']=partial(y,q[k],q['sutures'],q['time'])
        out.update({k+'.'+m:v for m,v in a.items()})
    for m in a:out['diff.'+m]=out['gpt.'+m]-out['glass_cv.'+m]
    return out

def subset(d,fn,pre,loc):
    # Small unequal-size clusters. Batch together draws of identical size.
    groups=list(d.groupby('student').indices.values())
    ii=draws(len(groups))
    lengths=np.array(list(map(len,groups)))
    padded=np.array([list(v)+[-1]*(2-len(v)) for v in groups])
    n=lengths[ii].sum(1)
    out={}
    data={k:d[k].to_numpy(float) for k in d.select_dtypes(include=['number','bool'])}
    for count in np.unique(n):
        mask=n==count
        a=padded[ii[mask]]
        res=clusters(data,a[a>=0].reshape(-1,count),fn)
        for k,val in res.items():out.setdefault(k,np.full(B+1,np.nan))[mask]=val
    for k,val in out.items():put(pre+'.'+k,val,len(d),loc)

def extra(d,ix):
    def kin(q):
        s,t=q['sutures'],q['time']
        e=resid(np.stack([q['grs'],q['gpt']],2),s,s*s,s**3,t,s*t,q['ext'],
            *[q[k] for k in ['path_1s_mm','idle_frac','mean_speed','moves']])
        return dict(partial=corr(e[:,:,0],e[:,:,1]))
    good=d[['cov_driver','cov_forceps']].min(axis=1)>=.5
    subset(d[good],kin,'motion','L135')
    subset(d.iloc[:46].drop(['A83X','C33I','C48S']),paired_data,'cv43','L535, historical 5x5 CV only')
    subset(d.iloc[:46][good.iloc[:46]],paired_data,'qc43','P35, historical 5x5 CV only')
    for k in ['rep','mask']:
        sub=d.dropna(subset=[k])
        subset(sub,lambda a:dict(icc=icc(a['gpt'],a[k]),shift=(a[k]-a['gpt']).mean(1),
            mad=abs(a[k]-a['gpt']).mean(1)),k,'L115,440')
    subset(d.dropna(subset=['mask','rep']),lambda a:dict(mad_delta=(abs(a['mask']-a['gpt'])-abs(a['rep']-a['gpt'])).mean(1)),'paired_mask','P106')
    for alpha in [.05,.025]:
        put('power.'+str(alpha),norm.cdf(np.arctanh(.3)*np.sqrt(59)-norm.ppf(1-alpha)),63,'L258')
    for k in ['gpt','cal']:
        a,b=[np.digitize(d[c].values[:46],[16,24]) for c in ['grs',k]]
        for i,j in itertools.product(range(3),repeat=2):
            put(f'{k}.confusion.{i}{j}',((a==i)&(b==j)).sum(),46,'L527')
    diff=[]
    for x in [design(d),np.c_[design(d),d.gpt]]:
        y=d.grs.values
        H=x@np.linalg.pinv(x)
        err=(y-H@y).reshape(-1,2)
        diff.append(abs(np.linalg.solve(np.eye(2)-np.stack([H[i:i+2,i:i+2] for i in range(0,126,2)]),err[...,None])).mean((1,2)))
    for k,v in zip(['base','augmented','gain'],diff+[diff[0]-diff[1]]):
        put('loso.'+k,v[ix[:,::2]//2].mean(1),63,'L120','Student bootstrap of fixed leave-one-student-out absolute errors')
    # Strata with ties. Recompute within-cell midranks by multinomial frequencies.
    weights=np.zeros((B+1,126),int)
    np.add.at(weights,(np.arange(B+1)[:,None],ix),1)
    bad=np.zeros(B+1,bool)
    stats=np.zeros((2,2,B+1))
    pairs=[]
    groups=videos=0
    for ids in d.groupby(['time','sutures']).indices.values():
        w=weights[:,ids]
        n=w.sum(1)
        y=d[['rA','rB','rC']].values[ids].sum(1)
        x=d.gpt.values[ids]
        for a,b in itertools.combinations(range(len(ids)),2):
            if y[a]!=y[b]:pairs.append((abs(y[a]-y[b]),np.sign((x[a]-x[b])*(y[a]-y[b]))))
        def wrank(v):
            return w@np.sign(v[None,:]-v[:,None])
        u,v=wrank(y),wrank(x)
        den=np.sqrt((w*u*u).sum(1)*(w*v*v).sum(1))
        bad|=(den==0)&(n>=6)
        z=np.arctanh(np.clip((w*u*v).sum(1)/den,-.999,.999))
        if len(ids)>=6:groups+=1;videos+=len(ids)
        for h,eligible in enumerate([n>=6,(len(ids)>=6)&(n>=4)]):
            ok=eligible&(den>0)
            mass=n-3 if h==0 else len(ids)-3
            stats[h,0]+=np.where(ok,z*mass,0)
            stats[h,1]+=np.where(ok,mass,0)
    for k,v in zip(['dynamic','fixed'],stats):
        put('strata.'+k,np.tanh(v[0]/v[1]),videos,'L135,238','Fisher z pooled. Fixed uses original cells and weights, minimum four sampled rows. Constant groups omitted.')
    put('strata.affected',bad[1:].sum(),B,'L238')
    put('strata.groups',groups,videos,'L135')
    for gap in [0,7]:
        z=[v for dy,v in pairs if dy>=3*gap]
        for k,m in zip(['correct','tied','reversed'],[1,0,-1]):
            put(f'pairs.gap{gap}.'+k,z.count(m),len(z),'L135')


def prepare(labels,features):
    d,train,b=merge(labels)
    js=load_outputs(d)
    tr=d.iloc[46:]
    cb=np.polyfit(tr.gpt,tr.grs,1)
    d['cal']=np.polyval(cb,d.gpt)
    a=np.linalg.lstsq(np.c_[np.ones(len(tr)),tr.g_completed,tr.time],tr.grs,rcond=None)[0]
    d['own']=np.c_[np.ones(len(d)),d.g_completed,d.time]@a
    for k,x in {**b,'cal':cb,'own':a}.items():
        for i,v in enumerate(x):put(k+'.coef'+str(i),v,80 if k in ['own','cal'] else 268,'L120,228','OLS coefficients. Calibration slope then intercept. Other fits intercept, count, optional status.')
    if features:
        for k,aa in predict(d,train,features,SEED).items():
            for i,v in enumerate(aa):put(k+'.alpha.'+str(i),v,268,'L230','Outer folds 0 to 4. Index 5 is the official test fit.')
    else:print('No V-JEPA features supplied. Skipping probe and ensemble statistics.')
    return d,js,train


def profiles(d,js,ix):
    human=np.stack([d[[i+'_'+k for i in ITEMS]].values for k in 'ABC'],axis=1)
    model=np.stack([scores(js['main',v]) for v in d.index])
    def profile(q):
        m=q['m']
        a=q['a']
        out={}
        def dev(x):
            h=x-x.mean(2,keepdims=True)
            return h-h.mean(1,keepdims=True)
        def comp(x,y):
            x,y=dev(x),dev(y)
            return np.column_stack([corr(x,y),corr(x.reshape(len(x),-1),y.reshape(len(y),-1))])
        mvals=[]; hvals=[]
        for j,k in enumerate('ABC'):
            pair=(a[:,:,j-2]+a[:,:,j-1])/2
            mvals.append(comp(m,pair))
            hvals.append(comp(a[:,:,j],pair))
        for k,v in [('gpt',np.mean(mvals,0)),('human',np.mean(hvals,0)),('gap',np.mean(mvals,0)-np.mean(hvals,0)),('three',comp(m,a.mean(2)))]+list(zip('ABC',hvals)):
            for key,col in zip(ITEMS+['pooled'],v.T):out[k+'.'+key]=col
        for i,key in enumerate(ITEMS):
            r=[a[:,:,j,i] for j in range(3)]
            out['icc_gpt.'+key]=np.mean([icc(m[:,:,i],x) for x in r],0)
            out['icc_human.'+key]=np.mean([icc(x,y) for x,y in itertools.combinations(r,2)],0)
            for j,c in enumerate('ABC'):out['panel_'+c+'.'+key]=icc(m[:,:,i],r[j-1],r[j-2],panel=True)
        return out
    for k,v in clusters({'a':human,'m':model},ix,profile).items():put('profile.'+k,v,126,'L167,533, Fig 3c')
    y=human.mean(1)
    for i,key in enumerate(ITEMS):
        u=ix[:,:46]
        x,z=model[u,i],y[u,i]
        for k,v in [('r',corr(x,z)),('mae',abs(x-z).mean(1)),('bias',(x-z).mean(1))]:
            put('item.'+key+'.'+k,v,46,'L152, Table S6')
    for start in [0,1]:
        put('item.mae_from_'+str(start),np.abs(y-model)[:,start:].mean(1)[ix[:,:46]].mean(1),46,'L152')
    for k,x in [('human',y),('model',model)]:
        put('item.inter_'+k,np.corrcoef(x.T)[np.triu_indices(8,1)].mean(),126,'L152')
    error=abs(d.grs-d.gpt).values
    sd=d[['rA','rB','rC']].std(axis=1).values
    put('error.disagreement',corr(rank(sd[ix]),rank(error[ix])),126,'L169')
    for level in ['high','medium','low']:
        sel=np.array([js['main',v]['confidence']==level for v in d.index])
        if sel.any():put('confidence.'+level,error[sel].mean(),sel.sum(),'L537')
    themes={'knot':('knot|tension|throw|tying',3),'needle':('needle|grip|regrasp',2),
        'efficiency':('efficien|pace|hesitat|speed|motion',1),'spacing':('spac|bite|evers|symmetr',7),
        'trim':('trim|cut|tail',7)}
    for k,(pat,i) in themes.items():
        yes=np.array([bool(re.search(pat,' '.join(c['issue'] for c in js['main',v]['coaching']),re.I)) for v in d.index])
        for name,sel in [('novice',d.grs<16),('proficient',d.grs>=24),('all',d.grs>0)]:
            put('theme.'+k+'.'+name,yes[sel].mean(),sel.sum(),'L523, reconstructed dictionary')
        w=yes[ix]
        for typ,vec in [('relative',y[:,i]-y.mean(1)),('idle',d.idle_frac.values),('rate',d.sutures.values/d['T'].values)]:
            def avg(mask):return np.nansum(np.where(mask,vec[ix],np.nan),1)/(mask&np.isfinite(vec[ix])).sum(1)
            put('theme.'+k+'.'+typ,avg(w)-avg(~w),126,'L523, reconstructed dictionary')

def signs(v):
    # Enumerate all 2**20 assignments, including ties at their full multiplicity.
    a=np.array([0.])
    for x in v:a=np.r_[a+x,a-x]
    return np.mean(a>=np.sum(v)-1e-12)

def editing(d,js):
    plan=read(RESULTS/'editing_cut_manifest.json')
    ids=[v['video'] for v in plan]
    assert len(set(d.loc[ids,'student']))==len(ids)==20
    idx=draws(20)
    arms=['main','NEG','POS','RAND']
    x={k:np.stack([scores(js[k,v]) for v in ids]) for k in arms}
    score={k:z.sum(1) for k,z in x.items()}
    pats=r'\b(discontinu\w*|abrupt\w*|jumps?\b|jumped|edit(?:s|ed|ing)?\b|splic\w*|video cuts?|recording (?:jump|cut)\w*|missing footage|omitted (?:footage|frames))'
    flag={}
    counts={}
    for k in arms:
        flag[k]=np.array([bool(re.search(pats,json.dumps(js[k,v]),re.I)) for v in ids])
        put('edits.'+k+'.flagged',flag[k].sum(),20,'L185,525')
        counts[k]=pd.DataFrame([js[k,v]['counts'] for v in ids])
        for c in counts[k]:
            put('edits.'+k+'.'+c,counts[k][c].values[idx].mean(1),20,'L525')
        if k!='main':
            put('edits.'+k+'.windows',np.array([len(z[k]) for z in plan])[idx].mean(1),20,'L253')
            for j,it in enumerate(ITEMS):
                put('edits.'+k+'.'+it,(x[k]-x['RAND'])[idx,j].mean(1),20,'Fig 4b')
        for v in plan:
            if k!='main':assert abs(sum(b-a for a,b in v[k])-.2*v['T'])<1e-5
    ps={}
    for a,b in [('NEG','POS'),('NEG','RAND'),('POS','RAND'),('NEG','main'),('POS','main'),('RAND','main')]:
        delta=score[a]-score[b]
        key='edits.'+a+'_'+b
        if b!='main':ps[key]=signs(delta if a=='NEG' else -delta)
        put(key,delta[idx].mean(1),20,'L183, Fig 4',p=ps.get(key))
        for label,cond in [('up',delta>0),('down',delta<0),('tie',delta==0)]:put(key+'.'+label,cond.sum(),20,'L183')
        if b=='RAND':
            z=delta[flag[a]&flag[b]]
            put(key+'.flagged',z[draws(len(z))].mean(1),len(z),'L185')
    old=0
    for i,k in enumerate(sorted(ps,key=ps.get)):
        old=min(1,max(old,(3-i)*ps[k]))
        rows[k]['holm_p']=old
    for key in ['main','RAND']:
        for col in counts[key]:
            contrast=(counts['NEG']-counts[key])[col].values
            put('edits.NEG_minus_'+key+'.'+col,contrast[idx].mean(1),20,'L185')
    diff=counts['NEG']-counts['POS']
    for k in diff:put('edits.delta.'+k,diff[k].values[idx].mean(1),20,'L185')
    cov=diff[['sutures_completed','knots_tied','needle_regrasps_estimate']].values
    X=np.c_[np.ones(20),cov][idx]
    put('edits.adjusted',(np.linalg.pinv(X)@(score['NEG']-score['POS'])[idx][...,None])[:,0,0],20,'L185','Intercept controlling completed sutures, knots and estimated regrasps')
    delta=(abs(score['NEG']-score['main'])+abs(score['POS']-score['main']))/2-abs(score['RAND']-score['main'])
    put('edits.absolute',delta[idx].mean(1),20,'L183','Reconstructed absolute contrast, sign-flip sensitivity',signs(delta))
    for k in ['NEG','POS']:
        seconds=np.array([[sum(max(0,min(y['t_end'],b)-max(y['t_start'],a))
                   for a,b in w[k] for y in js['main',w['video']]['observations']
                   if y['item']==item and y['valence']==('negative' if k=='NEG' else 'positive'))
                   for item in ITEMS] for w in plan])
        delta=x[k]-x['RAND']
        put('edits.'+k+'.specificity',corr(center(seconds)[idx].reshape(B+1,-1),center(delta)[idx].reshape(B+1,-1)),20,'L187','Pooled within-video item deviations, removed observation seconds versus change relative to random')


def grounding(d,ix):
    o=pd.read_csv(RESULTS/'grounding_observations.csv')
    valid=o.dropna(subset=['dist','dist0']).copy()
    mm=valid.dropna(subset=['mm_per_px'])
    put('ground.records',len(o),o.video.nunique(),'L167')
    put('ground.valid',len(valid),valid.video.nunique(),'L167')
    put('ground.mm_n',len(mm),mm.video.nunique(),'L163')
    for k in ['dist','dist0']:put('ground.'+k+'_mm',(mm[k]*mm.mm_per_px).median(),len(mm),'L163')
    put('ground.nearer',(valid.dist<valid.dist0).mean(),len(valid),'L167')
    put('ground.inside',o.inside.dropna().astype(float).mean(),o.inside.count(),'Plan A')
    put('ground.area',o.padfrac.mean(),o.padfrac.count(),'Plan A')
    def ratios(x,a,b,key):
        x=x.dropna(subset=[a,b])
        v=x.groupby('video')[[a,b]].median()
        ratio=(x[a]/x[b]).groupby(x.video).median()
        for stat,col in [('planned',v[a]/v[b]),('obs',ratio)]:
            q=d[['student']].join(np.log(col.rename('logratio')),how='inner')
            assert np.isfinite(q.logratio).all()
            subset(q,lambda u:{stat:np.exp(u['logratio'].mean(1))},'ground.'+key,'L167,251')
        put('ground.'+key+'.n',len(x),len(v),'L167')
    ratios(valid,'dist','dist0','distance')
    ratios(valid,'dist','median_position_px','median_instrument_position')
    ratios(o[o.pa],'spd','spd0','pause')
    def mean_metric(k,x,loc='L115,521'):
        put(k,x[ix].mean(1),len(x),loc)
    for k in ['overview','end_zoom','nreads','frac_ge1','frac_crop','mean_fps']:
        mean_metric('reads.'+k,d[k].values)
    for k in ['midpoint','evidence']:
        n=d[k+'_n'].values
        put('reads.'+k,d[k+'_dense'].values[ix].sum(1)/n[ix].sum(1),n.sum(),'L521')
    w=d[d[['cov_driver','cov_forceps']].min(axis=1)>=.5]
    subset(w,lambda a:dict(fast_slow=a['fast_slow'].mean(1)),'h5','L521')
    w=w.dropna(subset=['d_knot','d_idle','d_act'])
    put('h5.students',w.student.nunique(),len(w),'L521')
    def phase(a):
        z={k:a[k].mean(1) for k in ['d_knot','d_idle','d_act']}
        z['diff']=z['d_knot']-z['d_idle']
        for k in ['needle','knot']:z[k+'_enrichment']=a[k+'_hits'].sum(1)/a[k+'_chance'].sum(1)
        return z
    subset(w,phase,'h5','L521, reconstructed event dictionary')

def context(d,js,train):
    u=pd.read_csv(RESULTS/'usage.csv')
    u['legacy']=(8*u.inputs-7.6*u.cached+40*u.outputs)/1e6
    u['cost']=u.legacy+(2*u.writes+10*u.long_writes)/1e6
    dev=u.stage.isin(['pilot','phase01'])
    for k,m in [('all',u.inputs>=0),('development',dev),('main_study',u.stage!='addendum'),('addendum',u.stage=='addendum'),('released',~dev),('scoring',~dev&(u.arm!='P'))]:
        for col in ['cost','legacy']:put('api.'+k+'.'+col,u.loc[m,col].sum(),m.sum(),'L258,304','Estimated USD at standard token rates. Legacy omits cache write premium.' if col=='cost' else 'Original runner estimate, USD')
    for k,v in u.groupby('stage'):
        put('api.stage.'+k,v.cost.sum(),len(v),'L258,304','Estimated standard USD including cache write charges')
    for k in ['main','F','C','M','W']:
        z=u[(u.arm==k)&(u.stage!='step2')]
        for col in ['inputs','outputs','cost','legacy']:put('view.'+k+'.'+col,z[col].mean(),len(z),'L192, Fig S3')
    assert u.long_writes.sum()==0
    for name,v in [('first',u.date.min()),('last',u.date.max())]:
        put('api.'+name,int(v[:10].replace('-','')),len(u),'L223','New York calendar date YYYYMMDD')
    put('api.sum_mismatch',sum(float(j['grs'])!=scores(j).sum() for j in js.values()),len(js),'L225')
    for k in ['observations','coaching']:
        a=[len(js['main',v][k]) for v in d.index]
        put('main.'+k+'.min',min(a),len(a),'L115')
        put('main.'+k+'.max',max(a),len(a),'L115')
    for k in ['observations','coaching']:put('main.'+k,sum(len(js['main',v][k]) for v in d.index),len(d),'L115')
    for k,ids in [('test',d.index[:46]),('all',train.index.union(d.index[:46]))]:
        put('id.'+k,sum('0' in v[1:3] for v in ids),len(ids),'L217,441')
    g=pd.DataFrame(read(ROOT/'outputs/addendum_P_forced_guess.json')['guesses']).set_index('id').loc[d.index[:46]]
    ok=(g.timepoint=='after').values==d.time.values[:46]
    reveal=g.index.str.contains('0')
    put('forced.accuracy',ok.mean(),46,'L441')
    put('forced.revealing',ok[reveal].mean(),reveal.sum(),'L441')
    x,y=rankdata(g.grs),rankdata(d.grs[:46])
    perm=np.argsort(rng().random((B,23)),axis=1)
    null=x[(2*perm[:,:,None]+[0,1]).reshape(B,46)]
    p=(1+(np.abs(center(null)@(y-y.mean()))>=abs((x-x.mean())@(y-y.mean()))-1e-10).sum())/(B+1)
    put('forced.rho',np.corrcoef(x,y)[0,1],46,'L441','Two-sided block permutation',p)
    v=pd.read_csv(RESULTS/'development_predictions.csv')
    for k,a in v.groupby('cond'):
        put('dev.'+k+'.mae',abs(a.items_sum.values-train.loc[a.video].grs.values).mean(),len(a),'L517')
        for col in ['cost','reads']:put('dev.'+k+'.'+col,a[col].mean(),len(a),'L517')
        if k=='C1m':
            orig=v[v.cond=='C1'].set_index('video').loc[a.video]
            put('dev.mirror_reference',abs(orig.items_sum.values-train.loc[a.video].grs.values).mean(),len(a),'L517')
    for k,val in [('min',GRID.min()),('max',GRID.max()),('steps',len(GRID))]:put('ridge.'+k,val,268,'L230')
    for k,val in [('min',d['T'].min()),('max',d['T'].max())]:put('duration.'+k,val,126,'L215')
    put('pra.r',read(RESULTS/'source_numbers.json')['pra.r'][0],46,'L96, Fig 1','Published reference only. Cheng et al. arXiv:2611.15125 Table II')

def supplementary(d,js,train):
    # Reconstructed identifier sensitivity: group-held-out nearest ridge scores.
    lab=pd.concat([train,d.iloc[:46][train.columns]]).sort_index()
    labels=lab.group.astype('category').cat.codes.to_numpy()
    ids=lab.student.to_numpy()
    people,inv=np.unique(ids,return_inverse=True)
    first=np.unique(ids,return_index=True)[1]
    yy=labels[first]
    assert np.array_equal(yy[inv],labels)
    shuffles=np.argsort(rng().random((B,len(people))),axis=1)
    G=np.eye(3)[np.vstack([yy,yy[shuffles]])]
    X=[]
    ps=[]
    for j in range(4):
        x=pd.get_dummies(lab.index.str[j],dtype=float).values
        X.append(x)
        counts=np.zeros((len(people),x.shape[1]))
        np.add.at(counts,inv,x)
        tab=counts.T@G
        expected=x.sum(0)[:,None]*G[0].mean(0)
        chi=(((tab-expected)**2)/expected).sum((1,2))
        p=(1+(chi[1:]>=chi[0]-1e-10).sum())/(B+1)
        ps.append(p)
        put('id.chi'+str(j),chi[0],314,'L519','Student-level trial-arm permutation, position '+str(j+1),p)
    prev=0
    for j,i in enumerate(np.argsort(ps)):
        prev=min(1,max(prev,(4-j)*ps[i]))
        rows['id.chi'+str(i)]['holm_p']=prev
    x=np.column_stack(X)
    for k,y in [('time',lab.time.values),('group',labels)]:
        Y=np.eye(y.max()+1)[y]
        pred=np.zeros_like(y)
        from probes import folds
        for tr,va in folds(ids,SEED):
            A=x[tr]-x[tr].mean(0)
            w=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(Y[tr]-Y[tr].mean(0)))
            pred[va]=((x[va]-x[tr].mean(0))@w+Y[tr].mean(0)).argmax(1)
        put('id.predict_'+k,(pred==y).mean(),314,'L519','Reconstructed grouped five-fold one-hot ridge classifier, penalty 1')
    for name,x in [('test',d.iloc[:46]),('rep',d.iloc[46:]),('all',d)]:
        put(name+'.students',x.student.nunique(),len(x),'Table S1')
    for key,n in [('train',220),('validation',48),('published_test',46)]:
        put('source.'+key,n,314,'Table 1','Cheng et al. section IV-A, published split')
    for k,v in read(RESULTS/'source_numbers.json').items():
        put('source.'+k,v[0],v[1],v[2],v[3])
    for k in ['rep','mask']:
        assert d[k].count()==10
    for k,mask in [('PRE',d.time==0),('POST',d.time==1)]:
        put('sample.'+k,mask.sum(),len(d),'L215')
    for k,subset_ in [('trainval',train),('rep',d[d.ext]),('test',d[~d.ext])]:
        put('sample.'+k,len(subset_),subset_.student.nunique(),'L220')
    plan=read(RESULTS/'editing_cut_manifest.json')
    cut=d.loc[[w['video'] for w in plan]]
    for key,count in [('test',(~cut.ext).sum()),('rep',cut.ext.sum()),('pre',(cut.time==0).sum()),('post',cut.time.sum())]:
        put('edits.n_'+key,count,len(cut),'L253')
    put('edits.seconds',np.array([w['R'] for w in plan])[draws(len(plan))].mean(1),len(plan),'L181')
    for key,count in [('width',768),('layers',4),('clips',8)]:
        put('architecture.'+key,count,268,'L230','Expected frozen encoder feature shape, checked when features are present')
    for idx in (0,1):
        sel=d.time==idx
        put('within_status.'+str(idx)+'.gap',np.corrcoef(d.grs[sel],d.gpt[sel])[0,1]-np.corrcoef(d.grs[sel],d.sutures[sel])[0,1],sel.sum(),'L118')

    same=d[(d.sutures==5.5)&(d.time==1)]
    put('example.same_count_n',len(same),len(d),'Fig 1')
    put('example.range',same.grs.max()-same.grs.min(),len(same),'Fig 1')
    for title,vid in [('A','H71D'),('B','T34C'),('novice','V11G'),('proficient','N85I')]:
        # Suppress per-video labels in the public outputs.
        put('example.'+title+'.model',d.loc[vid,'gpt'],1,'Fig 1 and Box 1')
    for key in ['C','W','F','M']:
        assert d[key].count()==46

def save(dest):
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'paper_numbers.json').write_text(json.dumps(rows,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
    lines=['# Manuscript numbers','','Seed 20261219. 10,000 student resamples within each set. Percentile 95% intervals condition on fitted predictions. Missing entries indicate undefined or uncomputed quantities. See README for keys and tests.','','| Key | Estimate | CI low | CI high | p | Holm p | N | Location | Description |','|---|---:|---:|---:|---:|---:|---:|---|---|']
    for k,x in sorted(rows.items()):
        fmt=lambda n:'' if n is None else f'{n:.7g}'
        vals=[fmt(x.get(j)) for j in ['value','ci_low','ci_high','p','holm_p']]
        lines.append('| '+ ' | '.join(['`'+k+'`',*vals,str(x['n']),x['manuscript_location'],x['description']])+' |')
    (dest/'paper_numbers.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('labels',type=Path)
    p.add_argument('--features',type=Path)
    p.add_argument('--out',type=Path,default=RESULTS)
    args=p.parse_args()
    with threadpool_limits(1),np.errstate(divide='ignore',invalid='ignore'):
        d,js,train=prepare(args.labels,args.features)
        ix=indices()
        context(d,js,train)
        supplementary(d,js,train)
        editing(d,js)
        grounding(d,ix)
        print('Computing item profiles and student-level intervals...',flush=True)
        profiles(d,js,ix)
        extra(d,ix)
        print('Computing primary and comparison statistics...',flush=True)
        core(d,ix,args.features is not None)
        # Contract checks and nulls.
        for k in ['test','rep','all']:
            for tail in ['count.partial','count.count_adjusted','count.matched','count.h2','status_count.h2']:
                rows[k+'.'+tail]['description']='Undefined by construction. Predictor has zero residual variance.'
        assert abs(rows['test.C.partial']['value']-.4080701444)<1e-8
        save(args.out)
        print(len(rows),'statistics written to',args.out)

if __name__=='__main__':main()


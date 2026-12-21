"""Private joins only. Do not redistribute the merged data."""
from pathlib import Path
import argparse,json
import pandas as pd
import numpy as np

ITEMS = 'RESPECT MOTION INSTRUMENT SUTURE FLOW KNOWLEDGE PERFORMANCE FINAL_QUALITY'.split()
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'

def design(d, status=True):
    return np.column_stack([np.ones(len(d)), d.sutures] + ([d.time] if status else []))

def merge(path, source=RESULTS/'per_video_126_model_and_tracks.csv'):
    x = pd.read_excel(path)
    assert len(x)==942 and not x.duplicated(['VIDEO','INVESTIGATOR']).any()
    assert (x[['OSATS_'+i for i in ITEMS]].sum(axis=1)==x.GLOBA_RATING_SCORE).all()
    lab = x.groupby('VIDEO').agg(student=('STUDENT','first'),group=('GROUP','first'),
        sutures=('SUTURES','first'),status=('TIME','first'),grs=('GLOBA_RATING_SCORE','mean'))
    lab['time'] = (lab.status=='POST').astype(int)
    lab['arm_hmd'] = (lab.group=='HMD-BASED').astype(int)
    lab['arm_el'] = (lab.group=='E-LEARNING').astype(int)
    for col in ['GLOBA_RATING_SCORE']+['OSATS_'+i for i in ITEMS]:
        v=x.pivot(index='VIDEO',columns='INVESTIGATOR',values=col)
        v.columns=[('r' if col=='GLOBA_RATING_SCORE' else col[6:]+'_')+str(c) for c in v.columns]
        lab=lab.join(v)
    data=pd.read_csv(source,index_col='VIDEO')
    test=data.index[~data.ext]
    train=lab.drop(test)
    assert len(train)==268 and set(train.student).isdisjoint(lab.loc[test].student)
    d=lab.join(data,how='inner',validate='1:1').sort_values(['ext','student','time'])
    assert len(d)==126 and d.groupby('student').size().eq(2).all()
    assert np.array_equal(d.time,np.tile([0,1],63)) and d.groupby('student').ext.nunique().eq(1).all()
    coefs={}
    for key,flag in [('count',False),('status_count',True)]:
        coefs[key]=np.linalg.lstsq(design(train,flag),train.grs,rcond=None)[0]
        d[key]=design(d,flag)@coefs[key]
    d['sc268']=d.status_count
    js={f.stem.split('_')[-2]:json.loads(f.read_bytes())['counts'] for f in (ROOT/'outputs').glob('*main*.json')}
    for key,field in [('g_started','sutures_started'),('g_completed','sutures_completed'),('g_knots','knots_tied')]:
        d[key]=[js[v][field] for v in d.index]
    return d,train,coefs

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['labels','source','private_output']:p.add_argument(k)
    a=p.parse_args()
    merge(a.labels,a.source)[0].to_csv(a.private_output)


"""Second opinion on the headline scores: raw label files plus saved predictions, scikit-learn's F1, no cowcam code.

Run after `evaluate`: python scripts/independent_score.py        the frozen first run
                      python scripts/independent_score.py v2     the second, exploratory attempt
"""
import json, glob, sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R=str(Path(__file__).resolve().parents[1])+'/'; TZ=ZoneInfo('America/Chicago')
S=json.load(open(R+'configs/official_split_s2.json')); u=lambda s:int(datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp())
seg=[(g,int(k),u(a),u(b)) for g in (1,2) for k,(a,b) in S[f'group_{g}'].items()]
fold_of={int(v['test'][0]):int(k[-1]) for k,v in S['folds'].items()}
import os
ts=sorted(int(f[:10]) for f in os.listdir(R+'data/raw/visual_data/labels/combined/0725/cam_1') if f.endswith('.txt'))
rows=[]
for c in range(1,17):
    L=pd.read_csv(R+f'data/raw/visual_data/behavior_labels/individual/C{c:02d}_0725.csv').set_index('timestamp').behavior
    for t in ts:
        y=int(L.loc[t])
        if 1<=y<=7: rows.append((t,c,y))
T=pd.DataFrame(rows,columns=['t','cow','y'])
def where(t):
    for g,k,a,b in seg:
        if a<=t<b: return g,k
m={t:where(t) for t in ts}; T['g']=T.t.map(lambda t:m[t][0]); T['k']=T.t.map(lambda t:m[t][1]); T['fold']=T.k.map(fold_of)
v2='v2' in sys.argv[1:]
P=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R+('runs/v2/oof/*' if v2 else 'runs/oof/budget1080')+'/fold_*.parquet'))])
print('roster',len(T),'predictions',len(P),'dup preds',P.duplicated(['t','cow']).sum())
# each prediction must come from the fold whose TEST segment contains it
chk=P[['t','cow','fold','p']].merge(T,on=['t','cow'],suffixes=('_p','')); print('fold mismatch',int((chk.fold_p!=chk.fold).sum()))
D=T.merge(P[['t','cow','p','source']],on=['t','cow'],how='left'); D['p']=D.p.fillna(0).astype(int)
def score(D,col='p'):
    per=[f1_score(g.y,g[col],labels=list(range(1,8)),average=None,zero_division=0) for _,g in D.groupby('fold')]
    return np.mean([p.mean() for p in per]), np.mean(per,0)
b,bc=score(D); print('B all16   ',repr(b),np.round(bc,3))
W=pd.read_parquet(R+'runs/wearable/official.parquet'); W2=pd.read_parquet(R+'runs/wearable/modern.parquet')
J=D[D.cow<=10].merge(W[['t','cow','p','ok']].rename(columns={'p':'s'}),on=['t','cow']).merge(W2[['t','cow','p']].rename(columns={'p':'s2'}),on=['t','cow'])
C=J[J.ok]; print('paired rows',len(C),'excluded',len(J)-len(C))
c,cc=score(C); s,sc=score(C,'s'); s2,_=score(C,'s2'); print('C camera  ',repr(c),np.round(cc,3)); print('C sensor  ',repr(s),np.round(sc,3)); print('C sensor modern',repr(s2)); print('delta',c-s)
M=json.load(open(R+'reports/metrics.json'))
if v2: q=json.load(open(R+'reports/v2_result.json')); M=dict(B_all16=q['B'],C_camera=q['C_camera'],C_sensor=q['C_sensor'],C_sensor_modern_sklearn=q['C_sensor_modern'],bootstrap=q['C_vs_sensor'])
print('MATCHES '+('v2_result.json' if v2 else 'metrics.json')+':',np.isclose(b,M['B_all16']['macro_f1']),np.isclose(c,M['C_camera']['macro_f1']),np.isclose(s,M['C_sensor']['macro_f1']),np.isclose(s2,M['C_sensor_modern_sklearn']['macro_f1']))
# independent bootstrap: 30-min clock blocks inside each (fold, lighting-group) segment
rng=np.random.default_rng(11); reps=2000; dl=np.zeros(reps)
for f,g in C.groupby('fold'):
    acc=np.zeros((reps,2,7,3))
    for _,h in g.groupby('g'):
        h=h.assign(b=((h.t-h.t.min())//1800)); bl=[x for _,x in h.groupby('b')]
        st=np.array([[[[((x.y==k)&(x[q]==k)).sum(),((x.y!=k)&(x[q]==k)).sum(),((x.y==k)&(x[q]!=k)).sum()] for k in range(1,8)] for q in ('p','s')] for x in bl],float)
        pick=rng.integers(0,len(bl),(reps,len(bl))); acc+=st[pick].sum(1)
    tp,fp,fn=acc[...,0],acc[...,1],acc[...,2]; F=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=(2*tp+fp+fn)>0).mean(-1); dl+=(F[:,0]-F[:,1])/5
print('independent 30-min bootstrap delta CI',np.round(np.percentile(dl,[2.5,97.5]),4),'vs',np.round(M['bootstrap']['30']['delta_ci'],4))
# class contributions to the gap against the sensor
n=['walking','standing','feed_up','feed_down','licking','drinking','lying']
print('gap to sensor by class (macro F1 points):',{a:round(float(x),4) for a,x in zip(n,(cc-sc)/7)})

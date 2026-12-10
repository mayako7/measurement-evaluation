"""Frozen scalar prediction rules: exact e-BH and coupled U-eBH inference."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pandas as pd
O=None
from .ordering import evalues,literal_evalues,ebh,scalar_pairs,randomized_ebh_metrics
ALPHA=.1

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,v):(O/n).write_text(json.dumps(v,indent=2),encoding='utf-8')

def exact_u(e,wrong,alpha=ALPHA):
 e=np.asarray(e,float);wrong=np.asarray(wrong,bool);m=len(e)
 order=np.argsort(-e,kind='stable');es=e[order];k=np.arange(1,m+1)
 # Shared U: rank r is accepted iff U <= max_{k>=r} alpha*k*e_(k)/m.
 ps=np.clip(np.maximum.accumulate((alpha*k*es/m)[::-1])[::-1],0,1)
 p=np.empty(m);p[order]=ps;cw=np.cumsum(wrong[order]);weights=ps-np.r_[ps[1:],0.]
 det=ebh(e,alpha);nd=int(det.sum());nw=int((det&wrong).sum())
 metrics={'det_n':nd,'det_wrong':nw,'det_FDP':nw/max(nd,1),'det_any_wrong':int(nw>0),
          'U_n':float(ps.sum()),'U_wrong':float((p*wrong).sum()),
          'U_FDP':float(np.sum(weights*cw/k)),'U_any_wrong':float(ps[np.flatnonzero(wrong[order])[0]]) if wrong.any() else 0.}
 return p,det,metrics

def validate():
 rng=np.random.default_rng(20261205);maxerr=0.;cases=0
 # Algorithm checks only. These arrays are not scientific results.
 for tied in [False,True]:
  for q in range(5):
   cy=rng.normal(size=60);cp=cy+rng.normal(size=60)*.7;tp=rng.normal(size=6);ty=rng.normal(size=6)
   if tied:cp=np.round(cp);tp=np.round(tp)
   v=evalues(cp,cy,tp,ALPHA);raw,adj,th=literal_evalues(cp,cy,tp,ALPHA)
   np.testing.assert_allclose(v['raw'],raw,atol=1e-12);np.testing.assert_allclose(v['adjusted'],adj,atol=1e-12)
   _,wrong,_,_=scalar_pairs(tp,ty)
   for ee in [v['adjusted'],np.round(rng.uniform(0,40,size=15),0)]:
    p,det,m=exact_u(ee,wrong);old,_=randomized_ebh_metrics(ee,wrong,ALPHA,[.13,.37,.73,.99])
    for a,b in [('U_n','n_certified'),('U_wrong','n_wrong'),('U_FDP','FDP'),('U_any_wrong','any_false_certificate')]:
     err=abs(m[a]-old[b]);maxerr=max(err,maxerr);assert err<1e-10,(a,m[a],old[b])
    for u in [.13,.37,.73,.99]:np.testing.assert_array_equal(p>=u,ebh(ee/u,ALPHA))
    cases+=1
 return dict(literal_cases=10,U_cases=cases,max_exact_U_error=maxerr,synthetic_algorithm_checks_only=True)

def run(fold):
 begin=time.time();checks=validate();meta=json.loads((O/'HEADS_AND_CONTEXTS.json').read_text());tasks=meta['tasks']
 z=np.load(O/f'PREDICTIONS_FOLD{fold}.npz',allow_pickle=False);Y=z['Y_raw'];cal=z['cal'];test=z['test'];i,j=np.triu_indices(len(test),1)
 probabilities=np.empty((4,3,36,32,len(i)));masks=np.empty_like(probabilities,dtype=bool);signs=np.empty_like(probabilities,dtype=np.int8);rows=[]
 ps=[z['original_predictions'][0],z['original_predictions'][1],z['scaled_predictions'][0],z['scaled_predictions'][1]]
 geo=['original_fixed','original_CV','scaled_fixed','scaled_CV']
 for g,P in enumerate(ps):
  for t,task in enumerate(tasks):
   for h in range(36):
    for r in range(32):
     pred=P[t,h,r];v=evalues(pred[cal],Y[cal,t],pred[test],ALPHA);gap=pred[test[i]]-pred[test[j]];wrong=gap*(Y[test[i],t]-Y[test[j],t])<=0
     p,det,m=exact_u(v['adjusted'],wrong);probabilities[g,t,h,r]=p;masks[g,t,h,r]=det;signs[g,t,h,r]=np.sign(gap).astype(np.int8)
     rows.append(dict(fold=fold,geometry=geo[g],target=task,head=h,scan_plan=r,**m))
     if h==0 and r==0:
      old,_=randomized_ebh_metrics(v['adjusted'],wrong,ALPHA,[.13,.37,.73,.99])
      assert abs(m['U_n']-old['n_certified'])<1e-9 and abs(m['U_FDP']-old['FDP'])<1e-12
   dump(f'INFERENCE_STATUS_FOLD{fold}.json',dict(status='RUNNING',geometry=g,target=t,seconds=time.time()-begin,checks=checks))
   print('INFERENCE',fold,geo[g],task,'seconds',round(time.time()-begin,1),flush=True)
 np.savez_compressed(O/f'INFERENCE_FOLD{fold}.npz',probabilities=probabilities,deterministic=masks,signs=signs,test=test,pair_i=i,pair_j=j)
 pd.DataFrame(rows).to_csv(O/f'HEAD_METRICS_FOLD{fold}.csv',index=False)
 dump(f'INFERENCE_STATUS_FOLD{fold}.json',dict(status='COMPLETE',seconds=time.time()-begin,checks=checks,predictions_sha256=sha(O/f'PREDICTIONS_FOLD{fold}.npz'),inference_source_sha256=sha(Path(__file__).with_name('ordering.py')),code_sha256=sha(__file__)))
 print('INFERENCE COMPLETE',fold,round(time.time()-begin,1),flush=True)


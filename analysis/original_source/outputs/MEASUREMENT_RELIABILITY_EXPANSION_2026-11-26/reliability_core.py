"""Finite measurement-family calibration and comparison certificates.

Existing split-conformal, union-bound and exact-binomial tools are explicit
baselines, not claimed as new probability theorems.
"""
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import Ridge
import replay_core as replay

BUDGETS=['ridge10','ridge_cv6','ridge_exact'];LAMBDAS=[2e-5,2e-4,2e-3,2e-2,.2,2.]
MARGINS=np.array([0.,.25,.5,1.,2.,4.,8.]);QUERIES=['reference_mean','target_mean','condition_swap','adaptive_extreme']
def split_quantile(scores,alpha):
 scores=np.asarray(scores);assert scores.ndim==1 and np.isfinite(scores).all()
 rank=int(np.ceil((len(scores)+1)*(1-alpha)-1e-12))
 return float(np.partition(scores,rank-1)[rank-1]) if rank<=len(scores) else float('inf')
def binomial_upper(errors,n,delta):
 return 1. if n==0 or errors==n else float(beta.ppf(1-delta,errors+1,n-errors))
def group_max(scores,groups,units):return np.stack([scores[...,groups==g].max(axis=-1) for g in units],axis=-1)
def representative_indices(groups,units,rng):return np.asarray([rng.choice(np.flatnonzero(groups==g)) for g in units],int)
def pairs(indices,disjoint=False):
 if disjoint:return indices[:2*(len(indices)//2):2],indices[1:2*(len(indices)//2):2]
 i,j=np.triu_indices(len(indices),1);return indices[i],indices[j]
def feature_cache(data,tr):
 stats={n:replay.pca_fit(data['means'][n],tr) for n in data['names']}
 X={n:replay.transform(data['means'][n],stats[n]) for n in data['names']}
 return stats,X
def model_keys(names):return list(names)+[(a,b) for i,a in enumerate(names) for b in names[i+1:]]
def concatenate(X,key):return X[key] if isinstance(key,str) else np.hstack([X[key[0]],X[key[1]]])
def fit_potential_family(data,y,fit,innercaches):
 names=data['names'];keys=model_keys(names);stats,X=feature_cache(data,fit);ym=y[fit].mean();ys=y[fit].std()+1e-9;yz=(y-ym)/ys;selected={};oof_losses={}
 for key in keys:
  errors=[]
  for lam in LAMBDAS:
   total=count=0
   for tr,va,xx in innercaches:
    mu=y[tr].mean();sd=y[tr].std()+1e-9;features=concatenate(xx,key)
    m=Ridge(alpha=len(tr)*lam,solver='svd').fit(features[tr],(y[tr]-mu)/sd);p=m.predict(features[va])*sd+mu
    total+=np.sum((p-y[va])**2);count+=len(va)
   errors.append((float(total/count),lam))
  selected[key]=min(errors,key=lambda r:(r[0],-r[1]))[1];oof_losses[str(key)]=errors
 # Each conditional linear contribution is evaluated over every archived scan.
 zraw={n:[replay.transform(b,stats[n]) for b in data['scans'][n]] for n in names}
 result={}
 for budget in BUDGETS:
  pm=[];pl=[];pu=[]
  for key in keys:
   features=concatenate(X,key);alpha=10. if budget=='ridge10' else len(fit)*(selected[key] if budget=='ridge_cv6' else 2e-5)
   model=Ridge(alpha=alpha,fit_intercept=True,solver='svd').fit(features[fit],yz[fit]);pred=model.predict(features)
   assert pred.shape==y.shape and np.isfinite(pred).all()
   if isinstance(key,str):
    blocks=[v@model.coef_+model.intercept_ for v in zraw[key]];lo=np.asarray([v.min() for v in blocks]);hi=np.asarray([v.max() for v in blocks])
   else:
    a,b=key;p=X[a].shape[1];aa=[v@model.coef_[:p] for v in zraw[a]];bb=[v@model.coef_[p:] for v in zraw[b]]
    lo=np.asarray([x.min()+z.min()+model.intercept_ for x,z in zip(aa,bb)]);hi=np.asarray([x.max()+z.max()+model.intercept_ for x,z in zip(aa,bb)])
   assert (lo<=pred+1e-8).all() and (hi>=pred-1e-8).all()
   pm.append(pred);pl.append(lo);pu.append(hi)
  result[budget]=dict(mean=np.stack(pm),lower=np.stack(pl),upper=np.stack(pu))
 return result,dict(y_mean=float(ym),y_sd=float(ys),selected={str(k):v for k,v in selected.items()},inner_MSE=oof_losses,keys=[str(k) for k in keys]),yz
def query_predictions(pred,i,j,nconditions):
 mean,lo,hi=pred['mean'],pred['lower'],pred['upper'];n=len(i)
 queries={
 'reference_mean':(mean[0,i]-mean[0,j],np.zeros(n,int),np.zeros(n,int)),
 'target_mean':(mean[nconditions-1,i]-mean[nconditions-1,j],np.full(n,nconditions-1),np.full(n,nconditions-1)),
 'condition_swap':(mean[0,i]-mean[nconditions-1,j],np.zeros(n,int),np.full(n,nconditions-1))}
 lkey=lo.argmin(0);ukey=hi.argmax(0);minimum=lo.min(0);maximum=hi.max(0);d1=maximum[i]-minimum[j];d2=minimum[i]-maximum[j];pick=np.abs(d1)>=np.abs(d2)
 queries['adaptive_extreme']=(np.where(pick,d1,d2),np.where(pick,ukey[i],lkey[i]),np.where(pick,lkey[j],ukey[j]))
 return queries
def pair_scores(pred,yz,i,j):
 rlo=pred['lower'].min(0)-yz;rhi=pred['upper'].max(0)-yz
 return np.maximum(np.abs(rlo[i]-rhi[j]),np.abs(rhi[i]-rlo[j]))
def certificate_metrics(dp,dy,radius,delta=0.):
 dp=np.asarray(dp);dy=np.asarray(dy);radius=np.broadcast_to(radius,dp.shape)
 selected=np.abs(dp)>radius+delta;wrong=np.sign(dp)*dy<=delta
 violation=np.abs(dp-dy)>radius
 return dict(pair_interval_coverage=float(np.mean(~violation)),certified_fraction=float(np.mean(selected)),false_certificate_fraction=float(np.mean(selected&wrong)),conditional_error=float(np.mean(wrong[selected])) if selected.any() else float('nan'),n_queries=len(dp),n_certified=int(selected.sum()),n_false_certificates=int((selected&wrong).sum()))
def calibrate_selective(dp,dy,risk,confidence_delta=.05,delta=0.):
 candidates=[]
 for margin in MARGINS:
  take=np.abs(dp)>margin+delta;n=int(take.sum());errors=int(((np.sign(dp)*dy<=delta)&take).sum());upper=binomial_upper(errors,n,confidence_delta/len(MARGINS))
  candidates.append(dict(margin=float(margin),n_accepted=n,n_errors=errors,risk_upper=upper,passes=upper<=risk))
 passing=[r for r in candidates if r['passes']]
 return (passing[0]['margin'] if passing else float('inf')),candidates
def self_checks():
 assert np.isinf(split_quantile(np.arange(9.),.05));assert split_quantile(np.arange(9.),.1)==8
 assert abs(binomial_upper(0,30,.05)-(1-.05**(1/30)))<1e-12
 # Common offset cancels in pair scores; it must not cancel in individual scores.
 pred=dict(mean=np.array([[2.,4.,5.]]),lower=np.array([[2.,4.,5.]]),upper=np.array([[2.,4.,5.]]));truth=np.array([0.,2.,3.])
 assert np.max(np.abs(pred['mean'][0]-truth))==2 and np.all(pair_scores(pred,truth,np.array([0,1]),np.array([1,2]))==0)
 out=certificate_metrics(np.array([2.,-.2]),np.array([1.,1.]),np.array([.5,.5]));assert out['certified_fraction']==.5 and out['conditional_error']==0
 dp=np.zeros(100);dp[0]=2;dy=np.ones(100);dy[0]=-1;out=certificate_metrics(dp,dy,1.)
 assert out['false_certificate_fraction']==.01 and out['conditional_error']==1.
 return dict(quantile_rank_and_infinity='PASS',binomial_zero_error_formula='PASS',common_offset_pair_cancellation='PASS',certificate_risk_denominators='PASS',marginal_vs_conditional_error_distinguished='PASS')

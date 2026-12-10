"""Training-role-local feature learning and Ridge controls."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
NAMES=[];REPEATED=[];TASKS=[]
CFG={'seed':20261126,'models':['ridge10','ridge_cv6'],'ridge_cv6_grid':[2e-5,2e-4,2e-3,2e-2,.2,2.]}

def make_plans(scans,nplan=32,seed=20261126):
 rng=np.random.default_rng(seed);n=len(next(iter(scans.values())));first={};second={}
 for name,blocks in scans.items():
  a=np.empty((nplan,n),int);b=np.full_like(a,-1)
  for i,block in enumerate(blocks):
   a[:,i]=rng.integers(len(block),size=nplan)
   if len(block)>=2:
    q=rng.integers(len(block)-1,size=nplan);b[:,i]=q+(q>=a[:,i])
  first[name]=a;second[name]=b
  if name in REPEATED:assert (a!=b).all() and (b>=0).all()
 return first,second

def pca_fit(means,train):
 means=np.asarray(means,dtype=np.float64)
 mu=means[train].mean(0);sd=means[train].std(0)+1e-9
 pca=PCA(n_components=min(40,len(train)-1,means.shape[1]),svd_solver='full')
 pca.fit((means[train]-mu)/sd)
 return mu,sd,pca
def transform(X,stats):
 mu,sd,pca=stats;shape=X.shape;return pca.transform(((X-mu)/sd).reshape(-1,shape[-1])).reshape(*shape[:-1],-1)
def prepare_features(means,scans,first,second,train,nplan):
 zmean={};one={};two={};noise={}
 for name in NAMES:
  stats=pca_fit(means[name],train);zmean[name]=transform(means[name],stats)
  # Linear transforms commute with scan means; retain every raw-scan identity.
  blocks=[transform(s,stats) for s in scans[name]]
  one[name]=np.stack([np.vstack([blocks[i][first[name][r,i]] for i in range(len(blocks))]) for r in range(nplan)])
  if name in REPEATED:
   additional=np.stack([np.vstack([blocks[i][second[name][r,i]] for i in range(len(blocks))]) for r in range(nplan)])
   two[name]=(one[name]+additional)/2
  noise[name]=blocks
 return dict(mean=zmean,one=one,two=two,noise=noise)

def features(cache,key):
 if isinstance(key,str):return cache['mean'][key],cache['one'][key],cache['two'].get(key)
 a,b=key;return np.hstack([cache['mean'][a],cache['mean'][b]]),np.concatenate([cache['one'][a],cache['one'][b]],axis=2),None
def head(X,y,train,alpha):
 model=Ridge(alpha=float(alpha),fit_intercept=True,solver='svd').fit(np.asarray(X[train],np.float64),np.asarray(y[train],np.float64))
 assert model.predict(X[train]).shape==y[train].shape
 return model
def ccc_rows(P,y):
 pmean=P.mean(1);ym=y.mean();cov=((P-pmean[:,None])*(y-ym)).mean(1)
 return 2*cov/np.maximum(P.var(1)+y.var()+(pmean-ym)**2,1e-12)
def metrics(P,y,threshold=.5):
 assert P.ndim==2 and y.ndim==1 and P.shape[1]==len(y)
 i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];keep=np.abs(dy)>threshold
 e2=((P[:,i[keep]]-P[:,j[keep]])*dy[keep]>0).mean(1) if keep.any() else np.full(len(P),np.nan)
 return dict(rmse=np.sqrt(np.mean((P-y[None])**2,axis=1)),ccc=ccc_rows(P,y),E2=e2)

def fit_models(outer,inner,y,train):
 """Models and inner-OOF predictions; no outer-test outcomes enter here."""
 keys=list(NAMES)+[(a,b) for ai,a in enumerate(NAMES) for b in NAMES[ai+1:]]
 innerfold=np.arange(len(train))%3
 oof={budget:{key:np.full((4,len(y)),np.nan) for key in keys} for budget in CFG['models']}
 oof_two={budget:{n:np.full((4,len(y)),np.nan) for n in REPEATED} for budget in CFG['models']}
 selected={};models={budget:{} for budget in CFG['models']};notes=[]
 # Precompute candidate predictions on inner-validation scan plans. Scalar
 # label units are restored only for model selection and policy diagnostics.
 candidates={key:[] for key in keys}
 for lam in CFG['ridge_cv6_grid']:
  candidate={key:np.full((4,len(y)),np.nan) for key in keys};twocandidate={n:np.full((4,len(y)),np.nan) for n in REPEATED}
  mse={key:0. for key in keys};count={key:0 for key in keys}
  for f,cache in enumerate(inner):
   tr=train[innerfold!=f];va=train[innerfold==f];ym=y[tr].mean();ys=y[tr].std()+1e-9;yz=(y-ym)/ys
   for key in keys:
    mean,obs,two=features(cache,key);model=head(mean,yz,tr,len(tr)*lam)
    pred=model.predict(obs[:,va].reshape(-1,mean.shape[1])).reshape(4,len(va))*ys+ym
    candidate[key][:,va]=pred
    if two is not None:
     pred2=model.predict(two[:,va].reshape(-1,mean.shape[1])).reshape(4,len(va))*ys+ym;twocandidate[key][:,va]=pred2
     mse[key]+=float(np.sum((pred-y[va])**2)+np.sum((pred2-y[va])**2));count[key]+=8*len(va)
    else:mse[key]+=float(np.sum((pred-y[va])**2));count[key]+=4*len(va)
  for key in keys:candidates[key].append((mse[key]/count[key],lam,candidate[key],twocandidate.get(key)))
 for key in keys:
  score,lam,p,p2=min(candidates[key],key=lambda z:(z[0],-z[1]));selected[key]=lam;oof['ridge_cv6'][key]=p
  if p2 is not None:oof_two['ridge_cv6'][key]=p2
  notes.append(dict(model=str(key),normalized_lambda=lam,inner_original_unit_MSE=score))
 # Fixed-alpha10 gets its own genuinely inner-OOF diagnostics.
 for f,cache in enumerate(inner):
  tr=train[innerfold!=f];va=train[innerfold==f];ym=y[tr].mean();ys=y[tr].std()+1e-9;yz=(y-ym)/ys
  for key in keys:
   mean,obs,two=features(cache,key);m=head(mean,yz,tr,10.)
   oof['ridge10'][key][:,va]=m.predict(obs[:,va].reshape(-1,mean.shape[1])).reshape(4,len(va))*ys+ym
   if two is not None:oof_two['ridge10'][key][:,va]=m.predict(two[:,va].reshape(-1,mean.shape[1])).reshape(4,len(va))*ys+ym
 ym=y[train].mean();ys=y[train].std()+1e-9;yz=(y-ym)/ys
 for key in keys:
  mean,_,_=features(outer,key)
  models['ridge10'][key]=head(mean,yz,train,10.)
  models['ridge_cv6'][key]=head(mean,yz,train,len(train)*selected[key])
 return models,oof,oof_two,dict(mean=ym,sd=ys,notes=notes)

def model_predict(model,obs,ix):return model.predict(obs[:,ix].reshape(-1,obs.shape[-1])).reshape(len(obs),len(ix))
def canonical_pair(a,b):return (a,b) if NAMES.index(a)<NAMES.index(b) else (b,a)

def self_checks():
 scans={n:[np.arange(12,dtype=float).reshape(3,4)+i for i in range(4)] for n in NAMES}
 first,second=make_plans(scans,8,11)
 assert all((first[n]!=second[n]).all() for n in REPEATED)
 y=np.array([-1.,0.,2.]);p=y[None].copy();m=metrics(p,y)
 assert m['rmse'][0]==0 and m['E2'][0]==1 and abs(m['ccc'][0]-1)<1e-12
 rejected=False
 try:metrics(p,y[:,None])
 except AssertionError:rejected=True
 assert rejected
 return dict(identity_metrics='PASS',wrong_shape_rejected=True,distinct_added_scan='PASS')

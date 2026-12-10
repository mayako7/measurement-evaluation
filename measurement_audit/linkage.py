"""Complete declared LIBS common-role prediction fits."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from . import core
from .io import load_libs
O=None;DATA=None
GRID=np.array([2e-5,2e-4,2e-3,2e-2,.2,2.]);TASKS=['Na2O','K2O','P2O5']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,v):(O/n).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
def coeffs(X,Y,tr,alphas):
 xm=X[tr].mean(0);ym=Y[tr].mean(0);u,s,vt=np.linalg.svd(X[tr]-xm,full_matrices=False);uy=u.T@(Y[tr]-ym)
 beta=np.stack([vt.T@((s/(s*s+a))[:,None]*uy) for a in alphas]);intercept=ym[None]-np.einsum('p,apt->at',xm,beta)
 return beta,intercept
def predict(obs,beta,intercept):return np.einsum('...p,apt->a...t',obs,beta,optimize=True)+intercept.reshape(len(beta),*([1]*(obs.ndim-1)),3)
def scaled(cache,tr):
 d={k:{} for k in ['mean','one','two']}
 for name in core.NAMES:
  sd=cache['mean'][name][tr].std(0);sd=np.where(sd>1e-10,sd,1.)
  for k in d:
   if name in cache[k]:d[k][name]=cache[k][name]/sd
 return d
def arrays(cache,key,ix):
 if isinstance(key,str):return cache['mean'][key],cache['one'][key][:,ix],cache['two'][key][:,ix]
 a,b=key;return np.hstack([cache['mean'][a],cache['mean'][b]]),np.concatenate([cache['one'][a][:,ix],cache['one'][b][:,ix]],-1),None
def acc(P,Y,sd):
 i,j=np.triu_indices(len(Y),1);dy=Y[i]-Y[j];keep=np.abs(dy)>.5*sd
 return float(np.mean((P[:,i[keep]]-P[:,j[keep]])*dy[keep]>0)) if keep.any() else float('nan')
def fit_rep(outer,inner,Y,fit,keys,check):
 P=np.empty((2,3,len(keys),32,len(Y)));OOF=np.empty((2,3,len(keys),4,len(fit)));notes=[]
 role=np.arange(len(fit))%3
 for hi,key in enumerate(keys):
  candidates=np.full((6,4,len(Y),3),np.nan);fixed=np.full((4,len(Y),3),np.nan);loss=np.zeros((6,3));count=0
  for k,c in enumerate(inner):
   tr=fit[role!=k];va=fit[role==k];X,one,two=arrays(c,key,va);obs=one if two is None else two
   b,it=coeffs(X,Y,tr,np.r_[len(tr)*GRID,10.]);pp=predict(obs,b,it)
   candidates[:,:,va,:]=pp[:6];fixed[:,va]=pp[-1]
   loss+=((pp[:6]-Y[va])**2).sum((1,2));count+=4*len(va)
   if two is not None:
    p1=predict(one,b[:6],it[:6]);loss+=((p1-Y[va])**2).sum((1,2));count+=4*len(va)
  loss/=count;chosen=np.array([min(range(6),key=lambda k:(loss[k,t],-GRID[k])) for t in range(3)])
  X,one,two=arrays(outer,key,np.arange(len(Y)));obs=one if two is None else two
  b,it=coeffs(X,Y,fit,np.r_[10.,len(fit)*GRID]);fixedP=predict(obs,b[:1],it[:1])[0]
  beta=np.stack([b[1+chosen[t],:,t] for t in range(3)],1)[None];intercept=np.array([it[1+chosen[t],t] for t in range(3)])[None]
  cvP=predict(obs,beta,intercept)[0]
  P[0,:,hi]=fixedP.transpose(2,0,1);P[1,:,hi]=cvP.transpose(2,0,1)
  OOF[0,:,hi]=fixed[:,fit].transpose(2,0,1)
  OOF[1,:,hi]=np.stack([candidates[chosen[t],:,fit,t].T for t in range(3)])
  # numpy advanced indexing yields (n_fit, plans) above; transpose restores plans x n_fit.
  for t in range(3):notes.append({'head':str(key),'task':TASKS[t],'lambda':float(GRID[chosen[t]]),'inner_MSE':float(loss[chosen[t],t])})
  if hi in [0,8]:
   for t in range(3):
    for model,pred,alpha in [('fixed',fixedP,10.),('cv',cvP,len(fit)*GRID[chosen[t]])]:
     sk=Ridge(alpha=alpha,solver='svd').fit(X[fit],Y[fit,t]);sp=sk.predict(obs.reshape(-1,X.shape[1])).reshape(32,len(Y))
     err=float(np.max(np.abs(sp-pred[:,:,t])));check['max_sklearn_raw_prediction_error']=max(check['max_sklearn_raw_prediction_error'],err)
     assert err<1e-8,(key,t,model,err)
  assert np.isfinite(OOF[:,:,hi]).all()
 return P,OOF,notes
def main():
 begin=time.time();protocol=O/'PROTOCOL.json';assert protocol.exists();protocol_sha=sha(protocol)
 ids,Y,scans,grid,rawhashes=load_libs();core.NAMES=list(scans);core.REPEATED=core.NAMES;core.TASKS=TASKS
 assert Y.shape==(150,3);first,second=core.make_plans(scans,32,core.CFG['seed'])
 archived=np.load(DATA/'scan_plans.npz')
 for n in core.NAMES:
  np.testing.assert_array_equal(first[n],archived[n+'__initial']);np.testing.assert_array_equal(second[n],archived[n+'__additional']);assert np.all(first[n]!=second[n])
 np.savez_compressed(O/'SCAN_PLANS.npz',ids=ids,**{n+'__initial':first[n] for n in core.NAMES},**{n+'__additional':second[n] for n in core.NAMES})
 means={n:np.vstack([b.mean(0,dtype=np.float64) for b in scans[n]]) for n in core.NAMES}
 keys=list(core.NAMES)+[(a,b) for i,a in enumerate(core.NAMES) for b in core.NAMES[i+1:]]
 directions=[(a,b) for a in core.NAMES for b in core.NAMES if a!=b];index={str(k):i for i,k in enumerate(keys)}
 dump('HEADS_AND_CONTEXTS.json',{'conditions':core.NAMES,'heads':[list(k) if isinstance(k,tuple) else k for k in keys],'directions':[list(k) for k in directions],'tasks':TASKS,'budgets':['fixed10','CV6'],'representations':['original','scaled']})
 rows=[];selected=[];role_records=[];checks={'max_sklearn_raw_prediction_error':0.,'role_disjointness':True,'scan_plan_archive_match':True};alltest=[]
 cache_sha=sha(DATA/'libs_scan_cache.npz')
 for fold in range(5):
  p=DATA/'linkage_roles.npz'
  with np.load(p,allow_pickle=False) as z:
   np.testing.assert_array_equal(ids,z['ids']);fit=z[f'fit_{fold}'];cal=z[f'cal_{fold}'];test=z[f'test_{fold}']
  assert [len(fit),len(cal),len(test)]==[60,60,30]
  assert not(set(fit)&set(cal) or set(fit)&set(test) or set(cal)&set(test));assert len(set(np.r_[fit,cal,test]))==150
  alltest.extend(test.tolist());role_records.append({'fold':fold,'source':str(p),'source_sha256':sha(p),'fit':fit.tolist(),'cal':cal.tolist(),'test':test.tolist(),'fit_ids':ids[fit].tolist(),'cal_ids':ids[cal].tolist(),'test_ids':ids[test].tolist()})
  role=np.arange(len(fit))%3
  with threadpool_limits(limits=1):
   outer=core.prepare_features(means,scans,first,second,fit,32)
   inner=[core.prepare_features(means,scans,first,second,fit[role!=k],4) for k in range(3)]
   archive={'ids':ids,'Y_raw':Y,'fit':fit,'cal':cal,'test':test}
   for rep in ['original','scaled']:
    oc=outer if rep=='original' else scaled(outer,fit)
    ic=inner if rep=='original' else [scaled(c,fit[role!=k]) for k,c in enumerate(inner)]
    P,OOF,notes=fit_rep(oc,ic,Y,fit,keys,checks)
    sd=Y[fit].std(0)+1e-9;choice=np.zeros((2,3,56),np.int8)
    for budget in range(2):
     for t,task in enumerate(TASKS):
      for di,(a,b) in enumerate(directions):
       rh=index[a];sh=index[str(core.canonical_pair(a,b))]
       trainR=acc(OOF[budget,t,rh],Y[fit,t],sd[t]);trainS=acc(OOF[budget,t,sh],Y[fit,t],sd[t]);choice[budget,t,di]=int(trainS>trainR)
       testR=acc(P[budget,t,rh][:,test],Y[test,t],sd[t]);testS=acc(P[budget,t,sh][:,test],Y[test,t],sd[t])
       rows.append({'fold':fold,'representation':rep,'budget':['fixed10','CV6'][budget],'task':task,'A':a,'B':b,'repeat_accuracy':testR,'switch_accuracy':testS,'advantage_pp':100*(testS-testR),'OOF_repeat':trainR,'OOF_switch':trainS,'selected_action':['repeat','switch'][choice[budget,t,di]],'n_fit':60,'n_cal':60,'n_test':30})
    archive[rep+'_predictions']=P;archive[rep+'_choice']=choice;archive[rep+'_OOF']=OOF
    selected.extend([dict(fold=fold,representation=rep,**r) for r in notes])
    print('PREDICTIONS',fold,rep,'seconds',round(time.time()-begin,1),flush=True)
   np.savez_compressed(O/f'PREDICTIONS_FOLD{fold}.npz',**archive)
  pd.DataFrame(rows).to_csv(O/'ACQUISITION_CONTEXTS.csv',index=False);pd.DataFrame(selected).to_csv(O/'SELECTED_PENALTIES.csv',index=False)
  D=pd.DataFrame(rows);macro=D.groupby(['fold','representation','budget']).advantage_pp.mean().reset_index();macro.to_csv(O/'ACQUISITION_FOLD_MEANS.csv',index=False)
  dump('PREDICTION_STATUS.json',{'status':'RUNNING' if fold<4 else 'COMPLETE','completed_folds':fold+1,'seconds':time.time()-begin,'checks':checks,'macro':macro.to_dict('records'),'protocol_sha256':protocol_sha})
  if fold==0:dump('FAST_PRECHECK.json',{'scope':'First fixed fold, all targets and directions; diagnostic, no outcome-driven scope changes.','macro':macro.to_dict('records'),'contexts':len(rows),'checks':checks})
 assert len(alltest)==len(set(alltest))==150
 assert sha(DATA/'libs_scan_cache.npz')==cache_sha and sha(protocol)==protocol_sha
 dump('ROLE_ASSIGNMENTS.json',role_records)
 dump('SOURCE_MANIFEST.json',{'protocol_sha256':protocol_sha,'code_sha256':sha(__file__),'raw_cache_sha256':cache_sha,'raw_index_sha256':sha(DATA/'libs_raw_index.json'),'raw_source_recorded_hashes':rawhashes,'checks':checks,'seconds':time.time()-begin})
 print('PREDICTIONS COMPLETE',round(time.time()-begin,1),flush=True)

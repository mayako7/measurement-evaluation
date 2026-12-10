"""Complete declared LIBS nonlinear analysis; independent of the original workspace."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd,sklearn,scipy
from threadpoolctl import threadpool_limits
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from . import core
from .io import load_libs
O=None;DATA=None
GAMMA=np.array([.1,1.,10.]);LAM=np.array([1e-6,1e-5,1e-4,1e-3,1e-2,.1,1.]);TASKS=['Na2O','K2O','P2O5']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,v):(O/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
def whiten(c,tr):
 d={k:{} for k in ['mean','one','two']}
 for n in core.NAMES:
  sd=c['mean'][n][tr].std(0);sd=np.where(sd>1e-10,sd,1.)
  for k in d:
   if n in c[k]:d[k][n]=c[k][n]/sd
 return d
def arrays(c,key,ix):
 X,one,two=core.features(c,key);return X,one[:,ix],None if two is None else two[:,ix]
def distance(a,b):return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None]-2*a@b.T,0.)

def rbf_predict(X,Y,tr,obs,check=None):
 xx=X[tr];D=distance(xx,xx);med=float(np.median(D[np.triu_indices(len(tr),1)]));assert med>0
 yy=Y[tr];ym=yy.mean(0);yc=yy-ym;Q=obs.reshape(-1,X.shape[1]);DQ=distance(Q,xx);pred=[]
 for gi,g in enumerate(GAMMA):
  K=np.exp(-g*D/med);km=K.mean(0);kg=K.mean();Kc=K-km[:,None]-km[None]+kg;KQ=np.exp(-g*DQ/med);KQc=KQ-KQ.mean(1)[:,None]-km[None]+kg
  eigen,V=np.linalg.eigh(Kc);assert eigen.min()>-1e-8;eigen=np.maximum(eigen,0);vy=V.T@yc
  beta=np.einsum('ik,akt->ait',V,vy[None]/(eigen[None,:,None]+len(tr)*LAM[:,None,None]),optimize=True)
  pp=np.einsum('qi,ait->aqt',KQc,beta,optimize=True)+ym
  if check is not None:
   for li in [0,3,6]:
    model=KernelRidge(alpha=len(tr)*LAM[li],kernel='precomputed').fit(Kc,yc);ref=model.predict(KQc)+ym;err=float(abs(ref-pp[li]).max());check['max_sklearn_RBF_prediction_error']=max(check['max_sklearn_RBF_prediction_error'],err);assert err<1e-7,err
  pred.append(pp.reshape(len(LAM),*obs.shape[:-1],3))
 return np.stack(pred),med

def metrics(P,y,sd):
 i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];keep=abs(dy)>.5*sd
 return {'E2':float(((P[:,i[keep]]-P[:,j[keep]])*dy[keep]>0).mean()) if keep.any() else None,'standardized_RMSE':float(np.sqrt(np.mean(((P-y)/sd)**2,axis=1)).mean()),'eligible_pairs':int(keep.sum()),'prediction_SD':float(P.std(1).mean())}

def main():
 begin=time.time();protocol_sha=sha(O/'PROTOCOL.json');assert protocol_sha==(O/'PROTOCOL.sha256').read_text().split()[0]
 ids,Y,scans,_,rawhashes=load_libs();core.NAMES=list(scans);core.REPEATED=core.NAMES;core.TASKS=TASKS
 ref=np.load(DATA/'acquisition_roles.npz');np.testing.assert_array_equal(ids,ref['ids']);np.testing.assert_allclose(Y,ref['Y_raw']);folds=ref['folds'];first,second=core.make_plans(scans,32,core.CFG['seed']);plans=np.load(DATA/'scan_plans.npz')
 for n in core.NAMES:np.testing.assert_array_equal(first[n],plans[n+'__initial']);np.testing.assert_array_equal(second[n],plans[n+'__additional'])
 means={n:np.vstack([q.mean(0,dtype=np.float64) for q in scans[n]]) for n in core.NAMES};keys=list(core.NAMES)+[(a,b) for i,a in enumerate(core.NAMES) for b in core.NAMES[i+1:]];directions=[(a,b) for a in core.NAMES for b in core.NAMES if a!=b]
 dump('HEADS_AND_CONTEXTS.json',{'conditions':core.NAMES,'heads':[list(k) if isinstance(k,tuple) else k for k in keys],'directions':[list(k) for k in directions],'tasks':TASKS})
 rows=[];cells=[];selected=[];rfrows=[];roles=[];checks={'max_sklearn_RBF_prediction_error':0.,'max_compensated_kernel_error':0.,'max_compensated_prediction_error':0.,'max_RF_prediction_change':0.,'RF_changed_predictions':0,'RF_total_predictions':0,'RF_matching_tree_structures':0,'RF_total_trees':0}
 for fold in range(5):
  tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold);assert len(tr)==120 and len(te)==30 and not set(tr)&set(te);roles.append(dict(fold=fold,fit=tr.tolist(),test=te.tolist()));sd=Y[tr].std(0)+1e-9;ym=Y[tr].mean(0)
  with threadpool_limits(limits=1):
   outer=core.prepare_features(means,scans,first,second,tr,32);inner=[]
   for k in range(3):
    it=tr[np.arange(len(tr))%3!=k];iv=tr[np.arange(len(tr))%3==k];inner.append((it,iv,core.prepare_features(means,scans,first,second,it,4)))
   OUT=[outer,whiten(outer,tr)];IN=[inner,[(it,iv,whiten(c,it)) for it,iv,c in inner]];P=np.empty((2,2,3,36,32,30));trees={}
   for ri,rep in enumerate(['original','scaled']):
    for h,key in enumerate(keys):
     X,one,two=arrays(OUT[ri],key,te);obs=one if two is None else two;Q=obs.reshape(-1,X.shape[1]);loss=np.zeros((3,7,3));count=0
     for it,iv,c in IN[ri]:
      xx,o1,o2=arrays(c,key,iv);oo=o1 if o2 is None else o2;pp,_=rbf_predict(xx,Y,it,oo);loss+=((pp-Y[iv])**2).sum((2,3));count+=4*len(iv)
      if o2 is not None:pp,_=rbf_predict(xx,Y,it,o1);loss+=((pp-Y[iv])**2).sum((2,3));count+=4*len(iv)
     loss/=count;chosen=[min([(gi,li) for gi in range(3) for li in range(7)],key=lambda z:(loss[z[0],z[1],t],-LAM[z[1]],GAMMA[z[0]])) for t in range(3)]
     allP,median=rbf_predict(X,Y,tr,obs,checks if h in [0,8] else None)
     for t,(gi,li) in enumerate(chosen):
      P[1,ri,t,h]=allP[gi,li,:,:,t];selected.append(dict(fold=fold,representation=rep,head=h,target=TASKS[t],gamma_factor=float(GAMMA[gi]),normalized_penalty=float(LAM[li]),training_median_squared_distance=median,inner_MSE=float(loss[gi,li,t])))
      rf=RandomForestRegressor(n_estimators=128,criterion='squared_error',max_features=1.,min_samples_leaf=2,bootstrap=True,n_jobs=1,random_state=20261205+10000*fold+100*h+t)
      rf.fit(X[tr],(Y[tr,t]-ym[t])/sd[t]);P[0,ri,t,h]=rf.predict(Q).reshape(32,30)*sd[t]+ym[t]
      if ri==0:trees[h,t]=rf
      else:
       old=trees.pop((h,t));matching=0
       for aa,bb in zip(old.estimators_,rf.estimators_):
        a=aa.tree_;b=bb.tree_;same=(a.node_count==b.node_count and np.array_equal(a.feature,b.feature) and np.array_equal(a.children_left,b.children_left) and np.array_equal(a.children_right,b.children_right));matching+=int(same)
       delta=abs(P[0,0,t,h]-P[0,1,t,h]);checks['RF_matching_tree_structures']+=matching;checks['RF_total_trees']+=128;checks['max_RF_prediction_change']=max(checks['max_RF_prediction_change'],float(delta.max()));checks['RF_changed_predictions']+=int((delta>1e-12).sum());checks['RF_total_predictions']+=delta.size
       rfrows.append(dict(fold=fold,target=TASKS[t],head=h,matching_tree_structures=matching,total_trees=128,max_prediction_change=float(delta.max()),changed_predictions=int((delta>1e-12).sum()),total_predictions=int(delta.size)))
     if ri==1:
      X0,o10,o20=arrays(OUT[0],key,te);obs0=o10 if o20 is None else o20
      names=[key] if isinstance(key,str) else list(key);sc=np.concatenate([np.where(outer['mean'][n][tr].std(0)>1e-10,outer['mean'][n][tr].std(0),1.) for n in names]);XR=X*sc;QR=obs*sc
      med0=float(np.median(distance(X0[tr],X0[tr])[np.triu_indices(len(tr),1)]));D0=distance(obs0.reshape(-1,X0.shape[1]),X0[tr]);DR=distance(QR.reshape(-1,XR.shape[1]),XR[tr]);err=float(abs(np.exp(-D0/med0)-np.exp(-DR/med0)).max());checks['max_compensated_kernel_error']=max(checks['max_compensated_kernel_error'],err);assert err<1e-10
      restored,_=rbf_predict(XR,Y,tr,QR)
      ss=[r for r in selected if r['fold']==fold and r['head']==h and r['representation']=='original']
      for t,r in enumerate(ss):
       gi=int(np.flatnonzero(GAMMA==r['gamma_factor'])[0]);li=int(np.flatnonzero(LAM==r['normalized_penalty'])[0]);err=float(abs(restored[gi,li,:,:,t]-P[1,0,t,h]).max());checks['max_compensated_prediction_error']=max(checks['max_compensated_prediction_error'],err);assert err<1e-7
     for mi,model in enumerate(['RF','RBF_CV']):
      for t,task in enumerate(TASKS):rows.append(dict(fold=fold,model=model,representation=rep,head=h,target=task,**metrics(P[mi,ri,t,h],Y[te,t],sd[t])))
    print('NONLINEAR',fold,rep,'seconds',round(time.time()-begin,1),flush=True)
   for mi,model in enumerate(['RF','RBF_CV']):
    for ri,rep in enumerate(['original','scaled']):
     for t,task in enumerate(TASKS):
      for a,b in directions:
       rh=keys.index(a);sh=keys.index(core.canonical_pair(a,b));r=metrics(P[mi,ri,t,rh],Y[te,t],sd[t]);s=metrics(P[mi,ri,t,sh],Y[te,t],sd[t]);cells.append(dict(fold=fold,model=model,representation=rep,target=task,A=a,B=b,repeat_E2=r['E2'],switch_E2=s['E2'],advantage_pp=100*(s['E2']-r['E2']),repeat_standardized_RMSE=r['standardized_RMSE'],switch_standardized_RMSE=s['standardized_RMSE']))
   np.savez_compressed(O/f'PREDICTIONS_FOLD{fold}.npz',predictions=P,ids=ids,Y_raw=Y,fit=tr,test=te,models=np.array(['RF','RBF_CV']),representations=np.array(['original','scaled']))
  pd.DataFrame(rows).to_csv(O/'HEAD_METRICS.csv',index=False);pd.DataFrame(cells).to_csv(O/'ACQUISITION_CONTEXTS.csv',index=False);pd.DataFrame(selected).to_csv(O/'RBF_SELECTIONS.csv',index=False);pd.DataFrame(rfrows).to_csv(O/'RF_INVARIANCE.csv',index=False)
  D=pd.DataFrame(cells);macro=D.groupby(['fold','model','representation']).advantage_pp.mean().reset_index();macro.to_csv(O/'FOLD_MACRO.csv',index=False)
  dump('STATUS.json',dict(status='RUNNING' if fold<4 else 'COMPLETE',completed_folds=fold+1,checks=checks,seconds=time.time()-begin,macro=macro.to_dict('records')))
 assert sha(O/'PROTOCOL.json')==protocol_sha
 # Source bytes are checked against the bundled data manifest by the CLI.
 dump('ROLES.json',roles);dump('SOURCE_MANIFEST.json',{'protocol_sha256':protocol_sha,'code_sha256':sha(__file__),'raw_source_recorded_hashes':rawhashes,'versions':{'python':sys.version,'numpy':np.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__},'checks':checks,'seconds':time.time()-begin})
 print('NONLINEAR COMPLETE',json.dumps(checks),flush=True)


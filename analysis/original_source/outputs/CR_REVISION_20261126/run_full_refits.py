"""Fresh complete fits on declared disjoint-unit random subdivisions."""
from paper_common import *
import time
from threadpoolctl import threadpool_limits
import reliability_data as data_source,reliability_core as uq,replay_core as replay

def load_action(family):
 if family=='RAMAN':
  ids,Y,scans,grid,hashes=replay.load_raman();return [(ids,Y,scans,grid,hashes,list(replay.TASKS))]
 if family=='LIBS':
  from load_libs_expansion import load_libs
  ids,Y,scans,grid,hashes=load_libs();return [(ids,Y,scans,grid,hashes,list(replay.TASKS))]
 from run_sugarcane_expansion import load,FILES
 ids,Y,tasks,data,hashes=load();parts=[]
 for b in FILES:
  w=data['R1'][0];lo=max(data[n][0].min() for n in ['R1','R2','R3',b]);hi=min(data[n][0].max() for n in ['R1','R2','R3',b]);grid=w[(w>=lo)&(w<=hi)]
  def interp(name):
   x,Z=data[name];assert grid.min()>=x.min() and grid.max()<=x.max();return np.vstack([np.interp(grid,x,row) for row in Z])
  A=np.stack([interp('R1'),interp('R2'),interp('R3')],1);B=interp(b);scans={'MicroNIR1700':[v for v in A],b:[v[None] for v in B]};parts.append((ids,Y,scans,grid,hashes,tasks))
 return parts

def state(mode,family,status,records,begin,extra=None):
 save(f'{mode}_{family}_STATE.json',dict(status=status,mode=mode,family=family,completed=len(records),seconds=time.time()-begin,protocol_sha256=sha(OUT/'STRENGTHENING_PROTOCOL.json'),code_sha256=sha(__file__),records=records,**(extra or {})))

def reliability(family,nrep):
 begin=time.time();data=data_source.load(family);units=np.unique(data['groups']);rows=[];riskrows=[];records=[];directory=OUT/'refits'/family;directory.mkdir(parents=True,exist_ok=True)
 with threadpool_limits(limits=1):
  for r in range(nrep):
   rng=np.random.default_rng(cfg()['S3_pipeline_uncertainty']['seed_start']+r);order=rng.permutation(units);ntest=int(round(.2*len(units)));testunits=order[:ntest];remaining=order[ntest:];ncal=int(round(len(remaining)/2));calunits=remaining[:ncal];fitunits=remaining[ncal:];groups=data['groups'];fit=np.flatnonzero(np.isin(groups,fitunits));cal=np.flatnonzero(np.isin(groups,calunits));test=np.flatnonzero(np.isin(groups,testunits));assert not set(groups[fit])&set(groups[cal]) and not set(groups[fit])&set(groups[test]) and not set(groups[cal])&set(groups[test]);calrep=uq.representative_indices(groups,calunits,rng);testrep=uq.representative_indices(groups,testunits,rng);ci,cj=uq.pairs(calrep,True);ti,tj=uq.pairs(testrep);assignment={u:i%3 for i,u in enumerate(fitunits)};inner=[]
   for k in range(3):
    tr=fit[np.asarray([assignment[groups[i]] for i in fit])!=k];va=fit[np.asarray([assignment[groups[i]] for i in fit])==k];_,X=uq.feature_cache(data,tr);inner.append((tr,va,X))
   record=dict(repetition=r,seed=cfg()['S3_pipeline_uncertainty']['seed_start']+r,fit_units=fitunits.tolist(),cal_units=calunits.tolist(),test_units=testunits.tolist(),fits=[])
   for t,task in enumerate(data['tasks']):
    preds,info,y=uq.fit_potential_family(data,data['Y'][:,t],fit,inner);record['fits'].append(dict(task=task,**info));dy=y[ti]-y[tj];cdy=y[ci]-y[cj]
    for model,pred in preds.items():
     gs=uq.group_max(np.maximum(abs(pred['lower']-y),abs(pred['upper']-y)),groups,calunits);geo=uq.pair_scores(pred,y,ci,cj);queries=uq.query_predictions(pred,ti,tj,len(data['names']));calqueries=uq.query_predictions(pred,ci,cj,len(data['names']));meta=dict(family=family,repetition=r,task=task,model=model,n_fit_units=len(fitunits),n_cal_units=ncal,n_test_units=len(testunits))
     if r in [0,29,59]:np.savez_compressed(directory/f'r{r}_t{t}_m{uq.BUDGETS.index(model)}.npz',ids=data['ids'],groups=groups,fit=fit,cal=cal,test=test,cal_representatives=calrep,test_representatives=testrep,y_standardized=y,**pred,group_scores=gs,geometry_scores=geo)
     for alpha in [.05,.1,.2]:
      qh=np.asarray([uq.split_quantile(s,alpha) for s in gs]);qj=uq.split_quantile(gs.max(0),alpha);qg=uq.split_quantile(geo,alpha)
      for name,(dp,ki,kj) in queries.items():
       for method,rad in dict(source_only_transfer=2*qh[0],per_selected_head=qh[ki]+qh[kj],joint_family=2*qj,disjoint_pair_geometry=qg).items():rows.append(dict(**meta,query=name,calibrator=method,alpha=alpha,**uq.certificate_metrics(dp,dy,rad)))
     for name,(dp,ki,kj) in queries.items():
      for risk in [.1,.2]:
       margin,rr=uq.calibrate_selective(calqueries[name][0],cdy,risk);riskrows.append(dict(**meta,query=name,target_risk=risk,margin=margin,passing=any(x['passes'] for x in rr),**uq.certificate_metrics(dp,dy,margin)))
   records.append(record)
   if (r+1)%5==0 or r==nrep-1:
    csv(OUT/f'UQ_{family}.csv',rows);csv(OUT/f'RISK_{family}.csv',riskrows);state('UQ',family,'RUNNING',records,begin);print('REFIT UQ',family,r+1,'seconds',round(time.time()-begin,1),flush=True)
 for rel,h in data['source_hashes'].items():assert sha(ROOT/rel)==h
 state('UQ',family,'COMPLETE',records,begin,dict(source_hashes=data['source_hashes'],source_hashes_unchanged=True,rows=len(rows),risk_rows=len(riskrows),independence='Material/cultivar-disjoint fitting/calibration/testing; repeated subdivisions of same cohort'))

def action(family,nrep):
 begin=time.time();parts=load_action(family);ids,Y=parts[0][:2];n=len(ids);rows=[];records=[];directory=OUT/'refits'/('ACT_'+family);directory.mkdir(parents=True,exist_ok=True);prepared=[]
 for ids,Y,scans,grid,hashes,tasks in parts:
  replay.NAMES=list(scans);replay.REPEATED=[a for a,v in scans.items() if min(map(len,v))>=2];replay.TASKS=tasks;first,second=replay.make_plans(scans);means={k:np.vstack([v.mean(0,dtype=np.float64) for v in blocks]) for k,blocks in scans.items()};prepared.append((scans,first,second,means,tasks,hashes))
 with threadpool_limits(limits=1):
  for r in range(nrep):
   rng=np.random.default_rng(cfg()['S3_pipeline_uncertainty']['seed_start']+r);order=rng.permutation(n);ntest=int(round(.2*n));test=order[:ntest];train=order[ntest:];assert not set(train)&set(test);record=dict(repetition=r,train_ids=ids[train].tolist(),test_ids=ids[test].tolist(),fits=[]);archive={}
   for part,(scans,first,second,means,tasks,hashes) in enumerate(prepared):
    replay.NAMES=list(scans);replay.REPEATED=[a for a,v in scans.items() if min(map(len,v))>=2];replay.TASKS=tasks;outer=replay.prepare_features(means,scans,first,second,train,32);inner=[replay.prepare_features(means,scans,first,second,train[np.arange(len(train))%3!=k],4) for k in range(3)];directions=[(a,b) for a in replay.REPEATED for b in replay.NAMES if a!=b]
    for t,task in enumerate(tasks):
     models,oof,oof2,info=replay.fit_models(outer,inner,Y[:,t],train);y=(Y[:,t]-info['mean'])/info['sd'];record['fits'].append(dict(part=part,task=task,**info));i,j=np.triu_indices(len(test),1);dy=y[test[i]]-y[test[j]];keep=abs(dy)>.5;eligible=int(keep.sum())
     for budget in replay.CFG['models']:
      for a,b in directions:
       key=replay.canonical_pair(a,b);_,fused,_=replay.features(outer,key);P=dict(repeat=replay.model_predict(models[budget][a],outer['two'][a],test),switch=replay.model_predict(models[budget][key],fused,test));cvR=(oof2[budget][a][:,train]-info['mean'])/info['sd'];cvS=(oof[budget][key][:,train]-info['mean'])/info['sd'];cmR=replay.metrics(cvR,y[train]);cmS=replay.metrics(cvS,y[train]);sE='switch' if np.nanmean(cmS['E2'])>np.nanmean(cmR['E2']) else 'repeat';sR='switch' if cmS['rmse'].mean()<cmR['rmse'].mean() else 'repeat';dec=dict(always_repeat='repeat',always_switch='switch',cv_E2=sE,cv_RMSE=sR)
       met={}
       for act,p in P.items():
        mm=replay.metrics(p,y[test]);met[act]=dict(E2=float(np.nanmean(mm['E2'])) if eligible else float('nan'),correct_pair_sum=float((((p[:,i[keep]]-p[:,j[keep]])*dy[keep])>0).mean(0).sum()) if eligible else 0.,eligible_pairs=eligible,rmse=float(mm['rmse'].mean()),ccc=float(mm['ccc'].mean()))
        if r in [0,29,59]:archive[f'{task}__{budget}__{a}__{b}__{act}']=p
       for policy,act in dec.items():rows.append(dict(family=family,repetition=r,task=task,model=budget,A=a,B=b,policy=policy,action=act,**met[act],n_test=len(test),test_label_mean=float(Y[train,t].mean()),test_label_sd=float(Y[train,t].std()+1e-9)))
   if r in [0,29,59]:np.savez_compressed(directory/f'r{r}.npz',ids=ids,test=test,train=train,Y_raw=Y,**archive)
   records.append(record)
   if (r+1)%5==0 or r==nrep-1:csv(OUT/f'ACT_{family}.csv',rows);state('ACT',family,'RUNNING',records,begin);print('REFIT ACT',family,r+1,'seconds',round(time.time()-begin,1),flush=True)
 for rel,h in parts[0][4].items():assert sha(ROOT/rel)==h
 state('ACT',family,'COMPLETE',records,begin,dict(source_hashes=parts[0][4],source_hashes_unchanged=True,rows=len(rows),independence='All scans of each material stay in one role; repeated subdivisions of the same public cohorts'))

if __name__=='__main__':
 mode,family=sys.argv[1:3];nrep=int(sys.argv[3]) if len(sys.argv)>3 else cfg()['S3_pipeline_uncertainty']['full_refit_repetitions'];(reliability if mode=='reliability' else action)(family,nrep)

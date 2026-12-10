"""All42 directed contexts x3 targets x2 model budgets x5 material folds."""
from pathlib import Path
import sys,json,time,numpy as np
from threadpoolctl import threadpool_limits
import replay_core as core
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def run_system(family,ids,Y,scans,grid,hashes,fold_seed=20261029,outputdir=None):
 outputdir=Path(outputdir) if outputdir is not None else (OUT if fold_seed==20261029 else OUT/'sensitivity'/f'action_{fold_seed}');outputdir.mkdir(parents=True,exist_ok=True)
 start=time.time();checks=core.self_checks();n=len(ids)
 folds=np.arange(n)%5;np.random.default_rng(fold_seed).shuffle(folds)
 first,second=core.make_plans(scans,core.CFG['scan_plans'],core.CFG['seed']);means={k:np.vstack([b.mean(0,dtype=np.float64) for b in v]) for k,v in scans.items()}
 directions=[(a,b) for a in core.REPEATED for b in core.NAMES if b!=a];rows=[];policy=[];choices=[]
 output={};nplan=core.CFG['scan_plans']
 for task in core.TASKS:
  for budget in core.CFG['models']:
   for a,b in directions:
    for act in ['baseline','repeat','switch']:output[f'{task}__{budget}__{a}__{b}__{act}']=np.full((nplan,n),np.nan)
 notes=dict(protocol_sha256=core.sha(OUT/'EXPANSION_PROTOCOL.json'),fold_seed=fold_seed,family=family,tasks=core.TASKS,instruments=core.NAMES,repeat_capable=core.REPEATED,source_hashes=hashes,source_code_hashes={f:core.sha(OUT/f) for f in ['replay_core.py','run_raman_expansion.py']},checks=checks,n_materials=n,ids=ids.tolist(),folds=folds.tolist(),counts_by_instrument={k:list(map(len,v)) for k,v in scans.items()},selected=[])
 with threadpool_limits(limits=1):
  for f in range(5):
   fstart=time.time();tr=np.flatnonzero(folds!=f);te=np.flatnonzero(folds==f)
   outer=core.prepare_features(means,scans,first,second,tr,nplan)
   inner=[core.prepare_features(means,scans,first,second,tr[np.arange(len(tr))%3!=i],4) for i in range(3)]
   for ti,task in enumerate(core.TASKS):
    y=Y[:,ti];models,oof,oof2,info=core.fit_models(outer,inner,y,tr);yz=(y-info['mean'])/info['sd'];notes['selected'].append(dict(fold=f,task=task,**info))
    for budget in core.CFG['models']:
     for a,b in directions:
      key=core.canonical_pair(a,b);mean,combined,_=core.features(outer,key)
      P=dict(baseline=core.model_predict(models[budget][a],outer['one'][a],te),repeat=core.model_predict(models[budget][a],outer['two'][a],te),switch=core.model_predict(models[budget][key],combined,te))
      cvbase=(oof[budget][a][:,tr]-info['mean'])/info['sd'];cvrepeat=(oof2[budget][a][:,tr]-info['mean'])/info['sd'];cvswitch=(oof[budget][key][:,tr]-info['mean'])/info['sd']
      assert all(np.isfinite(q).all() for q in [*P.values(),cvbase,cvrepeat,cvswitch])
      cm={act:core.metrics(pred,yz[tr]) for act,pred in [('baseline',cvbase),('repeat',cvrepeat),('switch',cvswitch)]}
      # Training-only measurement noise in property units standardized by
      # outer-training labels; B's test measurements do not enter diagnostics.
      head_a=models[budget][a];noise=np.asarray([np.std(head_a.predict(outer['noise'][a][i]),ddof=1) for i in tr])
      train_one=core.model_predict(head_a,outer['one'][a],tr)
      train_dual=core.model_predict(models[budget][key],combined,tr)
      gaussian_repeat=gaussian_switch=float('nan')
      if b in core.REPEATED:
       head_b=models[budget][b];noise_b=np.asarray([np.var(head_b.predict(outer['noise'][b][i]),ddof=1) for i in tr])
       cv_b=(oof[budget][b][:,tr]-info['mean'])/info['sd']
       residual=np.stack([cvbase.mean(0)-yz[tr],cv_b.mean(0)-yz[tr]])
       cov=np.cov(residual)+np.eye(2)*1e-6;tau_a=float(np.mean(noise**2));tau_b=float(noise_b.mean())
       cov_repeat=np.array([[cov[0,0]+tau_a,cov[0,0]],[cov[0,0],cov[0,0]+tau_a]])+np.eye(2)*1e-6
       cov_switch=cov+np.diag([tau_a,tau_b])
       ones=np.ones(2);gaussian_repeat=float(1/(1+ones@np.linalg.solve(cov_repeat,ones)));gaussian_switch=float(1/(1+ones@np.linalg.solve(cov_switch,ones)))
      policy.append(dict(task=task,model_budget=budget,A=a,B=b,fold=f,n_train=len(tr),n_test=len(te),cv_baseline_rmse=float(cm['baseline']['rmse'].mean()),cv_repeat_rmse=float(cm['repeat']['rmse'].mean()),cv_switch_rmse=float(cm['switch']['rmse'].mean()),cv_baseline_E2=float(np.nanmean(cm['baseline']['E2'])),cv_repeat_E2=float(np.nanmean(cm['repeat']['E2'])),cv_switch_E2=float(np.nanmean(cm['switch']['E2'])),cv_repeat_ccc=float(cm['repeat']['ccc'].mean()),cv_switch_ccc=float(cm['switch']['ccc'].mean()),repeat_noise_sd=float(noise.mean()),repeat_noise_p90=float(np.quantile(noise,.9)),training_prediction_shift_sd=float(np.std(train_dual-train_one)),training_signal_sd=float(np.std(train_one)),n_features_single=len(head_a.coef_),n_features_dual=len(models[budget][key].coef_),gaussian_repeat_variance=gaussian_repeat,gaussian_switch_variance=gaussian_switch))
      for act,pred in P.items():
       output[f'{task}__{budget}__{a}__{b}__{act}'][:,te]=pred
       m=core.metrics(pred,yz[te]);rows.append(dict(task=task,model_budget=budget,A=a,B=b,fold=f,action=act,n_test=len(te),**{k:float(np.nanmean(v)) for k,v in m.items()}))
    print(family,'expanded fold',f,task,'elapsed',round(time.time()-fstart,1),flush=True)
   core.save_csv(outputdir/f'{family}_ACTION_FOLD_METRICS.csv',rows);core.save_csv(outputdir/f'{family}_TRAINING_POLICY_FEATURES.csv',policy)
   (outputdir/f'{family}_EXPANSION_FIT_RECORD.json').write_text(json.dumps(notes,indent=2)+'\n')
 for rel,h in hashes.items():assert core.sha(ROOT/rel)==h
 assert all(np.isfinite(v).all() for v in output.values())
 np.savez_compressed(outputdir/f'{family}_ALL_ACTION_OOF.npz',ids=ids,Y_raw=Y,folds=folds,grid=grid,**output)
 np.savez_compressed(outputdir/f'{family}_SCAN_INDEX_PLANS.npz',ids=ids,**{n+'__initial':v for n,v in first.items()},**{n+'__additional':v for n,v in second.items()})
 notes.update(status='COMPLETE',seconds=time.time()-start,directed_contexts=len(directions),task_model_contexts=len(directions)*len(core.TASKS)*len(core.CFG['models']),fold_action_rows=len(rows),source_hashes_unchanged=True,OOF_sha256=core.sha(outputdir/f'{family}_ALL_ACTION_OOF.npz'))
 (outputdir/f'{family}_EXPANSION_FIT_RECORD.json').write_text(json.dumps(notes,indent=2)+'\n')
 print('COMPLETE',family,'expansion',len(rows),'rows;',round(time.time()-start,1),'seconds',flush=True)
if __name__=='__main__':run_system('RAMAN',*core.load_raman(),fold_seed=int(sys.argv[1]) if len(sys.argv)>1 else 20261029)

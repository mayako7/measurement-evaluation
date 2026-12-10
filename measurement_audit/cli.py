"""Command-line entry points use explicit data and output directories only."""
from pathlib import Path
import argparse,json,hashlib,time,sys,importlib.metadata,shutil
import numpy as np,pandas as pd
from . import io,core
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def output(path):p=Path(path).resolve();p.mkdir(parents=True,exist_ok=True);return p
def verify(data):
 root=data.parent.resolve();manifest=json.loads((root/'DATA_MANIFEST.json').read_text())
 checked=[];missing=[]
 for optional,key in [(False,'files'),(True,'optional_files')]:
  for f in manifest.get(key,[]):
   p=(root/f['path']).resolve()
   if not p.is_relative_to(root):raise ValueError('Manifest path outside repository: '+f['path'])
   if optional and not p.exists():missing.append(f['path']);continue
   if not p.is_file() or p.stat().st_size!=f['bytes'] or sha(p)!=f['sha256']:raise ValueError('Data integrity failure: '+f['path'])
   checked.append(f['path'])
 return {'status':'PASS','files':len(checked),'optional_missing':missing,'archive_scope':'full_LIBS_and_processed_replay' if (data/'libs_scan_cache.npz').exists() else 'demo_and_processed_replay'}

def configure(module,data,out,protocol):
 module.DATA=data;module.O=out;io.configure(data);shutil.copy2(data/'protocols'/protocol,out/'PROTOCOL.json');(out/'PROTOCOL.sha256').write_text(sha(out/'PROTOCOL.json')+'  PROTOCOL.json\n')
def environment(out):
 import numpy,pandas,scipy,sklearn,joblib,threadpoolctl
 modules=[numpy,pandas,scipy,sklearn,joblib,threadpoolctl]
 record={'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,'versions':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl']},'module_paths':{m.__name__:m.__file__ for m in modules},'sys_path':sys.path}
 assert sys.prefix!=sys.base_prefix,'Validation commands must use an isolated virtual environment.'
 assert all(Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()) for m in modules),'Scientific dependency outside virtual environment.'
 (out/'ENVIRONMENT.json').write_text(json.dumps(record,indent=2));return record
def replay(data,out):
 A=data/'artifacts';ref=pd.read_csv(A/'refit_action.csv.gz');q=ref[ref.family=='LIBS'].pivot(index='repetition',columns='model',values='value');D=pd.read_csv(A/'mechanism_cells.csv.gz');K=['fold','A','B','task'];r=[]
 for rep in ['original','pc_unit_variance']:
  d=D[(D.representation==rep)&(D.setting=='CV_MSE')];R=d[d.action=='repeat'].set_index(K);F=d[d.action=='real_AB'].set_index(K).reindex(R.index)
  r.append(dict(representation=rep,E2_gain_pp=float(100*(F.E2-R.E2).mean()),RMSE_reduction_SD=float((R.rmse-F.rmse).mean()),CCC_gain=float((F.ccc-R.ccc).mean())))
 U=pd.read_csv(A/'refit_reliability.csv.gz');u=U[(U.family=='RAMAN')&(U.model=='ridge_cv6')&(U['query']=='adaptive_extreme')&(U.calibrator=='joint_family')&(U.alpha==.1)]
 X=pd.read_csv(A/'mango_actions.csv.gz');m=X[(X.cohort=='instrument_high')&(X.test_year==2017)&(X.setting=='CV_WIDE')].groupby('representation').advantage_pp.mean().to_dict()
 F=pd.read_csv(A/'ordering_baselines.csv.gz');keys=['family','fold','calibration_fraction','task','model','query'];F=F[(F.model=='ridge_cv6')&(F['query']=='target_mean')&(F.alpha==.1)&(F.calibration_fraction==.5)];F=F[F.batch_size==F.groupby(keys).batch_size.transform('max')];fdr=F[F.method=='LeeRen_UeBH_consistent'].groupby('family')[['certified_fraction','FDP']].mean().to_dict('index')
 all_actions={}
 for family,g in ref.groupby('family'):
  v=g.pivot(index='repetition',columns='model',values='value');all_actions[family]={'n':len(v),'reversals':int((v.ridge10*v.ridge_cv6<0).sum()),'medians':v.median().to_dict()}
 physical=pd.read_csv(A/'physical_decisions.csv.gz',usecols=['task','model','query','method','calibration_fraction','delta_raw','reference_error_bound','certified_fraction']);physical=physical[(physical.model=='ridge_cv6')&(physical.calibration_fraction==.5)&(physical['query']=='condition_swap')]
 phys=[]
 for task,delta in [('protein',.14),('LMA',.5),('WQ',5.)]:
  z=physical[(physical.task==task)&(physical.delta_raw==delta)&(physical.reference_error_bound==0)&physical.method.isin(['joint_family','disjoint_pair_geometry'])]
  for method,g in z.groupby('method'):phys.append({'task':task,'difference_threshold':delta,'method':method,'mean_certified_fraction':float(g.certified_fraction.mean())})
 result={'status':'PASS','mode':'Archived numerical-source replay, not raw refitting of six systems.','acquisition_refits':all_actions,'LIBS_60_refits':{'n':len(q),'reversals':int((q.ridge10*q.ridge_cv6<0).sum()),'medians':q.median().to_dict()},'five_fold_continuous_metrics':r,'Raman_refits':{'n':len(u),'empty':int((u.n_certified==0).sum()),'nonempty_median_error':float(u.pooled_accepted_error.median())},'mango_primary_chronological_contrasts':m,'ordering_U_eBH':fdr,'physical_unit_decisions':phys}
 assert len(q)==60 and result['LIBS_60_refits']['reversals']==60 and len(u)==60 and result['Raman_refits']['empty']==36
 np.testing.assert_allclose([r[0]['RMSE_reduction_SD'],r[1]['RMSE_reduction_SD']],[.02763860101933263,-.027237358197324278],atol=1e-12)
 (out/'REPLAY_RESULTS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
def demo(data,out):
 from sklearn.linear_model import Ridge
 from sklearn.ensemble import RandomForestRegressor
 from threadpoolctl import threadpool_limits
 from . import nonlinear,linkage,inference
 begin=time.time();cfg=json.loads((data/'config.json').read_text());z=np.load(data/'demo_records.npz');names=[cfg['conditions'][0],cfg['conditions'][-1]];core.NAMES=names;core.REPEATED=names;core.TASKS=cfg['tasks'];Y=z['labels'];ids=z['ids'];scans={n:[z[f'{ni}_{i}'] for i in range(len(ids))] for ni,n in enumerate(names)};means={n:z[f'means_{ni}'] for ni,n in enumerate(names)};first,second=core.make_plans(scans,32,20261208);roles=np.load(data/'linkage_roles.npz');tr=roles['fit_0'];cal=roles['cal_0'];te=roles['test_0'];within=np.arange(len(tr))%3
 checks={'max_sklearn_raw_prediction_error':0.}
 with threadpool_limits(limits=1):
  c=core.prepare_features(means,scans,first,second,tr,32);inner=[core.prepare_features(means,scans,first,second,tr[within!=k],4) for k in range(3)];keys=[*names,tuple(names)];P,OOF,_=linkage.fit_rep(c,inner,Y,tr,keys,checks);sd=Y[tr].std(0)+1e-9
  X,one,two=core.features(c,names[0]);model=Ridge(alpha=10,solver='svd').fit(X[tr],Y[tr]);repeat=model.predict(two.reshape(-1,X.shape[1])).reshape(32,len(Y),3);dup=Ridge(alpha=20,solver='svd').fit(np.hstack([X[tr],X[tr]]),Y[tr]);Q=np.concatenate([one,2*two-one],-1);matched=dup.predict(Q.reshape(-1,Q.shape[-1])).reshape(32,len(Y),3);identity_error=float(abs(repeat-matched).max());assert identity_error<1e-8
  sc=nonlinear.whiten(c,tr);XS,_,QS=core.features(sc,names[0]);r0=RandomForestRegressor(n_estimators=128,max_features=1.,min_samples_leaf=2,random_state=20261208,n_jobs=1).fit(X[tr],Y[tr,0]);r1=RandomForestRegressor(n_estimators=128,max_features=1.,min_samples_leaf=2,random_state=20261208,n_jobs=1).fit(XS[tr],Y[tr,0]);rferr=float(abs(r0.predict(two[:,te].reshape(-1,X.shape[1]))-r1.predict(QS[:,te].reshape(-1,XS.shape[1]))).max());assert rferr<1e-12
  rbfcheck={'max_sklearn_RBF_prediction_error':0.};original_rbf,_=nonlinear.rbf_predict(X,Y,tr,two[:,te],rbfcheck);scaled_rbf,_=nonlinear.rbf_predict(XS,Y,tr,QS[:,te]);scale=X[tr].std(0);scale=np.where(scale>1e-10,scale,1.);restored_rbf,_=nonlinear.rbf_predict(XS*scale,Y,tr,QS[:,te]*scale);rbf_restore_error=float(abs(restored_rbf-original_rbf).max());assert rbf_restore_error<1e-7
  rows=[]
  for t,task in enumerate(cfg['tasks']):
   actions=[]
   for bi in range(2):actions.append(2 if linkage.acc(OOF[bi,t,2],Y[tr,t],sd[t])>linkage.acc(OOF[bi,t,0],Y[tr,t],sd[t]) else 0)
   for plan in range(32):
    pp=[];dd=[];ss=[]
    for bi,h in enumerate(actions):
     pred=P[bi,t,h,plan];e=inference.evalues(pred[cal],Y[cal,t],pred[te],.1);i,j=e['i'],e['j'];gap=pred[te[i]]-pred[te[j]];prob,det,_=inference.exact_u(e['adjusted'],gap*(Y[te[i],t]-Y[te[j],t])<=0);pp.append(prob);dd.append(det);ss.append(np.sign(gap))
    flip=ss[0]*ss[1]==-1;rows.append(dict(target=task,plan=plan,old_action=actions[0],new_action=actions[1],added=int((~dd[0]&dd[1]).sum()),removed=int((dd[0]&~dd[1]).sum()),accepted_flip=int((dd[0]&dd[1]&flip).sum()),U_added=float(np.maximum(pp[1]-pp[0],0).sum()),U_removed=float(np.maximum(pp[0]-pp[1],0).sum()),U_flip=float((np.minimum(pp[0],pp[1])*flip).sum())))
 pd.DataFrame(rows).to_csv(out/'DEMO_MATCHED_COMPARISONS.csv',index=False)
 result={'status':'PASS','seconds':time.time()-begin,'data':'Actual released LIBS records: first three integrations per material in the first/last declared conditions; fitting support uses means of all released integrations. Demo plans are fixed independently of labels.','scope':'Minimal workflow demonstration, not a replacement for the complete archived scan-plan experiment.','fit_cal_test':[len(tr),len(cal),len(te)],'targets':cfg['tasks'],'conditions':names,'penalty_matched_duplication_max_error':identity_error,'RF_scale_invariance_max_error':rferr,'sklearn_Ridge_max_error':checks['max_sklearn_raw_prediction_error'],'RBF_compensated_metric_max_error':rbf_restore_error,'RBF_independent_sklearn_max_error':rbfcheck['max_sklearn_RBF_prediction_error'],'RBF_fixed_grid_point_scaling_change_max':float(abs(original_rbf[1,3]-scaled_rbf[1,3]).max()),'comparison_batches':len(rows),'independent_ordering_algorithm_checks':inference.validate()};(out/'DEMO_RESULTS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','replay','demo','fit-nonlinear','fit-linkage','infer','aggregate']);p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('results'));p.add_argument('--fold',type=int,choices=range(5));a=p.parse_args();data=a.data_dir.resolve();out=output(a.out);assert not out.is_relative_to(data),'Output must be outside immutable input data.';io.configure(data);environment(out)
 if a.command in ['fit-nonlinear','fit-linkage'] and not (data/'libs_scan_cache.npz').is_file():p.error('Full fitting requires the complete data archive with libs_scan_cache.npz; the demo archive supports demo and processed-result replay.')
 if a.command=='verify':print(json.dumps(verify(data),indent=2))
 elif a.command=='replay':replay(data,out)
 elif a.command=='demo':demo(data,out)
 elif a.command=='fit-nonlinear':
  from . import nonlinear
  configure(nonlinear,data,out,'nonlinear.json');nonlinear.main()
 elif a.command=='fit-linkage':
  from . import linkage
  configure(linkage,data,out,'linkage.json');linkage.main()
 elif a.command=='infer':
  assert a.fold is not None,'--fold is required'
  from . import inference
  inference.O=out;inference.run(a.fold)
 else:
  from . import aggregate
  aggregate.O=out;aggregate.main()
if __name__=='__main__':main()

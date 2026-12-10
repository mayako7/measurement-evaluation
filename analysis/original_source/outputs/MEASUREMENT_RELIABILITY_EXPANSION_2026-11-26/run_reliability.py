from pathlib import Path
import sys,json,time,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import reliability_data as source,reliability_core as core,replay_core as replay
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def run(family,seed=20261126):
 output=OUT if seed==20261126 else OUT/'sensitivity'/f'reliability_{seed}';output.mkdir(parents=True,exist_ok=True)
 begin=time.time();cfg=json.loads((OUT/'RELIABILITY_PROTOCOL.json').read_text());data=source.load(family);units=np.unique(data['groups']);rng=np.random.default_rng(seed);order=rng.permutation(units);foldmap={u:i%5 for i,u in enumerate(order)};folds=np.asarray([foldmap[g] for g in data['groups']]);rows=[];riskrows=[];fits=[];points=[]
 notes=dict(status='RUNNING',seed=seed,protocol_sha256=replay.sha(OUT/'RELIABILITY_PROTOCOL.json'),family=family,n_materials=len(data['ids']),n_units=len(units),tasks=data['tasks'],conditions=data['names'],source_hashes=data['source_hashes'],checks=core.self_checks(),splits=[])
 directory=output/'reliability_predictions'/family;directory.mkdir(parents=True,exist_ok=True)
 with threadpool_limits(limits=1):
  for fold in range(5):
   testunits=np.asarray([u for u in order if foldmap[u]==fold]);trainunits=np.asarray([u for u in order if foldmap[u]!=fold]);local_rng=np.random.default_rng(seed+fold);calorder=local_rng.permutation(trainunits)
   for fraction in cfg['calibration_fractions']:
    ncal=int(round(len(trainunits)*fraction));calunits=calorder[:ncal];fitunits=calorder[ncal:];fit=np.flatnonzero(np.isin(data['groups'],fitunits));cal=np.flatnonzero(np.isin(data['groups'],calunits));test=np.flatnonzero(folds==fold)
    assert not set(fit)&set(cal) and not set(fit)&set(test) and not set(cal)&set(test)
    rep_rng=np.random.default_rng(90261+fold+seed-20261126);calreps=core.representative_indices(data['groups'],rep_rng.permutation(calunits),rep_rng);testreps=core.representative_indices(data['groups'],testunits,rep_rng);ci,cj=core.pairs(calreps,True);ti,tj=core.pairs(testreps)
    innerassign={g:i%3 for i,g in enumerate(fitunits)};inner=[]
    for infold in range(3):
     a=fit[np.asarray([innerassign[data['groups'][i]] for i in fit])!=infold];v=fit[np.asarray([innerassign[data['groups'][i]] for i in fit])==infold];_,xx=core.feature_cache(data,a);inner.append((a,v,xx))
    notes['splits'].append(dict(fold=fold,calibration_fraction=fraction,n_fit_materials=len(fit),n_cal_materials=len(cal),n_test_materials=len(test),n_fit_units=len(fitunits),n_cal_units=ncal,n_test_units=len(testunits),n_disjoint_cal_pairs=len(ci),fit_ids=data['ids'][fit].tolist(),cal_ids=data['ids'][cal].tolist(),test_ids=data['ids'][test].tolist()))
    for t,task in enumerate(data['tasks']):
     predictions,info,yz=core.fit_potential_family(data,data['Y'][:,t],fit,inner);dy=yz[ti]-yz[tj];cdy=yz[ci]-yz[cj]
     fits.append(dict(fold=fold,calibration_fraction=fraction,task=task,**info))
     for budget,pred in predictions.items():
      group_scores=core.group_max(np.maximum(np.abs(pred['lower']-yz),np.abs(pred['upper']-yz)),data['groups'],calunits)
      all_scores=group_scores.max(0);geometry=core.pair_scores(pred,yz,ci,cj);calquery=core.query_predictions(pred,ci,cj,len(data['names']));query=core.query_predictions(pred,ti,tj,len(data['names']))
      meta=dict(family=family,fold=fold,calibration_fraction=fraction,task=task,model=budget,n_cal_units=ncal,n_disjoint_cal_pairs=len(ci),n_test_units=len(testunits))
      filename=f'f{fold}_c{fraction}_{task}_{budget}.npz' if seed==20261126 else f'f{fold}_c{int(100*fraction)}_t{t}_m{core.BUDGETS.index(budget)}.npz'
      np.savez_compressed(directory/filename,ids=data['ids'],groups=data['groups'],fit=fit,cal=cal,test=test,cal_representatives=calreps,test_representatives=testreps,y_standardized=yz,**pred,group_scores=group_scores,geometry_scores=geometry)
      for alpha in cfg['alpha']:
       qheads=np.asarray([core.split_quantile(s,alpha) for s in group_scores]);qjoint=core.split_quantile(all_scores,alpha);qpair=core.split_quantile(geometry,alpha)
       for name,(dp,ki,kj) in query.items():
        radii=dict(source_only_transfer=2*qheads[0],per_selected_head=qheads[ki]+qheads[kj],joint_family=2*qjoint,disjoint_pair_geometry=qpair)
        for method,radius in radii.items():
         for delta in cfg['decision_thresholds']:rows.append(dict(**meta,query=name,calibrator=method,alpha=alpha,delta=delta,radius_mean=float(np.mean(radius)),**core.certificate_metrics(dp,dy,radius,delta)))
      for name,(dp,ki,kj) in query.items():
       cdp=calquery[name][0]
       for risk in cfg['selective_risk_control']['risks']:
        margin,rr=core.calibrate_selective(cdp,cdy,risk,cfg['selective_risk_control']['confidence_delta'])
        riskrows.append(dict(**meta,query=name,target_risk=risk,chosen_margin=margin,**core.certificate_metrics(dp,dy,margin),calibration_max_accepted=max(r['n_accepted'] for r in rr),calibration_any_pass=any(r['passes'] for r in rr),minimum_calibration_risk_upper=min(r['risk_upper'] for r in rr)))
     print('RELIABILITY',family,'fold',fold,'cal',fraction,task,'elapsed',round(time.time()-begin,1),flush=True)
    pd.DataFrame(rows).to_csv(output/f'{family}_RELIABILITY_FOLDS.csv',index=False);pd.DataFrame(riskrows).to_csv(output/f'{family}_SELECTIVE_RISK_FOLDS.csv',index=False);(output/f'{family}_RELIABILITY_FIT_RECORD.json').write_text(json.dumps(dict(notes,fits=fits),indent=2)+'\n')
 for rel,h in data['source_hashes'].items():assert replay.sha(ROOT/rel)==h,rel
 notes.update(status='COMPLETE',seconds=time.time()-begin,rows=len(rows),selective_rows=len(riskrows),source_hashes_unchanged=True)
 (output/f'{family}_RELIABILITY_FIT_RECORD.json').write_text(json.dumps(dict(notes,fits=fits),indent=2)+'\n');print('COMPLETE reliability',family,len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 20261126)

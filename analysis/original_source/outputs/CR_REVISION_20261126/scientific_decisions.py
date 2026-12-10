from paper_common import *
from functools import lru_cache
import time
from scipy.stats import beta
import reliability_core as uq
@lru_cache(None)
def upper(e,n):return 1. if n==0 or e==n else float(beta.ppf(1-.05/7,e+1,n-e))
def details(dp,dy,rad,delta,u):
 take=abs(dp)>rad+delta+2*u;signed=np.sign(dp)*dy;n=int(take.sum());observed=take&(signed<=delta);possible=take&(signed<=delta+2*u);certain=take&(signed+2*u<=delta)
 return dict(n_pairs=len(dp),n_certified=n,certified_fraction=n/len(dp),n_reference_wrong=int(observed.sum()),n_possible_physical_wrong=int(possible.sum()),n_certain_physical_wrong=int(certain.sum()),reference_error_if_certified=float(observed.sum()/n) if n else np.nan,possible_physical_error_if_certified=float(possible.sum()/n) if n else np.nan,certain_physical_error_if_certified=float(certain.sum()/n) if n else np.nan)
def main():
 begin=time.time();protocol=cfg()['S2_scientific_decisions'];rows=[];pairrows=[]
 for family in ['WHEAT','WVAPOL']:
  for seed in protocol['seeds']:
   path=BASE if seed==20261126 else BASE/'sensitivity'/f'reliability_{seed}';record=json.loads((path/f'{family}_RELIABILITY_FIT_RECORD.json').read_text());nc=len(record['conditions']);fits={(r['fold'],r['calibration_fraction'],r['task']):r for r in record['fits']}
   for fold in range(5):
    for fraction in [.25,.5,.75]:
     for t,task in enumerate(record['tasks']):
      info=fits[(fold,fraction,task)];sd=info['y_sd'];ym=info['y_mean'];deltas=protocol['difference_grids'][task].copy()
      if task=='protein':deltas=sorted(set([*deltas,.07]))
      for mi,model in enumerate(['ridge10','ridge_cv6','ridge_exact']):
       name=f'f{fold}_c{fraction}_{task}_{model}.npz' if seed==20261126 else f'f{fold}_c{int(100*fraction)}_t{t}_m{mi}.npz';z=np.load(path/'reliability_predictions'/family/name,allow_pickle=True);y=z['y_standardized']*sd+ym;cal=z['cal_representatives'];test=z['test_representatives'];ci,cj=uq.pairs(cal,True);i,j=uq.pairs(test);dy=y[i]-y[j];cdy=y[ci]-y[cj];pred={k:z[k]*sd+ym for k in ['mean','lower','upper']};queries=uq.query_predictions(pred,i,j,nc);calqueries=uq.query_predictions(pred,ci,cj,nc);gs=z['group_scores']*sd;geo=z['geometry_scores']*sd;qh=np.asarray([uq.split_quantile(s,.05) for s in gs]);qj=uq.split_quantile(gs.max(0),.05);qg=uq.split_quantile(geo,.1)
       for query in protocol['queries']:
        dp,ki,kj=queries[query];cdp=calqueries[query][0];radii=dict(source_only_transfer=2*qh[0],per_selected_head=qh[ki]+qh[kj],joint_family=2*qj,disjoint_pair_geometry=qg)
        for delta in deltas:
         for u in protocol['reference_error_bounds'][task]:
          meta=dict(family=family,seed=seed,fold=fold,task=task,model=model,calibration_fraction=fraction,query=query,delta_raw=delta,reference_error_bound=u,unit=protocol['units'][task],n_cal_units=gs.shape[1],n_cal_pairs=len(ci))
          for method,rad in radii.items():rows.append(dict(**meta,method=method,nominal_target='marginal_pair_coverage0.90',radius_raw=float(np.mean(rad)),passing_rule=True,**details(dp,dy,rad,delta,u)))
          for risk in [.1,.2]:
           passing=[]
           for margin in uq.MARGINS:
            take=abs(cdp)>margin*sd+delta+2*u;n=int(take.sum());e=int((take&(np.sign(cdp)*cdy<=delta+2*u)).sum());up=upper(e,n)
            if up<=risk:passing.append((float(margin*sd),n,e,up))
           margin=passing[0][0] if passing else float('inf');rows.append(dict(**meta,method=f'selective_risk{risk}',nominal_target=f'accepted_pair_risk{risk}_confidence0.95',radius_raw=margin,passing_rule=bool(passing),calibration_n_accepted=passing[0][1] if passing else 0,calibration_n_possible_errors=passing[0][2] if passing else 0,calibration_risk_upper=passing[0][3] if passing else 1.,**details(dp,dy,margin,delta,u)))
         if seed==20261126 and model=='ridge_cv6' and fraction==.5 and query=='condition_swap' and delta=={'protein':.14,'LMA':.5,'WQ':5}[task]:
          for method,rad in radii.items():
           rad=np.broadcast_to(rad,dp.shape);take=abs(dp)>rad+delta
           for k in range(len(dp)):pairrows.append(dict(family=family,fold=fold,task=task,method=method,id_i=str(z['ids'][i[k]]),id_j=str(z['ids'][j[k]]),group_i=str(z['groups'][i[k]]),group_j=str(z['groups'][j[k]]),condition_i=record['conditions'][0],condition_j=record['conditions'][-1],reference_i=float(y[i[k]]),reference_j=float(y[j[k]]),reference_difference=float(dy[k]),predicted_difference=float(dp[k]),radius_raw=float(rad[k]),delta_raw=delta,certified=bool(take[k]),outcome='certified_correct' if take[k] and np.sign(dp[k])*dy[k]>delta else 'certified_wrong' if take[k] else 'abstain',unit=protocol['units'][task]))
   csv(OUT/'RAW_UNIT_DECISIONS.csv',rows);csv(OUT/'RAW_UNIT_PAIRS.csv',pairrows);print('RAW DECISIONS',family,seed,len(rows),'seconds',round(time.time()-begin,1),flush=True)
 D=pd.DataFrame(pairrows);selected=[]
 for key,g in D.groupby(['family','task','method','outcome']):
  g=g.assign(absolute_difference=abs(g.reference_difference)).sort_values(['absolute_difference','id_i','id_j']);r=g.iloc[len(g)//2].to_dict();r.update(selection_rule='Median absolute reference difference within complete primary-config outcome class, tie IDs; retrospective visualization',class_n=len(g));selected.append(r)
 csv(OUT/'REPRESENTATIVE_COMPARISONS.csv',selected);save('RAW_DECISION_STATUS.json',dict(status='COMPLETE',summary_rows=len(rows),traceable_pair_rows=len(pairrows),representatives=len(selected),cached_binomial_bounds=upper.cache_info()._asdict(),protocol_sha256=sha(OUT/'STRENGTHENING_PROTOCOL.json'),source_amendment_sha256=sha(OUT/'S2_SOURCE_AMENDMENT.json'),seconds=time.time()-begin,interpretation='Actual released property units; illustrative thresholds and reference-error bounds, not inferred physical truth or validated detection limits.'))
if __name__=='__main__':main()

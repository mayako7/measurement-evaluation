"""Matched context/plan/test-pair changes, without selecting successful cases."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
O=None
NAMES=['primary_total','primary_direct_old_action','primary_action_only_CV','primary_repeat','primary_switch','coordinate_total','coordinate_repeat','coordinate_switch','scaled_reg_total']
EVENTS=['added','removed','accepted_orientation_flip']

def main():
 meta=json.loads((O/'HEADS_AND_CONTEXTS.json').read_text());conditions=meta['conditions'];tasks=meta['tasks'];heads=meta['heads'];directions=meta['directions']
 def hi(a,b=None):return heads.index(a if b is None else sorted([a,b],key=conditions.index))
 rows=[];actionrows=[];unique={n:{e:set() for e in EVENTS} for n in NAMES};cand={e:{} for e in EVENTS};state={};examples=[]
 for fold in range(5):
  z=np.load(O/f'PREDICTIONS_FOLD{fold}.npz',allow_pickle=False);q=np.load(O/f'INFERENCE_FOLD{fold}.npz');Y=z['Y_raw'];ids=z['ids'];test=z['test'];ii=q['pair_i'];jj=q['pair_j'];p=q['probabilities'];d=q['deterministic'];s=q['signs']
  choices=np.stack([z['original_choice'][0],z['original_choice'][1],z['scaled_choice'][0],z['scaled_choice'][1]])
  predictions=np.stack([z['original_predictions'][0],z['original_predictions'][1],z['scaled_predictions'][0],z['scaled_predictions'][1]])
  hm=pd.read_csv(O/f'HEAD_METRICS_FOLD{fold}.csv');fields=['det_n','det_wrong','det_FDP','U_n','U_wrong','U_FDP'];metrics=hm[fields].to_numpy().reshape(4,3,36,32,len(fields))
  for t,task in enumerate(tasks):
   refgap=Y[test[ii],t]-Y[test[jj],t]
   for di,(a,b) in enumerate(directions):
    R=hi(a);S=hi(a,b);ch=choices[:,t,di];hh=np.where(ch,S,R)
    actionrows.append(dict(fold=fold,target=task,A=a,B=b,old_action=int(ch[0]),new_action=int(ch[1]),scaled_fixed_action=int(ch[2]),scaled_CV_action=int(ch[3])))
    comparisons=[(0,hh[0],1,hh[1]),(0,hh[0],1,hh[0]),(1,hh[0],1,hh[1]),(0,R,1,R),(0,S,1,S),(1,hh[1],3,hh[3]),(1,R,3,R),(1,S,3,S),(2,hh[2],3,hh[3])]
    for name,(ga,ha,gb,hb) in zip(NAMES,comparisons):
     A=d[ga,t,ha];B=d[gb,t,hb];pa=p[ga,t,ha];pb=p[gb,t,hb];flip=s[ga,t,ha]*s[gb,t,hb]==-1
     ev=[(~A)&B,A&(~B),A&B&flip];uev=[np.maximum(pb-pa,0),np.maximum(pa-pb,0),np.minimum(pa,pb)*flip]
     row=dict(contrast=name,fold=fold,target=task,A=a,B=b,old_head=int(ha),new_head=int(hb),old_geometry=ga,new_geometry=gb,training_action_changed=bool(ha!=hb),training_policy_action_changed=bool(ch[ga]!=ch[gb]),n_batches=32,n_pair_instances=int(A.size))
     oldwrong=s[ga,t,ha]*refgap[None]<=0;newwrong=s[gb,t,hb]*refgap[None]<=0
     for label,mask in [('wrong_to_correct',oldwrong&~newwrong),('correct_to_wrong',~oldwrong&newwrong),('reference_tie',oldwrong&newwrong)]:
      row['det_flip_'+label]=int((ev[2]&mask).sum());row['U_flip_'+label]=float((uev[2]*mask).sum())
     for e,arr,uarr in zip(EVENTS,ev,uev):
      row['det_'+e]=int(arr.sum());row['U_expected_'+e]=float(uarr.sum())
      for k in np.flatnonzero(arr.any(0)):
       key=(task,str(ids[test[ii[k]]]),str(ids[test[jj[k]]]))
       unique[name][e].add(key)
       if name=='primary_total':
        r=int(np.flatnonzero(arr[:,k])[0]);ck=(fold,t,int(k));v=dict(fold=fold,target=task,A=a,B=b,scan_plan=r,local_pair=int(k),material_i=key[1],material_j=key[2],reference_i=float(Y[test[ii[k]],t]),reference_j=float(Y[test[jj[k]],t]),reference_gap=float(refgap[k]),event=e,old_action=['repeat','switch'][ch[0]],new_action=['repeat','switch'][ch[1]],training_action_changed=bool(ch[0]!=ch[1]),old_prediction_gap=float(predictions[ga,t,ha,r,test[ii[k]]]-predictions[ga,t,ha,r,test[jj[k]]]),new_prediction_gap=float(predictions[gb,t,hb,r,test[ii[k]]]-predictions[gb,t,hb,r,test[jj[k]]]),old_accepted=bool(A[r,k]),new_accepted=bool(B[r,k]),old_U_probability=float(pa[r,k]),new_U_probability=float(pb[r,k]))
        if ck not in cand[e] or (v['training_action_changed'] and not cand[e][ck]['training_action_changed']):cand[e][ck]=v
     row['all_prediction_orientation_flips']=int(flip.sum())
     row['det_retained_same_orientation']=int((A&B&~flip).sum())
     for side,g,h in [('old',ga,ha),('new',gb,hb)]:
      mm=metrics[g,t,h].mean(0)
      for f,v in zip(fields,mm):row[side+'_'+f]=float(v)
     rows.append(row)
  print('AGGREGATED FOLD',fold,flush=True)
 D=pd.DataFrame(rows);D.to_csv(O/'MATCHED_CONTEXT_CHANGES.csv',index=False);C=pd.DataFrame(actionrows);C.to_csv(O/'TRAINING_ACTION_CHOICES.csv',index=False)
 countcols=['n_pair_instances','n_batches',*['det_'+e for e in EVENTS],*['U_expected_'+e for e in EVENTS],'all_prediction_orientation_flips','det_retained_same_orientation',*[s+'_flip_'+v for s in ['det','U'] for v in ['wrong_to_correct','correct_to_wrong','reference_tie']]]
 sums=D.groupby('contrast',sort=False)[countcols].sum();means=D.groupby('contrast',sort=False)[[s+'_'+f for s in ['old','new'] for f in fields]].mean();summary=sums.join(means)
 for name in NAMES:
  for e in EVENTS:summary.loc[name,'unique_'+e]=len(unique[name][e])
 for f in ['det_'+e for e in EVENTS]+['U_expected_'+e for e in EVENTS]:summary[f+'_per_batch']=summary[f]/summary.n_batches
 summary.to_csv(O/'LINKAGE_SUMMARY.csv')
 D.groupby(['contrast','fold'])[countcols].sum().to_csv(O/'FOLD_CHANGE_TOTALS.csv');D.groupby(['contrast','target'])[countcols].sum().to_csv(O/'TARGET_CHANGE_TOTALS.csv')
 A=pd.crosstab(C.old_action,C.new_action).reindex(index=[0,1],columns=[0,1],fill_value=0);A.index=['old_repeat','old_switch'];A.columns=['new_repeat','new_switch'];A.to_csv(O/'PRIMARY_ACTION_TRANSITIONS.csv')
 used=set()
 for event in ['accepted_orientation_flip','added','removed']:
  pool=list(cand[event].values());changed=[v for v in pool if v['training_action_changed']]
  if changed:pool=changed
  pool=[v for v in pool if (v['target'],v['material_i'],v['material_j']) not in used]
  if pool and len(examples)<2:
   pool.sort(key=lambda x:(abs(x['reference_gap']),x['fold'],x['target'],x['material_i'],x['material_j']));v=pool[(len(pool)-1)//2];v['selection']='Retrospective median absolute reference gap within event; different training actions prioritized if available; illustration only.';examples.append(v);used.add((v['target'],v['material_i'],v['material_j']))
 pd.DataFrame(examples).to_csv(O/'ILLUSTRATIVE_MATERIAL_PAIRS.csv',index=False)
 for e,pool in cand.items():pd.DataFrame(pool.values()).to_csv(O/f'ALL_PRIMARY_{e}_PAIR_CANDIDATES.csv',index=False)
 m=pd.read_csv(O/'ACQUISITION_FOLD_MEANS.csv');allmacro=m.groupby(['representation','budget']).advantage_pp.agg(['mean','min','max']).reset_index();allmacro.to_csv(O/'ACQUISITION_OVERALL.csv',index=False)
 targ=pd.read_csv(O/'ACQUISITION_CONTEXTS.csv').groupby(['fold','representation','budget','task']).advantage_pp.mean().reset_index();targ.to_csv(O/'ACQUISITION_TARGET_FOLD_MEANS.csv',index=False)
 pivot=m[m.representation=='original'].pivot(index='fold',columns='budget',values='advantage_pp')
 result={'scope':'All five fixed folds; 3 targets; 56 directed contexts; 32 scan plans; 435 test pairs per batch.','instances_per_contrast':int(summary.loc['primary_total','n_pair_instances']),'batches_per_contrast':int(summary.loc['primary_total','n_batches']),'possible_unique_oxide_material_pairs':6525,'unique_sets_note':'Union over dependent contexts/plans; change classes can overlap for a unique pair across contexts.','primary_training_action_changes':int((C.old_action!=C.new_action).sum()),'training_action_decisions':len(C),'primary_macro_reversal_folds':int((pivot.fixed10*pivot.CV6<0).sum()),'primary_macro':allmacro[allmacro.representation=='original'].to_dict('records'),'summaries':summary.reset_index().to_dict('records'),'illustrations':examples,'baseline_unchanged':True}
 (O/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(summary.to_string());print('ACTION TRANSITIONS');print(A.to_string());print('EXAMPLES');print(pd.DataFrame(examples).to_string())


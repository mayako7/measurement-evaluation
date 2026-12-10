"""Independent Mango chronological replication of the frozen four-view diagnostic."""
from pathlib import Path
import sys,json,hashlib,time,warnings
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
O=Path(__file__).resolve().parent;BASE=O.parent/'MEASUREMENT_RELIABILITY_EXPANSION_2026-11-26';sys.path.insert(0,str(BASE))
import replay_core as core
LAM=np.array([2e-5,2e-4,2e-3,.02,.2,2,20,200,2000.]);ACTS=['repeat','real_AB','AA_blocks','AA_matched_penalty','permuted_B']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):(O/n).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def predict(X,Y,tr,obs,alphas):
 xm=X[tr].mean(0);ym=Y[tr].mean(0);u,s,vt=np.linalg.svd(X[tr]-xm,full_matrices=False);uy=u.T@(Y[tr]-ym);x=obs.reshape(-1,obs.shape[-1])-xm
 return np.stack([(x@(vt.T@((s/(s*s+alpha))[:,None]*uy))+ym).reshape(*obs.shape[:-1],Y.shape[1]) for alpha in alphas])
def scaled(c,tr):
 out={k:{} for k in ['mean','one','two']}
 for n in core.NAMES:
  sd=c['mean'][n][tr].std(0);sd=np.where(sd>1e-10,sd,1.)
  for k in out:out[k][n]=c[k][n]/sd
 return out
def arrays(c,a,b,action,pm,ix):
 ma=c['mean'][a];oa=c['one'][a][:,ix];ta=c['two'][a][:,ix]
 if action=='repeat':return ma,oa,ta
 if action.startswith('AA_'):return np.hstack([ma,ma]),np.concatenate([oa,oa],-1),np.concatenate([oa,2*ta-oa],-1)
 p=pm if action=='permuted_B' else np.arange(len(ma))
 return np.hstack([ma,c['mean'][b][p]]),None,np.concatenate([oa,c['one'][b][:,p][:,ix]],-1)
def metrics(p,y,sd):
 p=np.asarray(p);y=np.asarray(y).ravel();i,j=np.triu_indices(len(y),1);dy=(y[i]-y[j])/sd;keep=abs(dy)>.5
 E2=float((((p[:,i[keep]]-p[:,j[keep]])*dy[keep])>0).mean()) if keep.any() else float('nan')
 rmse=float(np.sqrt(((p-y)**2).mean(1)).mean());pm=p.mean(1);ccc=float(np.mean(2*((p-pm[:,None])*(y-y.mean())).mean(1)/(p.var(1)+y.var()+(pm-y.mean())**2)))
 return dict(E2=E2,rmse_raw=rmse,ccc=ccc,eligible_pairs=int(keep.sum()))
def permutation(tr,te,n,seed):
 rng=np.random.default_rng(seed);p=np.arange(n);p[tr]=rng.permutation(tr);p[te]=rng.permutation(te);assert set(p[tr])==set(tr) and set(p[te])==set(te);return p
def main():
 begin=time.time();qual=json.loads((O/'MANGO_QUALIFICATION.json').read_text());cells=[];selection=[];policies=[];diagnostics=[];records=[];snap={};checkerr=0.
 with threadpool_limits(limits=1):
  for ci,item in enumerate(qual['cohorts']):
   cohort=item['name'];file=O/f'MANGO_{cohort}_CACHE.npz';assert sha(file)==item['cache_sha256'];z=np.load(file);ids=z['ids'];Y=z['Y'];years=z['years'];groups=z['groups'];names=z['conditions'].tolist();n=len(ids);tr=np.flatnonzero(years==2015);te=np.flatnonzero(years>2015);sd=Y[tr,0].std()+1e-9
   assert not set(ids[tr])&set(ids[te]);assert not set(groups[tr])&set(groups[te])
   scans={name:[z[f'c{k}_{i}'] for i in range(n)] for k,name in enumerate(names)};core.NAMES=names;core.REPEATED=names
   first,second=core.make_plans(scans,32,20261126031);means={name:np.vstack([a.mean(0) for a in scans[name]]) for name in names}
   assert all((first[name]!=second[name]).all() for name in names)
   outer=core.prepare_features(means,scans,first,second,tr,32);assignment=item['inner_population_folds'];inner=[]
   for k in range(3):
    it=tr[np.array([assignment[g] for g in groups[tr]])!=k];iv=tr[np.array([assignment[g] for g in groups[tr]])==k]
    assert not set(groups[it])&set(groups[iv])
    inner.append((it,iv,core.prepare_features(means,scans,first,second,it,4)))
   rec=dict(cohort=cohort,n_train=len(tr),train_ids=ids[tr].tolist(),test_ids=ids[te].tolist(),train_populations=sorted(set(groups[tr])),test_populations=sorted(set(groups[te])),cache_sha256=sha(file),inner_roles=[dict(train_ids=ids[it].tolist(),validation_ids=ids[iv].tolist()) for it,iv,_ in inner])
   records.append(rec);views={};test_predictions={}
   for rep in ['original','pc_unit_variance']:
    c=outer if rep=='original' else scaled(outer,tr);ic=[(it,iv,cc if rep=='original' else scaled(cc,it)) for it,iv,cc in inner]
    for ai,a in enumerate(names):
     for bi,b in enumerate(names):
      if a==b:continue
      pm=permutation(tr,te,n,20261126100+100*ci+bi);im=[permutation(it,iv,n,20261126100+100*ci+bi) for it,iv,_ in inner]
      for act in ACTS:
       factor=2 if act=='AA_matched_penalty' else 1;X,o1,o2=arrays(c,a,b,act,pm,te);allp=predict(X,Y,tr,o2,np.r_[len(tr)*LAM,10]*factor);loss=np.zeros(9);count=0;oof=np.full((9,4,n),np.nan)
       for k,(it,iv,cc) in enumerate(ic):
        xx,one,two=arrays(cc,a,b,act,im[k],iv);pp=predict(xx,Y,it,two,len(it)*LAM*factor);oof[:,:,iv]=pp[:,:,:,0];loss+=((pp-Y[iv])**2).sum((1,2,3));count+=4*len(iv)
        if one is not None:pp=predict(xx,Y,it,one,len(it)*LAM*factor);loss+=((pp-Y[iv])**2).sum((1,2,3));count+=4*len(iv)
       loss/=count
       choices={tag:min(range(k),key=lambda j:(loss[j],-LAM[j])) for tag,k in [('CV_BASE6',6),('CV_WIDE',9)]}
       for tag,k in choices.items():
        trainmet=metrics(oof[k][:,tr],Y[tr,0],sd);views[(rep,a,b,act,tag)]=trainmet['E2'];test_predictions[(rep,a,b,act,tag)]=allp[k,:,:,0]
        selection.append(dict(cohort=cohort,representation=rep,A=a,B=b,action=act,setting=tag,normalized_lambda=float(LAM[k]),inner_MSE=float(loss[k]),inner_E2=trainmet['E2'],MSE_grid=loss.tolist()))
       if act in ['repeat','real_AB'] and a==names[0] and b==names[-1]:
        sk=Ridge(alpha=10,solver='svd').fit(X[tr],Y[tr]);direct=sk.predict(o2.reshape(-1,o2.shape[-1])).reshape(*o2.shape[:-1],1);err=float(np.max(abs(direct-allp[-1])));assert err<1e-9;checkerr=max(checkerr,err)
       for year in sorted(set(years[te])):
        ix=np.flatnonzero(years[te]==year)
        for k,p in enumerate([*allp,allp[choices['CV_BASE6']],allp[choices['CV_WIDE']]]):
         setting=f'lambda_{LAM[k]:g}' if k<9 else 'alpha10' if k==9 else 'CV_BASE6' if k==10 else 'CV_WIDE'
         cells.append(dict(cohort=cohort,representation=rep,A=a,B=b,action=act,setting=setting,test_year=int(year),n_train=len(tr),n_test=len(ix),**metrics(p[:,ix,0],Y[te[ix],0],sd)))
   for a in names:
    for b in names:
     if a==b:continue
     gains=[views[(rep,a,b,'real_AB',tag)]-views[(rep,a,b,'repeat',tag)] for rep in ['original','pc_unit_variance'] for tag in ['CV_BASE6','CV_WIDE']]
     fragile=min(gains)<0<max(gains);choose_all=all(v>0 for v in gains)
     for rep in ['pc_unit_variance','original']:
      single=views[(rep,a,b,'real_AB','CV_WIDE')]>views[(rep,a,b,'repeat','CV_WIDE')]
      pR=test_predictions[(rep,a,b,'repeat','CV_WIDE')];pS=test_predictions[(rep,a,b,'real_AB','CV_WIDE')]
      for year in sorted(set(years[te])):
       ix=np.flatnonzero(years[te]==year);y=Y[te[ix],0];r=metrics(pR[:,ix],y,sd);s=metrics(pS[:,ix],y,sd)
       for name,pick in [('always_repeat',False),('always_switch',True),('single_view_CV_E2',single),('four_view_guardrail',choose_all)]:
        policies.append(dict(cohort=cohort,representation=rep,A=a,B=b,test_year=int(year),policy=name,choice='switch' if pick else 'repeat',train_fragile=fragile,train_gains_pp=(100*np.array(gains)).tolist(),n_test=len(ix),**(s if pick else r)))
       policies.append(dict(cohort=cohort,representation=rep,A=a,B=b,test_year=int(year),policy='context_coin_expectation',choice='randomized context action',train_fragile=fragile,n_test=len(ix),E2=(s['E2']+r['E2'])/2,rmse_raw=(s['rmse_raw']+r['rmse_raw'])/2,ccc=(s['ccc']+r['ccc'])/2,eligible_pairs=r['eligible_pairs']))
     for year in sorted(set(years[te])):
      testgains=[]
      for rep in ['original','pc_unit_variance']:
       for tag in ['CV_BASE6','CV_WIDE']:
        ix=np.flatnonzero(years[te]==year);y=Y[te[ix],0];v=metrics(test_predictions[(rep,a,b,'real_AB',tag)][:,ix],y,sd)['E2']-metrics(test_predictions[(rep,a,b,'repeat',tag)][:,ix],y,sd)['E2'];testgains.append(v)
      diagnostics.append(dict(cohort=cohort,A=a,B=b,test_year=int(year),training_fragile=fragile,heldout_fragile=min(testgains)<0<max(testgains),training_gains_pp=(100*np.array(gains)).tolist(),heldout_gains_pp=(100*np.array(testgains)).tolist(),guardrail_switch=choose_all))
   # Additional model family, same retained original PC information; no alteration of frozen rule.
   for a in names:
    for b in names:
     if a==b:continue
     for act in ['repeat','real_AB']:
      X,_,obs=arrays(outer,a,b,act,np.arange(n),te);grid=[1,2,4,8,12,20];loss=[]
      for comp in grid:
       total=count=0
       for it,iv,cc in inner:
        xx,_,oo=arrays(cc,a,b,act,np.arange(n),iv);m=PLSRegression(n_components=comp,scale=False,max_iter=1000).fit(xx[it],Y[it]);pr=m.predict(oo.reshape(-1,oo.shape[-1])).reshape(*oo.shape[:-1],1);total+=float(((pr-Y[iv])**2).sum());count+=oo.shape[0]*len(iv)
       loss.append(total/count)
      k=min(range(len(grid)),key=lambda k:(loss[k],grid[k]));m=PLSRegression(n_components=grid[k],scale=False,max_iter=1000).fit(X[tr],Y[tr]);p=m.predict(obs.reshape(-1,obs.shape[-1])).reshape(*obs.shape[:-1])
      for year in sorted(set(years[te])):
       ix=np.flatnonzero(years[te]==year);cells.append(dict(cohort=cohort,representation='PLS_original_PCs',A=a,B=b,action=act,setting='PLS_CV',test_year=int(year),n_train=len(tr),n_test=len(ix),selected_components=grid[k],**metrics(p[:,ix],Y[te[ix],0],sd)))
   # Save deterministic held-out spot-check predictions for independent audit.
   if ci==0:
    for key,p in test_predictions.items():snap['__'.join(key)]=p
    np.savez_compressed(O/'MANGO_PREDICTION_CHECKS.npz',ids=ids,Y=Y,train=tr,test=te,years=years,**snap)
   for name,rows in [('EXTERNAL_CELLS.csv',cells),('EXTERNAL_SELECTIONS.csv',selection),('EXTERNAL_POLICIES.csv',policies),('EXTERNAL_FRAGILITY.csv',diagnostics)]:pd.DataFrame(rows).to_csv(O/name,index=False,float_format='%.15g')
   save('EXTERNAL_PROGRESS.json',dict(status='RUNNING',completed_cohorts=ci+1,seconds=time.time()-begin));print('EXTERNAL',cohort,'complete',round(time.time()-begin,1),'seconds',flush=True)
 D=pd.DataFrame(cells);key=['cohort','representation','A','B','setting','test_year'];P=D[D.representation!='PLS_original_PCs'].pivot(index=key,columns='action',values='E2');assert np.max(abs(P.AA_matched_penalty-P['repeat']))<1e-12
 for r in records:assert sha(O/f"MANGO_{r['cohort']}_CACHE.npz")==r['cache_sha256']
 save('EXTERNAL_STATUS.json',dict(status='COMPLETE',rows=len(cells),policy_rows=len(policies),diagnostic_rows=len(diagnostics),max_direct_Ridge_prediction_error=checkerr,matched_penalty_E2_error=float(np.max(abs(P.AA_matched_penalty-P['repeat']))),records=records,seconds=time.time()-begin,code_sha256=sha(__file__),plan_sha256=sha(O/'STRENGTHENING_PLAN.json'),amendment_sha256=sha(O/'MANGO_ANALYSIS_AMENDMENT.json'),scope='New fruit cohort, chronological held-out seasons, inner population-disjoint fitting. Dependent overlapping contexts. Fixed diagnostic retained regardless of outcome, no zero-shot or prospective acquisition claim.'))
 print('EXTERNAL COMPLETE',len(cells),flush=True)
if __name__=='__main__':main()


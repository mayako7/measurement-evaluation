"""Role-preserving LIBS mechanism controls fixed in MECHANISM_PROTOCOL.json."""
from paper_common import ROOT,BASE,sha,np,pd
from pathlib import Path
import json
OUT=Path(__file__).resolve().parent
def csv(p,rows):pd.DataFrame(rows).to_csv(p,index=False,float_format='%.15g')
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

import time
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from load_libs_expansion import load_libs
import replay_core as core
LAM=np.array([2e-5,2e-4,2e-3,2e-2,.2,2.,20.,200.,2000.])
ACTIONS=['repeat','real_AB','AA_blocks','AA_matched_penalty','permuted_B']

def fit_predict(X,Y,tr,obs,alphas):
 xm=X[tr].mean(0);ym=Y[tr].mean(0);u,s,vt=np.linalg.svd(X[tr]-xm,full_matrices=False);uy=u.T@(Y[tr]-ym);xx=obs.reshape(-1,obs.shape[-1])-xm
 return np.stack([(xx@(vt.T@((s/(s*s+a))[:,None]*uy))+ym).reshape(*obs.shape[:-1],Y.shape[1]) for a in alphas])

def whiten(cache,tr):
 d={k:{} for k in ['mean','one','two']}
 for n in core.NAMES:
  sd=cache['mean'][n][tr].std(0);sd=np.where(sd>1e-10,sd,1.)
  for k in d:
   if n in cache[k]:d[k][n]=cache[k][n]/sd
 return d

def mappings(tr,te,n,fold,bidx):
 rng=np.random.default_rng(2026112700+100*fold+bidx);p=np.arange(n);p[tr]=rng.permutation(tr);p[te]=rng.permutation(te);assert set(p[tr])==set(tr) and set(p[te])==set(te);return p

def arrays(c,a,b,action,permutation,ix):
 ma,oa,ta=[c[k][a] for k in ['mean','one','two']]
 if action=='repeat':return ma,oa[:,ix],ta[:,ix]
 if action.startswith('AA_'):return np.hstack([ma,ma]),np.concatenate([oa[:,ix],oa[:,ix]],-1),np.concatenate([oa[:,ix],2*ta[:,ix]-oa[:,ix]],-1)
 mb=c['mean'][b];ob=c['one'][b]
 if action=='permuted_B':mb=mb[permutation];ob=ob[:,permutation]
 obs=np.concatenate([oa[:,ix],ob[:,ix]],-1);return np.hstack([ma,mb]),None,obs

def metric_rows(P,Y,te,sd):
 rows=[];i,j=np.triu_indices(len(te),1)
 for t in range(Y.shape[1]):
  y=Y[te,t];dy=(y[i]-y[j])/sd[t];keep=abs(dy)>.5;pr=P[...,t];E2=(((pr[:,i[keep]]-pr[:,j[keep]])*dy[keep])>0).mean() if keep.any() else np.nan;rmse=np.sqrt(np.mean(((pr-y)/sd[t])**2,axis=1)).mean();pm=pr.mean(1);cov=((pr-pm[:,None])*(y-y.mean())).mean(1);ccc=np.mean(2*cov/(pr.var(1)+y.var()+(pm-y.mean())**2));rows.append(dict(E2=float(E2),rmse=float(rmse),ccc=float(ccc),eligible_pairs=int(keep.sum())))
 return rows

def main():
 begin=time.time();ids,Y,scans,grid,hashes=load_libs();names=list(scans);core.NAMES=names;core.REPEATED=names;primary=np.load(BASE/'LIBS_ALL_ACTION_OOF.npz');np.testing.assert_array_equal(ids,primary['ids']);np.testing.assert_allclose(Y,primary['Y_raw']);folds=primary['folds'];first,second=core.make_plans(scans,32,core.CFG['seed']);plans=np.load(BASE/'LIBS_SCAN_INDEX_PLANS.npz')
 for name in names:np.testing.assert_array_equal(first[name],plans[name+'__initial']);np.testing.assert_array_equal(second[name],plans[name+'__additional'])
 means={n:np.vstack([b.mean(0,dtype=np.float64) for b in scans[n]]) for n in names};rows=[];selected=[];permutations=[];checks=dict(reference_prediction_arrays=0,max_reference_prediction_error=0.,max_AA_half_penalty_error=0.,max_AA_matched_penalty_error=0.,max_sklearn_prediction_error=0.);tasks=['Na2O','K2O','P2O5'];snap={}
 with threadpool_limits(limits=1):
  for fold in range(5):
   tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold);sd=Y[tr].std(0)+1e-9;ym=Y[tr].mean(0);outer=core.prepare_features(means,scans,first,second,tr,32);inner=[]
   for k in range(3):
    it=tr[np.arange(len(tr))%3!=k];iv=tr[np.arange(len(tr))%3==k];inner.append((it,iv,core.prepare_features(means,scans,first,second,it,4)))
   maps={};imaps={}
   for bi,b in enumerate(names):
    maps[b]=mappings(tr,te,len(ids),fold,bi);imaps[b]=[mappings(it,iv,len(ids),fold,bi) for it,iv,_ in inner];permutations.append(dict(fold=fold,B=b,outer=maps[b].tolist(),inner=[p.tolist() for p in imaps[b]]))
   for representation in ['original','pc_unit_variance']:
    oc=outer if representation=='original' else whiten(outer,tr);ic=[(it,iv,c if representation=='original' else whiten(c,it)) for it,iv,c in inner]
    for a in names:
     # Repeated and AA heads do not depend on B; cache their fits and diagnostics.
     shared={}
     for b in names:
      if a==b:continue
      for action in ACTIONS:
       if action in shared:allP,cv_choice,cvP,alpha,base_cv_choice,base_cvP=shared[action]
       else:
        X,one,two=arrays(oc,a,b,action,maps[b],te);factor=2. if action=='AA_matched_penalty' else 1.;alpha=np.r_[len(tr)*LAM,10.]*factor;allP=fit_predict(X,Y,tr,two,alpha);loss=np.zeros((len(LAM),3));count=0
        for k,(it,iv,c) in enumerate(ic):
         xx,o1,o2=arrays(c,a,b,action,imaps[b][k],iv);pp=fit_predict(xx,Y,it,o2,len(it)*LAM*factor);loss+=((pp-Y[iv])**2).sum((1,2));count+=o2.shape[0]*len(iv)
         if o1 is not None:pp=fit_predict(xx,Y,it,o1,len(it)*LAM*factor);loss+=((pp-Y[iv])**2).sum((1,2));count+=o1.shape[0]*len(iv)
        loss/=count;cv_choice=np.array([min(range(len(LAM)),key=lambda k:(loss[k,t],-LAM[k])) for t in range(3)]);cvP=np.stack([allP[cv_choice[t],:,:,t] for t in range(3)],-1);base_cv_choice=np.array([min(range(6),key=lambda k:(loss[k,t],-LAM[k])) for t in range(3)]);base_cvP=np.stack([allP[base_cv_choice[t],:,:,t] for t in range(3)],-1)
        for t,task in enumerate(tasks):selected.append(dict(fold=fold,representation=representation,A=a,B=b,action=action,task=task,normalized_lambda=float(LAM[cv_choice[t]]),inner_MSE=float(loss[cv_choice[t],t]),base6_normalized_lambda=float(LAM[base_cv_choice[t]]),inner_MSE_grid=loss[:,t].tolist()))
        if action in ['repeat','AA_blocks','AA_matched_penalty']:shared[action]=(allP,cv_choice,cvP,alpha,base_cv_choice,base_cvP)
        # Algebraic checks and independent sklearn reconstruction at every outer role.
        if action=='AA_blocks':
         Xr,_,Qr=arrays(oc,a,b,'repeat',maps[b],te);half=fit_predict(Xr,Y,tr,Qr,alpha/2);checks['max_AA_half_penalty_error']=max(checks['max_AA_half_penalty_error'],float(np.max(abs(half-allP))))
        if action=='AA_matched_penalty':checks['max_AA_matched_penalty_error']=max(checks['max_AA_matched_penalty_error'],float(np.max(abs(shared['repeat'][0]-allP))))
        if b==next(n for n in names if n!=a) and action in ['repeat','real_AB','AA_blocks','permuted_B']:
         sk=Ridge(alpha=float(alpha[-1]),solver='svd').fit(X[tr],Y[tr]);pr=sk.predict(two.reshape(-1,two.shape[-1])).reshape(*two.shape[:-1],3);checks['max_sklearn_prediction_error']=max(checks['max_sklearn_prediction_error'],float(np.max(abs(pr-allP[-1]))))
       if representation=='original' and action in ['repeat','real_AB']:
        for budget,P in [('ridge10',allP[-1]),('ridge_cv6',base_cvP)]:
         for t,task in enumerate(tasks):
          archived=primary[f'{task}__{budget}__{a}__{b}__'+('repeat' if action=='repeat' else 'switch')][:,te];err=float(np.max(abs((P[:,:,t]-ym[t])/sd[t]-archived)));checks['max_reference_prediction_error']=max(checks['max_reference_prediction_error'],err);checks['reference_prediction_arrays']+=1
       for k,P in enumerate([*allP,cvP,base_cvP]):
        setting=f'lambda_{LAM[k]:g}' if k<len(LAM) else 'alpha10' if k==len(LAM) else 'CV_WIDE' if k==len(LAM)+1 else 'CV_BASE6';selectedlam=[LAM[k]]*3 if k<len(LAM) else [np.nan]*3 if k==len(LAM) else LAM[cv_choice] if k==len(LAM)+1 else LAM[base_cv_choice]
        for t,met in enumerate(metric_rows(P,Y,te,sd)):rows.append(dict(fold=fold,representation=representation,A=a,B=b,action=action,setting=setting,task=tasks[t],selected_lambda=selectedlam[t],**met))
       if fold==0 and b==next(n for n in names if n!=a):snap[f'{representation}__{a}__{b}__{action}']=allP
    csv(OUT/'MECHANISM_CELLS.csv',rows);csv(OUT/'MECHANISM_SELECTED.csv',selected);save('MECHANISM_PROGRESS.json',dict(status='RUNNING',completed_folds=fold+1,seconds=time.time()-begin,checks=checks));print('MECHANISM',fold,representation,'rows',len(rows),'seconds',round(time.time()-begin,1),flush=True)
   np.savez_compressed(OUT/'MECHANISM_CHECK_PREDICTIONS.npz',ids=ids,folds=folds,Y_raw=Y,**snap)
 for name in ['max_reference_prediction_error','max_sklearn_prediction_error']:assert checks[name]<1e-10,(name,checks[name])
 for name in ['max_AA_half_penalty_error','max_AA_matched_penalty_error']:assert checks[name]<1e-7,(name,checks[name])
 D=pd.DataFrame(rows);keys=['fold','representation','A','B','setting','task'];r=D[D.action=='repeat'].set_index(keys);m=D[D.action=='AA_matched_penalty'].set_index(keys);checks['max_AA_matched_E2_error']=float(np.max(abs(r.E2-m.E2)));assert checks['max_AA_matched_E2_error']<1e-12
 for rel,h in hashes.items():assert sha(ROOT/rel)==h
 save('MECHANISM_PERMUTATIONS.json',dict(assignments=permutations));save('MECHANISM_STATUS.json',dict(status='COMPLETE',rows=len(rows),completed_folds=5,checks=checks,source_hashes_unchanged=True,protocol_sha256=sha(OUT/'STRENGTHENING_PLAN.json'),code_sha256=sha(__file__),seconds=time.time()-begin,scope='Wide nine-candidate and original six-candidate CV diagnostic on the same LIBS folds; no external-validation claim.'));print('MECHANISM COMPLETE',checks,flush=True)
if __name__=='__main__':main()

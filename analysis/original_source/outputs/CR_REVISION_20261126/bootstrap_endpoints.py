"""Explicitly different across-fold pair-weighted estimand, no fold deletion."""
from paper_common import *
import time
from threadpoolctl import threadpool_limits
def main(family):
 start=time.time();z=np.load(BASE/f'{family}_ALL_ACTION_OOF.npz');meta=json.loads((BASE/f'{family}_EXPANSION_FIT_RECORD.json').read_text());tasks=meta['tasks'];Y=z['Y_raw'];folds=z['folds'];table=pd.read_csv(BASE/f'{family}_ACTION_FOLD_METRICS.csv');frame=pd.read_csv(BASE/f'{family}_TRAINING_POLICY_FEATURES.csv').set_index(['task','model_budget','A','B','fold']);contexts=list(table[table.action=='repeat'][['task','model_budget','A','B']].drop_duplicates().itertuples(index=False,name=None));B=5000;rng=np.random.default_rng(2026112609);policies=['repeat','switch','cv_E2','cv_RMSE'];N=np.zeros((B,len(contexts),4));D=np.zeros((B,len(contexts)));n=np.zeros((len(contexts),4));den=np.zeros(len(contexts));fold_macros=[];old_valid=np.ones(B,bool)
 with threadpool_limits(limits=1):
  for f in range(5):
   ix=np.flatnonzero(folds==f);tr=folds!=f;W=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B);i,j=np.triu_indices(len(ix),1);pair=W[:,i]*W[:,j];fold_values=np.full((B,len(contexts),4),np.nan)
   for c,(task,model,a,b) in enumerate(contexts):
    y=Y[:,tasks.index(task)];yz=(y[ix]-y[tr].mean())/(y[tr].std()+1e-9);dy=yz[i]-yz[j];keep=abs(dy)>.5;d=pair[:,keep].sum(1);D[:,c]+=d;den[c]+=int(keep.sum());r=frame.loc[(task,model,a,b,f)];se=int(r.cv_switch_E2>r.cv_repeat_E2);sr=int(r.cv_switch_rmse<r.cv_repeat_rmse);scores=[]
    for act in ['repeat','switch']:
     p=z[f'{task}__{model}__{a}__{b}__{act}'][:,ix];scores.append(((p[:,i[keep]]-p[:,j[keep]])*dy[keep]>0).mean(0))
    for k,sel in enumerate([0,1,se,sr]):
     correct=scores[sel];num=pair[:,keep]@correct;N[:,c,k]+=num;n[c,k]+=correct.sum();fold_values[:,c,k]=np.divide(num,d,out=np.full(B,np.nan),where=d>0)
   fold_macros.append(fold_values);old_valid&=np.isfinite(fold_values).all((1,2))
  estimates=np.divide(N,D[:,:,None],out=np.full_like(N,np.nan),where=D[:,:,None]>0);point=n/den[:,None];rows=[]
  for model in ['ridge10','ridge_cv6']:
   ci=[i for i,c in enumerate(contexts) if c[1]==model];P=point[ci].mean(0);draw=estimates[:,ci].mean(1);valid=np.isfinite(draw).all(1);equal_fold=np.mean([q[:,ci] for q in fold_macros],axis=(0,2));equalvalid=np.isfinite(equal_fold).all(1)
   for k,policy in enumerate(policies):
    for j,comp in enumerate(['repeat','switch']):
     dd=(draw[:,k]-draw[:,j]);vv=dd[np.isfinite(dd)];lo,hi=np.quantile(vv,[.025,.975]);rows.append(dict(family=family,model=model,policy=policy,comparator=comp,estimand='Equal-context E2 with across-fold eligible-pair count weights',point_advantage=float(P[k]-P[j]),quantile025=float(lo),quantile975=float(hi),total_draws=B,complete_draws=int(valid.sum()),missing_draws=int((~valid).sum()),original_equal_fold_complete=int(equalvalid.sum()),original_equal_fold_missing=int((~equalvalid).sum()),inference='Descriptive fixed-fit bootstrap quantiles, not unconditional confidence coverage; changed weighting is explicitly separate from original endpoint'))
  csv(OUT/f'BOOT_{family}.csv',rows);np.savez_compressed(OUT/f'BOOT_{family}.npz',contexts=np.asarray(contexts),point=point,draws=estimates,eligible_pairs_per_context=den,original_equal_fold_valid=old_valid)
 save(f'BOOT_{family}_STATUS.json',dict(status='COMPLETE',family=family,n_draws=B,new_complete=int(np.isfinite(estimates).all((1,2)).sum()),old_complete=int(old_valid.sum()),seconds=time.time()-start,source_OOF_sha256=sha(BASE/f'{family}_ALL_ACTION_OOF.npz'),source_training_features_sha256=sha(BASE/f'{family}_TRAINING_POLICY_FEATURES.csv'),scope='Fixed fitted models; full refit distributions supplied separately. No discarded folds or coerced undefined ratios.'))
 print('COMPLETE BOOTSTRAP',family,rows[:2],flush=True)
if __name__=='__main__':main(sys.argv[1])

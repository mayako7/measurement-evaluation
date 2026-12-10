"""Independent formulas for all saved complete-refit uncertainty predictions."""
from paper_common import *
import math
def q(s,alpha):
 k=math.ceil((len(s)+1)*(1-alpha)-1e-12);return float(np.sort(s)[k-1]) if k<=len(s) else float('inf')
def main():
 count=0;maxerr=0;arrays=0
 for family in ['RAMAN','LIBS','WHEAT','WVAPOL']:
  T=pd.read_csv(OUT/f'UQ_{family}.csv');rec=json.loads((BASE/f'{family}_RELIABILITY_FIT_RECORD.json').read_text());nc=len(rec['conditions']);tasks=rec['tasks'];budgets=['ridge10','ridge_cv6','ridge_exact']
  for file in (OUT/'refits'/family).glob('*.npz'):
   r,t,m=[int(v[1:]) for v in file.stem.split('_')];z=np.load(file,allow_pickle=True);y=z['y_standardized'];mu=z['mean'];lo=z['lower'];hi=z['upper'];groups=z['groups'];fit,cal,test=[z[k] for k in ['fit','cal','test']];assert not set(groups[fit])&set(groups[cal]) and not set(groups[fit])&set(groups[test]) and not set(groups[cal])&set(groups[test]);res=np.maximum(abs(lo-y),abs(hi-y));gs=np.stack([res[:,groups==g].max(1) for g in np.unique(groups[cal])],1);np.testing.assert_allclose(np.sort(gs,axis=1),np.sort(z['group_scores'],axis=1),atol=1e-12);cp=z['cal_representatives'];ci,cj=cp[:len(cp)//2*2:2],cp[1:len(cp)//2*2:2];rl=lo.min(0)-y;rh=hi.max(0)-y;geo=np.maximum(abs(rl[ci]-rh[cj]),abs(rh[ci]-rl[cj]));np.testing.assert_allclose(geo,z['geometry_scores'],atol=1e-12);test=z['test_representatives'];ii,jj=np.triu_indices(len(test),1);i,j=test[ii],test[jj];dy=y[i]-y[j];mx=hi.max(0);mn=lo.min(0);d1=mx[i]-mn[j];d2=mn[i]-mx[j];pick=abs(d1)>=abs(d2);kh=hi.argmax(0);kl=lo.argmin(0);Q={'reference_mean':(mu[0,i]-mu[0,j],0,0),'target_mean':(mu[nc-1,i]-mu[nc-1,j],nc-1,nc-1),'condition_swap':(mu[0,i]-mu[nc-1,j],0,nc-1),'adaptive_extreme':(np.where(pick,d1,d2),np.where(pick,kh[i],kl[i]),np.where(pick,kl[j],kh[j]))};rows=T[(T.repetition==r)&(T.task==tasks[t])&(T.model==budgets[m])]
   for row in rows.itertuples():
    dp,ki,kj=Q[row.query];qh=np.asarray([q(s,row.alpha) for s in gs]);rad={'source_only_transfer':2*qh[0],'per_selected_head':qh[ki]+qh[kj],'joint_family':2*q(gs.max(0),row.alpha),'disjoint_pair_geometry':q(geo,row.alpha)}[row.calibrator];take=abs(dp)>rad;wrong=np.sign(dp)*dy<=0;vals=dict(pair_interval_coverage=np.mean(abs(dp-dy)<=rad),certified_fraction=take.mean(),n_certified=take.sum(),n_false_certificates=(take&wrong).sum(),conditional_error=wrong[take].mean() if take.any() else np.nan)
    for name,v in vals.items():
     e=getattr(row,name);assert (np.isnan(v) and np.isnan(e)) or abs(v-e)<1e-11,(family,file.name,name,v,e)
     if np.isfinite(v):maxerr=max(maxerr,float(abs(v-e)))
    count+=1
   arrays+=1
 save('REFIT_UQ_VALIDATION.json',dict(status='PASS',saved_prediction_archives=arrays,independent_metric_rows=count,max_error=maxerr,group_and_pair_scores='PASS',unit_disjointness='PASS',scope='Exhaustive for saved repetitions0,29,59,all4systems/targets/threecontrols. Other57repetitions have role checks and recorded outputs, rather than a claim that unarchived predictions were independently recomputed.'));print('REFIT UQ PASS',arrays,count,maxerr,flush=True)
if __name__=='__main__':main()

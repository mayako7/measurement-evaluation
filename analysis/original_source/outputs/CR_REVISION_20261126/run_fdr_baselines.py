from paper_common import *
import time
from ordering_fdr import *
import reliability_core as uq
from archive_identity import parse_archive

def measure(take,wrong):
 n=int(take.sum());errors=int((take&wrong).sum());return dict(certified_fraction=n/len(take),n_certified=n,n_wrong=errors,FDP=errors/max(n,1),any_false_certificate=bool(errors))

def main():
 start=time.time();rows=[];randomrows=[]
 for family in ['RAMAN','LIBS','WHEAT','WVAPOL']:
  rec=json.loads((BASE/f'{family}_RELIABILITY_FIT_RECORD.json').read_text())
  for file in sorted((BASE/'reliability_predictions'/family).glob('*.npz')):
   z=np.load(file,allow_pickle=True);fold,fraction,task,model=parse_archive(file.name,rec['tasks']);y=z['y_standardized'];cal=z['cal_representatives'];test=z['test_representatives'];mu=z['mean'];nc=len(rec['conditions'])
   for query,k in [('reference_mean',0),('target_mean',nc-1)]:
    p=mu[k];cp,cy=p[cal],y[cal]
    for m in sorted(set([5,min(10,len(test)),len(test)])):
     te=test[:m];tp,ty=p[te],y[te];gap,wrong,i,j=scalar_pairs(tp,ty);ci=cal[:len(cal)//2*2:2];cj=cal[1:len(cal)//2*2:2];geo=uq.pair_scores(dict(mean=mu,lower=z['lower'],upper=z['upper']),y,ci,cj);unit=np.max(z['group_scores'],axis=0);K=len(cal)//m;block=np.asarray([scalar_pairs(cp[g*m:(g+1)*m],cy[g*m:(g+1)*m])[0][scalar_pairs(cp[g*m:(g+1)*m],cy[g*m:(g+1)*m])[1]].max(initial=0) for g in range(K)])
     seed=int(hashlib.sha256(f'{family}_{file.name}_{query}_{m}'.encode()).hexdigest()[:8],16);U=np.random.default_rng(seed).uniform(size=64)
     for alpha in [.05,.1,.2]:
      E=evalues(cp,cy,tp,alpha);meta=dict(family=family,fold=fold,calibration_fraction=fraction,task=task,model=model,query=query,batch_size=m,alpha=alpha,n_cal_units=len(cal),n_cal_pairs=len(cal)//2,n_test_pairs=len(gap))
      decisions={'LeeRen_Bonferroni':(E['pvalues']<=alpha/len(gap),'FWER'),'LeeRen_Partition':(gap>uq.split_quantile(block,alpha),'FWER'),'Joint_unit_Bonferroni':(gap>2*uq.split_quantile(unit,alpha/m),'FWER'),'Pair_family_Bonferroni':(gap>uq.split_quantile(geo,alpha/len(gap)),'FWER'),'LeeRen_eBH_raw':(ebh(E['raw'],alpha),'FDR'),'LeeRen_eBH_consistent':(ebh(E['adjusted'],alpha),'FDR'),'pBH_diagnostic_no_guarantee':(bh(E['pvalues'],alpha),'none')}
      for method,(take,guarantee) in decisions.items():rows.append(dict(**meta,method=method,guarantee=guarantee,randomization_expected=False,**measure(take,wrong)))
      expected,draws=randomized_ebh_metrics(E['adjusted'],wrong,alpha,U);rows.append(dict(**meta,method='LeeRen_UeBH_consistent',guarantee='FDR',**expected))
      for u,n,e,fdp in zip(draws['U'],draws['n_certified'],draws['n_wrong'],draws['FDP']):randomrows.append(dict(**meta,U=float(u),n_certified=int(n),n_wrong=int(e),FDP=float(fdp)))
   if model=='ridge_exact' and task==rec['tasks'][-1]:print('FDR',family,'fold',fold,'cal',fraction,'elapsed',round(time.time()-start,1),flush=True)
  csv(OUT/'FDR_BASELINES.csv',rows);csv(OUT/'FDR_U_DRAWS.csv',randomrows)
 save('FDR_STATUS.json',dict(status='COMPLETE',rows=len(rows),U_draw_rows=len(randomrows),source='https://arxiv.org/html/2610.40340v2',primary_randomization='Exact integration over an independent shared uniform U;64fixed draws retained for sensitivity',scope='Fixed scalar reference/target heads. No theorem applied to mixed-condition or adaptive measurement queries.',seconds=time.time()-start,protocol_sha256=sha(OUT/'STRENGTHENING_PROTOCOL.json'),code_sha256=sha(__file__)))
 print('COMPLETE FDR',len(rows),flush=True)
if __name__=='__main__':main()

from paper_common import *
from ordering_fdr import *
import time
def main():
 rng=np.random.default_rng(2026112601);start=time.time();maxerr=0.;cases=0
 for m in [5,7,9]:
  for n in [8,20,40]:
   for ties in [False,True]:
    for rep in range(10):
     cp=rng.normal(size=n);cy=cp+rng.normal(size=n);tp=rng.normal(size=m)
     if ties:cp=np.round(cp);tp=np.round(tp)
     for alpha in [.05,.1,.2]:
      e=evalues(cp,cy,tp,alpha);raw,adjusted,thresholds=literal_evalues(cp,cy,tp,alpha);np.testing.assert_allclose(e['raw'],raw,atol=1e-12);np.testing.assert_allclose(e['adjusted'],adjusted,atol=1e-12);np.testing.assert_allclose(e['thresholds'],thresholds,atol=1e-12);maxerr=max(maxerr,float(np.max(abs(raw-e['raw']))));cases+=1
      wrong=rng.integers(0,2,len(raw)).astype(bool);U=rng.uniform(size=64);expected,draw=randomized_ebh_metrics(e['adjusted'],wrong,alpha,U)
      for u,nc,ne in zip(U,draw['n_certified'],draw['n_wrong']):
       take=ebh(adjusted/u,alpha);assert int(take.sum())==nc and int((take&wrong).sum())==ne
      # Containment consistency and self-consistency checked directly.
      take=ebh(adjusted,alpha);ii,jj=e['i'],e['j']
      if take.any():assert np.all(raw[take]>=len(raw)/(alpha*take.sum())-1e-12)
      for k in np.flatnonzero(take):
       low,high=sorted([tp[ii[k]],tp[jj[k]]]);contains=(np.minimum(tp[ii],tp[jj])<=low)&(np.maximum(tp[ii],tp[jj])>=high);assert take[contains].all()
 # Known truth IID Monte Carlo evaluates expected FDP, not treating pairs independent.
 rows=[]
 for n,m in [(18,9),(80,20),(160,30)]:
  for rep in range(1000):
   cp=rng.normal(size=n);cy=cp+rng.normal(size=n);tp=rng.normal(size=m);ty=tp+rng.normal(size=m);E=evalues(cp,cy,tp,.1);_,wrong,_,_=scalar_pairs(tp,ty)
   for method,e in [('raw',E['raw']),('consistent',E['adjusted'])]:
    take=ebh(e,.1);rows.append(dict(n_cal=n,m=m,rep=rep,method=method,FDP=float(wrong[take].mean()) if take.any() else 0.,certified_fraction=float(take.mean())))
   expected,_=randomized_ebh_metrics(E['adjusted'],wrong,.1,[.5]);rows.append(dict(n_cal=n,m=m,rep=rep,method='U_consistent',FDP=expected['FDP'],certified_fraction=expected['certified_fraction']))
 df=pd.DataFrame(rows);csv(OUT/'FDR_TRUTH_SIMULATION.csv',rows);summary=[]
 for key,g in df.groupby(['n_cal','m','method']):
  mean=float(g.FDP.mean());se=float(g.FDP.std(ddof=1)/np.sqrt(len(g)));assert mean<=.1+4*se+.01,(key,mean,se);summary.append(dict(n_cal=int(key[0]),m=int(key[1]),method=key[2],mean_FDP=mean,Monte_Carlo_SE=se,mean_certification=float(g.certified_fraction.mean())))
 save('FDR_ALGORITHM_VALIDATION.json',dict(status='PASS',literal_definition_cases=cases,maximum_evalue_difference=maxerr,randomized_eBH_direct_checks=cases*64,known_truth_replicates=3000,known_truth=summary,seconds=time.time()-start,scope='Independent literal definitions and optimized algorithm, including ties and containment; known-truth IID simulations. Not an assertion that any public dataset satisfies exchangeability.'))
 print('FDR VALIDATION PASS',cases,summary,flush=True)
if __name__=='__main__':main()

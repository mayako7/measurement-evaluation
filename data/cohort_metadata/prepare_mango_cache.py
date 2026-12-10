from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
O=Path(__file__).resolve().parent;D=pd.read_csv(O/'external_data/MangoDMC_NIR_Data_v4.csv',low_memory=False)
audit=json.loads((O/'MANGO_KNOWN_CONDITION_AUDIT.json').read_text());bad=audit['conflicting_metadata_ids'];D=D[~D.reference_no.isin(bad)].copy()
D['condition']=D.instrument.astype(str)+'_'+D.temp;waves=[str(w) for w in range(684,991,3)];assert set(waves)<=set(D)
finite=np.isfinite(D[waves].to_numpy(float)).all(1)&np.isfinite(D.dry_matter);excluded=int((~finite).sum());D=D[finite].copy()
assert not D.duplicated(['reference_no','instrument','spectra_no']).any()
specs=[(f'instrument_{temp}',['15006_'+temp,'15016_'+temp]) for temp in ['high','low','mid']]+[('temperature_15006',['15006_low','15006_mid','15006_high'])]
records=[]
for name,conditions in specs:
 X=D[D.condition.isin(conditions)];counts=X.groupby(['reference_no','condition']).size().unstack(fill_value=0);ids=counts.index[(counts[conditions]>=2).all(1)].to_numpy()
 M=X[X.reference_no.isin(ids)].groupby('reference_no').first().loc[ids];Y=M.dry_matter.to_numpy(float)[:,None];years=M.season.astype(int).to_numpy();groups=M.population.astype(str).to_numpy(dtype=str)
 assert set(years)<=set([2015,2017,2018])
 arrays=dict(ids=ids,Y=Y,years=years,groups=groups,conditions=np.array(conditions),grid=np.array(list(range(684,991,3))))
 summary=[]
 for ci,c in enumerate(conditions):
  for i,material in enumerate(ids):
   g=X[(X.reference_no==material)&(X.condition==c)].sort_values('spectra_no');a=g[waves].to_numpy(float);assert len(a)>=2
   arrays[f'c{ci}_{i}']=a;summary.append(dict(condition=c,id=int(material),scan_ids=g.spectra_no.astype(int).tolist(),n=len(g)))
 p=O/f'MANGO_{name}_CACHE.npz';np.savez_compressed(p,**arrays)
 tests=sorted(int(v) for v in np.unique(years) if v>2015);tr=np.flatnonzero(years==2015);assert len(tr)>30
 pop=sorted(set(groups[tr]));inner={s:k%3 for k,s in enumerate(pop)}
 records.append(dict(name=name,conditions=conditions,materials=len(ids),training_year=2015,n_training=len(tr),training_populations=len(pop),test_seasons={str(y):int((years==y).sum()) for y in tests},inner_population_folds=inner,cache_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scans=summary))
json_out=dict(status='QUALIFIED_BEFORE_FITTING',source_doi='10.17632/46htwnp833.6',excluded_metadata_ids=bad,nonfinite_rows_excluded=excluded,cohorts=records,identity='Explicit reference_no; each spectrum has its own instrument/spectra_no key. Distinct repeated records may represent different cheek locations and contain instrument-internal scan averaging; not independent biological replicates.',split='Train2015; later seasons held out. Inner CV harvest populations disjoint. This paired-subset chronology is not original published benchmark and no scores will be compared against it.')
(O/'MANGO_QUALIFICATION.json').write_text(json.dumps(json_out,indent=2),encoding='utf-8')
print('QUALIFIED',[(r['name'],r['materials'],r['n_training'],r['test_seasons']) for r in records],flush=True)


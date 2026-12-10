from pathlib import Path
import pandas as pd,numpy as np,json
from itertools import combinations
O=Path(__file__).resolve().parent
D=pd.read_csv(O/'external_data/MangoDMC_NIR_Data_v4.csv',low_memory=False)
meta=list(D.columns[:18]);channels=list(D.columns[18:])
assert D.groupby('reference_no').dry_matter.nunique().max()==1
print('REFERENCE ID metadata conflicts',{k:int((D.groupby('reference_no')[k].nunique()>1).sum()) for k in ['population','season','date','cultivar','physio_stage']})
# Duplicate physical-record keys across origin exports must never count as independent scans.
key=['reference_no','instrument','spectra_no']
duplicate=D.duplicated(key,keep=False)
bad=[]
for k,g in D[duplicate].groupby(key):
 if g.temp.nunique()>1 or not np.allclose(g[channels].to_numpy(float),g[channels].iloc[0].to_numpy(float),rtol=0,atol=1e-12):bad.append(k)
print('duplicate rows',int(duplicate.sum()),'conflicting physical keys',len(bad))
assert not bad,bad[:5]
D=D.drop_duplicates(key,keep='first')
D=D[D.outlier_flag_1==0]
count=D.groupby(['reference_no','instrument']).size().unstack('instrument',fill_value=0)
rows=[]
for a,b in combinations(count.columns,2):
 ids=count.index[(count[a]>=2)&(count[b]>=2)]
 if len(ids)<100:continue
 g=D[D.reference_no.isin(ids)].drop_duplicates('reference_no')
 rows.append(dict(A=int(a),B=int(b),materials=len(ids),populations=int(g.population.nunique()),season_counts={str(k):int(v) for k,v in g.season.value_counts().items()},temperature_counts={str(k):int(v) for k,v in D[D.reference_no.isin(ids)].temp.value_counts().items()}))
rows=sorted(rows,key=lambda r:(-r['materials'],r['A'],r['B']))
(O/'MANGO_PAIRING_AUDIT.json').write_text(json.dumps(dict(status='STRUCTURE_CHECKED_NO_MODELS',duplicate_rows=int(duplicate.sum()),duplicate_record_conflicts=len(bad),eligible_pairs=rows),indent=2),encoding='utf-8')
print('PAIRS',json.dumps(rows[:8],indent=2))
D.iloc[:,:18].to_csv(O/'MANGO_DEDUPLICATED_STRUCTURE.csv',index=False)


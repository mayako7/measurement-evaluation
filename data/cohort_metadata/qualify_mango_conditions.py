from pathlib import Path
import pandas as pd,json,numpy as np
from itertools import combinations
O=Path(__file__).resolve().parent
D=pd.read_csv(O/'external_data/MangoDMC_NIR_Data_v4.csv',usecols=list(range(18)),low_memory=False)
conflict=set()
for key in ['cultivar','date']:
 conflict|=set(D.groupby('reference_no')[key].nunique().loc[lambda x:x>1].index)
D=D[~D.reference_no.isin(conflict)]
D=D[D.temp.isin(['low','mid','high'])].copy()
D['condition']=D.instrument.astype(str)+'_'+D.temp
count=D.groupby(['reference_no','condition']).size().unstack(fill_value=0)
rows=[]
for a,b in combinations(count.columns,2):
 if a.split('_')[1]!=b.split('_')[1]:continue
 ids=count.index[(count[a]>=2)&(count[b]>=2)]
 if len(ids)<100:continue
 g=D[D.reference_no.isin(ids)].drop_duplicates('reference_no')
 rows.append(dict(A=a,B=b,n=len(ids),pops=g.population.nunique(),seasons=g.season.value_counts().to_dict()))
rows=sorted(rows,key=lambda r:(-r['n'],r['A'],r['B']))
print('PAIRED AT SAME KNOWN TEMPERATURE',json.dumps(rows[:8],indent=2,default=int))
available=[]
for inst,g in D.groupby('instrument'):
 c=g.groupby(['reference_no','temp']).size().unstack(fill_value=0)
 if set(['low','mid','high'])<=set(c.columns):
  ids=c.index[(c[['low','mid','high']]>=2).all(1)];h=g[g.reference_no.isin(ids)].drop_duplicates('reference_no')
  available.append(dict(instrument=int(inst),n=len(ids),pops=int(h.population.nunique()),seasons=h.season.value_counts().to_dict()))
print('THREE TEMP COMPLETE',json.dumps(sorted(available,key=lambda r:-r['n'])[:5],indent=2,default=int))
(O/'MANGO_KNOWN_CONDITION_AUDIT.json').write_text(json.dumps(dict(conflicting_metadata_ids=sorted(map(int,conflict)),same_temperature_instrument_pairs=rows,three_temperature_cohorts=available),indent=2,default=int),encoding='utf-8')


"""Compare complete fresh output tables to frozen expected tables in the package."""
from pathlib import Path
import argparse,json
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--nonlinear',type=Path,default=Path('results/nonlinear'));p.add_argument('--linkage',type=Path,default=Path('results/linkage'));p.add_argument('--out',type=Path,default=Path('results/EXPECTED_TABLE_CHECK.json'));a=p.parse_args();rows=[]
for folder,prefix,files in [(a.nonlinear,'nonlinear',['ACQUISITION_CONTEXTS.csv','RF_INVARIANCE.csv','RBF_SELECTIONS.csv']),(a.linkage,'linkage',['ACQUISITION_CONTEXTS.csv','TRAINING_ACTION_CHOICES.csv','LINKAGE_SUMMARY.csv'])]:
 for name in files:
  got=pd.read_csv(folder/name);expected=pd.read_csv(a.data_dir/'expected'/f'{prefix}_{name}');pd.testing.assert_frame_equal(got,expected,check_exact=False,rtol=1e-12,atol=1e-12);rows.append({'analysis':prefix,'file':name,'rows':len(got),'columns':len(got.columns),'status':'PASS'})
a.out.parent.mkdir(parents=True,exist_ok=True);result={'status':'PASS','comparisons':rows,'tolerance':{'relative':1e-12,'absolute':1e-12},'note':'Expected tables are verification targets only; fitting and selection commands never read them.'};a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

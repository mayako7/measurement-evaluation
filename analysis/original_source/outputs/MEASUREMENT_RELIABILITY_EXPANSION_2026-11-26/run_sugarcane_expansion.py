"""Range-matched retrospective action test using actual MicroNIR triplicates."""
from pathlib import Path
import json,sys,numpy as np,pandas as pd
import replay_core as core
from run_raman_expansion import run_system
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
FILES={'LabSpec4':'Labspec.CSV','NIRscanNano':'Nirscan_nano.CSV','F750':'F750.CSV','Scio':'Scio.CSV','Tellspec':'Tellspec.CSV','MicroNIR2200':'2200.CSV'}
def load():
 p=ROOT/'work/data/ext3_screening/cand2_sugarcane/extracted_raw';ref=pd.read_csv(p/'References.csv',sep=';');tasks=['TS','CP','ADF','IVOMD'];ref[tasks]=ref[tasks].apply(pd.to_numeric,errors='coerce');keep=np.isfinite(ref[tasks].to_numpy(float)).all(1)
 ids=np.asarray(ref.Sample.astype(str).to_numpy()[keep],dtype=str);Y=ref[tasks].to_numpy(float)[keep];assert len(ids)==57
 names={**FILES,**{f'R{i}':f'R{i}_1700.CSV' for i in [1,2,3]}};data={};hashes={str((p/'References.csv').relative_to(ROOT)):core.sha(p/'References.csv')}
 for name,fn in names.items():
  d=pd.read_csv(p/fn,sep=';');assert np.array_equal(d.iloc[:,0].astype(str).to_numpy(),ref.Sample.astype(str).to_numpy());w=np.asarray([float(c) for c in d.columns[1:]]);X=d.iloc[:,1:].to_numpy(float)[keep];assert np.all(np.diff(w)>0) and np.isfinite(X).all();data[name]=(w,X);hashes[str((p/fn).relative_to(ROOT))]=core.sha(p/fn)
 assert len({hashes[str((p/f'R{i}_1700.CSV').relative_to(ROOT))] for i in [1,2,3]})==3
 return ids,Y,tasks,data,hashes
def main(seed=20261029):
 ids,Y,tasks,data,hashes=load();destination=OUT if seed==20261029 else OUT/'sensitivity'/f'action_{seed}';destination.mkdir(parents=True,exist_ok=True);parts=[];records=[];combined={};plans={};grids={}
 for j,b in enumerate(FILES):
  wa=data['R1'][0];wb=data[b][0];lo=max([data[n][0][0] for n in ['R1','R2','R3',b]]);hi=min([data[n][0][-1] for n in ['R1','R2','R3',b]]);grid=wa[(wa>=lo)&(wa<=hi)];assert len(grid)>=15
  def interp(name):
   w,X=data[name];assert grid.min()>=w.min() and grid.max()<=w.max();return np.vstack([np.interp(grid,w,row) for row in X])
  A=np.stack([interp('R1'),interp('R2'),interp('R3')],axis=1);B=interp(b);assert np.max(np.abs(A[:,0]-A[:,1]))>1e-5
  scans={'MicroNIR1700':[x for x in A],b:[x[None] for x in B]};core.NAMES=list(scans);core.REPEATED=['MicroNIR1700'];core.TASKS=tasks
  sub=destination/'sc_parts'/str(j);run_system('SC',ids,Y,scans,grid,hashes,fold_seed=seed,outputdir=sub)
  rec=json.loads((sub/'SC_EXPANSION_FIT_RECORD.json').read_text());records.append(dict(B=b,range_nm=[float(grid.min()),float(grid.max())],n_channels=len(grid),record=str(sub.relative_to(OUT))))
  for stem in ['ACTION_FOLD_METRICS','TRAINING_POLICY_FEATURES']:parts.append((stem,pd.read_csv(sub/f'SC_{stem}.csv')))
  z=np.load(sub/'SC_ALL_ACTION_OOF.npz');combined.update({k:z[k] for k in z.files if '__' in k});base={k:z[k] for k in ['ids','Y_raw','folds']};grids['grid__'+b]=grid
  q=np.load(sub/'SC_SCAN_INDEX_PLANS.npz')
  for k in q.files:
   if k=='ids':continue
   if k in plans:np.testing.assert_array_equal(plans[k],q[k])
   else:plans[k]=q[k]
 for stem in ['ACTION_FOLD_METRICS','TRAINING_POLICY_FEATURES']:pd.concat([d for s,d in parts if s==stem],ignore_index=True).to_csv(destination/f'SUGARCANE_{stem}.csv',index=False)
 np.savez_compressed(destination/'SUGARCANE_ALL_ACTION_OOF.npz',**base,**combined,**grids);np.savez_compressed(destination/'SUGARCANE_SCAN_INDEX_PLANS.npz',ids=ids,**plans)
 summary=dict(status='COMPLETE',family='SUGARCANE',n_materials=len(ids),tasks=tasks,instruments=['MicroNIR1700',*FILES],repeat_capable=['MicroNIR1700'],directed_contexts=len(FILES),fold_seed=seed,source_hashes=hashes,source_hashes_unchanged=all(core.sha(ROOT/k)==v for k,v in hashes.items()),parts=records,protocol_sha256=core.sha(OUT/'SUGARCANE_ACTION_PROTOCOL.json'),source_code_sha256=core.sha(__file__))
 (destination/'SUGARCANE_EXPANSION_FIT_RECORD.json').write_text(json.dumps(summary,indent=2)+'\n');print('SUGARCANE COMPLETE',seed,flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 20261029)

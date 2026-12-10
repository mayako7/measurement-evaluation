from pathlib import Path
import sys,json,hashlib,numpy as np,pandas as pd
import replay_core as core
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def load_libs():
 cache=OUT/'LIBS_SCAN_CACHE.npz';manifest=OUT/'LIBS_RAW_INDEX.json'
 if cache.exists() and manifest.exists():
  info=json.loads(manifest.read_text());d=np.load(cache);assert core.sha(cache)==info['cache_sha256']
  core.NAMES=info['conditions'];core.REPEATED=info['conditions'];core.TASKS=info['tasks']
  scans={c:[d[f'{ci}_{i}'] for i in range(len(d['ids']))] for ci,c in enumerate(core.NAMES)}
  return d['ids'],d['labels'],scans,d['grid'],info['source_hashes']
 pool=ROOT/'work/results/s1_energy_pool.json';metadata=ROOT/'work/data/libs_metadata.xlsx';raw=ROOT/'work/data/s1_raw';b=json.loads(pool.read_text());cells=list(b['files']);sets=[]
 available={c:{k:[f for f in ff if (raw/f).is_file()] for k,ff in b['files'][c].items()} for c in cells}
 for c in cells:sets.append({k for k,v in available[c].items() if v})
 ids=sorted(set.intersection(*sets));df=pd.read_excel(metadata);df=df[df['PELLET NAME'].notna()].copy();df['KEY']=df['PELLET NAME'].astype(str).str.strip().str.upper();tasks=['Na2O','K2O','P2O5'];labels=df.drop_duplicates('KEY').set_index('KEY')[tasks].apply(pd.to_numeric,errors='coerce')
 ids=[k for k in ids if k in labels.index and labels.loc[k].notna().all()];assert len(ids)==150
 grid=np.arange(240.,880.,.25)+.125;scans={};files=[];hashes={str(p.relative_to(ROOT)):core.sha(p) for p in [pool,metadata]}
 for c in cells:
  blocks=[]
  for i,k in enumerate(ids):
   rel=available[c][k][0];path=raw/rel
   with path.open(encoding='utf-8',errors='replace') as h:
    header={};skip=0
    for line in h:
     if line.split(',')[0].strip().lower().startswith('wave'):columns=line.strip().split(',');break
     key,_,value=line.split(',')[0].partition(':');header[key.strip()]=value.strip();skip+=1
   frame=pd.read_csv(path,skiprows=skip);array=frame.to_numpy(float);wave=array[:,0];X=array[:,1:].T
   assert wave.min()<=240 and wave.max()>=880 and np.isfinite(X).all() and len(X)>=2
   keep=(wave>=240)&(wave<880);bins=np.floor((wave[keep]-240)/.25).astype(int);count=np.bincount(bins,minlength=len(grid));present=count>0
   reduced=np.vstack([np.interp(np.arange(len(grid)),np.flatnonzero(present),np.bincount(bins,weights=row[keep],minlength=len(grid))[present]/count[present]) for row in X]).astype(np.float32)
   assert reduced.shape==(len(X),len(grid)) and np.isfinite(reduced).all()
   blocks.append(reduced);rr=str(path.relative_to(ROOT));hashes[rr]=core.sha(path);files.append(dict(condition=c,material=k,file=rr,integrations=columns[1:],header=header))
  scans[c]=blocks;print('LOADED LIBS',c,len(blocks),'materials',flush=True)
 np.savez_compressed(cache,ids=np.asarray(ids),labels=labels.loc[ids].to_numpy(float),grid=grid,**{f'{ci}_{i}':a for ci,c in enumerate(cells) for i,a in enumerate(scans[c])})
 manifest.write_text(json.dumps(dict(status='COMPLETE',conditions=cells,tasks=tasks,source_hashes=hashes,files=files,cache_sha256=core.sha(cache),metadata_note='Sequential ablation integrations; no independent-preparation or equal-operating-cost claim'),indent=2)+'\n')
 core.NAMES=cells;core.REPEATED=cells;core.TASKS=tasks
 return np.asarray(ids),labels.loc[ids].to_numpy(float),scans,grid,hashes
if __name__=='__main__':
 from run_raman_expansion import run_system
 run_system('LIBS',*load_libs(),fold_seed=int(sys.argv[1]) if len(sys.argv)>1 else 20261029)

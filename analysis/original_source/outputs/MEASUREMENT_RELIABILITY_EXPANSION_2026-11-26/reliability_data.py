from pathlib import Path
import sys,numpy as np
import replay_core as replay
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def load(family):
 if family=='RAMAN':
  ids,y,scans,grid,hashes=replay.load_raman();names=list(scans);tasks=list(replay.TASKS);groups=ids.copy()
 elif family=='LIBS':
  from load_libs_expansion import load_libs
  ids,y,scans,grid,hashes=load_libs();names=list(scans);tasks=['Na2O','K2O','P2O5'];groups=ids.copy()
 elif family=='WHEAT':
  import standalone_loaders as strong
  records={n:strong.read_sheet(*spec) for n,spec in strong.INSTRUMENTS.items()};names=list(records);ids=np.asarray(sorted(set.intersection(*[set(r['ids']) for r in records.values()])))
  assert len(ids)==248
  labelmap=dict(zip(records['A1']['ids'],records['A1']['protein']));y=np.asarray([labelmap[i] for i in ids])[:,None];tasks=['protein'];groups=ids.copy();grid=np.arange(max(r['axes'].min() for r in records.values()),min(r['axes'].max() for r in records.values())+1.,2.);assert grid[0]==850. and grid[-1]==1048.
  scans={};hashes={}
  for n,r in records.items():
   ix={v:i for i,v in enumerate(r['ids'])};scans[n]=[np.interp(grid,r['axes'],r['spectra'][ix[i]])[None] for i in ids]
   if r['has_protein']:np.testing.assert_allclose(y[:,0],[r['protein'][ix[i]] for i in ids],rtol=0,atol=1e-9)
   path=strong.WHEAT_DIR/strong.INSTRUMENTS[n][0];hashes[str(path.relative_to(ROOT))]=replay.sha(path)
 elif family=='WVAPOL':
  import standalone_loaders as c
  a,b,ys,ids,groups=c.load_wva();tasks=['LMA','WQ'];y=np.hstack([ys[t] for t in tasks]);names=['MicroNIR','NeoSpectra'];grid=np.arange(a.shape[1]);scans={n:[row[None] for row in x] for n,x in zip(names,[a,b])};hashes=dict(c.record['files'])
 else:raise ValueError(family)
 means={n:np.vstack([v.mean(0,dtype=np.float64) for v in scans[n]]) for n in names}
 return dict(family=family,ids=ids,Y=y,groups=groups,names=names,tasks=tasks,scans=scans,means=means,grid=grid,source_hashes=hashes)

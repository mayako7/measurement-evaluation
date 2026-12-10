from pathlib import Path
import json,hashlib,numpy as np
from . import core
DATA=None
def configure(path):
 global DATA
 DATA=Path(path).resolve();q=json.loads((DATA/'config.json').read_text());core.NAMES=q['conditions'];core.REPEATED=list(core.NAMES);core.TASKS=q['tasks'];core.CFG['seed']=q['seed']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_libs():
 assert DATA is not None
 info=json.loads((DATA/'libs_raw_index.json').read_text());p=DATA/'libs_scan_cache.npz';assert sha(p)==info['cache_sha256']
 with np.load(p,allow_pickle=False) as z:
  scans={c:[z[f'{ci}_{i}'] for i in range(len(z['ids']))] for ci,c in enumerate(core.NAMES)}
  return z['ids'],z['labels'],scans,z['grid'],info['source_hashes']

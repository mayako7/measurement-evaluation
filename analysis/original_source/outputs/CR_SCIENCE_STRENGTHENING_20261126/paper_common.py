from pathlib import Path
import sys,json,hashlib,numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];BASE=OUT.parent/'MEASUREMENT_RELIABILITY_EXPANSION_2026-11-26'
sys.path.insert(0,str(BASE))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def csv(p,rows):pd.DataFrame(rows).to_csv(p,index=False,float_format='%.15g')
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def cfg():return json.loads((OUT/'STRENGTHENING_PROTOCOL.json').read_text(encoding='utf-8'))

from pathlib import Path
import sys,subprocess,json,time
OUT=Path(__file__).resolve().parent;cfg=json.loads((OUT/'ROBUSTNESS_PROTOCOL.json').read_text())
def main(mode):
 records=[]
 if mode=='reliability':jobs=[('run_reliability.py',[family,str(seed)]) for seed in cfg['reliability_seeds'] for family in ['RAMAN','LIBS','WHEAT','WVAPOL']]
 elif mode=='sugarcane':jobs=[('run_sugarcane_expansion.py',[str(seed)]) for seed in cfg['action_fold_seeds']]
 else:jobs=[(script,[str(seed)]) for seed in cfg['action_fold_seeds'] for script in ['run_raman_expansion.py','load_libs_expansion.py']]
 for script,args in jobs:
  label=script+'_'+'_'.join(args);log=OUT/'sensitivity_logs'/(label+'.log');log.parent.mkdir(exist_ok=True)
  begin=time.time()
  with log.open('w') as h:r=subprocess.run([sys.executable,str(OUT/script),*args],stdout=h,stderr=subprocess.STDOUT)
  records.append(dict(script=script,args=args,returncode=r.returncode,seconds=time.time()-begin,log=str(log.relative_to(OUT))))
  (OUT/f'ROBUSTNESS_{mode}_STATE.json').write_text(json.dumps(dict(status='RUNNING',jobs=records),indent=2)+'\n')
  print('SENSITIVITY',mode,label,'exit',r.returncode,'seconds',round(time.time()-begin,1),flush=True)
  if r.returncode:raise RuntimeError('Sensitivity failed; inspect '+str(log))
 (OUT/f'ROBUSTNESS_{mode}_STATE.json').write_text(json.dumps(dict(status='COMPLETE',jobs=records),indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])

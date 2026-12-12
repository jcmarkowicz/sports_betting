"""Train closing models sequentially on one GPU; preserve per-run logs."""
import json, os, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
os.chdir(root)
manifest=Path('Data/feature_regeneration/2026-12-04/manifest.json')
if not manifest.exists(): raise RuntimeError('Regeneration must complete first')
env=os.environ.copy();env['PYTHONPATH']=str(root/'src')
status=[]
for market in ('close1','close2'):
 for train, evaluation in [('train','val'),('train+val','test')]:
  name=f"{market}_{train.replace('+','')}_{evaluation}"
  output=root/'Data/saved_models/autogluon'/market/'extreme_quality'/f"{train.replace('+','')}_{evaluation}"
  if (output/'completion.json').exists():
   print(f'Already completed {name}',flush=True)
   continue
  log=manifest.parent/f'{name}.log'
  config=dict(odds=market, train_set=train, eval_set=evaluation, quality='extreme_quality', skip_importance=True)
  command=[sys.executable,'-c', 'from ufc_betting.Models.AutoGluon.train import main; main('+repr(config)+')']
  print(f'Starting {name}',flush=True)
  with log.open('w') as stream:
   result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
  status.append(dict(run=name,exit_code=result.returncode,log=str(log)))
  (manifest.parent/'training_status.json').write_text(json.dumps(status,indent=2))
  if result.returncode: raise RuntimeError(f'{name} failed; see {log}')
  print(f'Completed {name}',flush=True)

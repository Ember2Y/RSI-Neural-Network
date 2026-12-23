"""Final three-way test comparison using frozen V3 Baseline, Random and GEPA strategies."""
import json, math, statistics
from pathlib import Path
import torch
from common import ROOT, Strategy, read_json, write_json, initial_strategy
from data import VerifiedFashionMNIST, tensors
from experiments.formal_core import train
from experiments.run_formal_final import test_checkpoint
BASE=ROOT/'results'/'random_search'/'final_comparison'; BASE.mkdir(parents=True,exist_ok=True); SEEDS=(42,43,44,45,46);EPOCHS=20
random_summary=read_json(ROOT/'results/random_search/formal_20epoch_seed_424242/summary.json');gepa=read_json(ROOT/'results/formal_v3/review/20epoch/selection.json')['candidate'];groups={'Baseline':initial_strategy().to_dict(),'Random Search':random_summary['best_record']['candidate'],'GEPA-RSI':gepa}
def run():
 if (BASE/'frozen_protocol.json').exists(): protocol=read_json(BASE/'frozen_protocol.json')
 else:
  protocol={'groups':groups,'epochs':EPOCHS,'seeds':list(SEEDS),'random_search_summary':str(ROOT/'results/random_search/formal_20epoch_seed_424242/summary.json'),'gepa_selection_summary':str(ROOT/'results/formal_v3/review/20epoch/selection.json'),'test_data_used_for_selection':False,'selection_frozen_before_test':True};write_json(BASE/'frozen_protocol.json',protocol)
 ds=tensors(VerifiedFashionMNIST(ROOT/'data',train=True,download=False)); test=tensors(VerifiedFashionMNIST(ROOT/'data',train=False,download=False)); rec=[]
 for label,c in groups.items():
  for seed in SEEDS:
   p=BASE/label.replace(' ','_')/f'seed_{seed}'/'result.json';p.parent.mkdir(parents=True,exist_ok=True)
   if p.exists(): r=read_json(p)
   elif label=='Baseline':
    old=ROOT/'results/formal_v3/final/training'/f'20_ca92ee36be61d067'/f'seed_{seed}'/'result.json'
    if not old.exists(): raise RuntimeError(f'Missing existing V3 Baseline {old}')
    r=read_json(old);write_json(p,r)
   elif label=='GEPA-RSI':
    old=ROOT/'results/formal_v3/final/training'/f'20_0bb28945686b7eb3'/f'seed_{seed}'/'result.json'
    if not old.exists(): raise RuntimeError(f'Missing existing V3 GEPA {old}')
    r=read_json(old);write_json(p,r)
   else:
    tr=train(c,ds,None,EPOCHS,seed,p.parent,final=True);r={**tr,**test_checkpoint(tr,test),'experiment':label};write_json(p,r)
   if 'test_accuracy' not in r: raise RuntimeError(f'No test result in {p}')
   r=dict(r);r['experiment']=label;rec.append(r)
 out={'status':'completed','records':rec,'groups':{},'selection_frozen_before_test':True,'test_data_used_for_selection':False,'epochs':EPOCHS,'seeds':list(SEEDS)}
 for label in groups:
  rows=[r for r in rec if r['experiment']==label]; vals=[r['test_accuracy'] for r in rows];out['groups'][label]={'accuracy_mean':statistics.mean(vals),'accuracy_sample_sd':statistics.stdev(vals),'loss_mean':statistics.mean(r['test_loss'] for r in rows)}
 for label in ('Random Search','GEPA-RSI'):
  d=[g-r for g,r in zip([r['test_accuracy'] for r in rec if r['experiment']==label],[r['test_accuracy'] for r in rec if r['experiment']=='Baseline'])];m=statistics.mean(d);sd=statistics.stdev(d);h=2.7764451051977987*sd/math.sqrt(5);out['groups'][label].update({'paired_differences_vs_baseline':d,'mean_difference_vs_baseline':m,'difference_sample_sd_vs_baseline':sd,'confidence_interval_95_vs_baseline':[m-h,m+h]})
 write_json(BASE/'summary.json',out);print(json.dumps(out['groups'],ensure_ascii=False,indent=2))
if __name__=='__main__':run()

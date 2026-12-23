"""Epoch convergence study. Eight fresh, serial FP32 trainings, no GEPA search."""
import json, statistics
from pathlib import Path
import torch
from common import ROOT, read_json, write_json, initial_strategy, Strategy
from data import VerifiedFashionMNIST, tensors
from experiments.formal_core import train
BASE=ROOT/'results/formal_epoch_study'; EPOCHS=(20,30,40,50); SEED=42
V3=read_json(ROOT/'results/formal_v3/final/frozen_protocol.json')
BASELINE=V3['baseline']; RSI=read_json(ROOT/'results/formal_v3/review/20epoch/selection.json')['candidate']
SPLIT=read_json(ROOT/'results/formal_v2/summary/split.json')
def run():
 BASE.mkdir(parents=True,exist_ok=True)
 if (BASE/'summary.json').exists(): return read_json(BASE/'summary.json')
 ds=VerifiedFashionMNIST(ROOT/'data',train=True,download=False); tr=tensors(ds,torch.tensor(SPLIT['train_indices'])); va=tensors(ds,torch.tensor(SPLIT['validation_indices']))
 rows=[]
 write_json(BASE/'protocol.json',{'groups':{'Baseline':BASELINE,'RSI':RSI},'epochs':list(EPOCHS),'seed':SEED,'split_id':SPLIT['split_id'],'train_size':48000,'validation_size':12000,'test_data_used':False,'fresh_training_per_epoch':True})
 for label,c in [('Baseline',BASELINE),('RSI',RSI)]:
  for ep in EPOCHS:
   p=BASE/'training'/label/f'epoch_{ep}'
   if (p/'result.json').exists(): result=read_json(p/'result.json')
   else: result=train(c,tr,va,ep,SEED,p,final=False)
   rows.append({'group':label,'epochs':ep,'candidate':c,'result':result})
 summary={'status':'completed','records':rows,'groups':{},'epochs':list(EPOCHS),'seed':SEED,'split_id':SPLIT['split_id'],'test_data_used':False,'real_training_count':len(rows),'selection_rule':'No epoch selected using test data. Curves are descriptive.'}
 for label in ('Baseline','RSI'):
  rs=[r for r in rows if r['group']==label]; all_epochs=[]
  for r in rs:
   h=r['result']['training_history']; best=max(h,key=lambda x:x['val_accuracy']); all_epochs.append({'trained_epochs':r['epochs'],'final_validation_accuracy':r['result']['validation_accuracy'],'final_validation_loss':r['result']['validation_loss'],'best_validation_accuracy':best['val_accuracy'],'best_epoch':best['epoch'],'final_train_accuracy':h[-1]['train_accuracy'],'final_train_loss':h[-1]['train_loss'],'training_time':r['result']['training_time'],'peak_gpu_bytes':r['result']['peak_gpu_bytes']})
  summary['groups'][label]=all_epochs
 write_json(BASE/'summary.json',summary); return summary
if __name__=='__main__': print(json.dumps(run(),ensure_ascii=False,indent=2))

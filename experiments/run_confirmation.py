"""Frozen supplementary holdout evaluation for Baseline, Random Search and GEPA."""
import json, math, statistics
from pathlib import Path
import torch
from common import ROOT, Strategy, read_json, write_json, initial_strategy
from data import VerifiedFashionMNIST, tensors
from experiments.formal_core import train
from model import MLP, select_device
from torch.utils.data import DataLoader
BASE=ROOT/'results'/'confirmation'; MAN=read_json(BASE/'supplementary_split.json'); EPOCHS=20; SEEDS=(42,43,44,45,46)
GEPA=read_json(ROOT/'results/formal_v3/review/20epoch/selection.json')['candidate']; RANDOM=read_json(ROOT/'results/random_search/formal_20epoch_seed_424242/summary.json')['best_record']['candidate']; BASELINE=initial_strategy().to_dict()
def eval_checkpoint(tr,test):
 state=torch.load(tr['checkpoint'],map_location='cpu',weights_only=False);d=select_device();m=MLP(Strategy.parse(tr['candidate'])).to(d);m.load_state_dict(state['model']);m.eval();correct=0;loss=0;n=0
 with torch.no_grad():
  for x,y in DataLoader(test,batch_size=256,shuffle=False,num_workers=0):
   x,y=x.to(d),y.to(d);z=m(x);loss+=torch.nn.functional.cross_entropy(z,y,reduction='sum').item();correct+=(z.argmax(1)==y).sum().item();n+=len(y)
 del m;torch.cuda.empty_cache();return {'accuracy':correct/n,'loss':loss/n,'size':n}
def run():
 ds=VerifiedFashionMNIST(ROOT/'data',train=True,download=False);tr=tensors(ds,torch.tensor(MAN['training_indices']));hold=tensors(ds,torch.tensor(MAN['supplementary_indices'])); groups={'Baseline':BASELINE,'Random Search':RANDOM,'GEPA-RSI':GEPA}; rec=[]
 write_json(BASE/'frozen_strategies.json',{'status':'frozen_before_evaluation','groups':groups,'epochs':EPOCHS,'seeds':list(SEEDS),'split_id':MAN['split_id'],'test_data_used':False,'historical_overlap_status':MAN['historical_overlap_status']})
 for label,c in groups.items():
  for seed in SEEDS:
   p=BASE/'training'/label.replace(' ','_')/f'seed_{seed}'/'result.json';p.parent.mkdir(parents=True,exist_ok=True)
   if p.exists():r=read_json(p)
   else:
    x=train(c,tr,None,EPOCHS,seed,p.parent,final=True);r={**x,**eval_checkpoint(x,hold),'experiment':label};write_json(p,r)
   rec.append(r)
 out={'status':'completed','groups':{},'records':rec,'split_id':MAN['split_id'],'selection_frozen_before_use':True,'test_data_used':False,'holdout_label':'supplementary validation set, not independent confirmation set','epochs':EPOCHS}
 for label in groups:
  a=[r['accuracy'] for r in rec if r['experiment']==label];out['groups'][label]={'accuracy_mean':statistics.mean(a),'accuracy_sample_sd':statistics.stdev(a),'loss_mean':statistics.mean([r['loss'] for r in rec if r['experiment']==label]),'seeds':list(SEEDS)}
 write_json(BASE/'summary.json',out);print(json.dumps(out['groups'],ensure_ascii=False,indent=2))
if __name__=='__main__':run()

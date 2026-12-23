"""V3 study. Serial FP32 training, frozen validation-only selection, shared A/C search."""
import json, math, statistics, time, sys
from pathlib import Path
from common import ROOT, Strategy, initial_strategy, read_json, write_json, changes, utc_now
from data import VerifiedFashionMNIST, tensors
from experiments.formal_core import train
from experiments.run_formal_final import test_checkpoint
from feedback import build_feedback
from run_rsi import AuditCallback, OBJECTIVE, BACKGROUND
from api_client import GatewayClient
from gepa.optimize_anything import optimize_anything, GEPAConfig, EngineConfig, ReflectionConfig
import torch
BASE=ROOT/'results'/'formal_v3'
BASE.mkdir(parents=True,exist_ok=True)
SPLIT=read_json(ROOT/'results/formal_v2/summary/split.json')
INITIAL=read_json(ROOT/'results/formal_v2/summary/selected_strategy.json')['candidate']
BASELINE=initial_strategy().to_dict()
def bundle():
 ds=VerifiedFashionMNIST(ROOT/'data',train=True,download=False)
 return tensors(ds,torch.tensor(SPLIT['train_indices'])),tensors(ds,torch.tensor(SPLIT['validation_indices']))
def pilot():
 tr,va=bundle(); results=[]
 for ep in (10,20):
  path=BASE/'pilot'/f'{ep}epoch'/'result.json'
  if path.exists(): r=read_json(path)
  else:
   r=train(INITIAL,tr,va,ep,42,path.parent);write_json(path,r)
  h=r['training_history']; ok=all(math.isfinite(x['train_loss']) and math.isfinite(x['val_loss']) for x in h) and h[-1]['train_loss']<h[0]['train_loss'] and h[-1]['val_loss']<h[0]['val_loss']
  results.append({'epochs':ep,'validation_accuracy':r['validation_accuracy'],'validation_loss':r['validation_loss'],'training_time':r['training_time'],'peak_gpu_bytes':r['peak_gpu_bytes'],'finite_and_decreasing_loss':ok})
 summary={'status':'completed','results':results,'split_id':SPLIT['split_id'],'initial_candidate':INITIAL,'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'gate_passed':all(x['finite_and_decreasing_loss'] and x['peak_gpu_bytes']<torch.cuda.get_device_properties(0).total_memory for x in results)}
 write_json(BASE/'pilot'/'summary.json',summary);print('PILOT',json.dumps(summary),flush=True)
class Evaluator:
 def __init__(self,tr,va,ep,run,budget): self.train,self.val,self.epochs,self.run_dir,self.budget=tr,va,ep,run,budget;self.records=[];self.training_evaluations=0;self.best_record=None
 def evaluate(self,candidate,parent=None,reflection_feedback=None):
  r={'iteration':len(self.records)+1,'new_version':f'V{len(self.records)}','parent_version':parent['new_version'] if parent else None,'candidate':None,'validation_accuracy':None,'validation_loss':None,'training_time':0.,'training_history':[],'seed':42,'split_id':SPLIT['split_id'],'trained':False,'accepted':False,'is_historical_best':False,'parameter_changes':{},'reflection_feedback':reflection_feedback,'error':None}
  try:
   strategy=Strategy.parse(candidate);r['candidate']=strategy.to_dict()
   if parent:r['parameter_changes']=changes(parent['candidate'],r['candidate'])
  except (ValueError,TypeError) as e:r['error']='Invalid candidate: '+str(e)
  else:
   if self.training_evaluations>=self.budget: raise RuntimeError('training budget exhausted')
   self.training_evaluations+=1;r['training_evaluation']=self.training_evaluations;write_json(self.run_dir/'in_progress.json',r)
   try:
    r.update(train(strategy,self.train,self.val,self.epochs,42,self.run_dir/'training'/r['new_version']));r['trained']=True
   except Exception as e:
    r['error']='CUDA out of memory' if 'out of memory' in str(e).lower() else type(e).__name__+': '+str(e)[:400]
   if r['trained']:
    best=self.best_record is None or r['validation_accuracy']>self.best_record['validation_accuracy'];r['accepted']=r['is_historical_best']=best
    if best:self.best_record=r
  r['feedback']=build_feedback(r);r['score']=r['validation_accuracy'] if r['trained'] else 0.;self.records.append(r)
  write_json(self.run_dir/f"candidate_{r['iteration']:03}.json",r);write_json(self.run_dir/'evaluations.json',self.records);(self.run_dir/'in_progress.json').unlink(missing_ok=True)
  return r['score'],r['feedback']
def search(ep,budget):
 run=BASE/f'search_{ep}';run.mkdir(exist_ok=True)
 if (run/'summary.json').exists():return read_json(run/'summary.json')
 if (run/'evaluations.json').exists():raise RuntimeError('Partial search saved. Investigate before restarting to avoid overwriting historical records.')
 tr,va=bundle();ev=Evaluator(tr,va,ep,run,budget);cb=AuditCallback(ev,run);client=GatewayClient();memo={};start=time.perf_counter()
 try:
  def evaluate(c):
   try:key=Strategy.parse(c).fingerprint()
   except (ValueError,TypeError):key=str(c)
   if key not in memo:memo[key]=ev.evaluate(c,parent=cb.parent,reflection_feedback=cb.reflection)
   return memo[key]
  def reflection(prompt):
   msgs=[{'role':'user','content':prompt}] if isinstance(prompt,str) else list(prompt)
   prior=[{'candidate':r['candidate'],'validation_accuracy':r['validation_accuracy'],'validation_loss':r['validation_loss']} for r in ev.records if r['trained']]
   msgs.append({'role':'user','content':'Propose a distinct valid JSON strategy. Previous measured candidates: '+json.dumps(prior)})
   return client.call_model(msgs)
  cfg=GEPAConfig(engine=EngineConfig(max_candidate_proposals=100,parallel=False,max_workers=1,cache_evaluation=True,candidate_selection_strategy='current_best',seed=2026,run_dir=str(run/'gepa_state'),use_cloudpickle=False,raise_on_exception=True),reflection=ReflectionConfig(reflection_lm=reflection,reflection_minibatch_size=1),callbacks=[cb],stop_callbacks=lambda state:ev.training_evaluations>=budget)
  result=optimize_anything(seed_candidate=Strategy.parse(INITIAL).to_json(),evaluator=evaluate,objective=OBJECTIVE,background=BACKGROUND.replace('exactly 2 epochs',f'exactly {ep} epochs'),config=cfg)
  if ev.training_evaluations!=budget or not ev.best_record:raise RuntimeError('Search did not reach budget or has no successful candidates')
  summary={'status':'completed','epochs':ep,'search_seed':2026,'candidate_seed':42,'real_training_attempts':ev.training_evaluations,'successful':sum(r['trained'] for r in ev.records),'failed':sum(bool(r.get('training_evaluation')) and not r['trained'] for r in ev.records),'api_request_counts':client.counts,'gepa_metric_calls':result.total_metric_calls,'reflection_proposals':len(cb.events),'best_record':ev.best_record,'search_wall_time':time.perf_counter()-start,'split_id':SPLIT['split_id']}
  write_json(run/'summary.json',summary);print('SEARCH_DONE',ep,summary['best_record']['validation_accuracy'],flush=True);return summary
 except Exception as e:
  write_json(run/'failure.json',{'type':type(e).__name__,'message':str(e).replace(client.api_key,'[REDACTED]'),'api_request_counts':client.counts,'real_training_attempts':ev.training_evaluations});raise
 finally:client.close()
def review(ep):
 summary=read_json(BASE/f'search_{ep}'/'summary.json');best=summary['best_record']['candidate'];tr,va=bundle(); rows=[]
 # Includes independent fresh training for both fixed seeds, even if search candidate equals initial.
 for label,c in [('initial',INITIAL),('search_best',best)]:
  for seed in (42,43):
   p=BASE/'review'/f'{ep}epoch'/label/f'seed_{seed}'/'result.json'
   if p.exists():r=read_json(p)
   else:r=train(c,tr,va,ep,seed,p.parent);write_json(p,r)
   rows.append({'label':label,'seed':seed,'validation_accuracy':r['validation_accuracy'],'validation_loss':r['validation_loss'],'candidate':c,'training_time':r['training_time'],'peak_gpu_bytes':r['peak_gpu_bytes']})
 means={label:statistics.mean(r['validation_accuracy'] for r in rows if r['label']==label) for label in ('initial','search_best')}
 chosen='search_best' if means['search_best']>means['initial'] else 'initial'
 result={'epochs':ep,'rows':rows,'mean_validation_accuracy':means,'chosen':chosen,'candidate':best if chosen=='search_best' else INITIAL,'rule':'highest mean validation accuracy over seeds 42 and 43, tie initial','test_data_used':False}
 write_json(BASE/'review'/f'{ep}epoch'/'selection.json',result);return result
def final():
 selections={ep:read_json(BASE/'review'/f'{ep}epoch'/'selection.json') for ep in (10,20)}
 protocol={'groups':{'A':{'search_epochs':10,'final_epochs':10},'B':{'search_epochs':20,'final_epochs':20},'C':{'search_epochs':10,'final_epochs':20}},'search_sharing':'A and C use the same 10-epoch search, candidate and validation selection to isolate final epoch effect','baseline':BASELINE,'selection':selections,'seeds':[42,43,44,45,46],'frozen_before_test':True}
 path=BASE/'final'/'frozen_protocol.json'
 if path.exists() and read_json(path)!=protocol:raise RuntimeError('Frozen protocol differs')
 write_json(path,protocol)
 tr=tensors(VerifiedFashionMNIST(ROOT/'data',train=True,download=False));test=tensors(VerifiedFashionMNIST(ROOT/'data',train=False,download=False))
 # Unique candidate/final-epoch combinations are trained once. A/C share selection, B/C share baseline when final epochs match.
 combos={}
 for group,(se,fe) in {'A':(10,10),'B':(20,20),'C':(10,20)}.items():
  for label,c in [('Baseline',BASELINE),('RSI',selections[se]['candidate'])]:
   key=f"{fe}_{Strategy.parse(c).fingerprint()[:16]}";combos.setdefault(key,{'epochs':fe,'candidate':c,'uses':[]})['uses'].append([group,label])
 write_json(BASE/'final'/'unique_combinations.json',combos); results={}
 for key,item in combos.items():
  results[key]=[]
  for seed in (42,43,44,45,46):
   p=BASE/'final'/'training'/key/f'seed_{seed}'/'result.json'
   if p.exists():r=read_json(p)
   else:
    training=train(item['candidate'],tr,None,item['epochs'],seed,p.parent,final=True);r={**training,**test_checkpoint(training,test)};write_json(p,r)
   results[key].append(r)
 groups={}
 for group in ('A','B','C'):
  bk=next(k for k,v in combos.items() if [group,'Baseline'] in v['uses']);rk=next(k for k,v in combos.items() if [group,'RSI'] in v['uses'])
  b=results[bk];r=results[rk];diff=[(y['test_accuracy']-x['test_accuracy']) for x,y in zip(b,r)];mean=statistics.mean(diff);sd=statistics.stdev(diff);half=2.7764451051977987*sd/math.sqrt(5)
  groups[group]={'baseline_key':bk,'rsi_key':rk,'baseline_mean':statistics.mean(x['test_accuracy'] for x in b),'baseline_sample_sd':statistics.stdev(x['test_accuracy'] for x in b),'rsi_mean':statistics.mean(x['test_accuracy'] for x in r),'rsi_sample_sd':statistics.stdev(x['test_accuracy'] for x in r),'paired_differences':diff,'mean_difference':mean,'difference_sample_sd':sd,'confidence_interval_95':[mean-half,mean+half],'seeds':[42,43,44,45,46]}
 out={'status':'completed','groups':groups,'combinations':combos,'selection_frozen_before_test':True,'ci_method':'paired t, df=4'};write_json(BASE/'final'/'summary.json',out);print('FINAL',json.dumps(groups),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='pilot':pilot()
 elif sys.argv[1]=='full':
  if not read_json(BASE/'pilot'/'summary.json')['gate_passed']:raise RuntimeError('Pilot did not pass')
  for ep in (10,20):search(ep,12)
  for ep in (10,20):review(ep)
  final()

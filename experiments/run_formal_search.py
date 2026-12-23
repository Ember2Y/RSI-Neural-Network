"""Run three resumable official GEPA searches under the formal protocol."""
import argparse, json, statistics, time
from pathlib import Path
from gepa.optimize_anything import optimize_anything, GEPAConfig, EngineConfig, ReflectionConfig
from common import Strategy, initial_strategy, changes, read_json, write_json, utc_now
from api_client import GatewayClient, GatewayError
from feedback import build_feedback
from run_rsi import AuditCallback, OBJECTIVE, BACKGROUND
from experiments.formal_core import BASE, search_bundle, train, setup

class FormalEvaluator:
    def __init__(self,train_data,val,split,run_dir):
        self.train,self.val,self.split,self.run_dir=train_data,val,split,run_dir
        p=run_dir/"evaluations.json"
        self.records=read_json(p) if p.exists() else []
        self.best_record=max((r for r in self.records if r["trained"]),key=lambda x:x["validation_accuracy"],default=None)
        self.training_evaluations=sum(1 for r in self.records if r.get("training_evaluation"))
        self.attempts=len(self.records)
    def evaluate(self,candidate,parent=None,reflection_feedback=None):
        self.attempts+=1
        r={"iteration":self.attempts,"new_version":f"V{self.attempts-1}","parent_version":parent["new_version"] if parent else None,
           "candidate":None,"validation_accuracy":None,"validation_loss":None,"training_time":0.,"training_history":[],
           "seed":42,"split_id":self.split,"trained":False,"accepted":False,"is_historical_best":False,
           "parameter_changes":{},"reflection_feedback":reflection_feedback,"error":None}
        try:
            strategy=Strategy.parse(candidate);r["candidate"]=strategy.to_dict()
            if parent:r["parameter_changes"]=changes(parent["candidate"],r["candidate"])
        except (ValueError,TypeError) as exc:
            r["error"]="Invalid candidate JSON: "+str(exc)
        else:
            if self.training_evaluations>=12:raise RuntimeError("Real training budget exhausted")
            self.training_evaluations+=1;r["training_evaluation"]=self.training_evaluations
            # Persist intent before starting. An interrupted run resumes the same epoch checkpoint.
            write_json(self.run_dir/"in_progress.json",r)
            try:
                result=train(strategy,self.train,self.val,10,42,self.run_dir/"training"/r["new_version"])
                r.update(result);r["trained"]=True
            except RuntimeError as exc:
                r["error"]="CUDA out of memory" if "out of memory" in str(exc).lower() else "Training failed: "+str(exc)[:400]
                failure=self.run_dir/"training"/r["new_version"]/"failure.json"
                if failure.exists():r["failure_details"]=read_json(failure)
            if r["trained"]:
                best=self.best_record is None or r["validation_accuracy"]>self.best_record["validation_accuracy"]
                r["accepted"]=r["is_historical_best"]=best
                if best:self.best_record=r
        r["feedback"]=build_feedback(r)
        r["score"]=r["validation_accuracy"] if r["trained"] else 0.
        self.records.append(r)
        write_json(self.run_dir/f"candidate_{self.attempts:03}.json",r)
        write_json(self.run_dir/"evaluations.json",self.records)
        (self.run_dir/"in_progress.json").unlink(missing_ok=True)
        if self.best_record:write_json(self.run_dir/"best_config.json",self.best_record["candidate"])
        return r["score"],r["feedback"]

def run(seed):
    setup()
    pilot=read_json(BASE/"pilot/result.json")
    if not pilot["gate_passed"]: raise RuntimeError("Pilot gate failed")
    run_dir=BASE/f"search_{seed}";run_dir.mkdir(exist_ok=True)
    summary_path=run_dir/"summary.json"
    if summary_path.exists() and read_json(summary_path).get("status")=="completed":
        print("REUSE_COMPLETED_SEARCH",seed,flush=True);return read_json(summary_path)
    client=GatewayClient(); started=time.perf_counter()
    try:
        preflight=client.test_connection()
        write_json(run_dir/"api_preflight.json",preflight)
        if not preflight["chat_ok"]:raise GatewayError("API check failed "+str(preflight["errors"]))
        train_data,val,split=search_bundle()
        ev=FormalEvaluator(train_data,val,split,run_dir)
        pending_path=run_dir/"in_progress.json"
        if pending_path.exists():
            pending=read_json(pending_path)
            parent=next((r for r in ev.records if r["new_version"]==pending.get("parent_version")),None)
            if any(r["new_version"]==pending["new_version"] for r in ev.records):
                pending_path.unlink()
            else:
                if pending["new_version"]!=f"V{len(ev.records)}":
                    raise RuntimeError("Pending candidate version does not match saved evaluation records")
                ev.evaluate(pending["candidate"],parent=parent,reflection_feedback=pending.get("reflection_feedback"))
        cb=AuditCallback(ev,run_dir)
        events=run_dir/"reflection_events.json"
        if events.exists():cb.events=read_json(events)
        memo={}
        for r in ev.records:
            if r["candidate"] is not None:
                memo[Strategy.parse(r["candidate"]).fingerprint()]=(r["score"],r["feedback"])
        def evaluate(candidate):
            try:key=Strategy.parse(candidate).fingerprint()
            except (ValueError,TypeError):key=str(candidate)
            if key in memo:return memo[key]
            result=ev.evaluate(candidate,parent=cb.parent,reflection_feedback=cb.reflection)
            memo[key]=result
            return result
        def reflection(prompt):
            msgs=[{"role":"user","content":prompt}] if isinstance(prompt,str) else list(prompt)
            prior=[{"candidate":r["candidate"],"validation_accuracy":r["validation_accuracy"],"validation_loss":r["validation_loss"]} for r in ev.records if r["trained"]]
            msgs.append({"role":"user","content":"Propose a distinct valid JSON strategy. Previous measured candidates: "+json.dumps(prior)})
            return client.call_model(msgs)
        config=GEPAConfig(engine=EngineConfig(max_candidate_proposals=100,parallel=False,max_workers=1,
                            cache_evaluation=True,candidate_selection_strategy="current_best",seed=seed,
                            run_dir=str(run_dir/"gepa_state"),use_cloudpickle=False,raise_on_exception=True),
                          reflection=ReflectionConfig(reflection_lm=reflection,reflection_minibatch_size=1),
                          callbacks=[cb],stop_callbacks=lambda state:ev.training_evaluations>=12)
        background=BACKGROUND.replace("exactly 2 epochs","exactly 10 epochs")
        result=optimize_anything(seed_candidate=initial_strategy().to_json(),evaluator=evaluate,
                                 objective=OBJECTIVE,background=background,config=config)
        successful=[r for r in ev.records if r["trained"]]
        if ev.training_evaluations!=12 or not successful:raise RuntimeError("Search did not reach the 12 real training attempt budget")
        summary={"status":"completed","search_seed":seed,"candidate_training_seed":42,"split_id":split,
                 "real_training_attempts":ev.training_evaluations,"successful_trainings":len(successful),
                 "failed_trainings":sum(bool(r.get("training_evaluation")) and not r["trained"] for r in ev.records),
                 "gepa_metric_calls":result.total_metric_calls,"reflection_proposals":len(cb.events),
                 "api_request_counts":client.counts,"api_cost":{"amount":None,"reason":"Gateway did not expose pricing or invoice cost. Request counts are recorded."},
                 "search_wall_time":time.perf_counter()-started,
                 "training_time_total":sum(r["training_time"] for r in ev.records),
                 "initial_accuracy":successful[0]["validation_accuracy"],"best_accuracy":ev.best_record["validation_accuracy"],
                 "last_accuracy":successful[-1]["validation_accuracy"],
                 "mean_accuracy":statistics.mean(r["validation_accuracy"] for r in successful),
                 "best_record":ev.best_record,"best_config":ev.best_record["candidate"],
                 "peak_gpu_bytes":max(r.get("peak_gpu_bytes",0) for r in ev.records),
                 "search_epochs":10,"train_size":48000,"validation_size":12000,"model":client.model}
        write_json(summary_path,summary);return summary
    except Exception as exc:
        write_json(run_dir/"failure.json",{"timestamp_utc":utc_now(),"error_type":type(exc).__name__,
                   "error":str(exc).replace(client.api_key,"[REDACTED]"),"api_request_counts":client.counts})
        raise
    finally:client.close()

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int,choices=[2026,2027,2028])
    args=parser.parse_args()
    for seed in ([args.seed] if args.seed else [2026,2027,2028]):
        summary=run(seed);print("SEARCH_DONE",seed,summary["best_accuracy"],flush=True)

"""V4 search drivers, one real-training ledger per search."""
from pathlib import Path
import json
import math
import random
import time

from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything, _build_reflection_prompt_template
from gepa.proposer.reflective_mutation.reflection_lm import StatelessReflectionLM

from common import read_json, write_json, utc_now
from feedback import build_feedback
from run_rsi import OBJECTIVE, BACKGROUND
from experiments.v4_api import BudgetGateway
from experiments.v4_common import BASE, PROTOCOL, canonical, freeze, guard_output, obj_hash, training_job
from experiments.v4_training import train


METHODS=("Full GEPA","Global Random Search","Local Random Search","No Diagnostic Feedback","No Parent Selection")
SLUGS=dict(zip(METHODS,("full_gepa","global_random","local_random","no_diagnostic","no_parent")))
SEARCH_BUDGET=PROTOCOL["search"]["training_attempts_per_search"]
MAX_PROPOSALS=PROTOCOL["search"]["max_proposals_per_search"]
SEED=PROTOCOL["training"]["seeds"]["candidate_training"]
START=canonical(PROTOCOL["strategies"]["search_start"])


def reflected(value, low, high):
    period=2*(high-low)
    return high-abs(((value-low)%period)-(high-low))


def global_candidate(rng):
    return canonical({"learning_rate":10**rng.uniform(-4,-2),"hidden_dim":rng.choice([128,256,512]),
        "dropout":rng.uniform(0,.5),"weight_decay":rng.uniform(0,.001),
        "batch_size":rng.choice([64,128,256]),"optimizer":rng.choice(["Adam","SGD"])})


def local_candidate(parent,rng):
    child=dict(parent)
    field=rng.choice(("learning_rate","dropout","weight_decay","hidden_dim","batch_size","optimizer"))
    if field=="learning_rate":
        child[field]=10**reflected(math.log10(parent[field])+rng.uniform(-.25,.25),-4,-2)
    elif field=="dropout":
        child[field]=reflected(parent[field]+rng.uniform(-.05,.05),0,.5)
    elif field=="weight_decay":
        child[field]=reflected(parent[field]+rng.uniform(-.0001,.0001),0,.001)
    elif field=="optimizer":
        child[field]="SGD" if parent[field]=="Adam" else "Adam"
    else:
        choices=[128,256,512] if field=="hidden_dim" else [64,128,256]
        pos=choices.index(parent[field])
        child[field]=rng.choice([choices[i] for i in (pos-1,pos+1) if 0<=i<len(choices)])
    return canonical(child)


def as_text(cfg):
    return json.dumps(cfg,sort_keys=True,separators=(",",":"))


def eventsafe(obj):
    return json.loads(json.dumps(obj,default=lambda x:str(x),allow_nan=False))


class Search:
    def __init__(self, method, epochs, seed, bundle, runtime, path):
        self.method,self.epochs,self.seed,self.bundle=method,epochs,seed,bundle
        self.root=guard_output(path)
        self.job=training_job(f"{SLUGS[method]}-{epochs}-{seed}","search",runtime)
        self.rng=random.Random(seed)
        self.visible={}
        self.records=[]
        self.proposal=0
        self.parent=None
        self.detailed=method!="No Diagnostic Feedback"
        self.gateway=None
        self.gateway_fault=None
        self.events=[]
        self.start=None
        self.resume_file=self.root/"sessions.json"
        self.sessions=[]
        self.summary=self.root/"summary.json"

    def _finish_session(self,status):
        self.sessions[-1].update(status=status,finished=utc_now(),elapsed=time.perf_counter()-self.start)
        write_json(self.resume_file,self.sessions)

    def _event(self,kind,event):
        self.events.append({"event":kind,"detail":eventsafe(event)})
        write_json(self.session_dir/"events.json",self.events)

    def on_candidate_selected(self,event):
        self.parent=self._key(event["candidate"].get("current_candidate"))
        self._event("parent_selected",event)

    def on_proposal_start(self,event):
        self.proposal+=1
        if self.proposal>MAX_PROPOSALS:
            raise RuntimeError("Search proposal budget exhausted")
        self.parent=self._key(event["parent_candidate"]["current_candidate"])
        self._event("proposal_start",event)

    def on_proposal_end(self,event):
        self._event("proposal_end",event)
        for value in event["new_instructions"].values():
            key=self._key(value)
            status="invalid" if key is None else "duplicate" if key in self.visible else "new"
            self._event("proposal_status",{"proposal":self.proposal,"status":status,
                        "candidate":canonical(value) if key is not None else value})

    def on_candidate_accepted(self,event):
        self._event("gepa_accepted",event)

    def on_candidate_rejected(self,event):
        self._event("gepa_rejected",event)

    def _key(self,value):
        try:
            return obj_hash(canonical(value))
        except (ValueError,TypeError):
            return None

    def evaluate(self,value):
        key=self._key(value)
        if key is None:
            self._event("invalid_candidate",{"proposal":self.proposal,"text":value})
            return 0.0,{"validation_accuracy":None,"validation_loss":None}
        if key in self.visible:
            r=self.visible[key]
            self._event("candidate_cache_hit",{"proposal":self.proposal,"attempt":r["attempt"]})
            return r["score"],r["feedback"]
        if len(self.records)>=SEARCH_BUDGET:
            raise RuntimeError("Search attempted to exceed 12 real training slots")
        attempt=len(self.records)+1
        directory=self.root/"training"/f"attempt_{attempt:02d}"
        c=canonical(value)
        parent=self.visible.get(self.parent)
        if self.method!="Global Random Search" and attempt>1 and parent is None:
            raise RuntimeError("Missing measured parent for candidate")
        intent={"candidate":c,"attempt":attempt,"proposal":self.proposal,
                "parent_attempt":parent["attempt"] if parent else None,"seed":SEED,"epochs":self.epochs}
        freeze(directory/"intent.json",intent)
        result_file=directory/"candidate.json"
        if result_file.exists():
            r=read_json(result_file)
            if any(r[k]!=v for k,v in intent.items()):
                raise RuntimeError("Candidate history does not match replay")
        else:
            def failed(exc):
                original=directory/"failure.json"
                failure=read_json(original) if original.exists() else None
                if not failure:
                    raise exc
                return {**intent,"status":"failed","score":0.0,"error":failure["error"],
                        "training_time":failure["training_time"],"peak_gpu_bytes":failure["peak_gpu_bytes"],
                        "validation_accuracy":None,"validation_loss":None,
                        "feedback":{"validation_accuracy":None,"validation_loss":None}}
            try:
                output=train(c,*self.bundle,self.epochs,SEED,directory,job=self.job)
                r={**intent,**output,"score":output["validation_accuracy"]}
                real=build_feedback(r,detailed=True)
                r["diagnostics"]=real
                r["feedback"]= real if self.detailed else {k:r[k] for k in ("validation_accuracy","validation_loss")}
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                r=failed(exc)
            prior=max((x["score"] for x in self.records if x["status"]=="completed"),default=-1)
            r["historical_best_updated"]=r["status"]=="completed" and r["score"]>prior
            freeze(result_file,r)
        self.records.append(r)
        self.visible[key]=r
        self._event("candidate_evaluated",{"attempt":attempt,"status":r["status"],"score":r["score"]})
        if r["status"]=="failed" and (attempt==1 or "out of memory" in r["error"].lower()):
            raise RuntimeError(f"Search stopped after failed candidate {attempt}: {r['error']}")
        return r["score"],r["feedback"]

    def reflection(self, prompt):
        msgs=[{"role":"user","content":prompt}] if isinstance(prompt,str) else list(prompt)
        prior=[{k:r[k] for k in ("candidate","validation_accuracy","validation_loss")}
               for r in self.records if r["status"]=="completed"]
        msgs.append({"role":"user","content":"Propose a distinct valid JSON strategy. Previous measured candidates: "+json.dumps(prior)})
        if self.gateway_fault is not None:
            raise self.gateway_fault
        try:
            return self.gateway.chat(msgs,self.proposal)
        except Exception as exc:
            # GEPA may catch reflection exceptions and try the same call again.
            # Stop the stage after SDK retries have been exhausted.
            self.gateway_fault=RuntimeError(f"Gateway stopped at proposal {self.proposal}: {type(exc).__name__}: {exc}")
            raise self.gateway_fault from None

    def stop(self,state):
        if self.gateway_fault is not None:
            raise self.gateway_fault
        return len(self.records)>=SEARCH_BUDGET or self.proposal>=MAX_PROPOSALS

    def native(self):
        cfg=GEPAConfig(engine=EngineConfig(max_candidate_proposals=MAX_PROPOSALS,parallel=False,
                         max_workers=1,cache_evaluation=True,candidate_selection_strategy="current_best",
                         acceptance_criterion="strict_improvement",seed=self.seed,
                         run_dir=str(self.session_dir/"gepa_state"),use_cloudpickle=False,
                         raise_on_exception=True),
            reflection=ReflectionConfig(reflection_lm=self.reflection if self.gateway else None,
                         reflection_minibatch_size=1,
                         custom_candidate_proposer=self.local_proposal if self.method=="Local Random Search" else None),
            callbacks=[self],stop_callbacks=self.stop)
        return optimize_anything(seed_candidate=as_text(START),evaluator=self.evaluate,objective=OBJECTIVE,
                   background=BACKGROUND.replace("exactly 2 epochs",f"exactly {self.epochs} epochs"),config=cfg)

    def local_proposal(self,candidate,reflective_dataset,components_to_update):
        parent=canonical(candidate["current_candidate"])
        return {k:as_text(local_candidate(parent,self.rng)) for k in components_to_update}

    def global_search(self):
        planned=[]
        candidates=[]
        seen={obj_hash(START)}
        for i in range(1,MAX_PROPOSALS+1):
            c=global_candidate(self.rng)
            key=obj_hash(c); duplicate=key in seen
            planned.append({"proposal":i,"candidate":c,"duplicate":duplicate})
            if not duplicate:
                candidates.append((i,c))
                seen.add(key)
            if len(candidates)==SEARCH_BUDGET-1: break
        freeze(self.root/"planned_proposals.json",planned)
        self.evaluate(START)
        for row in planned:
            self.proposal=row["proposal"]
            self._event("random_proposal",row)
            if not row["duplicate"]:
                self.evaluate(row["candidate"])

    def latest_parent(self):
        self.evaluate(START)
        lm=StatelessReflectionLM(self.reflection,_build_reflection_prompt_template(OBJECTIVE,
            BACKGROUND.replace("exactly 2 epochs",f"exactly {self.epochs} epochs")))
        for ordinal in range(1,MAX_PROPOSALS+1):
            if len(self.records)>=SEARCH_BUDGET: break
            self.proposal=ordinal
            parent=next(r for r in reversed(self.records) if r["status"]=="completed")
            c=parent["candidate"]
            self.parent=obj_hash(c)
            name="current_candidate"
            data={name:[parent["feedback"]]}
            self._event("proposal_start",{"parent_attempt":parent["attempt"],"reflective_dataset":data})
            response,lm=lm.reflect({name:as_text(c)},data,[name])
            self._event("proposal_end",{"proposal":self.proposal,"raw_lm_outputs":response.raw_lm_outputs,
                                        "new_instructions":response.new_texts})
            if name in response.new_texts:
                value=response.new_texts[name]
                key=self._key(value)
                status="invalid" if key is None else "duplicate" if key in self.visible else "new"
                self._event("proposal_status",{"proposal":self.proposal,"status":status,
                            "candidate":canonical(value) if key is not None else value})
                self.evaluate(value)

    def run(self):
        if self.summary.exists(): return read_json(self.summary)
        self.root.mkdir(parents=True,exist_ok=True)
        freeze(self.root/"protocol.json",{"method":self.method,"epochs":self.epochs,"search_seed":self.seed,
                                         "budget":SEARCH_BUDGET,"training_job":self.job,"initial":START})
        self.sessions=read_json(self.resume_file) if self.resume_file.exists() else []
        self.start=time.perf_counter()
        self.session_dir=self.root/"sessions"/f"session_{len(self.sessions)+1:03d}"
        self.session_dir.mkdir(parents=True,exist_ok=False)
        self.sessions.append({"directory":self.session_dir.name,"status":"running","started":utc_now()})
        write_json(self.resume_file,self.sessions)
        try:
            if self.method in ("Full GEPA","No Parent Selection","No Diagnostic Feedback"):
                self.gateway=BudgetGateway(self.root)
            if self.method=="Global Random Search":
                native=None; self.global_search()
            elif self.method=="No Parent Selection":
                native=None; self.latest_parent()
            else:
                native=self.native()
            if self.gateway_fault is not None: raise self.gateway_fault
            if len(self.records)!=SEARCH_BUDGET:
                raise RuntimeError(f"Search ended at {len(self.records)} real attempts of {SEARCH_BUDGET}")
            self._finish_session("completed")
            successful=[r for r in self.records if r["status"]=="completed"]
            init=self.records[0]
            winner=max(successful,key=lambda r:r["score"])
            improved=sum(r["score"]>init["score"] for r in successful[1:])
            elapsed=sum(s.get("elapsed",0) for s in self.sessions)
            data={"status":"completed","method":self.method,"epochs":self.epochs,"search_seed":self.seed,
                  "candidate_seed":SEED,"training_attempts":len(self.records),"successes":len(successful),
                  "failed_trainings":len(self.records)-len(successful),"proposals":self.proposal,
                  "initial":init,"best":winner,"last":successful[-1],"records":self.records,
                  "improvement_rate":improved/(len(self.records)-1),
                  "improvement_rate_success_only":improved/(len(successful)-1) if len(successful)>1 else None,
                  "training_time":sum(r["training_time"] for r in self.records),"search_wall_time":elapsed,
                  "gpu_peak_bytes":max(r["peak_gpu_bytes"] for r in self.records),
                  "gepa_metric_calls":native.total_metric_calls if native is not None else None,
                  "api":self.gateway.counts() if self.gateway else dict(chat_calls=0,model_list_calls=0,http_attempts=0,http_retries=0,logical_failures=0),
                  "protocol_sha256":self.job["protocol_sha256"],"execution_cycles":len(self.sessions),
                  "test_data_used":False}
            freeze(self.summary,data)
            return data
        except Exception as exc:
            self._finish_session("failed")
            write_json(self.session_dir/"failure.json",{"status":"failed","type":type(exc).__name__,
                         "reason":str(exc),"attempts_replayed_or_finished":len(self.records),
                         "api":self.gateway.counts() if self.gateway else None})
            raise
        finally:
            if self.gateway: self.gateway.close()


def run_search(method,epochs,seed,bundle,runtime):
    name=SLUGS[method]
    prefix=("full_gepa" if method=="Full GEPA" and epochs==40 else
            "budget_factorial/search_20" if epochs==20 else f"ablation/{name}")
    out=BASE/prefix/f"seed_{seed}"
    return Search(method,epochs,seed,bundle,runtime,out).run()


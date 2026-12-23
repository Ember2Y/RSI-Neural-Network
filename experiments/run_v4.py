"""Resume or run approved V4 stages in order, with test access gated by a final manifest."""
import argparse
from pathlib import Path

from filelock import FileLock

from common import read_json, write_json, utc_now
from experiments.v4_common import BASE, PROTOCOL, canonical, file_hash, final_bundle, freeze, obj_hash, runtime_freeze, search_bundle, training_job, verify_historical
from experiments.v4_preflight import run as preflight
from experiments.v4_search import METHODS, SLUGS, run_search
from experiments.v4_training import train

SEEDS=PROTOCOL["training"]["seeds"]
BASELINE=PROTOCOL["strategies"]["phase1_frozen"]["Baseline"]


def phase1(bundle,runtime):
    root=BASE/"convergence"
    job=training_job("convergence","search",runtime)
    pairs=[]
    for label,c in PROTOCOL["strategies"]["phase1_frozen"].items():
        for seed in SEEDS["convergence"]:
            path=root/"training"/label.replace(" ","_")/f"seed_{seed}"
            record=train(c,*bundle,50,seed,path,job=job)
            pairs.append({"strategy":label,"seed":seed,"record":record})
    out={"status":"completed","trainings":len(pairs),"rows":pairs}
    freeze(root/"summary.json",out)
    from experiments.v4_reporting import convergence
    convergence(out)
    return out


def search_jobs(bundle,runtime):
    all_runs={}
    for ep,title,methods in [(40,"full_gepa",METHODS[:1]),
                              (20,"budget_factorial",METHODS[:1]),
                              (40,"ablation",METHODS[1:])]:
        for method in methods:
            for seed in SEEDS["search"]:
                print("V4_SEARCH",ep,method,seed,flush=True)
                all_runs[ep,method,seed]=run_search(method,ep,seed,bundle,runtime)
        if title=="ablation":
            rows=[run for (epochs,_,_),run in all_runs.items() if epochs==40]
            path=BASE/title/"search_summary.json"
        elif title=="budget_factorial":
            rows=[run for (_,m,_),run in all_runs.items() if m=="Full GEPA"]
            path=BASE/title/"search_summary.json"
        else:
            rows=[run for (epochs,_,_),run in all_runs.items() if epochs==40]
            path=BASE/title/"summary.json"
        freeze(path,{"status":"completed","searches":len(rows),"training_attempts":sum(r["training_attempts"] for r in rows),
                     "runs":[{k:r[k] for k in ("method","epochs","search_seed","training_attempts","api","improvement_rate","search_wall_time")} for r in rows]})
    return all_runs


def review(all_runs,bundle,runtime):
    root=BASE/"review"
    job=training_job("review","search",runtime)
    rows=[]
    count=0
    for (ep,method,seed),summary in all_runs.items():
        print("V4_REVIEW",ep,method,seed,flush=True)
        roles=["initial","best"]+(["last"] if ep==40 and method=="Full GEPA" else [])
        roundpath=root/f"epoch_{ep}"/SLUGS[method]/f"seed_{seed}"
        result={}
        for role in roles:
            cfg=summary[role]["candidate"]
            reuse=next((name for name in ("initial","best") if name in result and canonical(summary[name]["candidate"])==canonical(cfg)),None) if role=="last" else None
            if reuse:
                result[role]=result[reuse]
            else:
                result[role]=[train(cfg,*bundle,ep,s,roundpath/role/f"seed_{s}",job=job) for s in SEEDS["review"]]
                count+=len(result[role])
        rows.append({"epochs":ep,"method":method,"search_seed":seed,"roles":result})
    out={"status":"completed","actual_training_jobs":count,"rows":rows}
    return freeze(root/"summary.json",out)


def create_plan(all_runs,review_data,runtime):
    rows=[]
    def add(method,search_seed,search_ep,final_ep,cfg,role):
        for seed in SEEDS["final"]:
            identity={"epochs":final_ep,"seed":seed,"candidate":canonical(cfg)}
            rows.append({"method":method,"search_seed":search_seed,"search_epochs":search_ep,
                         "final_epochs":final_ep,"role":role,"training_seed":seed,"job_id":obj_hash(identity),**identity})
    for final_ep in (20,40):
        add("Baseline",None,None,final_ep,BASELINE,"baseline")
    for (ep,method,seed),result in all_runs.items():
        for final_ep in ((20,40) if method=="Full GEPA" else (40,)):
            add(method,seed,ep,final_ep,result["best"]["candidate"],"best")
        if method=="Full GEPA" and ep==40:
            add("Last Candidate Deployment",seed,ep,40,result["last"]["candidate"],"last")
    if len(rows)!=145:
        raise RuntimeError("Unexpected final-manifest logical job count")
    if len(review_data["rows"])!=len(all_runs):
        raise RuntimeError("Incomplete candidate-review stage")
    manifest={"status":"frozen_before_test","protocol_sha256":runtime["protocol_sha256"],
              "runtime_sha256":obj_hash(runtime),"review_sha256":file_hash(BASE/"review/summary.json"),
              "selection_rule":"history best by seed-42 validation, or last successful as pre-registered",
              "slots":rows}
    return freeze(BASE/"final/frozen_plan.json",manifest)


def final_train(manifest,runtime):
    from experiments.run_formal_final import test_checkpoint
    root=BASE/"final"
    job=training_job("final","official_train",runtime)
    tr,te=final_bundle(file_hash(root/"frozen_plan.json"),runtime)
    unique={}
    for row in manifest["slots"]:
        key=row["job_id"]
        if key in unique:
            continue
        directory=root/"training"/key
        path=directory/"result.json"
        if path.exists():
            output=read_json(path)
        else:
            trained=train(row["candidate"],tr,None,row["epochs"],row["seed"],directory,job=job,final=True)
            with FileLock(BASE.parent/".training.lock",timeout=600):
                output={**trained,**test_checkpoint(trained,te)}
            freeze(path,output)
        if output["candidate"]!=row["candidate"] or output["seed"]!=row["seed"] or output["epochs"]!=row["epochs"]:
            raise RuntimeError("Final job identity mismatch")
        unique[key]=output
    rows=[{**r,**{k:unique[r["job_id"]][k] for k in ("test_accuracy","test_loss","training_time","peak_gpu_bytes")}}
          for r in manifest["slots"]]
    out=freeze(root/"summary.json",{"status":"completed","actual_training_jobs":len(unique),"rows":rows,
                                   "test_use":"historically reused official test partition"})
    return out


def main(limit):
    lock=FileLock(BASE/".v4_execution.lock",timeout=0)
    with lock:
        stage="preflight"
        try:
            preflight()
            if limit=="preflight": return
            runtime=runtime_freeze()
            verify_historical()
            print("V4_CONVERGENCE_START",flush=True)
            bundle=search_bundle()
            stage="convergence"
            conv=phase1(bundle,runtime)
            print("V4_CONVERGENCE_DONE",flush=True)
            if limit=="convergence": return
            stage="search"
            all_runs=search_jobs(bundle,runtime)
            stage="review"
            reviewed=review(all_runs,bundle,runtime)
            print("V4_REVIEW_DONE",flush=True)
            stage="freeze"
            manifest=create_plan(all_runs,reviewed,runtime)
            del bundle
            stage="final"
            print("V4_FROZEN_FINAL_PLAN",len(manifest["slots"]),flush=True)
            final=final_train(manifest,runtime)
            stage="reporting"
            from experiments.v4_reporting import results
            results(conv,all_runs,reviewed,final)
            verify_historical()
            freeze(BASE/"execution_summary.json",{"status":"completed","protocol_sha256":runtime["protocol_sha256"],
                  "convergence":conv["trainings"],"search":sum(r["training_attempts"] for r in all_runs.values()),
                  "review":reviewed["actual_training_jobs"],"final":final["actual_training_jobs"],
                  "total_formal":conv["trainings"]+sum(r["training_attempts"] for r in all_runs.values())+
                                  reviewed["actual_training_jobs"]+final["actual_training_jobs"]})
            print("V4_EXECUTION_DONE",flush=True)
        except Exception as exc:
            stamp=utc_now().replace(":","-")
            write_json(BASE/"failure_history"/f"{stamp}.json",{"status":"stopped","stage":stage,
                       "type":type(exc).__name__,"reason":str(exc)})
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--through",choices=("preflight","convergence","all"),default="all")
    main(parser.parse_args().through)


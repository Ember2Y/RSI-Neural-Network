"""Statistics, figures and documents for completed V4 runs. This module never trains."""
import json
import math
from pathlib import Path
import re
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, read_json
from experiments.v4_common import BASE, PROTOCOL, file_hash, freeze, obj_hash
from experiments.v4_convergence_report import COLORS, doc, mean_sd, save, sd_curve
from experiments.v4_search import METHODS

LAST="Last Candidate Deployment"
ARMS=(*METHODS,LAST)
SHORT=("Full GEPA","Global random","Local random","No diagnostics","Latest parent","Last candidate")
SS=tuple(PROTOCOL["training"]["seeds"]["search"])
TS=tuple(PROTOCOL["training"]["seeds"]["final"])
THRESHOLD=PROTOCOL["statistics"]["practical_absolute_accuracy_threshold_pp"]
CELLS=PROTOCOL["phase3"]["cells"]
CRIT={2:4.302652729696142,4:2.7764451051977987}


def paired(values, units):
    # Pairing starts from test correct counts with a 0.01 pp grid. Ignore arithmetic round-off.
    values=[round(float(x),10) for x in values]
    n=len(values)
    if len(units)!=n or n-1 not in CRIT:
        raise ValueError("Expected three search blocks or five training seeds")
    m=st.mean(values)
    s=st.stdev(values)
    df=n-1
    half=CRIT[df]*s/math.sqrt(n)
    tstat=p=dz=None
    if s>0:
        tstat=m*math.sqrt(n)/s
        dz=m/s
        a=abs(tstat)
        u=a/math.hypot(a,math.sqrt(df))
        tail=df/(math.hypot(a,math.sqrt(df))*(math.hypot(a,math.sqrt(df))+a))
        p=tail if df==2 else tail**2*(2+u)/2
    return {"unit_ids":list(units),"paired_differences_pp":values,"n":n,"mean_pp":m,"sample_sd_pp":s,
            "df":df,"ci95_pp":[m-half,m+half],"cohens_dz":dz,"t_statistic":tstat,
            "raw_p":p,"holm_p":None,"zero_observed_variance":s==0}


def holm(family):
    m=len(family)
    valid=sorted((r for r in family if r["raw_p"] is not None),key=lambda r:r["raw_p"])
    last=0.
    for j,r in enumerate(valid):
        last=max(last,(m-j)*r["raw_p"])
        r["holm_p"]=min(1.,last)


def two_panel():
    return plt.subplots(1,2,figsize=(11,4.4))


def finish(fig,name,title):
    fig.suptitle(title,fontsize=11)
    fig.tight_layout(rect=(0,0,1,.93))
    save(fig,name)


def validation_model(runs, review):
    items=[]
    diagnostics=[]
    lookup={(r["epochs"],r["method"],r["search_seed"]):r["roles"] for r in review["rows"]}
    if set(lookup)!=set(runs):
        raise ValueError("Review and search do not match")
    for (ep,method,seed),r in sorted(runs.items()):
        roles=lookup[ep,method,seed]
        a=r["initial"]
        b=r["best"]
        last=r["last"]
        if r["training_attempts"]!=12 or len(r["records"])!=12 or [x["attempt"] for x in r["records"]]!=list(range(1,13)):
            raise ValueError("Incomplete search attempt ledger")
        route=[]
        best=a["score"]
        for x in r["records"]:
            if x["status"]=="completed":
                best=max(best,x["score"])
            route.append({"attempt":x["attempt"],"running_best_pp":100*best,
                          "candidate_accuracy_pp":None if x["status"]!="completed" else 100*x["score"],
                          "status":x["status"],"candidate":x["candidate"]})
        if best!=b["score"] or a["status"]!="completed" or last["status"]!="completed":
            raise ValueError("Invalid search selection log")
        item={k:r[k] for k in ("method","epochs","search_seed","training_attempts","successes","failed_trainings",
                              "proposals","training_time","search_wall_time","gpu_peak_bytes","api",
                              "gepa_metric_calls","improvement_rate","improvement_rate_success_only")}
        item.update(initial_config=a["candidate"],best_config=b["candidate"],last_config=last["candidate"],
                    initial_accuracy_pp=100*a["score"],best_accuracy_pp=100*b["score"],last_accuracy_pp=100*last["score"],
                    best_loss=b["validation_loss"],last_loss=last["validation_loss"],
                    validation_gain_pp=100*(b["score"]-a["score"]),
                    strict_updates=sum(x["historical_best_updated"] for x in r["records"][1:]),
                    same_best_last=b["candidate"]==last["candidate"],
                    sgd_candidates=sum(x["candidate"]["optimizer"]=="SGD" for x in r["records"]),
                    successful_noninitial=[x["attempt"] for x in r["records"][1:] if x["status"]=="completed"],
                    best_attempt=b["attempt"],last_attempt=last["attempt"],trajectory=route)
        items.append(item)
        scores={}
        for key,arr in roles.items():
            if [x["seed"] for x in arr]!=[42,43]:
                raise ValueError("Missing review training seeds")
            scores[key]=[x["validation_accuracy"]*100 for x in arr]
        gains=[y-x for x,y in zip(scores["initial"],scores["best"],strict=True)]
        diagnostics.append({"method":method,"search_epochs":ep,"search_seed":seed,
                            "same_initial_best":a["candidate"]==b["candidate"],
                            "seed_42_search_gain_pp":item["validation_gain_pp"],"review_seed_42_gain_pp":gains[0],
                            "review_seed_43_gain_pp":gains[1],"review_mean_gain_pp":st.mean(gains),
                            "strict_reversal_42_43":gains[0]*gains[1]<0,
                            "strict_reversal_search_to_review_mean":item["validation_gain_pp"]*st.mean(gains)<0,
                            "role_validation_accuracy_pp":scores,
                            "role_validation_loss":{key:[x["validation_loss"] for x in arr] for key,arr in roles.items()}})
    return items,diagnostics


def final_model(summary):
    idx={}
    for r in summary["rows"]:
        k=(r["method"],r["search_epochs"],r["final_epochs"],r["search_seed"],r["training_seed"])
        if k in idx:
            raise ValueError("Duplicate final pairing key")
        idx[k]=r
    blocks={("Baseline",None,ep):[None] for ep in (20,40)}
    blocks.update({("Full GEPA",s,f):SS for s,f in CELLS.values()})
    blocks.update({(m,40,40):SS for m in ARMS[1:]})
    expected={(*g,ss,t) for g,seeds in blocks.items() for ss in seeds for t in TS}
    if set(idx)!=expected or len(idx)!=145:
        raise ValueError("Final paired-evaluation log has incomplete or unexpected rows")
    outcomes={}
    for g,flags in blocks.items():
        method,s_ep,f_ep=g
        data=[]
        for ss in flags:
            rr=[idx[*g,ss,t] for t in TS]
            base=[idx["Baseline",None,f_ep,None,t] for t in TS]
            acc=[r["test_accuracy"]*100 for r in rr]
            dif=[100*(r["test_accuracy"]-b["test_accuracy"]) for r,b in zip(rr,base,strict=True)]
            data.append({"search_seed":ss,"strategy":rr[0]["candidate"],"training_seeds":list(TS),
                         "test_accuracy_pct":acc,"mean_test_accuracy_pct":st.mean(acc),"seed_sample_sd_pp":st.stdev(acc),
                         "test_loss":[r["test_loss"] for r in rr],"mean_test_loss":st.mean(r["test_loss"] for r in rr),
                         "matched_baseline":None if method=="Baseline" else paired(dif,TS),
                         "logical_training_seconds":sum(r["training_time"] for r in rr),
                         "peak_gpu_bytes":max(r["peak_gpu_bytes"] for r in rr)})
        means=[b["mean_test_accuracy_pct"] for b in data]
        outcomes[g]={"method":method,"search_epochs":s_ep,"final_epochs":f_ep,"search_blocks":data,
                     "search_unit_n":len(data) if method!="Baseline" else 0,
                     "test_accuracy_pct":mean_sd(means),
                     "mean_test_loss":st.mean(b["mean_test_loss"] for b in data),
                     "mean_within_search_seed_sd_pp":st.mean(b["seed_sample_sd_pp"] for b in data),
                     "pooled_within_search_seed_sd_pp":math.sqrt(st.mean(b["seed_sample_sd_pp"]**2 for b in data)),
                     "matched_baseline_search_inference":None if method=="Baseline" else paired(
                         [b["matched_baseline"]["mean_pp"] for b in data],SS)}
    z={letter:np.asarray([b["matched_baseline"]["mean_pp"] for b in outcomes["Full GEPA",s,f]["search_blocks"]])
       for letter,(s,f) in CELLS.items()}
    a,b,c,d=(z[label] for label in "ABCD")
    contrast_arrays={
      "Full GEPA − Global Random Search": [("Full GEPA","Global Random Search"),"primary"],
      "Full GEPA − Local Random Search": [("Full GEPA","Local Random Search"),"primary"],
      "Budget interaction (D−C)−(B−A)": [(d-c)-(b-a),"primary"],
      "Search epoch main effect": [((c+d)-(a+b))/2,"auxiliary"],
      "Final epoch main effect": [((b+d)-(a+c))/2,"auxiliary"],
      "Full GEPA − No Diagnostic Feedback": [("Full GEPA","No Diagnostic Feedback"),"auxiliary"],
      "Full GEPA − No Parent Selection": [("Full GEPA","No Parent Selection"),"auxiliary"],
      "Full GEPA − Last Candidate Deployment": [("Full GEPA",LAST),"auxiliary"]}
    contrasts=[]
    for label,(array,family) in contrast_arrays.items():
        strata=None
        if isinstance(array,tuple):
            lhs,rhs=array
            strata=[]
            for ss in SS:
                values=[100*(idx[lhs,40,40,ss,t]["test_accuracy"]-idx[rhs,40,40,ss,t]["test_accuracy"]) for t in TS]
                strata.append({"search_seed":ss,**paired(values,TS)})
            array=[x["mean_pp"] for x in strata]
        contrasts.append({"name":label,"family":family,**paired(list(array),SS),"within_search":strata})
    for family in ("primary","auxiliary"):
        holm([r for r in contrasts if r["family"]==family])
    return outcomes,contrasts,z


def collect_resources(runs, final, reviewed, conv):
    keys=("chat_calls","http_attempts","http_retries","logical_failures","logical_incomplete","model_list_calls")
    # Stage-review aliases and final logical deployments can share one physical training.
    records={}
    for row in reviewed["rows"]:
        for arr in row["roles"].values():
            for r in arr:
                records[r["checkpoint"]]=r
    if len(records)!=reviewed["actual_training_jobs"]:
        raise ValueError("Review physical training count does not agree with unique checkpoints")
    unique={r["job_id"]:r for r in final["rows"]}
    if len(unique)!=final["actual_training_jobs"]:
        raise ValueError("Final physical training count does not agree with unique jobs")
    totals={k:sum(r["api"].get(k,0) for r in runs) for k in keys}
    def stage(n,t,p): return {"training_jobs":n,"training_seconds":t,"peak_gpu_bytes":p}
    sections={
        "convergence":stage(conv["trainings"],sum(r["record"]["training_time"] for r in conv["rows"]),
                            max(r["record"]["peak_gpu_bytes"] for r in conv["rows"])),
        "search":stage(sum(r["training_attempts"] for r in runs),sum(r["training_time"] for r in runs),
                       max(r["gpu_peak_bytes"] for r in runs)),
        "review":stage(len(records),sum(r["training_time"] for r in records.values()),
                       max(r["peak_gpu_bytes"] for r in records.values())),
        "final":stage(len(unique),sum(r["training_time"] for r in unique.values()),
                      max(r["peak_gpu_bytes"] for r in unique.values()))}
    return {"by_stage":sections,"formal_chat_http":totals,
            "candidate_training_failures":sum(r["failed_trainings"] for r in runs),
            "search_wall_seconds":sum(r["search_wall_time"] for r in runs),
            "formal_training_jobs":sum(r["training_jobs"] for r in sections.values()),
            "preflight_excluded":read_json(BASE/"preflight/summary.json")["api"],
            "final_logical_slots":len(final["rows"]),
            "final_deduplications":len(final["rows"])-len(unique)}


def build(conv, all_runs, reviewed, final):
    from experiments.v4_documents import write_ablation, write_budget, write_full, update_course
    from experiments.v4_figures import draw
    from experiments.v4_validation_transfer import summarize
    from experiments.v4_convergence_report import build as build_curves

    expected={(ep,method,seed) for method in METHODS for ep in ((20,40) if method=="Full GEPA" else (40,)) for seed in SS}
    if set(all_runs)!=expected:
        raise ValueError("Incomplete search groups; no incomplete groups may be silently pooled")
    rows,review=validation_model(all_runs,reviewed)
    outcomes,contrasts,z=final_model(final)
    resources=collect_resources(rows,final,reviewed,conv)
    curves=build_curves(conv)
    transfer=summarize(rows,outcomes)
    paths=[]
    for ep,method,seed in all_runs:
        from experiments.v4_search import SLUGS
        prefix="full_gepa" if (method,ep)==("Full GEPA",40) else (
            "budget_factorial/search_20" if ep==20 else f"ablation/{SLUGS[method]}")
        paths.append(f"{prefix}/seed_{seed}/summary.json")
    for rel in ("convergence/summary.json","review/summary.json","final/summary.json","final/frozen_plan.json",
                "preflight/summary.json","runtime.json","protocol.json"):
        paths.append(rel)
    cohorts=[]
    for ep,method in sorted({(r["epochs"],r["method"]) for r in rows}):
        rr=[r for r in rows if (r["epochs"],r["method"])==(ep,method)]
        cohorts.append({"epochs":ep,"method":method,"independent_search_n":len(rr),
                        "validation_accuracy_pct":mean_sd(r["best_accuracy_pp"] for r in rr),
                        "validation_gain_pp":mean_sd(r["validation_gain_pp"] for r in rr),
                        "best_validation_loss":mean_sd(r["best_loss"] for r in rr),
                        "candidate_improvement_rate":mean_sd(r["improvement_rate"] for r in rr),
                        "wall_seconds":mean_sd(r["search_wall_time"] for r in rr)})
    pipeline_files=(Path(__file__),Path(__file__).with_name("v4_reporting.py"),
                    Path(__file__).with_name("v4_documents.py"),Path(__file__).with_name("v4_figures.py"),
                    Path(__file__).with_name("v4_convergence_report.py"),Path(__file__).with_name("v4_validation_transfer.py"))
    report_sources={p.name:file_hash(p) for p in pipeline_files}
    record={"status":"completed","protocol_sha256":file_hash(BASE/"protocol.json"),
            "real_log_sources_sha256":{rel:file_hash(BASE/rel) for rel in paths},
            "analysis_source_sha256":report_sources,"search_runs":rows,"search_groups":cohorts,
            "candidate_reviews":review,"validation_transfer":transfer,"final_groups":list(outcomes.values()),"primary_auxiliary_contrasts":contrasts,
            "factorial_baseline_adjusted_by_search_seed_pp":{k:v.tolist() for k,v in z.items()},"resources":resources}
    draw(rows,outcomes,contrasts,z,ARMS,SS)
    write_budget(outcomes,contrasts)
    write_ablation(rows,outcomes,contrasts,ARMS,cohorts)
    write_full(curves,rows,review,outcomes,contrasts,resources,ARMS,cohorts,transfer)
    freeze(BASE/"analysis.json",record)
    freeze(BASE/"budget_factorial/summary.json",{"status":"completed","cell_order":CELLS,
           "outcomes":[outcomes["Full GEPA",s,f] for s,f in CELLS.values()],
           "baselines":[outcomes["Baseline",None,f] for f in (20,40)],
           "effects":[r for r in contrasts if "epoch main effect" in r["name"] or "interaction" in r["name"]]})
    freeze(BASE/"ablation/summary.json",{"status":"completed","actual_searches":15,"actual_candidate_attempts":180,
           "search_groups":[r for r in cohorts if r["epochs"]==40],"last_candidate_additional_searches":0,
           "outcomes":[outcomes[m,40,40] for m in ARMS],
           "contrasts":[r for r in contrasts if r["name"].startswith("Full GEPA")]})
    freeze(BASE/"statistics/summary.json",{"status":"completed","primary_auxiliary_contrasts":contrasts,
           "source":"../analysis.json","analysis_sha256":file_hash(BASE/"analysis.json")})
    update_course(contrasts,outcomes)
    return record

"""Deterministic Random Search control for the V3 20-epoch protocol."""
import argparse, json, math, random, statistics, time
from pathlib import Path
import torch
from common import ROOT, Strategy, initial_strategy, read_json, write_json, changes
from data import VerifiedFashionMNIST, tensors
from experiments.formal_core import train
from feedback import build_feedback

BASE = ROOT / "results" / "random_search"
V3 = ROOT / "results" / "formal_v3"
SPLIT = read_json(V3 / "final" / "frozen_protocol.json")
SPLIT_MANIFEST = read_json(ROOT / "results" / "formal_v2" / "summary" / "split.json")
# The same starting strategy used by the V3 20-epoch GEPA search.
START = read_json(V3 / "review" / "20epoch" / "selection.json")["rows"][0]["candidate"]
RANDOM_SEED = 424242
EPOCHS = 20
BUDGET = 12

def search_bundle():
    ds = VerifiedFashionMNIST(ROOT / "data", train=True, download=False)
    tr = torch.tensor(SPLIT_MANIFEST["train_indices"])
    va = torch.tensor(SPLIT_MANIFEST["validation_indices"])
    return tensors(ds, tr), tensors(ds, va)

def random_candidate(rng):
    return Strategy.parse({
        "learning_rate": 10 ** rng.uniform(-4, -2),
        "hidden_dim": rng.choice([128, 256, 512]),
        "dropout": rng.uniform(0.0, 0.5),
        "weight_decay": rng.uniform(0.0, 0.001),
        "batch_size": rng.choice([64, 128, 256]),
        "optimizer": rng.choice(["Adam", "SGD"]),
    }).to_dict()

def planned_candidates():
    rng = random.Random(RANDOM_SEED)
    out = [START]
    seen = {Strategy.parse(START).fingerprint()}
    while len(out) < BUDGET:
        c = random_candidate(rng)
        if Strategy.parse(c).fingerprint() not in seen:
            seen.add(Strategy.parse(c).fingerprint())
            out.append(c)
    return out

def run(mode="full", budget=BUDGET):
    if mode == "pilot":
        run_dir = BASE / "pilot"
        candidates = planned_candidates()[:2]
    else:
        run_dir = BASE / "formal_20epoch_seed_424242"
        candidates = planned_candidates()[:budget]
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "summary.json").exists():
        return read_json(run_dir / "summary.json")
    if (run_dir / "evaluations.json").exists():
        raise RuntimeError(f"Partial run already exists at {run_dir}. Preserve it and inspect before restart.")
    tr, va = search_bundle()
    records=[]; best=None; start=time.perf_counter()
    write_json(run_dir / "protocol.json", {"mode": mode, "search_seed": RANDOM_SEED, "epochs": EPOCHS,
        "budget": len(candidates), "candidate_generator": "Python random.Random seed 424242, log-uniform learning rate and uniform bounded continuous fields",
        "start_candidate": START, "split_id": SPLIT_MANIFEST["split_id"], "test_data_used": False})
    for index, candidate in enumerate(candidates, start=1):
        parent = records[-1] if records else None
        record={"iteration":index,"new_version":f"V{index-1}","parent_version":parent["new_version"] if parent else None,
                "candidate":candidate,"parameter_changes":changes(parent["candidate"],candidate) if parent else {},
                "seed":42,"epochs":EPOCHS,"training_evaluation":index,"trained":False,"accepted":False,
                "is_historical_best":False,"error":None}
        directory=run_dir / "training" / record["new_version"]
        try:
            result=train(candidate,tr,va,EPOCHS,42,directory)
            record.update(result); record["trained"]=True
        except Exception as exc:
            record["error"]="CUDA out of memory" if "out of memory" in str(exc).lower() else type(exc).__name__ + ": " + str(exc)[:400]
            failure=directory / "failure.json"
            if failure.exists(): record["failure_details"]=read_json(failure)
        record["feedback"]=build_feedback(record) if record.get("trained") else {"error":record["error"]}
        if record["trained"]:
            better=best is None or record["validation_accuracy"] > best["validation_accuracy"]
            record["accepted"]=record["is_historical_best"]=better
            if better: best=record
        records.append(record)
        write_json(run_dir / f"candidate_{index:03d}.json", record)
        write_json(run_dir / "evaluations.json", records)
    successful=[r for r in records if r["trained"]]
    if not successful: raise RuntimeError("Random Search had no successful training")
    summary={"status":"completed","mode":mode,"search_seed":RANDOM_SEED,"candidate_training_seed":42,
             "epochs":EPOCHS,"requested_budget":len(candidates),"real_training_evaluations":len(records),
             "successful_trainings":len(successful),"failed_trainings":len(records)-len(successful),
             "api_request_counts":{"http_requests":0,"model_list_requests":0,"chat_requests":0,"chat_calls":0},
             "candidate_generator":"seeded_random_log_uniform","split_id":SPLIT_MANIFEST["split_id"],
             "initial_accuracy":successful[0]["validation_accuracy"],"best_accuracy":best["validation_accuracy"],
             "last_accuracy":successful[-1]["validation_accuracy"],"mean_accuracy":statistics.mean(r["validation_accuracy"] for r in successful),
             "best_record":best,"candidate_improvement_rate":sum(r["validation_accuracy"]>successful[0]["validation_accuracy"] for r in successful[1:])/max(1,len(successful)-1),
             "search_wall_time":time.perf_counter()-start,"training_time_total":sum(r.get("training_time",0) for r in records),
             "peak_gpu_bytes":max(r.get("peak_gpu_bytes",0) for r in records),"test_data_used":False}
    write_json(run_dir / "summary.json", summary)
    return summary

if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--mode",choices=["pilot","full"],default="full");args=parser.parse_args()
    print(json.dumps(run(args.mode),ensure_ascii=False,indent=2))

"""Project-designed ablations. These are not official GEPA feature switches."""
import argparse
import json
import random
import re
from common import ROOT, Strategy, initial_strategy, new_run, read_json, validate_budget, write_json
from api_client import GatewayClient, GatewayError
from data import load_search_data
from evaluator import Evaluator
from run_rsi import run_search, BACKGROUND

def random_strategy(rng):
    return {"learning_rate": 10**rng.uniform(-4,-2), "hidden_dim": rng.choice([128,256,512]),
            "dropout": rng.uniform(0,.5), "weight_decay": rng.uniform(0,.001),
            "batch_size": rng.choice([64,128,256]), "optimizer": rng.choice(["Adam","SGD"])}

def extract_json(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^\`\`\`(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = text[:-3].strip()
    return Strategy.parse(text).to_dict()

def run_project_ablation(mode, budget=12, train_size=6000, validation_size=2000, seed=42):
    validate_budget(budget)
    if mode not in ("no_reflection", "no_selection"):
        raise ValueError("Unknown project ablation")
    run_dir = new_run(mode)
    client = GatewayClient() if mode == "no_selection" else None
    try:
        if client:
            preflight = client.test_connection()
            write_json(run_dir/"api_preflight.json",preflight)
            if not preflight["chat_ok"]:
                raise GatewayError("API preflight failed. " + " ".join(preflight["errors"]))
        bundle = load_search_data(train_size,validation_size)
        evaluator = Evaluator(bundle,run_dir,epochs=2,seed=seed,budget=budget)
        rng = random.Random(seed)
        candidate = initial_strategy().to_dict()
        parent = None
        seen = set()
        reflection = None
        for iteration in range(budget):
            evaluator.evaluate(candidate,parent=parent,reflection_feedback=reflection)
            last = evaluator.records[-1]
            if not last["trained"]:
                raise RuntimeError("Ablation training failed")
            seen.add(Strategy.parse(candidate).fingerprint())
            if iteration == budget-1:
                break
            if mode == "no_reflection":
                candidate = random_strategy(rng)
                while Strategy.parse(candidate).fingerprint() in seen:
                    candidate = random_strategy(rng)
                parent = None  # Independent proposals have no evolutionary parent.
                reflection = {"source":"independent_seeded_random_search"}
            else:
                parent = last
                prompt = BACKGROUND + "\nRespond only with changed JSON.\nCurrent candidate and measured feedback\n" + json.dumps(
                         {"candidate":last["candidate"],"feedback":last["feedback"]})
                candidate = None
                for _ in range(3):
                    raw = client.call_model(prompt)
                    reflection = {"source":"project_sequential_last_candidate","raw_lm_output":raw,"feedback":last["feedback"]}
                    try:
                        proposed = extract_json(raw)
                        if Strategy.parse(proposed).fingerprint() not in seen:
                            candidate = proposed
                            break
                    except ValueError:
                        pass
                    prompt += "\nThe previous proposal was invalid or already evaluated. Return a new valid JSON object."
                if candidate is None:
                    raise RuntimeError("No Selection proposer could not produce a new valid candidate after 3 attempts")
        selected = evaluator.records[-1] if mode == "no_selection" else evaluator.best_record
        for record in evaluator.records:
            if mode == "no_selection":
                record["accepted"] = record["trained"]
            record["selected_for_final"] = record["new_version"] == selected["new_version"]
            record["search_policy"] = mode
            write_json(run_dir/f"candidate_{record['iteration']:03d}.json",record)
        write_json(run_dir/"evaluations.json",evaluator.records)
        write_json(run_dir/"selected_config.json",selected["candidate"])
        summary = {"kind":mode,"status":"completed","run_dir":str(run_dir),"requested_budget":budget,
                   "real_training_evaluations":evaluator.training_evaluations,"epochs":2,"seed":seed,
                   "train_size":train_size,"validation_size":validation_size,"split_id":bundle.split_id,
                   "selected_record":selected,"best_record":evaluator.best_record,
                   "request_counts":dict(client.counts) if client else {"http_requests":0,"chat_requests":0},
                   "implementation_note":"Project-designed control. No Selection uses a sequential last-parent driver and deploys the last candidate."}
        write_json(run_dir/"summary.json",summary)
        write_json(ROOT/"results/metrics"/(mode+"_latest.json"),summary)
        return summary
    finally:
        if client:
            client.close()

def run_all(budget=12, reuse_full=True):
    full_path=ROOT/"results/metrics/gepa_rsi_latest.json"
    full=read_json(full_path) if reuse_full and full_path.exists() else None
    if not full or full.get("requested_budget") != budget or not full.get("closed_loop_verified"):
        full=run_search(budget)
    rows=[{"experiment":"GEPA-RSI","run_dir":full["run_dir"],"validation_accuracy":full["best_record"]["validation_accuracy"],
           "validation_loss":full["best_record"]["validation_loss"],"real_training_evaluations":full["real_training_evaluations"],
           "split_id":full["split_id"]}]
    for mode in ("no_reflection","no_diagnostic","no_selection"):
        result=run_search(budget,detailed=False) if mode=="no_diagnostic" else run_project_ablation(mode,budget)
        selected=result["best_record"] if mode=="no_diagnostic" else result["selected_record"]
        rows.append({"experiment":mode,"run_dir":result["run_dir"],"validation_accuracy":selected["validation_accuracy"],
                     "validation_loss":selected["validation_loss"],"real_training_evaluations":result["real_training_evaluations"],
                     "split_id":result["split_id"]})
        write_json(ROOT/"results/metrics/ablation_comparison.json",rows)
    if len({r["split_id"] for r in rows}) != 1:
        raise RuntimeError("Ablations used different data splits")
    return rows

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["all","no_reflection","no_diagnostic","no_selection"],default="all")
    parser.add_argument("--budget",type=int,default=12)
    args=parser.parse_args()
    result=run_all(args.budget) if args.mode=="all" else (
        run_search(args.budget,detailed=False) if args.mode=="no_diagnostic" else run_project_ablation(args.mode,args.budget))
    print(json.dumps(result,ensure_ascii=True,indent=2))

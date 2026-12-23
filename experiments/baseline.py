"""Two-epoch baseline using exactly the same split and trainer as RSI."""
import argparse
import json
from common import ROOT, initial_strategy, new_run, write_json
from data import load_search_data
from evaluator import Evaluator

def run_baseline(train_size=6000, validation_size=2000, seed=42):
    run_dir = new_run("baseline")
    bundle = load_search_data(train_size, validation_size)
    evaluator = Evaluator(bundle, run_dir, epochs=2, seed=seed, budget=1)
    evaluator.evaluate(initial_strategy().to_dict())
    record = evaluator.records[0]
    summary = {"kind": "baseline", "run_dir": str(run_dir), "epochs": 2, "seed": seed,
               "train_size": train_size, "validation_size": validation_size, "split_id": bundle.split_id,
               "record": record, "real_training_evaluations": evaluator.training_evaluations}
    write_json(run_dir / "summary.json", summary)
    write_json(ROOT / "results" / "metrics" / "baseline_latest.json", summary)
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, default=6000)
    parser.add_argument("--validation-size", type=int, default=2000)
    args = parser.parse_args()
    result = run_baseline(args.train_size, args.validation_size)
    print(json.dumps(result, ensure_ascii=True, indent=2))

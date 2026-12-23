"""Three-seed final retraining. Official test data never enters strategy search."""
import argparse
import json
import statistics
from pathlib import Path
from common import ROOT, Strategy, initial_strategy, read_json, write_json, new_run, validate_epochs
from data import load_final_data
from evaluator import train_and_evaluate

def run_final(best_config_path=None, epochs=2, seeds=(42,43,44)):
    validate_epochs(epochs)
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Final comparison requires exactly three distinct seeds")
    search=read_json(ROOT/"results/metrics/gepa_rsi_latest.json")
    if not search.get("closed_loop_verified"):
        raise RuntimeError("Final testing requires a verified GEPA search")
    if best_config_path:
        chosen=Strategy.parse(read_json(best_config_path))
    else:
        chosen=Strategy.parse(search["best_record"]["candidate"])
    configs={"Baseline":initial_strategy(),"GEPA-RSI":chosen}
    run_dir=new_run("final_test")
    train,test=load_final_data()
    records=[]
    for seed in seeds:
        for name,config in configs.items():
            metrics=train_and_evaluate(config,train,test,epochs,seed,run_dir/f"{name}_{seed}.pt")
            # Rename validation fields because this phase measures the official test partition.
            metrics["test_accuracy"]=metrics.pop("validation_accuracy")
            metrics["test_loss"]=metrics.pop("validation_loss")
            record={"experiment":name,"candidate":config.to_dict(),"train_size":len(train),"test_size":len(test),
                    "selection_source":search["run_dir"],**metrics}
            records.append(record)
            write_json(run_dir/f"{name}_{seed}.json",record)
            write_json(run_dir/"records.json",records)
            print(name,"seed",seed,"test_accuracy",round(record["test_accuracy"],6),flush=True)
    aggregates={}
    for name in configs:
        subset=[r for r in records if r["experiment"]==name]
        aggregates[name]={"test_accuracy_mean":statistics.mean(r["test_accuracy"] for r in subset),
                          "test_accuracy_std":statistics.stdev(r["test_accuracy"] for r in subset),
                          "test_loss_mean":statistics.mean(r["test_loss"] for r in subset),
                          "test_loss_std":statistics.stdev(r["test_loss"] for r in subset),
                          "std_definition":"sample standard deviation, ddof=1","seeds":list(seeds)}
    summary={"kind":"final_test","status":"completed","run_dir":str(run_dir),"epochs":epochs,
             "train_size":len(train),"test_size":len(test),"aggregates":aggregates,"records":records,
             "same_conditions":"Identical full data, per-pair seeds, epoch count, initialization procedure and trainer. Strategy hyperparameters differ by design.",
             "accuracy_mean_difference":aggregates["GEPA-RSI"]["test_accuracy_mean"]-aggregates["Baseline"]["test_accuracy_mean"]}
    write_json(run_dir/"summary.json",summary)
    write_json(ROOT/"results/metrics/final_test_latest.json",summary)
    return summary

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--best-config",type=Path)
    parser.add_argument("--epochs",type=int,default=2)
    args=parser.parse_args()
    print(json.dumps(run_final(args.best_config,args.epochs),ensure_ascii=True,indent=2))

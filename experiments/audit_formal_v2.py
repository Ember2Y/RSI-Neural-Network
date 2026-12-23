"""Verify experimental bookkeeping and historical preservation without retraining."""
import hashlib, json, math, statistics
from pathlib import Path
from common import ROOT, Strategy, initial_strategy, read_json, write_json, utc_now
from experiments.formal_core import BASE

def audit():
    split=read_json(BASE/"summary/split.json")
    assert split["train_size"]==48000 and split["validation_size"]==12000
    assert len(set(split["train_indices"]+split["validation_indices"]))==60000
    assert not set(split["train_indices"]) & set(split["validation_indices"])
    assert all(v["train"]==4800 and v["validation"]==1200 for v in split["class_counts"].values())
    assert read_json(BASE/"summary/dataset_integrity.json")["all_passed"]
    summaries=[]
    for seed in (2026,2027,2028):
        path=BASE/f"search_{seed}"
        s=read_json(path/"summary.json");rows=read_json(path/"evaluations.json")
        assert s["status"]=="completed" and s["real_training_attempts"]==12
        assert s["successful_trainings"]+s["failed_trainings"]==12
        assert s["split_id"]==split["split_id"]
        assert sum(bool(r.get("training_evaluation")) for r in rows)==12
        assert len({Strategy.parse(r["candidate"]).fingerprint() for r in rows if r["candidate"]})==12
        for r in rows:
            if r["trained"]:
                assert r["epochs"]==10 and r["seed"]==42 and len(r["training_history"])==10
                assert r["peak_gpu_bytes"]>0
                assert [v["epoch"] for v in r["training_history"]]==list(range(1,11))
                assert r["validation_accuracy"]==r["training_history"][-1]["val_accuracy"]
                assert Path(r["checkpoint"]).exists()
            if r["iteration"]>1 and r["candidate"]:
                assert r["parent_version"] is not None and r["reflection_feedback"] is not None
        assert max(r["validation_accuracy"] for r in rows if r["trained"])==s["best_accuracy"]
        assert s["best_config"]==s["best_record"]["candidate"]
        summaries.append(s)
    selected=read_json(BASE/"summary/selected_strategy.json")
    winner=sorted(summaries,key=lambda s:(-s["best_accuracy"],s["search_seed"]))[0]
    assert selected["chosen_search_seed"]==winner["search_seed"] and selected["candidate"]==winner["best_config"]
    assert not selected["test_data_used_for_selection"]
    final=read_json(BASE/"final_comparison/summary.json");records=final["records"]
    assert len(records)==10
    for group in ("Baseline","RSI"):
        subset=[r for r in records if r["experiment"]==group]
        assert sorted(r["seed"] for r in subset)==[42,43,44,45,46]
        assert all(r["epochs"]==20 and len(r["training_history"])==20 and r["test_size"]==10000 for r in subset)
        assert all(r["candidate"]==(initial_strategy().to_dict() if group=="Baseline" else selected["candidate"]) for r in subset)
        for r in subset:
            assert r["peak_gpu_bytes"]>0
            assert all(row["val_accuracy"] is None for row in r["training_history"])
            matrix=r["confusion_matrix"]
            assert sum(map(sum,matrix))==10000
            assert math.isclose(sum(matrix[i][i] for i in range(10))/10000,r["test_accuracy"])
            assert all(math.isclose(matrix[i][i]/sum(matrix[i]),r["class_accuracy"][i]) for i in range(10))
            assert Path(r["checkpoint"]).exists()
        assert math.isclose(statistics.mean(r["test_accuracy"] for r in subset),final["groups"][group]["accuracy_mean"])
    before=read_json(BASE/"summary/preflight_environment.json")["historical_files_sha256"]
    assert all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in before.items())
    names=["formal_search_accuracy.png","formal_search_loss.png","search_stability.png","final_accuracy_comparison.png",
           "final_loss_comparison.png","training_curves.png","confusion_matrix.png","class_accuracy.png","hyperparameter_evolution.png"]
    assert all((BASE/"figures"/name).is_file() for name in names)
    result={"status":"passed","timestamp_utc":utc_now(),"split_class_balance":True,
            "searches":3,"search_training_attempts":36,"final_training_runs":10,
            "paired_seeds":[42,43,44,45,46],"test_sequestered_from_selection":True,
            "historical_files_unchanged":len(before),"figures_verified":len(names),
            "test_accuracy_recomputed_from_saved_confusion_matrices":True}
    write_json(BASE/"summary/audit.json",result)
    print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":audit()

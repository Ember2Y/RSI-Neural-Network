"""Audit delivery evidence and re-evaluate every saved final checkpoint."""
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from common import ROOT, Strategy, initial_strategy, read_json, write_json, source_fingerprints, utc_now
from data import load_final_data
from evaluator import measure
from model import MLP, select_device, seed_everything

def verify():
    metrics=ROOT/"results/metrics"
    minimum=read_json(metrics/"minimal_rsi_verified.json")
    assert minimum["closed_loop_verified"] and minimum["real_training_evaluations"]==2
    full=read_json(metrics/"gepa_rsi_latest.json")
    assert full["status"]=="completed" and full["closed_loop_verified"]
    assert full["real_training_evaluations"]==12
    assert full["protected_source_sha256"]==source_fingerprints()
    rows=read_json(Path(full["run_dir"])/"evaluations.json")
    assert len(rows)==12 and all(r["trained"] and len(r["training_history"])==2 for r in rows)
    assert len({Strategy.parse(r["candidate"]).fingerprint() for r in rows})==12
    assert len({r["split_id"] for r in rows})==1
    assert max(r["validation_accuracy"] for r in rows)==full["best_record"]["validation_accuracy"]
    by_version={r["new_version"]:r for r in rows}
    for r in rows[1:]:
        assert r["parent_version"] in by_version
        assert by_version[r["parent_version"]]["iteration"]<r["iteration"]
        assert r["parameter_changes"] and r["reflection_feedback"]
    controls=read_json(metrics/"ablation_comparison.json")
    assert len(controls)==4
    assert len({r["split_id"] for r in controls})==1
    for control in controls:
        assert control["real_training_evaluations"]==12
        records=read_json(Path(control["run_dir"])/"evaluations.json")
        assert len(records)==12 and all(r["trained"] for r in records)
        if control["experiment"]=="no_diagnostic":
            assert all(set(r["feedback"])=={"validation_accuracy","validation_loss"} for r in records)
        if control["experiment"]=="no_reflection":
            assert all(r["parent_version"] is None for r in records)
        if control["experiment"]=="no_selection":
            summary=read_json(Path(control["run_dir"])/"summary.json")
            assert summary["selected_record"]["candidate"]==records[-1]["candidate"]
            assert all(r["parent_version"]==records[i-1]["new_version"] for i,r in enumerate(records) if i)
    final=read_json(metrics/"final_test_latest.json")
    assert len(final["records"])==6
    assert final["train_size"]==60000 and final["test_size"]==10000
    assert all(r["epochs"]==2 for r in final["records"])
    assert {r["seed"] for r in final["records"]}=={42,43,44}
    for name in ["Baseline","GEPA-RSI"]:
        rs=[r for r in final["records"] if r["experiment"]==name]
        assert len(rs)==3
        assert math.isclose(statistics.mean(r["test_accuracy"] for r in rs), final["aggregates"][name]["test_accuracy_mean"])
        assert math.isclose(statistics.stdev(r["test_accuracy"] for r in rs), final["aggregates"][name]["test_accuracy_std"])
    _,test=load_final_data()
    device=select_device()
    loader=DataLoader(test,batch_size=256,shuffle=False,num_workers=0)
    checkpoints=[]
    for record in final["records"]:
        path=Path(final["run_dir"])/f"{record['experiment']}_{record['seed']}.pt"
        saved=torch.load(path,map_location="cpu",weights_only=True)
        assert saved["candidate"]==record["candidate"] and saved["seed"]==record["seed"] and saved["epochs"]==2
        seed_everything(record["seed"])
        model=MLP(Strategy.parse(saved["candidate"])).to(device)
        model.load_state_dict(saved["state_dict"])
        accuracy,loss=measure(model,loader,device)
        assert accuracy==record["test_accuracy"]
        assert math.isclose(loss,record["test_loss"],abs_tol=1e-6)
        checkpoints.append({"file":str(path),"test_accuracy":accuracy,"test_loss":loss,"matches_saved_record":True})
        del model
    result={"timestamp_utc":utc_now(),"status":"passed","minimum_real_trainings":2,"full_real_trainings":12,
            "ablation_groups":4,"evaluations_per_ablation":12,"final_checkpoints_re_evaluated":6,
            "source_hashes_unchanged":True,"checkpoint_checks":checkpoints}
    write_json(metrics/"delivery_verification.json",result)
    print("DELIVERY_AUDIT_PASSED",len(checkpoints),"checkpoints reproduce recorded official-test metrics")
    return result

if __name__=="__main__":
    verify()

"""Run the two approved isolated GPU jobs and shared gateway check."""
import math
from pathlib import Path
import traceback

import torch
from filelock import FileLock

from common import read_json, write_json
from experiments.v4_api import BudgetGateway
from experiments.v4_common import BASE, PROTOCOL, file_hash, final_bundle, freeze, search_bundle, training_job, verify_historical, verify_static
from experiments.v4_training import train


def run():
    root=BASE/"preflight"
    if (root/"summary.json").exists():
        saved=read_json(root/"summary.json")
        if not saved["gate_passed"]:
            raise RuntimeError("Preflight gate failed")
        return saved
    spec=PROTOCOL["preflight_after_approval"]
    runtime={**verify_static(),"v4_code":{n:file_hash(Path(__file__).parent/n) for n in
              ("v4_common.py","v4_training.py","v4_api.py","v4_preflight.py")}}
    verify_historical()
    freeze(root/"runtime.json",runtime)
    try:
        final_bundle("preflight-must-not-open-test",runtime)
    except PermissionError:
        pass
    else:
        raise RuntimeError("Test access gate failed")
    est=[]
    gate=None
    try:
        tr,va=search_bundle()
        for ix,cfg in enumerate(spec["configs"]):
            directory=root/f"gpu_batch_{cfg['batch_size']}"
            job=training_job("preflight","search",runtime)
            checkpoint=directory/"checkpoint.pt"
            marker=directory/"resume_check.json"
            if ix==0 and not marker.exists() and not (directory/"training.json").exists():
                if not checkpoint.exists():
                    paused=train(cfg,tr,va,spec["epochs_each"],spec["candidate_seed"],directory,job=job,pause_at=5)
                    if paused!={"status":"paused","completed_epochs":5}:
                        raise RuntimeError("Preflight did not pause at epoch five")
                raw=torch.load(checkpoint,map_location="cpu",weights_only=False)
                snapshot=raw["history"]
                if len(snapshot)==5:
                    freeze(marker,{"prefix":snapshot,"checkpoint_sha256":file_hash(checkpoint)})
                else:
                    raise RuntimeError("Could not verify epoch-five checkpoint")
            result=train(cfg,tr,va,spec["epochs_each"],spec["candidate_seed"],directory,job=job)
            hist=result["training_history"]
            if ix==0 and read_json(marker)["prefix"]!=hist[:5]:
                raise RuntimeError("Checkpoint prefix changed during resume")
            if (len(hist)!=spec["epochs_each"] or any(
                not all(math.isfinite(row[k]) for k in ("train_loss","val_loss","train_accuracy",
                           "val_accuracy","learning_rate","generalization_gap","epoch_time"))
                or not 0<row["gpu_peak_bytes"]<runtime["gpu_total_bytes"] for row in hist)
                or hist[-1]["train_loss"]>=hist[0]["train_loss"] or hist[-1]["val_loss"]>=hist[0]["val_loss"]):
                raise RuntimeError("GPU/metric sanity checks failed")
            est.append({"candidate":cfg,"epochs":len(hist),"training_time":result["training_time"],
                        "peak_gpu_bytes":result["peak_gpu_bytes"],"seconds_per_epoch":result["training_time"]/len(hist),
                        "validation_accuracy":result["validation_accuracy"],"validation_loss":result["validation_loss"]})
        gate=BudgetGateway(root,preflight=True)
        if PROTOCOL["software"]["gateway_model"] not in gate.models():
            raise RuntimeError("Frozen reflection model absent in gateway model list")
        reply=gate.chat([{"role":"user","content":"Reply with the word OK."}],0)
        if not reply.strip():
            raise RuntimeError("Gateway returned empty preflight result")
        output={"status":"completed","gate_passed":True,"formal_statistics":False,"gpu_runs":est,
                "resume_epoch":5,"test_access_blocked":True,"protocol_sha256":runtime["protocol_sha256"],
                "api":gate.counts()}
        freeze(root/"summary.json",output)
        print("V4_PREFLIGHT_DONE",output,flush=True)
        return output
    except Exception as exc:
        write_json(root/"failure.json",{"status":"failed","type":type(exc).__name__,"reason":str(exc),
                                       "gpu_runs_completed":est,"api":gate.counts() if gate else None})
        raise
    finally:
        if gate:
            gate.close()


if __name__=="__main__":
    with FileLock(BASE/".v4_execution.lock",timeout=0):
        run()


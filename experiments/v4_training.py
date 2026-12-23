"""V4 trainer using the historical formal training loop with explicit telemetry and job checks."""
import gc
import time
from pathlib import Path

import torch
from filelock import FileLock
from torch.utils.data import DataLoader

from common import ROOT, Strategy, read_json, write_json, utc_now
from evaluator import measure
from model import MLP, seed_everything, select_device


def train(strategy, train_data, validation, epochs, seed, directory, *, job, final=False, pause_at=None):
    strategy=Strategy.parse(strategy) if not isinstance(strategy,Strategy) else strategy
    if epochs not in (10,20,30,40,50): raise ValueError("Formal protocol requires 10, 20, 30, 40 or 50 epochs")
    from experiments.v4_common import guard_output
    directory=guard_output(directory);directory.mkdir(parents=True,exist_ok=True)
    config=strategy.to_dict(); checkpoint=directory/"checkpoint.pt"; progress=directory/"progress.json"
    job_path=directory/"job.json"
    manifest={"candidate":config,"seed":seed,"epochs":epochs,"final":final,**job}
    if job_path.exists() and read_json(job_path)!=manifest:
        raise RuntimeError("V4 training job manifest mismatch")
    if not job_path.exists():
        if checkpoint.exists() or (directory/"training.json").exists():
            raise RuntimeError("V4 orphaned training artifact")
        write_json(job_path,manifest)
    if (directory/"training.json").exists():
        result=read_json(directory/"training.json")
        if not checkpoint.exists() or len(result["training_history"])!=epochs or result["job"]!=manifest:
            raise RuntimeError("V4 completed training record mismatch")
        return result
    if (directory/"failure.json").exists():
        raise RuntimeError("Prior V4 training failed. See original failure.json.")
    with FileLock(ROOT/"results"/".training.lock",timeout=600):
        seed_everything(seed)
        device=select_device()
        if device.type!="cuda": raise RuntimeError("Formal V2 requires the checked CUDA GPU")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model=None;optimizer=None;loaders=[]
        history=[];elapsed_prior=0.; peak_prior=0
        start=time.perf_counter()
        try:
            model=MLP(strategy).to(device)
            optimizer=(torch.optim.Adam(model.parameters(),lr=strategy.learning_rate,weight_decay=strategy.weight_decay)
                if strategy.optimizer=="Adam" else torch.optim.SGD(model.parameters(),lr=strategy.learning_rate,weight_decay=strategy.weight_decay))
            generator=torch.Generator().manual_seed(seed)
            train_loader=DataLoader(train_data,batch_size=strategy.batch_size,shuffle=True,generator=generator,num_workers=0)
            val_loader=DataLoader(validation,batch_size=256,shuffle=False,num_workers=0) if validation is not None else None
            loaders=[train_loader,val_loader]
            if checkpoint.exists():
                state=torch.load(checkpoint,map_location="cpu",weights_only=False)
                if state["candidate"]!=config or state["seed"]!=seed or state["epochs"]!=epochs or state["final"]!=final:
                    raise RuntimeError("Checkpoint protocol mismatch")
                model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
                generator.set_state(state["loader_rng"]);torch.set_rng_state(state["cpu_rng"])
                torch.cuda.set_rng_state_all(state["cuda_rng"])
                history=state["history"];elapsed_prior=state["training_time"];peak_prior=state["peak_gpu_bytes"]
            for epoch in range(len(history),epochs):
                torch.cuda.reset_peak_memory_stats(device)
                epoch_start=time.perf_counter();model.train();loss_sum=0.;correct=0;count=0
                for x,y in train_loader:
                    x,y=x.to(device),y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits=model(x);loss=torch.nn.functional.cross_entropy(logits,y)
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                    loss.backward();optimizer.step()
                    loss_sum+=loss.item()*len(y);correct+=(logits.argmax(1)==y).sum().item();count+=len(y)
                    del x,y,logits,loss
                accuracy,vloss=measure(model,val_loader,device) if val_loader is not None else (None,None)
                torch.cuda.synchronize()
                row={"epoch":epoch+1,"train_loss":loss_sum/count,"train_accuracy":correct/count,
                     "val_loss":vloss,"val_accuracy":accuracy,"learning_rate":optimizer.param_groups[0]["lr"],
                     "epoch_time":time.perf_counter()-epoch_start,
                     "generalization_gap":correct/count-accuracy if accuracy is not None else None,
                     "gpu_peak_bytes":torch.cuda.max_memory_allocated(device)}
                history.append(row)
                elapsed=elapsed_prior+time.perf_counter()-start
                peak_prior=peak=max(peak_prior,row["gpu_peak_bytes"])
                state={"candidate":config,"seed":seed,"epochs":epochs,"final":final,"model":model.state_dict(),
                       "optimizer":optimizer.state_dict(),"history":history,"loader_rng":generator.get_state(),
                       "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
                       "training_time":elapsed,"peak_gpu_bytes":peak}
                temp=directory/"checkpoint.tmp";torch.save(state,temp);temp.replace(checkpoint)
                write_json(progress,{"status":"running","candidate":config,"seed":seed,"epochs":epochs,
                                     "training_history":history,"training_time":elapsed,"peak_gpu_bytes":peak})
                print(directory.name,"epoch",epoch+1,"train_loss",round(row["train_loss"],4),
                      "val_accuracy",accuracy,"gpu_peak_mb",round(peak/1024**2,1),flush=True)
                if pause_at is not None and epoch+1==pause_at:
                    return {"status":"paused","completed_epochs":epoch+1}
            result={"job":manifest,"candidate":config,"seed":seed,"epochs":epochs,"training_history":history,
                    "validation_accuracy":history[-1]["val_accuracy"],"validation_loss":history[-1]["val_loss"],
                    "training_time":elapsed_prior+time.perf_counter()-start,
                    "peak_gpu_bytes":max(peak_prior,torch.cuda.max_memory_allocated(device)),
                    "device":str(device),"precision":"float32","status":"completed","checkpoint":str(checkpoint)}
            write_json(directory/"training.json",result)
            return result
        except Exception as exc:
            write_json(directory/"failure.json",{"status":"failed","error_type":type(exc).__name__,
                "error":"CUDA out of memory" if isinstance(exc,torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower() else str(exc),
                "seed":seed,"candidate":config,"epochs":epochs,"completed_epochs":len(history),
                "training_time":elapsed_prior+time.perf_counter()-start,
                "peak_gpu_bytes":max(peak_prior,torch.cuda.max_memory_allocated(device)),
                "timestamp_utc":utc_now()})
            raise
        finally:
            # Drop checkpoint dictionaries and loader references before clearing the CUDA cache.
            if "state" in locals(): del state
            if "train_loader" in locals(): del train_loader
            if "val_loader" in locals(): del val_loader
            if optimizer is not None: del optimizer
            if model is not None: del model
            del loaders
            gc.collect();torch.cuda.empty_cache()

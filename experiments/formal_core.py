"""Formal V2 shared data and training, isolated from historical outputs."""
import gc, hashlib, math, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from filelock import FileLock
from common import ROOT, Strategy, initial_strategy, read_json, write_json, utc_now
from data import VerifiedFashionMNIST, tensors
from model import MLP, seed_everything, select_device
from evaluator import measure

BASE = ROOT / "results" / "formal_v2"
CFG = ROOT / "configs" / "formal_v2.json"
def setup():
    for sub in ("search_2026","search_2027","search_2028","final_comparison","figures","summary","pilot"):
        (BASE/sub).mkdir(parents=True,exist_ok=True)
def search_bundle():
    setup()
    ds=VerifiedFashionMNIST(ROOT/"data",train=True,download=False)
    generator=torch.Generator().manual_seed(2026)
    tr=[];va=[];counts={}
    for c in range(10):
        indices=torch.where(ds.targets==c)[0]
        indices=indices[torch.randperm(len(indices),generator=generator)]
        n=round(len(indices)*0.2)
        va.extend(indices[:n].tolist());tr.extend(indices[n:].tolist())
        counts[str(c)]={"train":len(indices)-n,"validation":n}
    assert len(tr)==48000 and len(va)==12000 and not set(tr).intersection(va)
    assert len(set(tr+va))==60000
    digest=hashlib.sha256(torch.tensor(tr+va,dtype=torch.int64).numpy().tobytes()).hexdigest()
    manifest={"seed":2026,"train_size":len(tr),"validation_size":len(va),"class_counts":counts,
              "train_indices":tr,"validation_indices":va,"split_id":digest,"method":"stratified 80/20"}
    path=BASE/"summary"/"split.json"
    if path.exists():
        if read_json(path)!=manifest: raise RuntimeError("Existing formal split differs from deterministic split")
    else: write_json(path,manifest)
    return tensors(ds,torch.tensor(tr)),tensors(ds,torch.tensor(va)),digest

def train(strategy, train_data, validation, epochs, seed, directory, final=False):
    strategy=Strategy.parse(strategy) if not isinstance(strategy,Strategy) else strategy
    if epochs not in (10,20,30,40,50): raise ValueError("Formal protocol requires 10, 20, 30, 40 or 50 epochs")
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    config=strategy.to_dict(); checkpoint=directory/"checkpoint.pt"; progress=directory/"progress.json"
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
                     "val_loss":vloss,"val_accuracy":accuracy,"learning_rate":strategy.learning_rate,
                     "epoch_time":time.perf_counter()-epoch_start}
                history.append(row)
                elapsed=elapsed_prior+time.perf_counter()-start
                peak=max(peak_prior,torch.cuda.max_memory_allocated(device))
                state={"candidate":config,"seed":seed,"epochs":epochs,"final":final,"model":model.state_dict(),
                       "optimizer":optimizer.state_dict(),"history":history,"loader_rng":generator.get_state(),
                       "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
                       "training_time":elapsed,"peak_gpu_bytes":peak}
                temp=directory/"checkpoint.tmp";torch.save(state,temp);temp.replace(checkpoint)
                write_json(progress,{"status":"running","candidate":config,"seed":seed,"epochs":epochs,
                                     "training_history":history,"training_time":elapsed,"peak_gpu_bytes":peak})
                print(directory.name,"epoch",epoch+1,"train_loss",round(row["train_loss"],4),
                      "val_accuracy",accuracy,"gpu_peak_mb",round(peak/1024**2,1),flush=True)
            result={"candidate":config,"seed":seed,"epochs":epochs,"training_history":history,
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

def pilot():
    setup()
    from api_client import test_connection
    api=test_connection();write_json(BASE/"summary"/"api_preflight.json",api)
    if not api["chat_ok"]:raise RuntimeError("API preflight failed: "+str(api["errors"]))
    train_data,validation,split=search_bundle()
    result=train(initial_strategy(),train_data,validation,10,42,BASE/"pilot")
    h=result["training_history"]
    ok=(len(h)==10 and all(math.isfinite(r["train_loss"]) and math.isfinite(r["val_loss"]) for r in h)
        and h[-1]["train_loss"]<h[0]["train_loss"] and h[-1]["val_loss"]<h[0]["val_loss"]
        and result["peak_gpu_bytes"]<torch.cuda.get_device_properties(0).total_memory
        and result["training_time"]<3600)
    result.update({"split_id":split,"gate_passed":ok,"gate_definition":"finite losses, decreasing first-to-last train and validation loss, peak allocated below device memory, total time under 1 hour"})
    write_json(BASE/"pilot"/"result.json",result)
    if not ok: raise RuntimeError("Pilot quality gate failed; formal search stopped")
    print("PILOT_PASSED",result["training_time"],result["peak_gpu_bytes"],flush=True)

if __name__=="__main__": pilot()

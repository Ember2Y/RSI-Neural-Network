"""Select using validation only, then train ten final models."""
import json, math, statistics
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from common import ROOT, Strategy, initial_strategy, read_json, write_json
from data import VerifiedFashionMNIST, tensors
from model import MLP, select_device
from experiments.formal_core import BASE, train

def select():
    summaries=[read_json(BASE/f"search_{s}"/"summary.json") for s in (2026,2027,2028)]
    if any(s["status"]!="completed" or s["real_training_attempts"]!=12 for s in summaries):
        raise RuntimeError("All three formal searches must complete before selection")
    winner=sorted(summaries,key=lambda s:(-s["best_accuracy"],s["search_seed"]))[0]
    result={"rule":"highest validation accuracy, ties by smaller search seed",
            "chosen_search_seed":winner["search_seed"],"validation_accuracy":winner["best_accuracy"],
            "candidate":winner["best_config"],"searches":[{"seed":s["search_seed"],"accuracy":s["best_accuracy"]} for s in summaries],
            "test_data_used_for_selection":False}
    path=BASE/"summary"/"selected_strategy.json"
    if path.exists() and read_json(path)!=result:raise RuntimeError("Existing strategy decision differs")
    write_json(path,result);return result

def test_checkpoint(training, test_data):
    device=select_device();state=torch.load(training["checkpoint"],map_location="cpu",weights_only=False)
    model=MLP(Strategy.parse(training["candidate"])).to(device);model.load_state_dict(state["model"]);model.eval()
    confusion=torch.zeros((10,10),dtype=torch.int64);loss=0.;n=0
    with torch.no_grad():
        for x,y in DataLoader(test_data,batch_size=256,shuffle=False,num_workers=0):
            x,y=x.to(device),y.to(device);logits=model(x)
            loss+=torch.nn.functional.cross_entropy(logits,y,reduction="sum").item()
            preds=logits.argmax(1)
            confusion+=torch.bincount((y*10+preds).cpu(),minlength=100).reshape(10,10)
            n+=len(y)
    result={"test_accuracy":confusion.diag().sum().item()/n,"test_loss":loss/n,
            "confusion_matrix":confusion.tolist(),
            "class_accuracy":[confusion[i,i].item()/confusion[i].sum().item() for i in range(10)],"test_size":n}
    del model
    torch.cuda.empty_cache()
    return result

def run():
    chosen=select()
    train_ds=tensors(VerifiedFashionMNIST(ROOT/"data",train=True,download=False))
    # The test partition is opened only after all three search results and the selection have been persisted.
    test_ds=tensors(VerifiedFashionMNIST(ROOT/"data",train=False,download=False))
    records=[]
    for label,candidate in [("Baseline",initial_strategy().to_dict()),("RSI",chosen["candidate"])]:
        for seed in (42,43,44,45,46):
            directory=BASE/"final_comparison"/label/f"seed_{seed}"
            path=directory/"result.json"
            if path.exists():
                result=read_json(path)
            else:
                training=train(candidate,train_ds,None,20,seed,directory,final=True)
                result={"experiment":label,**training,**test_checkpoint(training,test_ds)}
                write_json(path,result)
            records.append(result)
    baseline=[r for r in records if r["experiment"]=="Baseline"]
    rsi=[r for r in records if r["experiment"]=="RSI"]
    diffs=[b["test_accuracy"]-a["test_accuracy"] for a,b in zip(baseline,rsi)]
    mean=statistics.mean(diffs);sd=statistics.stdev(diffs);half=2.776445105*sd/math.sqrt(5)
    summary={"status":"completed","selection":chosen,"records":records,"paired_differences":diffs,
             "mean_difference":mean,"difference_sample_std":sd,"confidence_interval_95":[mean-half,mean+half],
             "confidence_interval_method":"two-sided Student t, df=4, paired seeds",
             "groups":{name:{"accuracy_mean":statistics.mean(r["test_accuracy"] for r in rows),
                              "accuracy_std":statistics.stdev(r["test_accuracy"] for r in rows),
                              "loss_mean":statistics.mean(r["test_loss"] for r in rows)}
                       for name,rows in [("Baseline",baseline),("RSI",rsi)]}}
    write_json(BASE/"final_comparison"/"summary.json",summary)
    print("FINAL_DONE",json.dumps(summary["groups"]),flush=True)
if __name__=="__main__":run()

"""All figures are derived from saved real experiment records."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, read_json

def plot_all(run_dir=None):
    if run_dir is None:
        metrics=ROOT/"results/metrics/gepa_rsi_latest.json"
        if not metrics.exists():
            raise RuntimeError("No real GEPA experiment exists. Refusing to fabricate curves.")
        run_dir=Path(read_json(metrics)["run_dir"])
    else:
        run_dir=Path(run_dir)
    records=[r for r in read_json(run_dir/"evaluations.json") if r["trained"]]
    if not records:
        raise RuntimeError("No real training results")
    out=ROOT/"results/figures"
    out.mkdir(parents=True,exist_ok=True)
    x=[r["training_evaluation"] for r in records]
    accuracy=[r["validation_accuracy"] for r in records]
    loss=[r["validation_loss"] for r in records]
    best=[]
    for value in accuracy:
        best.append(max(best[-1] if best else 0.,value))
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(x,accuracy,"o-",label="Candidate")
    ax.plot(x,best,"s--",label="Best so far")
    ax.set(xlabel="Real training evaluation",ylabel="Validation accuracy",title="GEPA-RSI search")
    ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/"accuracy_curve.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(x,loss,"o-",color="tab:orange")
    ax.set(xlabel="Real training evaluation",ylabel="Validation cross-entropy",title="Measured validation loss")
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/"loss_curve.png",dpi=180);plt.close(fig)
    params=["learning_rate","hidden_dim","dropout","weight_decay","batch_size","optimizer"]
    fig,axes=plt.subplots(3,2,figsize=(10,9))
    for ax,key in zip(axes.flat,params):
        values=[r["candidate"][key] for r in records]
        if key=="optimizer":
            values=[0 if v=="Adam" else 1 for v in values];ax.set_yticks([0,1],["Adam","SGD"])
        ax.plot(x,values,"o-")
        if key=="learning_rate": ax.set_yscale("log")
        ax.set(xlabel="Real training evaluation",ylabel=key);ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(out/"hyperparameter_evolution.png",dpi=180);plt.close(fig)
    ablation_path=ROOT/"results/metrics/ablation_comparison.json"
    rows=read_json(ablation_path) if ablation_path.exists() else []
    if rows:
        fig,ax=plt.subplots(figsize=(9,5))
        bars=ax.bar([r["experiment"] for r in rows],[r["validation_accuracy"] for r in rows])
        ax.bar_label(bars,labels=[f"{r['validation_accuracy']*100:.2f}%" for r in rows],padding=4)
        ax.set_ylim(0,0.94)
        ax.set(ylabel="Validation accuracy",title="Ablation comparison on a fixed search split")
        ax.tick_params(axis="x",labelrotation=15)
    else:
        fig,ax=plt.subplots(figsize=(7,4.5))
        ax.bar(["Initial","GEPA-RSI"],[accuracy[0],max(accuracy)])
        ax.set(ylabel="Validation accuracy",title="Initial and selected strategy")
    fig.tight_layout();fig.savefig(out/"experiment_comparison.png",dpi=180);plt.close(fig)
    final_path=ROOT/"results/metrics/final_test_latest.json"
    if final_path.exists():
        final=read_json(final_path)
        names=list(final["aggregates"])
        fig,ax=plt.subplots(figsize=(7,4.5))
        bars=ax.bar(names,[final["aggregates"][n]["test_accuracy_mean"] for n in names],
               yerr=[final["aggregates"][n]["test_accuracy_std"] for n in names],capsize=7)
        ax.bar_label(bars,labels=[f"{final['aggregates'][n]['test_accuracy_mean']*100:.2f}%" for n in names],padding=7)
        ax.set_ylim(0,0.96)
        ax.set(ylabel="Official test accuracy",title="Three-seed mean and sample standard deviation")
        fig.tight_layout();fig.savefig(out/"final_test_comparison.png",dpi=180);plt.close(fig)
    return out

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path)
    args=parser.parse_args()
    print(plot_all(args.run_dir))

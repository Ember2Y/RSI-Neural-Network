"""Summaries and plots from the fifteen real convergence training logs."""
from collections import Counter
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT
from experiments.v4_common import BASE, PROTOCOL, file_hash, freeze

COLORS=("#235789","#E08E1B","#25836E","#9255A5","#B64749","#64748B")
EPOCHS=PROTOCOL["phase1"]["report_epochs"]
LABELS=tuple(PROTOCOL["strategies"]["phase1_frozen"])
FIELDS=("train_loss","train_accuracy","val_loss","val_accuracy","learning_rate","generalization_gap","epoch_time","gpu_peak_bytes")


def save(fig, name):
    p=BASE/"figures"/name
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp.png")
    fig.savefig(tmp,dpi=185,bbox_inches="tight",facecolor="white")
    tmp.replace(p)
    plt.close(fig)


def doc(name, content):
    p=ROOT/"report"/name
    tmp=p.with_suffix(".tmp.md")
    tmp.write_text(content,encoding="utf-8")
    tmp.replace(p)


def mean_sd(values):
    x=list(values)
    return {"mean":st.mean(x),"sd":st.stdev(x) if len(x)>1 else None,"n":len(x)}


def sd_curve(ax, x, data, label, color, *, line="-"):
    m=np.mean(data,axis=0)
    s=np.std(data,axis=0,ddof=1)
    ax.plot(x,m,line,label=label,color=color,linewidth=1.7)
    ax.fill_between(x,m-s,m+s,color=color,alpha=.13,linewidth=0)


def build(out):
    groups={label:sorted((r for r in out["rows"] if r["strategy"]==label),key=lambda r:r["seed"]) for label in LABELS}
    if out["trainings"]!=15:
        raise ValueError("Incomplete convergence experiment")
    detail={}
    for label, rows in groups.items():
        if [r["seed"] for r in rows]!=PROTOCOL["training"]["seeds"]["convergence"] or any(
            [v["epoch"] for v in r["record"]["training_history"]]!=list(range(1,51)) for r in rows):
            raise ValueError("Incomplete convergence curves")
        histories=[r["record"]["training_history"] for r in rows]
        moments={str(e):{k:mean_sd(h[e-1][k] for h in histories) for k in FIELDS} for e in EPOCHS}
        curve={k:[mean_sd(h[e][k] for h in histories) for e in range(50)] for k in FIELDS}
        best={str(r["seed"]):max(r["record"]["training_history"],key=lambda q:q["val_accuracy"])["epoch"] for r in rows}
        diffs={f"{after}-{before}":{k:mean_sd(h[after-1][k]-h[before-1][k] for h in histories)
                    for k in ("train_loss","val_loss","val_accuracy","generalization_gap")}
               for before,after in ((20,30),(30,40),(40,50),(20,40))}
        best_loss={str(r["seed"]):min(r["record"]["training_history"],key=lambda q:q["val_loss"])["epoch"] for r in rows}
        detail[label]={"best_val_loss_epoch_by_seed":best_loss,"endpoints":moments,"curve":curve,"best_epoch_by_seed":best,
                     "best_epoch_histogram":{str(e):n for e,n in sorted(Counter(best.values()).items())},
                     "per_seed_best":[{"seed":row["seed"],"epoch":best[str(row["seed"])],
                       "val_accuracy":h[best[str(row["seed"])]-1]["val_accuracy"]} for row,h in zip(rows,histories,strict=True)],
                     "paired_epoch_changes":diffs,
                     "training_time_seconds":mean_sd(r["record"]["training_time"] for r in rows),
                     "training_time_sum_seconds":sum(r["record"]["training_time"] for r in rows),
                     "peak_allocated_bytes":max(r["record"]["peak_gpu_bytes"] for r in rows)}
    for filename, title, panels in [
        ("convergence_accuracy_mean_std.png","Accuracy throughout training",
         (("train_accuracy","Training accuracy (%)",100),("val_accuracy","Validation accuracy (%)",100))),
        ("convergence_loss_mean_std.png","Cross-entropy throughout training",
         (("train_loss","Training cross-entropy",1),("val_loss","Validation cross-entropy",1))),
        ("generalization_gap.png","Training–validation accuracy gap",
         (("generalization_gap","Online train − validation (pp)",100),))]:
        fig, axes=plt.subplots(1,len(panels),figsize=(5.8*len(panels),4.35),squeeze=False)
        for ax,(metric,y,scale) in zip(axes.flat,panels,strict=True):
            for i,(label,rows) in enumerate(groups.items()):
                values=np.asarray([[h[metric] for h in r["record"]["training_history"]] for r in rows])*scale
                sd_curve(ax,np.arange(1,51),values,label,COLORS[i])
            if metric=="generalization_gap": ax.axhline(0,color="#999999",linewidth=.7)
            ax.axvline(20,color="#999999",linewidth=.7,linestyle=":")
            ax.axvline(40,color="#999999",linewidth=.7,linestyle=":")
            ax.set(xlabel="Epoch",ylabel=y)
            ax.grid(axis="y",alpha=.2)
        axes[0,0].legend(frameon=False,fontsize=8)
        fig.suptitle(f"{title}\nMean ± sample SD across 5 training seeds per strategy",fontsize=12)
        fig.tight_layout(rect=(0,0,1,.94))
        save(fig,filename)
    source=BASE/"convergence/summary.json"
    freeze(BASE/"convergence/analysis.json",{"status":"completed","training_runs":15,
            "training_seed_n":5,"log_sha256":file_hash(source),"analysis_source_sha256":file_hash(Path(__file__)),
            "strategies":detail})
    lines=["# V4 多种子收敛性分析","",
           "三种历史冻结策略各训练 50 轮，使用相同的 48,000／12,000 划分及种子 42–46。学习率在各次训练内恒定，训练实现不依赖预设总轮数。以下为同一长训练轨迹的检查点，轮次之间不能当作独立重复。全程未用测试集。","",
           "| 策略 | 轮数 | 训练损失 均值 ± SD | 验证损失 均值 ± SD | 训练准确率 均值 ± SD | 验证准确率 均值 ± SD | 训练减验证准确率 均值 ± SD（百分点） |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(d,s=1,p=""): return f"{d['mean']*s:.4f}{p} ± {d['sd']*s:.4f}{p}"
    for label,d in detail.items():
        for e,metrics in d["endpoints"].items():
            lines.append(f"| {label} | {e} | {fmt(metrics['train_loss'])} | {fmt(metrics['val_loss'])} | "
                         f"{fmt(metrics['train_accuracy'],100,'%')} | {fmt(metrics['val_accuracy'],100,'%')} | {fmt(metrics['generalization_gap'],100)} |")
    lines += ["","## 20 轮之后的变化","",
             "| 策略 | 后期区间 | 配对验证准确率差均值 ± SD（百分点） | 配对验证损失变化均值 ± SD |",
             "|---|---|---:|---:|"]
    for label,d in detail.items():
        for term,vals in d["paired_epoch_changes"].items():
            lines.append(f"| {label} | {term} | {fmt(vals['val_accuracy'],100)} | {fmt(vals['val_loss'])} |")
    lines += ["","验证准确率上升与验证损失上升可以同时出现。准确率考察分类结果，交叉熵也受预测置信度影响。训练准确率是在启用 dropout 时批内计量的即时准确率，验证准确率取自轮末评估，两者的差只用作诊断。围绕 20 轮的后续变化应结合幅度、种子间波动和验证损失解读。40 轮是预注册扩展预算，本设计无法确定全局最优训练轮次。","",
             "## 最佳轮次与训练成本","",
             "| 策略 | 种子 42–46 的最佳轮次 | 平均轨迹峰值轮次 | 单次训练秒数 均值 ± SD | 峰值分配 MiB |",
             "|---|---|---:|---:|---:|"]
    for label,d in detail.items():
        mean_best=max(range(1,51),key=lambda ep:d["curve"]["val_accuracy"][ep-1]["mean"])
        lines.append(f"| {label} | {', '.join(map(str,d['best_epoch_by_seed'].values()))} | {mean_best} | {fmt(d['training_time_seconds'])} | {d['peak_allocated_bytes']/2**20:.2f} |")
        h=d["paired_epoch_changes"]
        before,after=20,40
        v=h[f"{after}-{before}"]["val_accuracy"]["mean"]*100
        l=h[f"{after}-{before}"]["val_loss"]["mean"]
        c=h["50-40"]["val_accuracy"]["mean"]*100
        f=h["50-40"]["val_loss"]["mean"]
        direction=lambda n: "上升" if n>0 else "下降" if n<0 else "持平"
        tr=h["50-40"]["train_loss"]["mean"]
        gap=h["50-40"]["generalization_gap"]["mean"]*100
        sign=sum(q["val_accuracy"] > row["record"]["training_history"][19]["val_accuracy"]
                 for row in groups[label] for q in [row["record"]["training_history"][39]])
        mean_loss_best=min(range(1,51),key=lambda ep:d["curve"]["val_loss"][ep-1]["mean"])
        claim=("后 10 轮仍降低训练损失，但提高验证损失并扩大准确率差，存在过拟合迹象。"
               if tr<0<f and gap>0 else "这三个指标在 40 到 50 轮没有同时呈现训练损失下降、验证损失上升和准确率差扩大。")
        d["interpretation"]=(f"{label} 在 20 到 40 轮的平均验证准确率{direction(v)}（{v:+.3f} 个百分点，"
                             f"{sign}/5 个种子的端点准确率提高），验证损失{direction(l)}（{l:+.4f}）。"
                             f"40 到 50 轮的平均验证准确率变化 {c:+.3f} 个百分点，验证损失变化 {f:+.4f}，"
                             f"训练损失变化 {tr:+.4f}，训练与验证准确率差变化 {gap:+.3f} 个百分点。{claim}"
                             f"平均验证损失最低在第 {mean_loss_best} 轮。")
    lines += ["", "同一策略中若验证准确率峰值并列，最佳轮次取最早的一轮。峰值显存为 PyTorch 分配值。",""]
    lines.extend(f"- {d['interpretation']}" for d in detail.values())
    lines += ["", "原始逐轮数据与配对变化详见 [收敛日志](../results/formal_v4/convergence/summary.json) 和 [收敛统计](../results/formal_v4/convergence/analysis.json)。",""]
    for name in ("convergence_accuracy_mean_std.png","convergence_loss_mean_std.png","generalization_gap.png"):
        lines += [f"![{name}](../results/formal_v4/figures/{name})",""]
    doc("v4_convergence.md","\n".join(lines))
    return detail

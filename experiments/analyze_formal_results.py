"""Create formal figures and reports strictly from saved experiment records."""
import json, math, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, read_json, write_json, utc_now
from experiments.formal_core import BASE

def run():
    seeds=(2026,2027,2028)
    searches=[read_json(BASE/f"search_{s}"/"summary.json") for s in seeds]
    rows=[read_json(BASE/f"search_{s}"/"evaluations.json") for s in seeds]
    final=read_json(BASE/"final_comparison"/"summary.json")
    figures=BASE/"figures";figures.mkdir(exist_ok=True)
    for key,name,label in [("validation_accuracy","formal_search_accuracy.png","Validation accuracy"),
                           ("validation_loss","formal_search_loss.png","Validation loss")]:
        fig,ax=plt.subplots(figsize=(9,5))
        for seed,records in zip(seeds,rows):
            valid=[r for r in records if r["trained"]]
            ax.plot([r["training_evaluation"] for r in valid],[r[key] for r in valid],marker="o",label=str(seed))
        ax.set(xlabel="Real training attempt",ylabel=label,title="Independent GEPA searches")
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/name,dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    vals=[s["best_accuracy"] for s in searches];bars=ax.bar([str(s) for s in seeds],vals)
    ax.bar_label(bars,labels=[f"{v:.3%}" for v in vals],padding=3);ax.set_ylim(0,1)
    ax.set(xlabel="Search seed",ylabel="Best validation accuracy",title="Search stability")
    fig.tight_layout();fig.savefig(figures/"search_stability.png",dpi=180);plt.close(fig)
    for key,name,label in [("test_accuracy","final_accuracy_comparison.png","Test accuracy"),
                            ("test_loss","final_loss_comparison.png","Test loss")]:
        fig,ax=plt.subplots(figsize=(8,5))
        for group in ("Baseline","RSI"):
            rec=[r for r in final["records"] if r["experiment"]==group]
            ax.plot([r["seed"] for r in rec],[r[key] for r in rec],marker="o",label=group)
        ax.set(xlabel="Training seed",ylabel=label,title="Final paired test results")
        ax.set_xticks([42,43,44,45,46]);ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(figures/name,dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for group in ("Baseline","RSI"):
        subset=[r for r in final["records"] if r["experiment"]==group]
        for idx,(metric,axis) in enumerate((("train_loss",axes[0]),("train_accuracy",axes[1]))):
            values=np.array([[e[metric] for e in r["training_history"]] for r in subset])
            axis.plot(range(1,21),values.mean(axis=0),label=group)
            axis.fill_between(range(1,21),values.min(axis=0),values.max(axis=0),alpha=.15)
            axis.set(xlabel="Epoch",ylabel=metric.replace("_"," ").title())
            axis.grid(alpha=.2);axis.legend()
    fig.suptitle("Final training curves, five-seed mean and range");fig.tight_layout()
    fig.savefig(figures/"training_curves.png",dpi=180);plt.close(fig)
    # Aggregate all five confusion matrices per group, with one observation per test example per seed.
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,group in zip(axes,("Baseline","RSI")):
        matrix=sum(np.array(r["confusion_matrix"]) for r in final["records"] if r["experiment"]==group)
        norm=matrix/matrix.sum(axis=1,keepdims=True)
        im=ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
        ax.set(title=group,xlabel="Predicted class",ylabel="True class",xticks=range(10),yticks=range(10))
    fig.colorbar(im,ax=axes.tolist(),label="Row-normalized fraction")
    fig.savefig(figures/"confusion_matrix.png",dpi=180,bbox_inches="tight");plt.close(fig)
    labels=["T-shirt","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(10)
    for offset,group in [(-.19,"Baseline"),(.19,"RSI")]:
        values=np.mean([r["class_accuracy"] for r in final["records"] if r["experiment"]==group],axis=0)
        ax.bar(x+offset,values,width=.38,label=group)
    ax.set(xticks=x,xticklabels=labels,ylabel="Mean class accuracy",title="Per-class test accuracy across five seeds",ylim=(0,1))
    ax.tick_params(axis="x",labelrotation=30);ax.legend();fig.tight_layout();fig.savefig(figures/"class_accuracy.png",dpi=180);plt.close(fig)
    params=["learning_rate","hidden_dim","dropout","weight_decay","batch_size","optimizer"]
    fig,axes=plt.subplots(3,2,figsize=(11,10))
    for ax,param in zip(axes.flat,params):
        for seed,recs in zip(seeds,rows):
            valid=[r for r in recs if r["trained"]]
            vals=[r["candidate"][param] for r in valid]
            if param=="optimizer":vals=[0 if x=="Adam" else 1 for x in vals]
            ax.plot([r["training_evaluation"] for r in valid],vals,marker="o",label=str(seed))
        if param=="optimizer":ax.set_yticks([0,1],["Adam","SGD"])
        if param=="learning_rate":ax.set_yscale("log")
        ax.set(xlabel="Real training attempt",ylabel=param);ax.grid(alpha=.2)
    axes.flat[0].legend();fig.tight_layout();fig.savefig(figures/"hyperparameter_evolution.png",dpi=180);plt.close(fig)
    pilot=read_json(BASE/"pilot/result.json")
    table=["| 搜索种子 | 初始验证准确率 | 最佳验证准确率 | 最后候选 | 平均 | 真实训练 | 失败 | 反思 | HTTP 请求 | 搜索耗时秒 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in searches:
        table.append(f"| {s['search_seed']} | {s['initial_accuracy']:.4%} | {s['best_accuracy']:.4%} | {s['last_accuracy']:.4%} | {s['mean_accuracy']:.4%} | {s['real_training_attempts']} | {s['failed_trainings']} | {s['reflection_proposals']} | {s['api_request_counts']['http_requests']} | {s['search_wall_time']:.1f} |")
    records=final["records"]; pilot_peak=pilot["peak_gpu_bytes"]
    total_time=pilot["training_time"]+sum(s["training_time_total"] for s in searches)+sum(r["training_time"] for r in records)
    peaks=[pilot_peak]+[s["peak_gpu_bytes"] for s in searches]+[r["peak_gpu_bytes"] for r in records]
    baseline=final["groups"]["Baseline"];rsi=final["groups"]["RSI"];lo,hi=final["confidence_interval_95"]
    header=["# 正式实验 V2 报告","","## 协议","","Fashion-MNIST 官方训练集按类别分层，种子 2026，训练 48000 张、验证 12000 张。三次搜索共享划分，每个候选训练 10 轮，候选训练种子固定为 42，搜索种子分别为 2026、2027、2028。每组真实训练预算为 12，GPU 串行，FP32。",
            "","最终策略在读取测试数据前按最佳验证准确率选择，同分时取较小搜索种子。随后使用官方训练集 60000 张训练 20 轮，官方测试集 10000 张只用于最终评估。各组使用配对种子 42 至 46。最终训练使用全部训练数据，故不设验证集，也不在训练过程中查看官方测试集。训练曲线仅显示训练指标。","","## 预实验", "",
            f"十轮预实验耗时 {pilot['training_time']:.2f} 秒，峰值已分配显存 {pilot_peak/1024**2:.1f} MiB。训练损失 {pilot['training_history'][0]['train_loss']:.4f} 降至 {pilot['training_history'][-1]['train_loss']:.4f}，最终验证准确率 {pilot['validation_accuracy']:.4%}。",
            "","## 独立搜索",""]+table
    header+=["","每次搜索最佳配置如下。"]
    for s in searches:header+=["",f"搜索 {s['search_seed']}","", "```json",json.dumps(s["best_config"],indent=2),"```"]
    header+=["","## 最终比较","",f"Baseline 测试准确率为 {baseline['accuracy_mean']:.4%} ± {baseline['accuracy_std']:.4%}，RSI 为 {rsi['accuracy_mean']:.4%} ± {rsi['accuracy_std']:.4%}。± 表示五次的样本标准差。",
             "",f"RSI 减 Baseline 的配对差均值为 {final['mean_difference']*100:+.3f} 个百分点，95% 双侧配对 t 区间为 [{lo*100:+.3f}, {hi*100:+.3f}] 个百分点，df=4。仅有五组种子，区间依赖配对差近似正态假设。",
             "","| 种子 | Baseline 测试准确率 | RSI 测试准确率 | 配对差（百分点） |","| --- | --- | --- | --- |"]
    for seed,diff in zip(range(42,47),final["paired_differences"]):
        b=next(r for r in records if r["experiment"]=="Baseline" and r["seed"]==seed)
        r=next(r for r in records if r["experiment"]=="RSI" and r["seed"]==seed)
        header.append(f"| {seed} | {b['test_accuracy']:.4%} | {r['test_accuracy']:.4%} | {diff*100:+.3f} |")
    header+=["","## 成本与硬件","",f"预实验、正式搜索与最终训练的累计训练计时为 {total_time:.1f} 秒，最大 PyTorch 已分配显存峰值 {max(peaks)/1024**2:.1f} MiB。该计数不包含驱动和其他程序占用，不能等同于整卡显存占用。",
             "",f"三次搜索 HTTP 请求数分别为 {', '.join(str(s['api_request_counts']['http_requests']) for s in searches)}，包含各自预检及 SDK 重试。GEPA metric calls 分别为 {', '.join(str(s['gepa_metric_calls']) for s in searches)}，与真实训练次数分开记录。中转站未提供可核验单价或账单，API 货币成本未知。",
             "","## 机制与局限","","本项目优化 Harness / Training Strategy 层面的训练策略，PyTorch 权重通过反向传播更新，GEPA 负责外层反思式进化。没有训练 LLM 自身权重。",
             "","V1 到 V2 同时改变了数据规模和训练轮数，不能从两轮结果中单独归因任一因素。V1 消融提示反思与选择可能影响结果，正式 V2 没有新做消融，因此不能断言具体机制的因果贡献。GEPA 反馈有随机初始化、模型随机输出和有限验证样本带来的噪声。部分候选下降可能与超参数交互、短期优化轨迹或泛化差距有关，日志提供观察，不能确定单一原因。",
             "","三次搜索使用同一验证集并以其中最高值选择，存在验证集过拟合与多重比较风险。各搜索随机种子不同，但大模型服务可能非确定性，完整重现需要保留现有候选和响应。搜索仅三次，最终训练仅五个种子，不宜扩大统计结论。GPU 峰值按训练批次记录，数据保留在 CPU，使用 DataLoader 串行训练。"]
    (ROOT/"report/formal_experiment_report.md").write_text("\n".join(header)+"\n",encoding="utf-8")
    analysis=["# 正式实验分析","","本报告基于 formal_v2 真实日志。","","## 稳定性",""]+table+["","不同候选与曲线见搜索日志和图表。", "", "## 公平性与解释","","Baseline 与 RSI 使用相同数据、20 Epoch、配对种子和测试方法。训练策略参数不同是研究变量。最终测试不用于选择策略。五个模型的类别准确率和归一化混淆矩阵均已保存。","", "V1 的小样本两轮搜索与本次实验的划分和训练轮数均不同，不能单独量化数据规模或训练轮数的效果。V2 未开展新的反思或选择消融。候选性能下降可能有多个原因，相关性不构成因果证据。","",f"配对平均差为 {final['mean_difference']*100:+.3f} 个百分点，95% 区间 [{lo*100:+.3f}, {hi*100:+.3f}]，样本量仅为 5。"]
    (ROOT/"report/formal_experiment_analysis.md").write_text("\n".join(analysis)+"\n",encoding="utf-8")
    reproducibility=["# 正式实验可重复性","","Python 3.12.7，PyTorch 2.6.0+cu124，GEPA 0.1.4，RTX 3050 Laptop 4GB。配置见 configs/formal_v2.json。",
                     "","分层索引、类别数量与 SHA256 存储在 results/formal_v2/summary/split.json。搜索候选、每轮模型与优化器检查点、反馈和 API 请求计数分别保存在 search_2026、search_2027、search_2028。",
                     "","入口依次为 python -m experiments.formal_core，python -m experiments.run_formal_search，python -m experiments.run_formal_final，python -m experiments.analyze_formal_results。正式搜索重新调用 API 可能产生不同提案与额外费用。",
                     "","不同阶段保留独立输出，已完成的结果不会自动重训。所有训练均串行，使用固定随机种子、FP32、数据 CPU 存储与 DataLoader。出现 OOM 保留失败日志，候选批量不做静默调整。",
                     "","中转站模型和系统环境可能改变，保存的候选与指标是本次运行的可审计证据。测试集不能用于再次选择策略。"]
    (ROOT/"report/formal_reproducibility.md").write_text("\n".join(reproducibility)+"\n",encoding="utf-8")
    write_json(BASE/"summary"/"search_comparison.json",[{k:s[k] for k in ["search_seed","initial_accuracy","best_accuracy","last_accuracy","mean_accuracy","best_config","real_training_attempts","failed_trainings","reflection_proposals","api_request_counts","search_wall_time","training_time_total","peak_gpu_bytes","gepa_metric_calls"]} for s in searches])
    write_json(BASE/"summary"/"resource_summary.json",{"total_training_time":total_time,"peak_gpu_bytes":max(peaks),
               "peak_metric":"PyTorch max_memory_allocated","api_cost":None,"api_cost_reason":"No verified gateway price or invoice available"})
    print("ANALYSIS_COMPLETE",figures,flush=True)
if __name__=="__main__":run()

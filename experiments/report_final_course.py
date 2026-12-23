"""Build the course report and five figures strictly from saved experiment logs."""
import hashlib
import itertools
import math
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT, Strategy, read_json, write_json

R = ROOT / "results"
OUT = R / "course_final"
FIG = OUT / "figures"
REPORT = ROOT / "report" / "final_course_report.md"
V1 = R / "metrics"
V2 = R / "formal_v2"
V3 = R / "formal_v3"
RS = R / "random_search"
RS_RUN = RS / "formal_20epoch_seed_424242"
SUP = R / "confirmation"
LABELS = ("Baseline", "Random Search", "GEPA-RSI")
SEEDS = (42, 43, 44, 45, 46)
COLORS = ("#66788a", "#b96a23", "#16796d")
T4 = 2.7764451051977987


def load(path):
    return read_json(path)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return f"{100 * value:.4f}%"


def pp(value):
    return f"{100 * value:+.4f}"


def ci(values):
    return "[" + ", ".join(map(pp, values)) + "]"


def search_numbers(records):
    attempted = [r for r in records if r.get("training_evaluation")]
    assert attempted and attempted[0]["trained"]
    first = attempted[0]["validation_accuracy"]
    running = first
    improved = new_best = 0
    points = []
    for i, r in enumerate(attempted, 1):
        accuracy = r["validation_accuracy"] if r["trained"] else None
        if accuracy is not None:
            improved += i > 1 and accuracy > first
            new_best += i > 1 and accuracy > running
            running = max(running, accuracy)
        points.append({"attempt": i, "candidate_accuracy": accuracy, "running_best": running})
    count = len(attempted) - 1
    return {"training_evaluations": len(attempted),
            "successful": sum(r["trained"] for r in attempted),
            "invalid_without_training": len(records)-len(attempted),
            "initial_accuracy": first, "best_accuracy": running,
            "proposals_beating_initial": improved, "strict_new_records": new_best,
            "proposals_attempted": count, "improvement_rate": improved / count if count else None,
            "total_training_seconds": sum(r.get("training_time", 0) for r in attempted),
            "peak_allocated_mib": max((r.get("peak_gpu_bytes", 0) for r in attempted), default=0) / 2**20,
            "trajectory": points}


def phase_counts(summary, run):
    if "search_request_counts" in summary:
        return summary["search_request_counts"], summary["preflight_request_counts"]
    if "request_counts" in summary:
        total = summary["request_counts"]
        p = run / "api_preflight.json"
        pre = load(p)["request_counts"] if p.exists() else {"http_requests": 0, "chat_requests": 0, "chat_calls": 0}
        return {k: total.get(k, 0)-pre.get(k, 0) for k in total.keys() | pre.keys()}, pre
    return summary["api_request_counts"], {}


def ablate():
    names = ("Full GEPA", "No Reflection", "No Diagnostic Feedback", "No Selection")
    code_check = [
        "官方 GEPA，使用详细诊断和择优父策略",
        "独立随机候选、零 API，部署历史最佳。属于替代搜索驱动",
        "官方 GEPA 保留选择机制，每候选只反馈准确率和损失",
        "项目顺序反思驱动，上一候选作父策略，部署最后候选。不是 GEPA 内部开关",
    ]
    rows = []
    for label, note, entry in zip(names, code_check, load(V1 / "ablation_comparison.json"), strict=True):
        src = Path(entry["run_dir"])
        run = R / "logs" / src.name
        summ, rs = load(run / "summary.json"), load(run / "evaluations.json")
        selected = summ.get("selected_record", summ["best_record"])
        if label == "No Reflection":
            assert not summ["request_counts"]["http_requests"]
            assert all(r["parent_version"] is None for r in rs)
        if label == "No Diagnostic Feedback":
            assert all(set(r["feedback"]) == {"validation_accuracy", "validation_loss"} for r in rs if r["trained"])
        if label == "No Selection":
            assert selected["new_version"] == rs[-1]["new_version"]
            assert all(r["parent_version"] == rs[i-1]["new_version"] for i, r in enumerate(rs) if i)
        assert selected["validation_accuracy"] == entry["validation_accuracy"]
        n, pre = phase_counts(summ, run)
        metrics = search_numbers(rs)
        assert metrics["training_evaluations"] == entry["real_training_evaluations"]
        rows.append({"label":label, "run":rel(run), "implementation":note, "split_id":summ["split_id"],
                     "selected_version":selected["new_version"], "accuracy":selected["validation_accuracy"],
                     "loss":selected["validation_loss"], "selected_training_seconds":selected["training_time"],
                     "search_api":n, "preflight_api":pre, **metrics})
    assert len({r["split_id"] for r in rows}) == 1
    return rows


def paired(records, key):
    by = {(r["experiment"], r["seed"]): r[key] for r in records}
    assert len(records) == len(by) == 15 and set(by) == set(itertools.product(LABELS, SEEDS))
    results = {}
    for left, right in (("Random Search", "Baseline"), ("GEPA-RSI", "Baseline"), ("GEPA-RSI", "Random Search")):
        d = [by[left, s] - by[right, s] for s in SEEDS]
        m, sd = stats.mean(d), stats.stdev(d)
        half = T4 * sd / math.sqrt(len(d))
        perm = [abs(stats.mean(x*y for x,y in zip(d, signs))) for signs in itertools.product((-1,1),repeat=5)]
        results[f"{left} − {right}"] = {"differences":d,"mean":m,"sample_sd":sd,"ci_95":[m-half,m+half],
                                         "exact_sign_flip_p":sum(x >= abs(m)-1e-12 for x in perm)/len(perm)}
    return results


def audit():
    historical = sorted(p for base in (R/"logs", V1, V2, V3) for p in base.rglob("*.json"))
    candidates = {}
    for path in historical:
        data = load(path)
        if path.name == "evaluations.json":
            for rec in data:
                if rec.get("candidate") is not None:
                    Strategy.parse(rec["candidate"])
            candidates[rel(path)] = len(data)
    checked = load(ROOT/"report/formal_v2_analysis_provenance.json")["sources_sha256"]
    if any(digest(ROOT / p) != h for p,h in checked.items()):
        raise RuntimeError("A prior V1/V2 provenance hash changed")
    v1_splits = {}
    hold = set(load(SUP/"supplementary_split.json")["supplementary_indices"])
    for path in sorted(V1.glob("split_*.json")):
        d = load(path)
        v1_splits[rel(path)] = {"train_size":len(d["train_indices"]), "validation_size":len(d["validation_indices"]),
                                 "supplement_overlap":len(hold & (set(d["train_indices"])|set(d["validation_indices"])))}
    split = load(V2/"summary/split.json")
    tr, va = set(split["train_indices"]), set(split["validation_indices"])
    assert len(tr)==48000 and len(va)==12000 and not tr & va and tr | va == set(range(60000))
    assert set(load(SUP/"supplementary_split.json")["training_indices"]) == (tr | va) - hold
    assert len(hold) == 6000
    return {"historical_json_sha256":{rel(p):digest(p) for p in historical}, "candidate_records":candidates,
            "prior_v1_v2_hashes_checked":len(checked), "v1_splits":v1_splits,
            "v2_v3_official_training_partition_coverage":len(tr | va),
            "supplement_overlap_prior_search_training":len(hold & tr),
            "supplement_overlap_prior_validation":len(hold & va),
            "audited_documents":[rel(p) for p in sorted((ROOT/"report").glob("*.md")) if p!=REPORT] + ["README.md"]}


def figures(searches, abl, final, suppl):
    def save(fig, name):
        fig.savefig(FIG / name,dpi=170)
        plt.close(fig)

    fig, (ax,bx) = plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for (name, d), color in zip(searches.items(), COLORS[1:]):
        x=[v["attempt"] for v in d["trajectory"]]
        ax.plot(x,[100*v["running_best"] for v in d["trajectory"]], drawstyle="steps-post",
                color=color,marker="o",label=name)
        bx.plot(x,[100*v["candidate_accuracy"] if v["candidate_accuracy"] is not None else math.nan for v in d["trajectory"]], 
                color=color,marker="o",label=name)
    for axis,title in ((ax,"Best so far"),(bx,"Measured candidates")):
        axis.set(title=title,xlabel="Real training attempt (including start)",ylabel="Validation accuracy (%)", xticks=range(1,13))
        axis.grid(alpha=.2)
        axis.legend()
    fig.suptitle("Fashion-MNIST search comparison | 20 epochs per candidate")
    save(fig,"random_vs_gepa.png")

    fig, (ax,bx) = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for axis,data,key,title in ((ax,final,"test_accuracy","Official test (10,000)"),(bx,suppl,"accuracy","Supplementary validation (6,000)")):
        for i, (label,color) in enumerate(zip(LABELS,COLORS)):
            y=[100*r[key] for r in data["records"] if r["experiment"]==label]
            axis.scatter([i+z for z in (-.08,-.04,0,.04,.08)],y,color=color,alpha=.6)
            axis.errorbar(i,stats.mean(y),yerr=stats.stdev(y),fmt="D",color="#202529",capsize=5)
        axis.set(title=title,xticks=range(3),xticklabels=LABELS,ylabel="Accuracy (%)")
        axis.grid(axis="y",alpha=.25)
    fig.suptitle("Five paired seeds | Diamond = mean, error bar = sample SD")
    save(fig,"confirmation_accuracy.png")

    names=[x["label"].replace("No Diagnostic Feedback","No Diagnostic") for x in abl]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for axis,key,title,scale in ((ax,"accuracy","Selected validation accuracy (%)",100),(bx,"loss","Selected validation loss",1)):
        bars=axis.bar(names,[x[key]*scale for x in abl],color="#3e7779")
        axis.bar_label(bars,fmt="%.3f",padding=4)
        axis.margins(y=.12)
        axis.set_title(title)
        axis.tick_params(axis="x",rotation=18)
    fig.suptitle("Historical V1 ablations | 2 epochs, shared split")
    save(fig,"ablation_comparison.png")

    fig, ax=plt.subplots(figsize=(10,5),layout="constrained")
    keys=names+list(searches)
    arr=abl+list(searches.values())
    bars=ax.bar(keys,[100*d["improvement_rate"] for d in arr],color=["#66788a"]*4+list(COLORS[1:]))
    ax.bar_label(bars,labels=[f"{d['proposals_beating_initial']}/{d['proposals_attempted']}" for d in arr],padding=4)
    ax.axvline(3.5,color="gray",linestyle="--")
    ax.set(ylim=(0,113),ylabel="Attempts beating starting validation accuracy (%)",title="V1 ablations (left) and 20-epoch controls (right)")
    ax.tick_params(axis="x",rotation=20)
    save(fig,"candidate_improvement_rate.png")

    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for idx, (field,label,color) in enumerate((("training_evaluations","Real candidate training","#16796d"),("search_http","Search HTTP requests","#b96a23"))):
        bars=ax.bar([x + (-.17 if idx == 0 else .17) for x in range(len(keys))], [d[field] for d in arr],width=.32,label=label,color=color)
        ax.bar_label(bars,padding=2)
    ax.set(title="Search budget and search-phase HTTP traffic",xticks=range(len(keys)),xticklabels=keys,ylim=(0,15),ylabel="Count")
    ax.tick_params(axis="x",rotation=20)
    ax.legend(loc="upper center",ncols=2)
    save(fig,"evaluation_budget_comparison.png")


def build():
    if REPORT.exists() or (OUT/"analysis.json").exists():
        raise FileExistsError("Existing delivery is preserved")
    for p in (RS/"final_comparison/summary.json", SUP/"summary.json"):
        assert load(p)["status"] == "completed"
    old = audit()
    final, suppl = load(RS/"final_comparison/summary.json"), load(SUP/"summary.json")
    frozen = load(RS/"final_comparison/frozen_protocol.json")
    assert frozen["groups"] == load(SUP/"frozen_strategies.json")["groups"]
    searches = {}
    for label,path in (("Random Search",RS_RUN),("GEPA-RSI",V3/"search_20")):
        meta, rs = load(path/"summary.json"), load(path/"evaluations.json")
        n = search_numbers(rs)
        counts = meta["api_request_counts"]
        n.update({"search_http":counts["http_requests"],"search_chat":counts["chat_calls"],"source":rel(path),
                  "wall_seconds":meta["search_wall_time"],"best_record":meta["best_record"],
                  "optimizer_counts":{x:sum(r["candidate"]["optimizer"]==x for r in rs if r["candidate"]) for x in ("SGD","Adam")},
                  "split_id":meta["split_id"],"epochs":meta["epochs"]})
        assert n["training_evaluations"] == 12 and n["epochs"] == 20 and all(r["seed"]==42 for r in rs if r["trained"])
        assert frozen["groups"][label] == meta["best_record"]["candidate"]
        searches[label]=n
    assert searches[LABELS[1]]["split_id"]==searches[LABELS[2]]["split_id"]
    assert searches[LABELS[1]]["initial_accuracy"]==searches[LABELS[2]]["initial_accuracy"]
    abl=ablate()
    for d in abl:
        d["search_http"]=d["search_api"]["http_requests"]
    ptest, psup = paired(final["records"], "test_accuracy"), paired(suppl["records"], "accuracy")
    for r in final["records"]:
        assert r["test_size"]==10000 and r["epochs"]==20 and r["candidate"]==frozen["groups"][r["experiment"]]
    for r in suppl["records"]:
        assert r["size"]==6000 and r["epochs"]==20 and r["candidate"]==frozen["groups"][r["experiment"]]
    FIG.mkdir(parents=True,exist_ok=True)
    figures(searches,abl,final,suppl)
    write_json(OUT/"audit.json", old)
    write_json(OUT/"analysis.json", {"searches":searches,"ablations":abl,"official_test_pairing":ptest,"supplementary_pairing":psup})
    REPORT.write_text(report(old,searches,abl,final,suppl,ptest,psup,frozen),encoding="utf-8")


def report(audit_data, searches, abl, final, suppl, ptest, psup, frozen):
    G = "GEPA-RSI − Random Search"
    primary = ptest[G]
    supplement = psup[G]
    v1 = load(V1/"final_test_latest.json")["aggregates"]
    v1s = load(V1/"gepa_rsi_latest.json")
    v2f = load(V2/"final_comparison/summary.json")
    v3f = load(V3/"final/summary.json")["groups"]
    def pair_sentence(d):
        return f"{pp(d['mean'])} 个百分点，95% 配对 t 区间 {ci(d['ci_95'])} 个百分点"
    body = [
        "# GEPA 反思式神经网络训练策略优化｜课程实验报告",
        "",
        "## 摘要",
        "",
        f"在同一 Fashion-MNIST 划分、20 Epoch、各 12 次真实候选训练的对照中，GEPA-RSI 相对 Random Search 的官方测试准确率配对平均差为 **{pair_sentence(primary)}**。补充验证的配对平均差为 {pair_sentence(supplement)}。这些结果只描述本轮两种搜索选出的策略。每种方法仅运行一次搜索，补充验证集也与历史数据重合，证据不足以断定反思机制普遍优于普通随机搜索。",
        "",
        "## 1. RSI 与 GEPA 原理",
        "",
        "本项目把递归自我改进（RSI）实现为有边界的外层优化循环。系统用真实训练反馈改进下一轮策略，再从头训练并验证。内层网络权重由反向传播更新。GEPA 通过语言模型解读评估反馈，提出策略变体并按表现选择后续探索对象。本项目使用官方 GEPA 的单任务配置，按验证准确率择优。实验范围限于固定策略空间，没有验证多目标 Pareto 优化，也没有让系统修改自身代码、模型权重更新算法或评估数据。",
        "",
        "## 2. 系统架构与优化对象",
        "",
        "| 模块 | 职责 |",
        "|---|---|",
        "| data.py | 读取 Fashion-MNIST，固定归一化，训练与测试入口分开 |",
        "| model.py / formal_core.py | 固定 Flatten → Linear → ReLU → Dropout → Linear 的 MLP，PyTorch 从头训练 |",
        "| common.py / configs/search_space.json | 校验候选恰有六个字段及取值范围 |",
        "| feedback.py / run_rsi.py | 由真实指标生成反馈，将官方 GEPA 的父策略、提案和接纳过程写入日志 |",
        "| api_client.py | 中转站客户端，分别记录对话调用和 HTTP 请求，评估器不依赖 API |",
        "| run_random_search.py | 无 API 的独立随机提案和验证集择优 |",
        "",
        "六个优化字段为学习率 [0.0001, 0.01]、隐藏层宽度 {128, 256, 512}、dropout [0, 0.5]、权重衰减 [0, 0.001]、batch size {64, 128, 256} 和优化器 {Adam, SGD}。网络结构形式、损失函数、数据及训练轮数由实验预先定义。候选只能给出 JSON，无法执行任意代码。",
        "",
        "## 3. 反馈、候选生成和选择",
        "",
        "GEPA 获取验证准确率与损失，以及训练损失轨迹、训练时长和训练／验证准确率差。大语言模型据此提出配置，配置通过校验才启动真实训练。GEPA 记录父策略、反思输出、反馈和候选是否刷新最佳。所有候选保留在评估日志中，GEPA 指标回调次数、真实训练与 API 请求分开计数。日志中能核实评估、反思、候选变化、再训练的闭环。系统在配置空间内实现了自主反馈和迭代优化，结果仍受样本、预算和提案质量限制。",
        "",
        "## 4. 历史实验 V1、V2、V3",
        "",
        "| 实验 | 搜索训练 / 验证 | 搜索 → 最终 Epoch | 搜索真实训练次数 | 最终配对数 | Baseline 测试均值 | RSI 测试均值 |",
        "|---|---|---|---|---:|---:|---:|",
        f"| V1 主实验 | 6,000 / 2,000 | 2 → 2 | {v1s['real_training_evaluations']} | 3 | {pct(v1['Baseline']['test_accuracy_mean'])} | {pct(v1['GEPA-RSI']['test_accuracy_mean'])} |",
        f"| V2 | 48,000 / 12,000 | 10 → 20 | 3 × 12 | 5 | {pct(v2f['groups']['Baseline']['accuracy_mean'])} | {pct(v2f['groups']['RSI']['accuracy_mean'])} |",
    ]
    for label, setting, budget in (("A","10 → 10","12，与 C 共用"),("B","20 → 20","12"),("C","10 → 20","12，与 A 共用")):
        d = v3f[label]
        body.append(f"| V3 {label} | 48,000 / 12,000 | {setting} | {budget} | 5 | {pct(d['baseline_mean'])} | {pct(d['rsi_mean'])} |")
    body += [
        "",
        f"V1 主搜索的初始和最佳验证准确率为 {pct(v1s['baseline_record']['validation_accuracy'])} 和 {pct(v1s['best_record']['validation_accuracy'])}。其搜索阶段有 {v1s['search_request_counts']['http_requests']} 次 HTTP 请求，另有 {v1s['preflight_request_counts']['http_requests']} 次预检请求。V2 的测试配对差为 {pp(v2f['mean_difference'])} 个百分点，95% 区间为 {ci(v2f['confidence_interval_95'])}。V1 与 V2 同时改变了数据规模、训练轮数、搜索和最终评估条件，无法进行单因素归因。",
        "",
        "| 历史搜索 | 初始验证准确率 | 历史最佳 | 最后成功候选 | 真实训练 | API HTTP / 对话调用 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    sources = [(f"V2 {seed}", V2/f"search_{seed}") for seed in (2026,2027,2028)] + [(f"V3 {ep} Epoch",V3/f"search_{ep}") for ep in (10,20)]
    for name, path in sources:
        meta, ev = load(path/"summary.json"), load(path/"evaluations.json")
        api=meta["api_request_counts"]
        body.append(f"| {name} | {pct(ev[0]['validation_accuracy'])} | {pct(meta['best_record']['validation_accuracy'])} | {pct([r for r in ev if r['trained']][-1]['validation_accuracy'])} | {meta['real_training_attempts']} | {api['http_requests']} / {api['chat_calls']} |")
    body += [
        "",
        "V2 的 API 数包含预检，V3 两个搜索目录中的计数来自搜索请求。V2 Search 2028 的最后候选低于起点，正式保留策略按历史最佳确定。三次 V2 搜索共享验证集和候选训练种子，不能视作完全独立的数据重复。",
        "",
        f"V3 的 B 与 C 共用 20 Epoch 最终训练口径，两种选出策略的五种子差异与本报告官方测试中的同一对比相同。平均差为 {pair_sentence(primary)}。10 Epoch 搜索保留 V2 的起点，20 Epoch 搜索选出更宽的隐藏层和更低的学习率，且两个复核种子的验证排序一致。每种轮数只有一次搜索，策略提案与轮数同时变化，也缺少 20→10 组。这些数据支持进一步研究较长搜索训练预算，无法确认增加 Epoch 或预算匹配本身改善了泛化。此处沿用同一测试结果，不能视作新增的独立证据。",
        "",
        "## 5. Random Search 与 GEPA 的公平对照",
        "",
        "两种搜索共享 V2/V3 的 48,000/12,000 分层索引、V2 已选策略作为起点、完整的六字段搜索空间、正式训练器、候选训练种子 42 与 20 Epoch。每种搜索正式预算 12 次真实训练，含起点，另行保存的两候选预实验不计入正式预算。固定 Baseline 直接使用项目初始配置，零候选搜索和零 LLM 调用。",
        "",
        "Random Search 使用 Python Random 的固定种子 424242。学习率在 log10 空间均匀采样，dropout 与权重衰减在规定区间均匀采样，其余字段在各选项间等概率抽样。配置在训练前由种子生成并去重，抽样与验证反馈无关。历史最佳以验证准确率严格提升确定，平局保留先出现者。GEPA 使用 V3 现成的 20 Epoch 日志及历史冻结策略，复核使用种子 42 与 43，选择与单种子历史最佳一致。Random Search 的历史最佳就是起点，追加同配置复核不会改变本次选择。搜索内 12 次的预算可比，GEPA 在 V3 中另有 4 次真实复核训练和推理调用，实际总开销不同。",
        "",
        "| 方法 | 真实训练 / 成功 / 失败 | 搜索 HTTP / 对话 | 起点准确率 | 最佳准确率 | 最佳损失 | 超过起点 | 刷新历史最佳 | 训练累计 / 墙钟秒 | 峰值分配 MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name,d in searches.items():
        body.append(f"| {name} | {d['training_evaluations']} / {d['successful']} / {d['training_evaluations']-d['successful']} | {d['search_http']} / {d['search_chat']} | {pct(d['initial_accuracy'])} | {pct(d['best_accuracy'])} | {d['best_record']['validation_loss']:.5f} | {d['proposals_beating_initial']}/{d['proposals_attempted']} | {d['strict_new_records']}/{d['proposals_attempted']} | {d['total_training_seconds']:.1f} / {d['wall_seconds']:.1f} | {d['peak_allocated_mib']:.1f} |")
    g,r = searches["GEPA-RSI"], searches["Random Search"]
    body += [
        "",
        f"本轮 GEPA 的验证最高值比 Random Search 高 {pp(g['best_accuracy']-r['best_accuracy'])} 个百分点，相当于 12,000 个样本中净多 21 个正确预测。随机新候选中有 {r['optimizer_counts']['SGD']} 个 SGD，GEPA 对同一空间的探索全部采用 Adam，更多围绕较强起点做局部调整。均匀随机法是这里预先固定的对照，搜索分布不同本身可能影响结果。单次对照无法把差异拆分为 LLM 反思、局部提案、候选选择与随机种子各自的贡献。",
        "",
        "![两种搜索的真实候选和历史最佳](../results/course_final/figures/random_vs_gepa.png)",
        "",
        "### 冻结配置",
        "",
        "| 方法 | 学习率 | 隐藏层 | Dropout | Weight decay | Batch size | 优化器 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for label,c in frozen["groups"].items():
        body.append(f"| {label} | {c['learning_rate']:g} | {c['hidden_dim']} | {c['dropout']:g} | {c['weight_decay']:g} | {c['batch_size']} | {c['optimizer']} |")
    body += [
        "",
        "## 6. 官方测试与补充验证",
        "",
        "官方测试使用全部 60,000 个训练样本重新训练，固定 20 Epoch 和配对种子 42–46，在官方 10,000 张测试图像上评估。Baseline 和 GEPA-RSI 复用配置、种子与训练条件相同的 V3 B 组逐种子真实结果。Random Search 保留的策略也恰好与 V3 C 组相同，本次仍在同条件下重新训练五次。冻结规则仅使用搜索和验证日志。官方测试已在历史实验报告中多次使用，整项课程研究不能把它描述为此前从未查看的新数据。",
        "",
        f"**未获得完全独立的确认集。** V2/V3 的搜索训练与验证并集已覆盖全部 {audit_data['v2_v3_official_training_partition_coverage']:,} 个官方训练样本。新增补充验证集用固定种子 3030 每类取 600 个，共 6,000 个，与历史搜索训练索引重合 {audit_data['supplement_overlap_prior_search_training']:,} 个，与历史验证索引重合 {audit_data['supplement_overlap_prior_validation']:,} 个。切出这 6,000 个后，三种冻结策略均在其余 54,000 个样本上从头训练 20 Epoch，再按同样五个种子评估。补充验证分数未用于生成、筛选或更新配置，其中部分样本此前参与搜索训练或选择。这一对照检查策略在重新划分后的表现，无法消除历史数据使用痕迹或量化验证集选择偏差。",
        "",
        "| 评估集 | 方法 | 平均准确率 | 样本标准差，百分点 | 平均损失 |",
        "|---|---|---:|---:|---:|",
    ]
    for phase,data in (("官方测试",final),("补充验证",suppl)):
        for name in LABELS:
            d=data["groups"][name]
            body.append(f"| {phase} | {name} | {pct(d['accuracy_mean'])} | {100*d['accuracy_sample_sd']:.4f} | {d['loss_mean']:.5f} |")
    body += [
        "",
        "![官方测试与补充验证的五个真实种子](../results/course_final/figures/confirmation_accuracy.png)",
        "",
        "## 7. 统计分析",
        "",
        "| 评估集 | 配对方向 | 种子 42、43、44、45、46 的差 | 均值 | 差值样本标准差 | 95% 配对 t 区间 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for phase,data in (("官方测试",ptest),("补充验证",psup)):
        for name,d in data.items():
            body.append(f"| {phase} | {name} | {' / '.join(map(pp,d['differences']))} | {pp(d['mean'])} | {100*d['sample_sd']:.4f} | {ci(d['ci_95'])} |")
    body += [
        "",
        "差值以百分点表示。按同一训练种子配对，报告样本标准差和双侧 Student t 区间（自由度 4）。区间描述固定数据和固定策略下训练随机性的变化，未纳入样本重新抽取或重复搜索的不确定性。所有区间均未作多重比较校正，辅助比较按探索性结果解读。区间包含零时，实验无法确认方向或等效。",
        "",
        f"对最关心的 GEPA 与 Random Search 差值，官方测试的符号翻转检验双侧 p = {primary['exact_sign_flip_p']:.4f}，补充验证为 {supplement['exact_sign_flip_p']:.4f}。该小样本敏感性分析依赖零效应下的符号对称性。五对数据的双侧精确检验最小 p 值为 0.0625，不能把未校正配对 t 区间是否跨零单独当作稳健结论。",
        "",
        "## 8. V1 消融复核",
        "",
        "四组均使用同一 V1 的 6,000/2,000 划分、2 Epoch、训练种子 42 和 12 次真实训练。本次只读旧日志。Accuracy 和 Loss 指消融实际部署策略的验证结果。训练时间提供所选候选耗时和全轮训练累计两种口径。候选改善率是排除起点后，严格超过起点准确率的已训练候选次数除以真实训练尝试次数，训练失败也留在分母里。刷新历史最佳是另一项指标，不与改善率混用。",
        "",
        "| 消融 | 实现核对 | 选中版本 | Accuracy | Loss | 选中 / 累计训练秒 | 改善率 | 搜索 HTTP / 对话 | 预检 HTTP | 实际训练次数 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in abl:
        act,pre=d["search_api"],d["preflight_api"]
        body.append(f"| {d['label']} | {d['implementation']} | {d['selected_version']} | {pct(d['accuracy'])} | {d['loss']:.5f} | {d['selected_training_seconds']:.2f} / {d['total_training_seconds']:.2f} | {d['proposals_beating_initial']}/{d['proposals_attempted']}（{100*d['improvement_rate']:.1f}%） | {act['http_requests']} / {act.get('chat_calls',0)} | {pre.get('http_requests',0)} | {d['training_evaluations']} |")
    body += [
        "",
        f"日志中 No Diagnostic Feedback 的验证准确率比 Full GEPA 高 {pp(abl[2]['accuracy']-abl[0]['accuracy'])} 个百分点。No Selection 的末轮候选与 Full GEPA 的所选结果记录为相同准确率。两项现象都来自单次历史搜索，No Selection 还更换了驱动和部署规则。它们不能证明诊断无用或选择无影响，也不能与本轮 20 Epoch 对照混合估计。",
        "",
        "![四组历史消融](../results/course_final/figures/ablation_comparison.png)",
        "",
        "![候选超过各自起始值的比例](../results/course_final/figures/candidate_improvement_rate.png)",
        "",
        "![历史消融及新对照的预算](../results/course_final/figures/evaluation_budget_comparison.png)",
        "",
        "## 9. 技术瓶颈、局限和改进",
        "",
        "- **显存与时间。** RTX 3050 Laptop 为 4GB，数据保留在 CPU，DataLoader 逐批传入 CUDA，训练串行执行并保持 FP32。日志中的峰值是 PyTorch 已分配显存，不等于整张卡的占用。训练时长受候选宽度、batch、系统负载及运行批次影响。API 请求有独立延迟和重试，网关费用没有可靠日志，不能由调用次数推出实际成本。",
        "- **验证集选择。** 重复探索同一固定验证集会令偶然高分更容易被保留。V2 验证最佳相对起点的提升没有延续至最终平均测试表现，选择偏差、训练预算变化和候选噪声都可能解释差异。这些历史和新增日志无法识别选择偏差是否已实际造成落差，也无法估计其幅度。",
        "- **反思的贡献。** 本轮对比检验两套完整方法，而随机采样与 GEPA 的局部搜索分布不同。建议跨多个预设搜索种子重复、加入从同一强起点做局部随机扰动的对照，并匹配 Adam 与 SGD 分配、候选训练预算和复核预算，再通过更严格的机制消融比较反思反馈。",
        "- **确认与资源配置。** 在任何搜索之前保留未见数据或使用新的外部样本。候选端引入多个训练种子，按预设规则分配复核预算。完成搜索 Epoch × 最终 Epoch 的完整 2×2 设计，预设实际意义阈值，报告重复搜索与评估数据的共同不确定性。",
        "",
        "## 10. 可复现说明",
        "",
        "在项目根目录下，使用现成的 rsi_gepa 虚拟环境按以下顺序读取或执行入口。已完成的实验目录应保留。若要独立重复，使用新工作目录并记录 API 模型和新实验协议。补充划分由已保存的索引锁定，补充验证与官方测试分别使用各自的冻结记录。",
        "",
        "1. experiments.run_random_search --mode pilot，随后 --mode full。",
        "2. experiments.run_confirmation 用保存的 54,000 / 6,000 索引执行三组补充验证。",
        "3. experiments.final_random_vs_gepa 用保存的 V3 历史策略及 Random Search 结果冻结配置后汇总官方测试。",
        "4. experiments.report_final_course 从保存的日志计算本报告和全部图表。",
        "",
        "历史 V1 的逐配置日志位于 results/logs，V2/V3 位于 results/formal_v2 和 results/formal_v3。新增训练日志位于 results/random_search 与 results/confirmation。候选索引、历史 JSON SHA-256、消融实际实现与配对统计分别可查阅 results/course_final/audit.json 与 analysis.json。V2 分析此前记录的来源哈希均已重验。",
        "",
        "### 参考资料",
        "",
        "- [官方 GEPA 仓库](https://github.com/gepa-ai/gepa) 与 [GEPA 论文](https://arxiv.org/abs/2507.19457)",
        "- [Fashion-MNIST 官方仓库](https://github.com/zalandoresearch/fashion-mnist)",
    ]
    return "\n".join(body)+"\n"


if __name__ == "__main__":
    build()

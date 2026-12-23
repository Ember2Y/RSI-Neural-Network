"""Chinese V4 reports assembled from frozen source logs and computed results."""

from pathlib import PureWindowsPath
from common import ROOT, read_json
from experiments.v4_common import BASE, PROTOCOL, file_hash, freeze
from experiments.v4_convergence_report import doc

ALL_FIGURES=(
    "convergence_accuracy_mean_std.png","convergence_loss_mean_std.png","generalization_gap.png",
    "budget_factorial_comparison.png","budget_interaction_plot.png","search_trajectory_mean_std.png",
    "global_vs_local_vs_gepa.png","ablation_validation_accuracy.png","ablation_test_accuracy.png",
    "search_seed_variability.png","paired_effect_sizes.png","performance_cost_tradeoff.png","best_vs_last_candidate.png")
CELL=PROTOCOL["phase3"]["cells"]
PRACTICAL=PROTOCOL["statistics"]["practical_absolute_accuracy_threshold_pp"]


def f(value,dec=4):
    return "不可估计" if value is None else f"{value:.{dec}f}"


def ci(x):
    return "["+", ".join(f"{v:+.3f}" for v in x)+"]"


def pic(name):
    return f"![{name}](../results/formal_v4/figures/{name})"


def contrast_table(contrasts):
    lines=["| 配对对比 | 2026 / 2027 / 2028（百分点） | 均值 | 样本 SD | 95% 区间 | Cohen’s dz | 原始 p | Holm p |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in contrasts:
        vals=" / ".join(f"{x:+.3f}" for x in r["paired_differences_pp"])
        lines.append(f"| {r['name']} | {vals} | {r['mean_pp']:+.3f} | {r['sample_sd_pp']:.3f} | {ci(r['ci95_pp'])} | "
                     f"{f(r['cohens_dz'],3)} | {f(r['raw_p'])} | {f(r['holm_p'])} |")
    return lines


def reading(r):
    lo,hi=r["ci95_pp"];p=r["holm_p"]
    mean=r["mean_pp"]
    if r["zero_observed_variance"]:
        conclusion="三个区组的观测差值相同，无法估计配对 t 检验和标准化效应"
    elif p is not None and p<.05:
        conclusion="配对检验在本组 Holm 校正后仍有方向证据"
    else:
        conclusion="校正后的结果不足以确定作用方向"
    if lo>PRACTICAL or hi<-PRACTICAL:
        relevant=f"未校正区间全在 ±{PRACTICAL:.1f} 个百分点界限之外"
    elif lo>=-PRACTICAL and hi<=PRACTICAL:
        relevant=f"未校正区间落在 ±{PRACTICAL:.1f} 个百分点内，未实施独立的等效检验"
    else:
        relevant=f"未校正区间跨越至少一个 ±{PRACTICAL:.1f} 个百分点界限"
    return (f"{r['name']} 的点估计为 {mean:+.3f} 个百分点，95% 区间 {ci([lo,hi])}。"
            f"{conclusion}。{relevant}。")


def outcome_row(name,r):
    a=r["test_accuracy_pct"];p=r["matched_baseline_search_inference"]
    s=r["search_blocks"]
    return (f"| {name} | {a['mean']:.4f}% | {f(a['sd'],3) if a['sd'] is not None else '—'} | "
            f"{r['pooled_within_search_seed_sd_pp']:.3f} | {r['mean_test_loss']:.5f} | "
            f"{(f'{p["mean_pp"]:+.3f} ' + ci(p['ci95_pp'])) if p else '—'} |")


OUTCOME_HEAD=["| 条件 | 平均测试准确率 | 搜索间 SD（百分点） | 组内种子合并 SD（百分点） | 测试损失 | 相对同预算 Baseline 的差 [95% 区间]（百分点） |",
              "|---|---:|---:|---:|---:|---:|"]


def strategy_table(items):
    lines=["| 搜索 Epoch | 方法 | 搜索种子 | 最佳尝试 | 起点 → 最佳验证准确率 | 最佳验证损失 | 最后一项验证准确率 | 超过起点 | 失败训练 | 训练 / 墙钟秒 | HTTP / 对话 | 峰值 MiB |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in items:
        lines.append(f"| {r['epochs']} | {r['method']} | {r['search_seed']} | {r['best_attempt']} | "
             f"{r['initial_accuracy_pp']:.4f}% → {r['best_accuracy_pp']:.4f}% | {r['best_loss']:.5f} | {r['last_accuracy_pp']:.4f}% | "
             f"{round(r['improvement_rate']*11)}/11 | {r['failed_trainings']} | {r['training_time']:.1f} / {r['search_wall_time']:.1f} | "
             f"{r['api']['http_attempts']} / {r['api']['chat_calls']} | {r['gpu_peak_bytes']/2**20:.2f} |")
    return lines


def write_budget(outcomes, contrasts):
    lines=["# V4 训练预算交叉分析","",
      "20 与 40 Epoch 搜索各独立执行三次。每次搜索选出的同一个配置分别进行 20 和 40 Epoch 最终训练。组间配对按搜索种子进行，组内按最终训练种子 42–46 进行。每个单元格在计算因子效应前扣除同预算、同训练种子的 Baseline。","",
      *OUTCOME_HEAD]
    lines.extend(outcome_row(f"{c} · {s}→{f}",outcomes["Full GEPA",s,f]) for c,(s,f) in CELL.items())
    lines.extend(outcome_row(f"Baseline · {e}",outcomes["Baseline",None,e]) for e in (20,40))
    lines += ["","## 因子效应","",
              "搜索主效应为 ((C+D)−(A+B))/2，最终预算主效应为 ((B+D)−(A+C))/2，交互作用为 (D−C)−(B−A)。交互是主要比较。两个主效应是辅助比较。","",
              *contrast_table([r for r in contrasts if "epoch main effect" in r["name"] or "interaction" in r["name"]]),""]
    lines += [reading(r) for r in contrasts if "epoch main effect" in r["name"] or "interaction" in r["name"]]
    lines += ["","匹配效应的估计来自交互。最终训练预算主效应基于相对匹配 Baseline 的差，原始测试平均准确率另在上表给出。单一单元格的排名无法识别训练预算匹配是否有效。","",
              pic("budget_factorial_comparison.png"),"",pic("budget_interaction_plot.png"),""]
    doc("v4_budget_analysis.md","\n".join(lines))


def detail_convergence(conv_data):
    if all("interpretation" in d for d in conv_data.values()):
        return [f"- {d['interpretation']}" for d in conv_data.values()]
    return [f"- {label} 的 20→40 轮验证准确率平均变化 "
            f"{d['paired_epoch_changes']['40-20']['val_accuracy']['mean']*100:+.3f} 个百分点，验证损失变化 "
            f"{d['paired_epoch_changes']['40-20']['val_loss']['mean']:+.4f}。"
            for label,d in conv_data.items()]


def history():
    v2=read_json(ROOT/"results/formal_v2/final_comparison/summary.json")
    v3=read_json(ROOT/"results/formal_v3/final/summary.json")["groups"]
    v1=read_json(ROOT/"results/logs/final_test_20261217T083820Z_e440189b/summary.json")
    v1_search=read_json(ROOT/"results"/"logs"/PureWindowsPath(v1["records"][0]["selection_source"]).name/"summary.json")
    b,g=(v1["aggregates"][k] for k in ("Baseline","GEPA-RSI"))
    v1_row=(f"| V1 主实验 | 6,000 / 2,000 | 2 → {v1['epochs']} | {v1_search['real_training_evaluations']} | "
            f"{len(b['seeds'])} | {b['test_accuracy_mean']:.4%} | {g['test_accuracy_mean']:.4%} |")
    lines=["| 实验 | 搜索训练 / 验证 | 搜索 → 最终 Epoch | 搜索真实训练次数 | 最终配对数 | Baseline 测试均值 | RSI 测试均值 |",
           "|---|---|---|---|---:|---:|---:|",v1_row,
           f"| V2 | 48,000 / 12,000 | 10 → 20 | 3 × 12 | {len(v2['paired_differences'])} | {v2['groups']['Baseline']['accuracy_mean']:.4%} | {v2['groups']['RSI']['accuracy_mean']:.4%} |"]
    for letter,(s,t) in zip("ABC",[(10,10),(20,20),(10,20)],strict=True):
        r=v3[letter]
        lines.append(f"| V3 {letter} | 48,000 / 12,000 | {s} → {t} | 12{'（A、C 共用搜索）' if letter!='B' else ''} | "
                     f"{len(r['seeds'])} | {r['baseline_mean']:.4%} | {r['rsi_mean']:.4%} |")
    return lines


def write_ablation(rows,outcomes,contrasts,arm_names,cohorts):
    lines=["# V4 机制对照与消融","",
      "40 Epoch 的五种搜索方法各完成三个独立搜索，每次包含起点共 12 次真实训练。最后候选部署组从完整 GEPA 的同一日志投影，新增搜索训练与 API 调用均为零。","",
      *OUTCOME_HEAD]
    lines.extend(outcome_row(m,outcomes[m,40,40]) for m in arm_names)
    lines += ["","## 候选训练日志摘要","",*strategy_table([r for r in rows if r["epochs"]==40]),"",
      "## 对照实现","",
      "- Global Random Search 在完整空间中事先采样。Local Random Search 从原生 GEPA 选定父策略做固定局部扰动，关闭 LLM 提案。两法的候选分布仍不同。",
      "- No Diagnostic Feedback 保留 LLM 反思和官方父策略选择，反馈只含验证准确率和损失，历史配置上下文保持一致。",
      "- No Parent Selection 改用最近一个成功训练的候选作父策略，即使该候选分数下降。官方选择接口无法访问被拒绝策略，因此该组复用官方无状态反思组件和相同历史最优部署规则，由外部驱动。该组不能解释为严格内部单因素消融。",
      "- Last Candidate Deployment 改变部署选择，其搜索过程与 Full GEPA 完全相同。","",
      *contrast_table([r for r in contrasts if r["name"].startswith("Full GEPA")]),""]
    lines += [reading(r) for r in contrasts if r["name"].startswith("Full GEPA")]
    full=[q for q in rows if q["epochs"]==40 and q["method"]=="Full GEPA"]
    lines += ["",f"三次完整搜索中有 {sum(r['same_best_last'] for r in full)}/3 次最后成功候选与历史最佳为同一配置。",""]
    for name in ("global_vs_local_vs_gepa.png","ablation_validation_accuracy.png","ablation_test_accuracy.png","best_vs_last_candidate.png"):
        lines += [pic(name),""]
    doc("v4_ablation.md","\n".join(lines))


def write_full(convergence,rows,reviews,outs,contrasts,res,arms,cohorts,transfer):
    lines=["# Formal V4｜长周期训练下的 GEPA-RSI 自适应优化与机制贡献","",
       "## 1. 摘要","",
       "在同一 Fashion-MNIST 划分、相同六字段搜索空间和每轮 12 次实际候选训练下，V4 使用重复搜索和配对最终训练研究训练预算与反思机制。主要差值以百分点报告，推断单位为三个搜索区组。"]
    lines += [reading(r) for r in contrasts if r["family"]=="primary"]
    lines += ["","## 2. RSI 与 GEPA 理论","",
      "本研究实现一个受限的递归自我改进（RSI）循环。内层以梯度方法更新神经网络权重，外层读取训练和验证反馈，提出并评估新的训练策略。GEPA 从实际评估提取诊断信息，以 LLM 反思生成新候选。原论文使用遗传式 Pareto 机制，本项目预先锁定单指标、严格改进接纳和当前最佳父策略。这些条件限定了结论的适用范围。","",
      "## 3. 相关研究","",
      "随机搜索为超参数优化的经典对照，完整空间随机采样能够覆盖多样配置，局部随机搜索可检查局部探索本身的收益。GEPA 的语言反馈旨在将训练诊断转化为更有针对性的提案。重复利用有限验证集容易引入选择偏差，候选增加时更应区分同集最佳与泛化表现。参见文末文献。","",
      "## 4. 系统架构","",
      "| 层 | 实现与证据 |","|---|---|",
      "| 训练数据 | 官方训练图像和 V3 索引留在 CPU，经 DataLoader 逐批传入 CUDA |",
      "| 内层评估 | PyTorch 固定 MLP 和交叉熵，逐轮指标、显存、检查点和随机状态写入 V4 目录 |",
      "| 外层搜索 | 六字段解析、官方 GEPA 回调、独立随机对照以及外部最近成功父策略对照 |",
      "| 网关和审计 | 分开记录逻辑调用、HTTP、重试、提案及真实训练路径；官方 GEPA 源码保持原样 |",
      "| 策略冻结 | 搜索和复核结束后，先写入最终任务清单，再访问官方测试分区 |","",
      "## 5. 优化对象","",
      "仅搜索学习率 [0.0001, 0.01]、隐藏维度 {128, 256, 512}、dropout [0, 0.5]、权重衰减 [0, 0.001]、批大小 {64, 128, 256}、优化器 {Adam, SGD}。同一网络结构形式、归一化、分类损失和训练循环在实验间保持一致。","",
      "## 6. 自主反馈与迭代机制","",
      "实际训练反馈作为新一轮反思输入，提案通过六字段校验后才能训练。验证结果写入候选历史，并决定是否更新历史最优。旧策略、父策略、反思输入和输出及后续训练可以在搜索目录相互核对。自动化范围限于预设训练策略，系统无权修改任务、训练实现、数据或协议。","",
      "## 7. 实验协议","",
      "固定搜索划分为 48,000／12,000。候选搜索用训练种子 42，复核用 42、43，最终训练用 42–46。搜索种子为 2026、2027、2028。正式搜索从 V3 B 组真实起点开始，最终训练使用完整 60,000 个官方训练样本。官方测试 10,000 个样本曾用于历史实验，本研究属于扩展性评估，没有独立确认集。机器为 RTX 3050 Laptop 4GB，FP32 串行训练。","",
      "[冻结协议](v4_experimental_protocol.md) · [协议原始 JSON](../results/formal_v4/protocol.json) · [最终冻结清单](../results/formal_v4/final/frozen_plan.json)","",
      "## 8. V1、V2、V3 历史实验","",*history(),"",
      "V1 与 V2 同时改变了数据量、轮数和实验条件，无法进行单因素归因。V2 最终 GEPA-RSI 平均低于 Baseline，配对区间跨零。V3 的历史随机对照只比较一次搜索得到的策略。V4 正式搜索不复用 V3 候选成绩，也不把这批历史结果与 V4 合并检验。","",
      "## 9. 多种子收敛性分析","",*detail_convergence(convergence),"",
      "验证准确率、验证损失与训练验证差反映不同方面。每条轨迹跨轮次共用训练路径，最佳 Epoch 取每个种子最早的峰值。40 轮已在看见正式结果前确定为扩展预算。[收敛分析](v4_convergence.md)提供 10、20、30、40、50 轮统计及过拟合判断所需指标。","",
      pic("convergence_accuracy_mean_std.png"),"",
      "## 10. V4 长周期搜索","",*search_overview([c for c in cohorts if c["method"]=="Full GEPA"]),"",
      *strategy_table([r for r in rows if r["method"]=="Full GEPA"]),"",
      "| 搜索轮数 | 搜索种子 | 最佳学习率 | 隐藏宽度 | Dropout | 权重衰减 | 批大小 | 优化器 |",
      "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        if r["method"]!="Full GEPA": continue
        vals=" | ".join(str(r["best_config"][k]) for k in ("learning_rate","hidden_dim","dropout","weight_decay","batch_size","optimizer"))
        lines.append(f"| {r['epochs']} | {r['search_seed']} | {vals} |")
    lines += ["","多个字段常随同一提案改变，因此策略差异仅描述预算和搜索共同产生的配置。搜索历史最优及最后成功候选均保留，全部复核结果见后节。","",
      pic("search_trajectory_mean_std.png"),"",
      "## 11. 训练预算交叉分析","",
      *OUTCOME_HEAD]
    lines += [outcome_row(f"{c} · {s}→{f}",outs["Full GEPA",s,f]) for c,(s,f) in CELL.items()]
    lines += [outcome_row(f"Baseline · {e}",outs["Baseline",None,e]) for e in (20,40)]
    lines += ["",*([reading(r) for r in contrasts if r["name"].startswith("Budget")]),"",
      "[预算专章](v4_budget_analysis.md)给出主效应、交互图和基线校正细节。","",
      "## 12. 正式对照实验","",
      "Full GEPA、Global Random Search 和 Local Random Search 共享起点、训练预算、数据、计分和部署规则。完全随机和局部随机方法不使用 LLM。其候选分布与反思生成不同，比较检验的是预先定义的完整候选生成方法。","",
      *OUTCOME_HEAD]
    lines += [outcome_row(m,outs[m,40,40]) for m in arms[:3]]
    lines += ["",pic("global_vs_local_vs_gepa.png"),"",
      "## 13. 正式消融","",*OUTCOME_HEAD]
    lines += [outcome_row(m,outs[m,40,40]) for m in (arms[0],*arms[3:])]
    lines += ["",
      "No Diagnostic Feedback 仅保留验证准确率和损失。No Parent Selection 用外部驱动改为最近成功父策略并保留历史最优部署。最后候选部署复用 Full GEPA 的三次搜索。官方接口限制意味着最近成功父策略组属于外部机制对照。[消融专章](v4_ablation.md)提供逐搜索指标和实现说明。","",
      "## 14. 统计分析","",*contrast_table(contrasts),"",
      "主要和辅助两组分别进行 Holm 校正。配对 t 区间未校正，搜索级自由度为 2。每次搜索的五个最终训练种子先取平均。组内固定策略的五种子配对差、区间和 Cohen’s dz 在分析 JSON 单独保存。相同最终配置可以共享一次真实训练，同一配置或共享数据会限制结果的信息量。零观测方差时区间退化为点，p 和 dz 不可估计。区间跨零无法证明等效。","",
      "### 候选复核和验证集选择","",
      "| 方法 | 搜索轮次 | 搜索种子 | 起点与最佳相同 | 复核种子 42 的提升 | 复核种子 43 的提升 | 两种子均值（百分点） |",
      "|---|---:|---:|---|---:|---:|---:|"]
    for r in reviews:
        lines.append(f"| {r['method']} | {r['search_epochs']} | {r['search_seed']} | "
                     f"{'是' if r['same_initial_best'] else '否'} | {r['review_seed_42_gain_pp']:+.3f} | "
                     f"{r['review_seed_43_gain_pp']:+.3f} | {r['review_mean_gain_pp']:+.3f} |")
    diff=[r for r in reviews if not r["same_initial_best"]]
    lines += ["", f"在 {len(diff)} 次起点与最佳不同的搜索中，种子 42 与 43 的复核出现 "
             f"{sum(r['strict_reversal_42_43'] for r in diff)} 次严格排序反转。"
             "复核用于观察排序波动，没有修改部署，也未重排全部候选。这些数据不能估计增加种子后候选排序噪声减少了多少。"
             "验证样本在搜索、择优和复核中反复使用，历史最高验证分可能受选择偏差影响。验证到测试的差异还可能来自重新训练、训练预算和数据分区，实验没有单独识别选择偏差的效应。","",
      "### 验证提升能否延续至最终测试","",*transfer_table(transfer),"",
      pic("paired_effect_sizes.png"),"",
      "## 15. 计算成本","",
      "| 阶段 | 实际训练任务 | 累计训练秒 | PyTorch 峰值分配 MiB |","|---|---:|---:|---:|"]
    for name,r in res["by_stage"].items():
        lines.append(f"| {name} | {r['training_jobs']} | {r['training_seconds']:.1f} | {r['peak_gpu_bytes']/2**20:.2f} |")
    api=res["formal_chat_http"]
    lines += ["",f"搜索累计墙钟 {res['search_wall_seconds']/3600:.2f} 小时，请求 {api['chat_calls']} 次逻辑对话和 "
      f"{api['http_attempts']} 次 HTTP，含 {api['http_retries']} 次 HTTP 重试，"
      f"逻辑调用失败 {api['logical_failures']} 次、未完成 {api['logical_incomplete']} 次。"
      f"真实候选训练失败 {res['candidate_training_failures']} 次并留在改善率分母。"
      f"最终 {res['final_logical_slots']} 个逻辑任务中有 {res['final_deduplications']} 个复用相同训练。预检单列。没有可靠计费数据。","",
      pic("performance_cost_tradeoff.png"),"",
      "## 16. 技术瓶颈","",
      "串行 CUDA 训练吞吐会随批大小和隐藏层宽度变化。FP32、逐批搬运和训练后显存清理降低显存风险。检查点开销和网关延迟属于系统成本。模型网关无法保证服务端随机性或持久固定权重，记录的回复可重放，未来的新搜索不保证逐字相同。","",
      "## 17. 局限性与未来研究","",
      "只有三个搜索区组，检验力有限。固定数据、有限超参数空间、单架构、评估次数和搜索种子限制了外推。进一步研究可以引入外部确认数据，事先锁定多个训练任务或数据划分，扩大独立搜索重复数，并在搜索时用多种子比较有竞争力的候选。应分开研究候选分布与反思输入对搜索效率的影响。","",
      "## 18. 结论",""]
    lines += [reading(r) for r in contrasts if r["family"]=="primary"]
    lines += ["搜索和复核阶段的验证赢家需独立检查最终泛化。日志支持系统在冻结策略空间中按反馈迭代，外层实现的证据来自候选评估、带反馈的提案及接纳记录。该结论不依赖准确率是否增长。","",
      "## 19. 可复现说明","",
      "在项目根目录调用下列命令。以下为原实验执行入口，会进行预检并可能训练或联网，本次整理未运行。独立重复需使用独立副本并另建协议。网关配置读取本机 .env。预检训练和调用不计入正式结果。旧分析构建器绑定原始源码哈希；提交版使用已有冻结统计，可运行 `python -B -m experiments.submission_report` 只生成分析。","",
      "```powershell",
      ".\\rsi_gepa\\Scripts\\python.exe -B -m experiments.run_v4 --through all",
      "```","",
      "[运行时指纹](../results/formal_v4/runtime.json) · [分析数据及源指纹](../results/formal_v4/analysis.json) · [复核日志](../results/formal_v4/review/summary.json) · [最终测试日志](../results/formal_v4/final/summary.json)",
      "", "## 20. 参考文献","",
      "- Agrawal et al. (2025). [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457).",
      "- Bergstra and Bengio (2012). [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html).",
      "- Cawley and Talbot (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html).",
      "- Xiao, Rasul, and Vollgraf (2017). [Fashion-MNIST](https://arxiv.org/abs/1708.07747).",
      "- Holm (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733).",""]
    lines += technical_appendices(convergence, rows, reviews, outs, res, transfer)
    doc("formal_v4_report.md","\n".join(lines))


def update_course(contrasts, outcomes):
    course=ROOT/"report"/"final_course_report.md"
    prior=ROOT/"report"/"final_course_report_pre_v4.md"
    marker="\n## 11. V4 扩展研究\n"
    raw=course.read_bytes()
    if not prior.exists():
        if marker in course.read_text(encoding="utf-8-sig"):
            raise RuntimeError("Historical course report backup missing")
        with prior.open("xb") as f:
            f.write(raw)
    old=prior.read_text(encoding="utf-8-sig")
    if raw!=prior.read_bytes() and course.read_text(encoding="utf-8-sig").split(marker)[0].rstrip()!=old.rstrip():
        raise RuntimeError("Course report has diverged from the preserved historical original")
    lines=["## 11. V4 扩展研究","",
      "V4 对相同训练预算下的完整 GEPA、全局和局部随机搜索进行各三次独立重复，并加入 20×40 Epoch 的搜索和最终训练预算交叉。每个搜索区组以五个最终训练种子的配对均值参与推断。"]
    lines.extend(reading(r) for r in contrasts if r["family"]=="primary")
    lines += ["","官方测试分区已用于此前课程项目，本扩展没有新增独立确认集。完整结果、机制局限、计算成本及复现步骤见 [Formal V4 报告](formal_v4_report.md)。"
              "V4 前版本保存在 [历史课程报告](final_course_report_pre_v4.md)。",""]
    doc("final_course_report.md",old.rstrip()+"\n\n"+"\n".join(lines))


def search_overview(cohorts):
    lines=["| 方法 | 搜索 Epoch | 搜索次数 | 最佳验证准确率 均值 ± 搜索间 SD | 验证增益 均值 ± SD（百分点） | 候选改善率 均值 ± SD |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in cohorts:
        a,g,p=(r[k] for k in ("validation_accuracy_pct","validation_gain_pp","candidate_improvement_rate"))
        lines.append(f"| {r['method']} | {r['epochs']} | {r['independent_search_n']} | {a['mean']:.4f}% ± {a['sd']:.4f} | "
                     f"{g['mean']:+.3f} ± {g['sd']:.3f} | {p['mean']:.1%} ± {p['sd']:.1%} |")
    return lines


def transfer_table(transfer):
    lines=["| Full GEPA 条件 | 平均验证提升（百分点） | 平均测试差（百分点） | 有验证提升且测试差非正 / 有验证提升 |",
           "|---|---:|---:|---:|"]
    for r in transfer["by_cell"]:
        lines.append(f"| {r['search_epochs']}→{r['final_epochs']} | {r['validation_gain_pp']['mean']:+.3f} | "
                     f"{r['paired_test_delta_pp']['mean']:+.3f} | "
                     f"{r['validation_gain_and_test_delta_non_positive']}/{r['observations_with_positive_validation_gain']} |")
    return [*lines,"","验证提升以搜索起点为参照，测试差以固定 Baseline 为参照，两者的 dropout 不同。"
            "这组并列统计说明验证提升与最终结果何时同向，不能用两个差值相减估计验证集过拟合。"]


def technical_appendices(convergence, rows, reviews, outcomes, resources, transfer):
    from experiments.v4_common import PROTOCOL
    from common import read_json
    from experiments.v4_results_report import paired

    root=ROOT
    p=PROTOCOL
    v1=read_json(root/"results/logs/final_test_20261217T083820Z_e440189b/summary.json")
    v1records=v1["records"]
    v1base={r["seed"]:r for r in v1records if r["experiment"]=="Baseline"}
    v1rsi={r["seed"]:r for r in v1records if r["experiment"]=="GEPA-RSI"}
    v1diff=[100*(v1rsi[s]["test_accuracy"]-v1base[s]["test_accuracy"]) for s in sorted(v1base)]
    v2=read_json(root/"results/formal_v2/final_comparison/summary.json")
    v3=read_json(root/"results/formal_v3/final/summary.json")
    hist=[]
    for label,bmean,rmean,ds in (
        ("V1 · 2→2",100*v1["aggregates"]["Baseline"]["test_accuracy_mean"],
         100*v1["aggregates"]["GEPA-RSI"]["test_accuracy_mean"],v1diff),
        ("V2 · 10→20",100*v2["groups"]["Baseline"]["accuracy_mean"],
         100*v2["groups"]["RSI"]["accuracy_mean"],[100*d for d in v2["paired_differences"]])):
        n=len(ds);m=sum(ds)/n
        import statistics as stats
        crit={3:4.302652729696142,5:2.7764451051977987}[n]
        half=crit*stats.stdev(ds)/(n**.5)
        hist.append((label,bmean,rmean,n,m,(m-half,m+half)))
    for letter,g in v3["groups"].items():
        ds=[100*d for d in g["paired_differences"]]
        q=[100*x for x in g["confidence_interval_95"]]
        hist.append((f"V3 {letter}",100*g["baseline_mean"],100*g["rsi_mean"],len(ds),sum(ds)/len(ds),q))
    histlines=["| 轮次 | Baseline 均值 | RSI 均值 | 配对种子 n | RSI−Baseline 均值差（百分点） | 95% 配对 t 区间（百分点） |",
              "|---|---:|---:|---:|---:|---:|"]
    for label,b,r,n,m,q in hist:
        histlines.append(f"| {label} | {b:.4f}% | {r:.4f}% | {n} | {m:+.3f} | {ci(q)} |")

    all_paths=[q for q in (root/"results/formal_v4").rglob("training.json") if "preflight" not in q.parts]
    epoch_slots=sum(read_json(q)["epochs"] for q in all_paths)
    runtime=read_json(root/"results/formal_v4/runtime.json")
    preflight=read_json(root/"results/formal_v4/preflight/summary.json")
    llm_rows=[r for r in rows if r["method"] in ("Full GEPA","No Diagnostic Feedback","No Parent Selection")]
    llm_by={method:sum(r["api"]["chat_calls"] for r in llm_rows if r["method"]==method)
            for method in ("Full GEPA","No Diagnostic Feedback","No Parent Selection")}
    search_summary=[
        "| Formal method | Searches | Candidate training evaluations | Search training failures | LLM chat calls | HTTP requests | GEPA metric calls |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for method in ("Full GEPA","Global Random Search","Local Random Search","No Diagnostic Feedback","No Parent Selection"):
        rr=[x for x in rows if x["method"]==method]
        search_summary.append(f"| {method} | {len(rr)} | {sum(x['training_attempts'] for x in rr)} | "
           f"{sum(x['failed_trainings'] for x in rr)} | {sum(x['api']['chat_calls'] for x in rr)} | "
           f"{sum(x['api']['http_attempts'] for x in rr)} | "
           f"{sum((x.get('gepa_metric_calls') or 0) for x in rr)} |")
    runtime_table=[
        "| 项目 | 实际记录 |","|---|---|",
        f"| Python | {runtime['python']} |",f"| PyTorch | {runtime['versions']['torch']} |",
        f"| Torchvision | {runtime['versions']['torchvision']} |",f"| GEPA | {runtime['versions']['gepa']} |",
        f"| OpenAI SDK | {runtime['versions']['openai']} |",
        f"| GPU | {runtime['gpu']}，{runtime['gpu_total_bytes']/2**30:.2f} GiB 可见 |",
        f"| 搜索划分 ID | `{p['data']['split_id']}` |",
        f"| 冻结协议 SHA-256 | `{runtime['protocol_sha256']}` |"]

    appendix=[
      "","## 附录 A. 历史实验的配对结果","",*histlines,"",
      "V1 与 V2 同时改变数据规模、搜索预算、划分和最终训练条件，表中差异不能归因于单一因素。V2 与 V3 使用过同一官方测试分区，V3 A、B、C 的数值依据其原始汇总。历史结果只作背景，不与 V4 合并推断。","",
      "## 附录 B. 模型与训练实现","",
      "Fashion-MNIST 灰度图转为浮点数，并按项目固定均值 0.2860、标准差 0.3530 归一化。模型为一层隐藏层 MLP，依次执行 Flatten、784→隐藏宽度线性层、ReLU、Dropout、隐藏宽度→10 线性层。训练目标为交叉熵。候选优化器为 Adam 或 SGD，权重衰减由配置控制，学习率保持常数。没有学习率调度、混合精度或模型结构搜索。","",
      "Python、NumPy 和 PyTorch 随机状态按训练种子初始化，并启用 PyTorch 确定性算法。数据保留在 CPU，由 DataLoader 逐批装载。训练 batch size 来自候选，验证 batch size 固定为 256，工作进程数为零。每轮重置显存峰值统计并同步记录。峰值表示 PyTorch 已分配显存，不代表所有进程的整卡占用。","",
      "### 冻结策略","",
      "| 策略 | 学习率 | 隐层宽度 | Dropout | 权重衰减 | Batch size | 优化器 |","|---|---:|---:|---:|---:|---:|---|",
      *(f"| {name} | {cfg['learning_rate']} | {cfg['hidden_dim']} | {cfg['dropout']} | {cfg['weight_decay']} | {cfg['batch_size']} | {cfg['optimizer']} |"
        for name,cfg in p["strategies"]["phase1_frozen"].items()),
      "",
      "Baseline 与搜索起点的 Dropout 分别为 0.20 和 0.15，搜索方法之间的起点一致。相对 Baseline 的最终估计包含搜索和策略改变的整体差异。","",
      "## 附录 C. 候选生成与搜索预算","",
      "GEPA 版本为 0.1.4。Full GEPA 使用当前最佳父策略、严格提升接纳、单个反思任务、串行 worker、评估缓存和最多 24 次提案。每个搜索以起点为第一项，完成 12 次真实训练。成功候选依末轮验证准确率确定历史最佳，同分时保留较早记录。重复或无效提案保留日志但不消耗真实训练名额。候选训练种子为 42。","",
      "Global Random Search 在读取验证反馈前用固定 Python RNG 生成候选。学习率按 log10 空间均匀采样，dropout 与权重衰减均匀采样，离散参数在完整选项中等概率抽样。Local Random Search 使用 GEPA 的公开 proposer hook，关闭 LLM。它以各自的父配置为基础，每次随机选择一个字段扰动。学习率在 log10 空间扰动 ±0.25，dropout 扰动 ±0.05，权重衰减扰动 ±0.0001。边界采用镜像回弹，类别参数在相邻类别中选取，优化器切换。","",
      "No Diagnostic Feedback 仍使用官方 GEPA 反思与父策略选择，仅向反思器提供验证准确率和验证损失。No Parent Selection 以最近一次成功评估的策略作为下一父策略，失败候选不成为父策略，最终部署仍由全程验证历史最佳决定。该实现是外部机制对照，不能视为 GEPA 内部算法开关。","",
      "### 搜索真实训练和调用数","",*search_summary,"",
      f"三次 40 Epoch Full GEPA 共 {sum(r['api']['chat_calls'] for r in rows if r['method']=='Full GEPA' and r['epochs']==40)} 次对话，三次 20 Epoch Full GEPA、三次 No Diagnostic Feedback 和三次 No Parent Selection 的对话数见表。正式搜索共 {sum(r['api']['chat_calls'] for r in rows)} 次对话，HTTP 数见成本节。随机搜索组没有 API 调用。GEPA metric call 是框架计数，不等于一次完整数据模型训练。","",
      "## 附录 D. 测试访问边界与候选复核","",
      "48,000/12,000 索引沿用 V3 固定划分，数据和划分哈希写入冻结协议。搜索及复核只使用训练和验证数据。运行器先保存最终策略与任务清单，然后才调用加载官方测试数据的函数。测试数据没有参与策略生成、复核或任务清单冻结。此前课程实验已多次使用官方测试分区，所以 V4 测试结果不是全研究周期中的独立确认。","",
      "每个搜索的初始和最佳策略分别用种子 42、43 从头复核。40 Epoch Full GEPA 的末候选也用这两个种子复核。同一配置的逻辑角色仍保留在记录，但不当作两个独立配置。复核排序不替换正式冻结的策略，也不根据测试结果重选。","",
      "## 附录 E. 预算、环境与资源核算","",
      "| 阶段 | 冻结上限或规划值 | 完成结果 | 说明 |","|---|---:|---:|---|",
      "| 收敛 | 15 组 × 50 Epoch | 15 组完成 | 三策略各五种子 |",
      "| 候选搜索 | 216 | 216 | 36 次 × 20 Epoch，180 次 × 40 Epoch |",
      "| 候选复核 | 78 | 78 | 初始、历史最佳，40 Epoch GEPA 另含末候选 |",
      f"| 最终模型 | 145 个逻辑任务 | 130 个唯一训练 | 相同配置、种子和 Epoch 共用一次实际训练 |",
      f"| 正式训练总数 | 454 上限 | {resources['formal_training_jobs']} | 与预算相符，未超过上限 |",
      f"| 正式搜索对话 | 132 预计 | {sum(r['api']['chat_calls'] for r in rows)} | API 预检对话另计 1 次 |",
      f"| 正式及预检 HTTP | 134 预计 | {resources['formal_chat_http']['http_attempts']+preflight['api']['http_attempts']} | 预检请求单列于日志 |",
      "",
      f"正式 training.json 共 {len(all_paths)} 项，合计 {epoch_slots} 训练 Epoch。预检另外包含两次 10 Epoch GPU 试训、一次模型列表请求和一次对话。正式实验记录 0 次训练失败、0 次 CUDA OOM。没有真实计费凭据，因此只报告请求数量。","",
      "### 运行环境","",*runtime_table,"",
      "总调度日志位于 `results/formal_v4/execution_20261218T092246Z.stdout.log`。阶段摘要、逐候选 JSON、训练检查点、API 请求账本、最终冻结清单和统计输入均保存在 `results/formal_v4` 下。可从日志重新生成报告，命令是 `python -B -m experiments.submission_report`，不会再训练或联网。","",
      "## 附录 F. 研究问题逐项回答","",
      "1. **搜索 Epoch 与最终 Epoch 匹配是否影响泛化？** 2×2 交互估计为 −0.009 个百分点，95% 区间 [−0.919, +0.900]。本研究未发现明确交互证据，三个搜索区组的统计能力不足以证明无影响或等效。",
      "2. **20 Epoch 与 40 Epoch 搜索策略怎样变化？** 六个最佳配置见正文。按相同搜索种子比较，20 与 40 Epoch 的最佳隐藏宽度均依次为 128、128、256；学习率、dropout 和 weight decay 则随提案共同变化。不能把最终差异归因于某个单一参数。",
      "3. **匹配训练预算会否提高性能？** 四个 Full GEPA 单元格均值为 88.6947%、89.0360%、88.7247% 和 89.0567%。交互区间较宽，没有确认匹配带来收益。",
      f"4. **多随机种子是否降低候选排序噪声？** {len([r for r in reviews if not r['same_initial_best']])} 组起点与最佳配置不同的搜索复核中，{sum(r['strict_reversal_42_43'] for r in reviews if not r['same_initial_best'])} 组出现种子 42 和 43 的严格排序反转。两个种子揭示了随机敏感性，但未对所有候选实施多种子训练，因此不能量化排序噪声减少。",
      "5. **验证选择偏差是否影响结果？** 最佳验证策略由反复查询同一验证集选出，存在乐观选择风险。验证分数提升和最终 Baseline 配对差有时同向、有时不同向，但两者参照不相同。这些日志不识别选择偏差的独立因果效应。",
      "6. **GEPA 反思机制是否超过普通随机搜索？** Full GEPA − Global Random Search 的搜索区组均值差为 −0.107 个百分点，95% 区间 [−1.371, +1.156]，Holm 校正 p=1.000。结论是不足以判定方向，不能声称 GEPA 更好。",
      "7. **系统是否实现自主反馈优化？** 是，在冻结的六字段策略空间内，真实训练结果进入后续反思提示，随后新配置继续真实训练，GEPA 记录父策略、候选接纳及历史最佳更新。自主范围受固定评估器、数据和协议限制。",
      "",
      "## 附录 G. 结果解释边界","",
      "正式测试评估是训练完毕后的端点模型准确率和损失，测试集不参与 checkpoint 选择。收敛曲线的最佳 Epoch 仅供解释，没有用于重新挑选正式策略。候选改善率的分母为起点后 11 次实际评估，比较该候选是否严格超过起点评分，失败候选计为未改善。刷新历史最佳是不同指标。",
      "",
      "40 Epoch 搜索中的局部和全局随机候选分布不同，No Parent Selection 的驱动实现也不同。机制对照结果是对应完整方法的比较，不足以分离单一算子效应。最后候选部署组来自相同 GEPA 搜索，仅更换部署规则。",
      "",
      "以三个独立搜索作为搜索方法推断单位，先在搜索区组内对五个最终训练种子取均值，再计算双侧配对 t 区间，df=2。五个最终种子提供固定策略的训练变异信息，不能把 15 次训练误作 15 次独立搜索。区间是未经多重校正的 95% 区间，三项主要比较的 p 值用 Holm 法校正，辅助比较另组成一个五项 family。样本量只有三个搜索区组，区间可能很宽。测试集也有历史重复使用边界。",
      "",
      "## 附录 H. 文件索引与审计",
      "",
      "| 文件 | 用途 |",
      "|---|---|",
      "| `results/formal_v4/protocol.json` | 冻结实验问题、划分、搜索空间、预算、比较和统计方法 |",
      "| `results/formal_v4/runtime.json` | Python、包版本、GPU 与代码 SHA-256 |",
      "| `results/formal_v4/convergence/summary.json` | 15 组逐轮训练指标 |",
      "| `results/formal_v4/full_gepa` | 40 Epoch GEPA 候选和反馈日志 |",
      "| `results/formal_v4/budget_factorial/search_20` | 20 Epoch GEPA 候选日志 |",
      "| `results/formal_v4/ablation` | 随机对照和机制消融 |",
      "| `results/formal_v4/review/summary.json` | 候选复核及排序结果 |",
      "| `results/formal_v4/final/frozen_plan.json` | 测试集访问前冻结的策略与最终任务 |",
      "| `results/formal_v4/final/summary.json` | 145 个逻辑任务和测试结果 |",
      "| `results/formal_v4/analysis.json` | 统计结果及日志输入哈希 |",
      "",
      "运行前后已重验 V1、V2、V3 历史 JSON 哈希。冻结协议的 SHA-256 与报告首页链接的协议一致。"]
    return appendix

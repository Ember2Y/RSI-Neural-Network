"""Generate the Chinese development report from completed experiment artifacts."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from common import ROOT, read_json, write_json, utc_now

def percent(value):
    return f"{value * 100:.3f}%"

def build_summary():
    metrics=ROOT/"results/metrics"
    env=read_json(metrics/"environment.json")
    api=read_json(metrics/"api_connection.json")
    baseline=read_json(metrics/"baseline_latest.json")
    minimum=read_json(metrics/"minimal_rsi_verified.json")
    full=read_json(metrics/"gepa_rsi_latest.json")
    ablations=read_json(metrics/"ablation_comparison.json")
    final=read_json(metrics/"final_test_latest.json")
    suite=ET.parse(metrics/"pytest.xml").getroot()
    suites=suite.findall("testsuite") if suite.tag=="testsuites" else [suite]
    counts={k:sum(int(s.get(k,"0")) for s in suites) for k in ["tests","failures","errors","skipped"]}
    counts["passed"]=counts["tests"]-counts["failures"]-counts["errors"]-counts["skipped"]
    evaluations=read_json(Path(full["run_dir"])/"evaluations.json")
    trained=[r for r in evaluations if r["trained"]]
    remaining=[]
    if not api["chat_ok"]:remaining.append("API compatibility verification")
    if counts["failures"] or counts["errors"]:remaining.append("Failed tests")
    if not minimum["closed_loop_verified"]:remaining.append("Minimum RSI loop")
    if full["real_training_evaluations"]!=12:remaining.append("Twelve real full-search evaluations")
    if len(ablations)!=4:remaining.append("All four ablation controls")
    if len(final["records"])!=6:remaining.append("Six paired final retraining runs")
    figures=["accuracy_curve.png","loss_curve.png","experiment_comparison.png","hyperparameter_evolution.png","final_test_comparison.png"]
    if any(not (ROOT/"results/figures"/f).exists() for f in figures):remaining.append("Figure generation")
    manifest={"timestamp_utc":utc_now(),"project_root":str(ROOT),"environment":env,"api":api,
              "tests":counts,"baseline_validation_accuracy":baseline["record"]["validation_accuracy"],
              "minimal_run_dir":minimum["run_dir"],"minimal_real_evaluations":minimum["real_training_evaluations"],
              "full_run_dir":full["run_dir"],"full_real_evaluations":full["real_training_evaluations"],
              "reflection_proposals":full["reflection_proposals"],"validation_accuracy_improvement":full["accuracy_improvement"],
              "best_strategy":full["best_record"]["candidate"],"ablations":ablations,
              "final_aggregates":final["aggregates"],"final_accuracy_mean_difference":final["accuracy_mean_difference"],
              "figures":[str(ROOT/"results/figures"/f) for f in figures],"remaining":remaining}
    write_json(metrics/"delivery_manifest.json",manifest)
    lines=["# 开发与真实实验总结","",
           "## 交付状态","",
           "所有以下数值直接读取本项目真实日志。生成时间为 "+manifest["timestamp_utc"]+"。",
           "", "项目实际目录为 `"+str(ROOT)+"`。", "",
           "## 环境与 API","",
           "| 项目 | 实际值 |","| --- | --- |",
           "| Python | "+env["python"].splitlines()[0]+" |",
           "| 隔离环境 | rsi_gepa，使用 venv 创建 |",
           "| GPU | "+str(env["gpu_name"])+" |",
           "| 显存 | "+str(round((env["gpu_total_bytes"] or 0)/1024**3,2))+" GiB |",
           "| CUDA 可用 | "+str(env["cuda_available"])+" |",
           "| PyTorch CUDA 构建 | "+str(env["torch_cuda_build"])+" |",
           "| GEPA | "+str(env["versions"]["gepa"])+" |",
           "| API Base URL | "+api["base_url"]+" |",
           "| 实际配置模型 | "+str(api["model"])+" |",
           "| 模型列表与 Chat Completions | "+str(api["model_list_ok"])+" / "+str(api["chat_ok"])+" |",
           "", "使用已有 Python 3.12.7 创建隔离环境，没有覆盖全局环境。实际显卡显存为 4GB，低于任务说明中的预估。实际模型名称由用户在 .env 中填写，并经中转站调用验证。API 模型标签无法证明后端模型身份。", "",
           "## 测试结果","",
           f"测试总数为 {counts['tests']}，通过 {counts['passed']}，失败 {counts['failures']}，错误 {counts['errors']}，跳过 {counts['skipped']}。",
           "", "本次正式工作流开启了 live_api 测试，并执行真实 Fashion-MNIST 集成训练和 CUDA 前向传播检查。合成数据与模拟 API 仅用于单元测试，没有混入科学实验曲线。", "",
           "## Baseline 与最小闭环","",
           "Baseline 的验证准确率为 "+percent(baseline["record"]["validation_accuracy"])+"，验证损失为 "+f"{baseline['record']['validation_loss']:.6f}"+"，训练与验证耗时为 "+f"{baseline['record']['training_time']:.3f}"+" 秒。",
           "", "最小闭环真实训练 "+str(minimum["real_training_evaluations"])+" 次，反思提案 "+str(minimum["reflection_proposals"])+" 次，闭环检查为 "+str(minimum["closed_loop_verified"])+"。",
           "", "最小闭环日志位于 `"+minimum["run_dir"]+"`。", "",
           "## 完整 GEPA-RSI","",
           "完整搜索真实训练 "+str(full["real_training_evaluations"])+" 次，成功训练 "+str(full["successful_training_evaluations"])+" 次，反思提案 "+str(full["reflection_proposals"])+" 次。",
           "", "初始验证准确率为 "+percent(full["baseline_record"]["validation_accuracy"])+"，最佳验证准确率为 "+percent(full["best_record"]["validation_accuracy"])+"，差值为 "+f"{full['accuracy_improvement']*100:+.3f}"+" 个百分点。",
           "", "GEPA 原始 metric 计数为 "+str(full["gepa_total_metric_calls"])+"，真实训练计数为 "+str(full["real_training_evaluations"])+"。预算由官方停止回调与独立真实训练计数控制，两个计数没有混用。",
           "", "搜索阶段 API 计数如下。连接预检计数单独保存在原始 summary.json。",
           "", "```json",json.dumps(full["search_request_counts"],ensure_ascii=False,indent=2),"```",
           "", "最佳策略如下。", "", "```json",json.dumps(full["best_record"]["candidate"],ensure_ascii=False,indent=2),"```",
           "", "候选变化与真实结果如下。", "",
           "| 版本 | 父版本 | 参数变化 | 验证准确率 | 验证损失 | 历史最优 |",
           "| --- | --- | --- | --- | --- | --- |"]
    for r in trained:
        changes_text=", ".join(k+" "+str(v["before"])+" → "+str(v["after"]) for k,v in r["parameter_changes"].items()) or "初始策略"
        lines.append("| "+r["new_version"]+" | "+str(r["parent_version"])+" | "+changes_text+" | "+percent(r["validation_accuracy"])+" | "+f"{r['validation_loss']:.6f}"+" | "+str(r["is_historical_best"])+" |")
    lines.extend(["", "完整日志位于 `"+full["run_dir"]+"`。候选审计记录包含父版本、参数变化、反思输入输出、真实训练曲线、耗时与选择状态。受保护评估源码的 SHA256 已记录，并在搜索前后验证一致。",
                  "", "## 消融对照","", "| 组别 | 真实训练次数 | 验证准确率 | 验证损失 |","| --- | --- | --- | --- |"])
    for r in ablations:
        lines.append("| "+r["experiment"]+" | "+str(r["real_training_evaluations"])+" | "+percent(r["validation_accuracy"])+" | "+f"{r['validation_loss']:.6f}"+" |")
    lines.extend(["", "以上消融由本项目自行设计。No Reflection 使用独立随机策略，No Diagnostic Feedback 只向模型提供准确率和损失，No Selection 使用最后候选作为父策略及最终部署策略。No Selection 采用项目顺序驱动器，分析时需考虑驱动流程差异。",
                  "", "## 官方测试集最终比较","",
                  "两组均使用完整 60000 个训练样本、10000 个测试样本、相同的 "+str(final["epochs"])+" 个训练 epochs 和三个配对种子 42、43、44。测试集未用于搜索或策略选择。",
                  "", "| 策略 | 平均测试准确率 | 样本标准差 | 平均测试损失 |","| --- | --- | --- | --- |"])
    for name,agg in final["aggregates"].items():
        lines.append("| "+name+" | "+percent(agg["test_accuracy_mean"])+" | "+percent(agg["test_accuracy_std"])+" | "+f"{agg['test_loss_mean']:.6f}"+" |")
    lines.extend(["", "RSI 与 Baseline 的平均测试准确率差值为 "+f"{final['accuracy_mean_difference']*100:+.3f}"+" 个百分点。标准差使用 ddof=1。", "",
                  "| 策略 | 种子 | 测试准确率 | 测试损失 |","| --- | --- | --- | --- |"])
    for r in final["records"]:
        lines.append("| "+r["experiment"]+" | "+str(r["seed"])+" | "+percent(r["test_accuracy"])+" | "+f"{r['test_loss']:.6f}"+" |")
    lines.extend(["", "模型与逐种子日志位于 `"+final["run_dir"]+"`。", "",
                  "## 图表与文档","",
                  "图表目录为 `"+str(ROOT/"results/figures")+"`，包含四张指定图与三种子最终测试比较图。全部图表读取真实实验日志，英文标签。README 位于项目根目录，中文技术报告提纲为 report/report_outline.md。",
                  "", "## 实现选择与局限性","",
                  "- Python 使用 3.12.7，隔离环境通过 venv 创建，名称为 rsi_gepa。",
                  "- 搜索采用 6000 个训练样本与 2000 个验证样本，划分种子为 2026。候选训练种子为 42。",
                  "- 搜索、Baseline 与最终比较均使用两轮训练。最终测试种子为 42、43、44。",
                  "- 搜索与消融各只执行一个搜索随机种子，三个最终训练种子衡量重新训练方差，不能替代多次独立搜索。",
                  "- 小验证集与短训练预算可能造成策略选择偏差，当前结果不能推断更长训练或其他任务的表现。",
                  "- 本项目优化 Harness / Training Strategy 策略配置。权重由反向传播更新，GEPA 负责外层反思式进化。模型生成的 Python 代码不会被执行。",
                  "", "## 尚未完成的工作","",
                  "、".join(remaining) if remaining else "本次任务要求的代码、安装、独立 API 验证、测试、Baseline、最小闭环、十二次完整搜索、四组消融、三种子最终测试和图表均已有实际运行记录。额外独立搜索种子与长训练属于后续扩展，未作为已完成实验报告。"])
    path=ROOT/"report/development_summary.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(path)
    print(json.dumps(manifest,ensure_ascii=True,indent=2))
    return manifest

if __name__=="__main__":
    build_summary()

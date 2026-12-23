# RSI-Neural-Network · V4 正式提交

# 基于 GEPA 的反思式神经网络训练策略优化：递归自我改进机制、训练预算依赖性与消融研究

本仓库以 V4 为唯一正式实验体系。V1～V3 和先导 Epoch Study 的代码及日志保留为历史归档。整理提交材料时没有重新训练，也没有调用 API。

## 阅读入口

- [最终课程报告](report/final_course_report.md)
- [实验复现说明](report/reproducibility.md)
- [提交审计与未解决事项](report/submission_audit.md)
- [冻结 V4 协议](results/formal_v4/protocol.json)
- [原始统计结果](results/formal_v4/analysis.json)
- [完整 V4 图表](results/formal_v4/figures/)

## 核心结论

RSI 在六字段训练策略空间内实现了真实反馈、反思、重新训练与选择闭环。性能优势尚未获得统计确认。

| 比较 | 准确率均值差，百分点 | 未校正 95% 配对 t 区间 | Holm p |
|---|---:|---:|---:|
| Full GEPA − Global Random Search | −0.107 | [−1.371, +1.156] | 1.000 |
| Full GEPA − Local Random Search | +0.222 | [−0.498, +0.942] | 1.000 |
| Full GEPA − No Diagnostic Feedback | −0.217 | [−1.222, +0.788] | 1.000 |
| 预算交互 (D−C)−(B−A) | −0.009 | [−0.919, +0.900] | 1.000 |

方法推断以三个搜索区组为单位，区组内先对五个训练种子取均值。No Diagnostic Feedback 的描述性均值较高，区间仍允许两个方向，不能断言移除诊断有益。测试集曾被历史实验使用，不属于全研究周期完全独立确认集。

## 环境与安装

实验环境为 Windows、Python 3.12.7、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、GEPA 0.1.4、OpenAI SDK 3.72.0。硬件为 RTX 3050 Laptop 4GB。实际环境指纹见 [runtime.json](results/formal_v4/runtime.json)。

在克隆或复制后的仓库根目录执行以下 PowerShell 命令。无需使用作者机器的绝对路径。

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-lock.txt
& '.\.venv\Scripts\python.exe' -m pip check
```

[requirements.txt](requirements.txt) 固定直接依赖，[requirements-lock.txt](requirements-lock.txt) 保存原运行环境版本。CUDA wheel 需要兼容驱动。安装命令会下载依赖，本次整理没有重新安装，未验证全新机器或离线安装。

如果使用项目已有虚拟环境，将命令中的 `.venv` 替换为本机环境目录即可。CPU 可用于日志分析，但原实验执行器会校验冻结 GPU 和运行环境。

## 离线重建报告和审计

以下命令只读取已有记录，不运行训练、不加载测试图像、不查询网关。必须随仓库保留历史 JSON、V4 日志及已生成图表。

```powershell
& '.\.venv\Scripts\python.exe' -B -m experiments.submission_report
& '.\.venv\Scripts\python.exe' -B -m experiments.submission_audit
```

审计同时离线重算最终配对统计、核对候选记录、检查本地链接和敏感信息。输出为 `report/submission_audit.json` 与 `report/submission_audit.md`。提交时已保留原始结果哈希清单 `report/submission_input_hashes.json`。

无需训练和联网的定向测试如下。

```powershell
& '.\.venv\Scripts\python.exe' -B -m pytest tests/test_config.py tests/test_model.py -m 'not gpu' -q
```

完整测试集包含训练和 live API 测试，本次整理未运行。不要将全部 pytest 当作纯离线审计入口。

## 正式实验复现边界

原入口是 `python -B -m experiments.run_v4 --through all`。该命令可能训练和联网，仅在明确需要重做实验时运行。本次没有执行。

现有目录包含冻结协议、完整候选日志、复核、模型检查点及最终任务清单。原执行器会复用已存在训练。完整独立重跑需要独立目录、重新冻结输出位置和协议并保留新旧协议差异，现有执行器没有 `--output-dir` 参数。不要清空正式结果以强迫重跑。详见 [复现说明](report/reproducibility.md)。

## 实验结构

| 目录或模块 | 用途 |
|---|---|
| `experiments/run_v4.py` | 冻结协议、收敛、搜索、复核、最终配对实验调度 |
| `experiments/v4_training.py` | FP32、DataLoader、串行训练、显存记录与检查点 |
| `experiments/v4_search.py` | Full GEPA、Global/Local Random 及正式消融 |
| `experiments/v4_results_report.py` | 配对统计、Holm 校正与资源核算 |
| `experiments/submission_report.py` | 从已完成日志生成 V4 唯一正式报告 |
| `experiments/submission_audit.py` | 无训练、无 API 的提交审计 |
| `results/formal_v4/convergence/` | 三种冻结策略 × 五训练种子 × 50 Epoch |
| `results/formal_v4/budget_factorial/` | 20/40 搜索与最终训练预算交叉 |
| `results/formal_v4/full_gepa/` | 40 Epoch 三次独立 GEPA 搜索 |
| `results/formal_v4/ablation/` | 全局随机、局部随机、无诊断、父策略机制对照 |
| `results/formal_v4/review/` | 初始、最佳及指定末候选的双种子复核 |
| `results/formal_v4/final/` | 测试访问前冻结清单及最终配对结果 |
| `results/formal_epoch_study/` | 纳入 V4 收敛讨论的先导研究，单独标注来源 |
| `results/logs/`, `results/formal_v2/`, `results/formal_v3/` | 历史日志和数据未删除或重写，过时派生图表已清理 |

48,000/12,000 划分用于搜索与收敛，最终在全部 60,000 个训练样本上训练，在官方 10,000 测试样本上评估。每次搜索预算为 12 次真实候选训练，包含起点。V4 正式训练 439 次，预检另有 2 次。正式搜索 132 次对话和 132 次 HTTP，含预检共 133 次对话、134 次 HTTP。

## 密钥与分发

`.env` 只供本机使用，已忽略，禁止打包或提交。只有真正重做含 LLM 的实验时才需要从 [.env.example](.env.example) 创建本地配置并自行填写密钥。不要在聊天、报告或提交包中包含密钥。

原始历史记录保留实验时的本地绝对路径，审计报告会列出命中文件与计数。为遵守原始日志不可修改的约束，本次保留这些记录，公开发布前需在单独的分发副本中进行脱敏并记录映射。相对路径脚本可重建报告，旧日志中的本机绝对路径不保证在新机器可用。检查点体积较大，分发时应使用能够保留完整文件的方式，远程 Git 服务可能需要 Git LFS。

## 参考资料

- [GEPA 论文](https://arxiv.org/abs/2507.19457)
- [GEPA 官方仓库](https://github.com/gepa-ai/gepa)
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html)

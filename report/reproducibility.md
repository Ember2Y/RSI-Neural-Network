# V4 实验复现说明

## 三种复现层级

1. **结果与文档复现**读取冻结日志，重算统计并重建报告。本次已实际执行，结果见提交审计。
2. **固定策略训练复现**使用同一配置、划分和种子重新训练，需要 GPU 时间。用户禁止本次训练，因此没有执行。
3. **全流程搜索复现**还需要模型网关。网关未保证服务端固定权重或采样种子，新请求不保证复现原提案。本次没有调用 API。

## 环境

使用 Python 3.12.7，在仓库根目录创建虚拟环境并安装 `requirements-lock.txt`。CUDA 12.4 wheel 与原 GPU 环境保持一致。精确版本和原训练源码指纹在 [runtime.json](../results/formal_v4/runtime.json)，核心软件与 GEPA 源码指纹在 [protocol.json](../results/formal_v4/protocol.json)。锁定依赖未因整理报告而改写。

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-lock.txt
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' -B -m experiments.submission_report
& '.\.venv\Scripts\python.exe' -B -m experiments.submission_audit
```

安装需要网络，本次未测试从零安装。日志分析不依赖密钥或数据下载。提交报告重建复用现有 13 张正式图表，审计检查图像解码与来源文件。它不会改写 `results/formal_v4` 的原始统计或图表。

## 日志与数据准备

保持 `results` 相对目录完整，尤其是协议引用的历史 JSON。搜索索引位于 `results/formal_v2/summary/split.json`，这是 V4 固定数据划分的来源。索引覆盖官方训练集 60,000 样本，无交集，训练 48,000、验证 12,000。数据下载代码在 `data.py`，正式执行器通过 `search_bundle` 读取本地已经校验的数据，不自动下载。需要训练复现时，可先在独立副本中用以下命令准备官方训练分区，再校验协议中的数据哈希。

```powershell
& '.\.venv\Scripts\python.exe' -c "from data import VerifiedFashionMNIST; from common import ROOT; VerifiedFashionMNIST(ROOT/'data', train=True, download=True)"
```

此命令会下载数据，不训练。torchvision 可能同时下载官方测试文件，搜索入口只加载训练分区，正式测试访问仍受冻结计划约束。测试原始文件摘要来自历史 V2 校验记录。

## 原实验执行入口与限制

以下命令涉及 GPU 训练和外部 API，不属于本次审计。

```powershell
& '.\.venv\Scripts\python.exe' -B -m experiments.run_v4 --through preflight
& '.\.venv\Scripts\python.exe' -B -m experiments.run_v4 --through convergence
& '.\.venv\Scripts\python.exe' -B -m experiments.run_v4 --through all
```

执行器具有以下真实限制。

- 输出位置固定为 `results/formal_v4`，没有任意输出目录参数。原目录已有记录时复用缓存与检查点，不代表一次新独立实验。
- 源码、GPU、Python、包版本、协议和训练数据受哈希或版本约束。CPU、不同 GPU 或不同包版本不会通过原正式执行器校验。
- 新独立研究须在独立副本中设定新的输出路径、冻结新协议并记录差异。不得修改或删除本提交的冻结协议和原始记录。
- 原统计构建器 `experiments.v4_reporting` 的 `analysis.json` 含当时报告源码哈希。本次修正文稿后该源码指纹可能不同，直接重建会触发冻结记录冲突。原始统计保留不变，使用 `experiments.submission_report` 重建提交文稿，使用 `experiments.submission_audit` 离线重算核对统计。
- 原最终检查点可能记录作者机器的绝对路径。本次审计将这些引用映射回仓库相对路径检查，不重写日志。

## 关键设计

搜索种子为 2026、2027、2028，候选训练种子为 42，初始与最佳候选复核用 42、43，最终训练用 42–46。每次搜索 12 次真实训练包含起点。搜索使用验证末轮准确率选策略，最终任务清单在测试访问前冻结。五个训练种子先在搜索区组内求均值，再以三个搜索区组作配对推断，使用样本标准差和双侧 t 区间，主要与辅助比较分别 Holm 校正。

Full GEPA 和两个 Random 对照共享搜索空间与训练预算。Global Random 预先固定随机候选，Local Random 关闭 LLM 并局部扰动。No Parent Selection 使用外部驱动，Last Candidate Deployment 复用 Full GEPA 搜索，只改变部署规则。实现差异保留在报告中，不解释为严格的内部单因素开关。

## 文件与审计范围

[提交审计](submission_audit.md) 列出本次实际执行的检查、失败项、敏感路径风险及未执行事项。[输入哈希清单](submission_input_hashes.json) 覆盖整理前的结果记录和检查点。新机器上的审计可能因环境差异报告版本或源码问题，应保留真实失败信息。

V1～V3 保留为历史归档，正式研究结论仅来自 V4，Epoch Study 作为先导背景与 V4 多种子收敛分开计数。官方测试集此前多次用于课程实验，不宣称完全独立确认。区间跨零不等于等效，也不证明两方法无差异。

## 整理边界

为保持 V4 为唯一提交体系，清理了旧版报告草稿和 26 张非 V4 派生图表。V1～V3 代码、实验日志和机器可读结果没有删除或改写。V4 的 13 张图表均保留，提交输入哈希清单按清理后的完整 results 目录重新生成。

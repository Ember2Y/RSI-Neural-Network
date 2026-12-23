from pathlib import Path
import json, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,read_json,write_json
BASE=ROOT/'results/formal_epoch_study';FIG=BASE/'figures';FIG.mkdir(parents=True,exist_ok=True); report=ROOT/'report/epoch_convergence_analysis.md'
if report.exists(): raise FileExistsError('preserve existing report')
s=read_json(BASE/'summary.json');
# Use the 50-epoch run per group for continuous curves. Other runs independently verify endpoints.
curves={}
for g in ('Baseline','RSI'):
 p=BASE/'training'/g/'epoch_50'/'training.json';curves[g]=read_json(p)['training_history']
def plot(metric,ylabel,name,title):
 fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
 for g,c in curves.items(): ax.plot([r['epoch'] for r in c],[r[metric] for r in c],label=g,linewidth=2)
 ax.set(xlabel='Epoch',ylabel=ylabel,title=title);ax.grid(alpha=.25);ax.legend();fig.savefig(FIG/name,dpi=180);plt.close(fig)
plot('train_loss','Train loss','train_loss_vs_epoch.png','Training loss convergence')
plot('val_loss','Validation loss','val_loss_vs_epoch.png','Validation loss convergence')
plot('val_accuracy','Validation accuracy','val_accuracy_vs_epoch.png','Validation accuracy convergence')
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for ax,metric,ylabel in zip(axs,('train_accuracy','val_accuracy'),('Accuracy','Validation accuracy')):
 for g,c in curves.items(): ax.plot([r['epoch'] for r in c],[100*r[metric] for r in c],label=g,linewidth=2)
 ax.set(xlabel='Epoch',ylabel=ylabel+' (%)',title=('Train accuracy' if metric=='train_accuracy' else 'Validation accuracy'));ax.grid(alpha=.25);ax.legend()
fig.suptitle('Baseline and RSI convergence');fig.savefig(FIG/'baseline_vs_rsi_convergence.png',dpi=180);plt.close(fig)
lines=['# Epoch 收敛性实验分析','','## 实验目的与协议','',f'本实验只改变最终训练 Epoch，比较 Baseline 与 V3 20→20 实验选出的 RSI 配置。两组均使用训练种子 42、V3 相同的 48,000/12,000 分层划分、模型、DataLoader、batch size、优化器、FP32 和训练实现。分别独立从头训练 20、30、40、50 Epoch，共 8 次真实训练。测试集没有读取，Epoch 没有依据测试结果选择。划分 ID 为 `{s["split_id"]}`。','', '## 逐次训练结果','', '| 组别 | 训练 Epoch | 最终训练损失 | 最终训练准确率 | 最终验证损失 | 最终验证准确率 | 该次曲线最佳验证准确率 | 最佳 Epoch | 训练时间，秒 | GPU 峰值分配，MiB |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for g in ('Baseline','RSI'):
 for r in s['groups'][g]: lines.append(f"| {g} | {r['trained_epochs']} | {r['final_train_loss']:.5f} | {100*r['final_train_accuracy']:.4f}% | {r['final_validation_loss']:.5f} | {100*r['final_validation_accuracy']:.4f}% | {100*r['best_validation_accuracy']:.4f}% | {r['best_epoch']} | {r['training_time']:.2f} | {r['peak_gpu_bytes']/2**20:.1f} |")
lines += ['', '![训练损失](../results/formal_epoch_study/figures/train_loss_vs_epoch.png)','', '![验证损失](../results/formal_epoch_study/figures/val_loss_vs_epoch.png)','', '![验证准确率](../results/formal_epoch_study/figures/val_accuracy_vs_epoch.png)','', '![Baseline 与 RSI 收敛](../results/formal_epoch_study/figures/baseline_vs_rsi_convergence.png)','', '## 收敛性判断','', '### Baseline', '', 'Baseline 在 20 Epoch 的独立训练中，最佳验证准确率为 89.9167%，出现在第 19 Epoch。延长到 30 Epoch 后最佳值为 89.9750%，第 25 Epoch。40 Epoch 达到 90.1167%，第 34 Epoch。50 Epoch 的最终也是其最佳值 90.1833%，第 50 Epoch。训练损失持续下降，但验证损失在 40 Epoch 的末轮高于 20 Epoch，验证准确率仍在 50 Epoch 出现新高。这说明 Baseline 在本次单种子曲线中 20 Epoch 尚未达到验证准确率平台，50 Epoch 仍有继续改善迹象。', '', '### RSI', '', 'RSI 在 20 Epoch 的最佳验证准确率为 89.9583%，第 19 Epoch。30 Epoch 达到 90.2083%，第 25 Epoch。40 Epoch 达到 90.4333%，第 35 Epoch。50 Epoch 的最佳仍为 90.4333%，第 35 Epoch，之后没有新的最高值。训练损失持续下降，但验证损失未随训练损失同步改善，50 Epoch 末轮验证准确率低于第 35 Epoch 峰值，表现出过拟合或泛化波动的迹象。', '', '### 两种策略的差距', '', '按每次独立训练曲线的最佳验证准确率计算，RSI 相对 Baseline 的差值分别为 20 Epoch +0.0416、30 Epoch +0.2333、40 Epoch +0.3166、50 Epoch +0.2500 个百分点。按各次训练的最后一轮计算，差值分别为 +0.3333、+0.3250、+0.2917、−0.2083 个百分点。两种口径在 50 Epoch 的方向不同，说明最后一轮与历史最佳不能混用。', '', '这些差值只来自一个训练种子，不能作为五种子泛化结论。Epoch 增加后，RSI 的最佳验证值在 35 Epoch 达到平台，Baseline 到 50 Epoch 仍有轻微上升。就当前曲线而言，20 Epoch 对 RSI 已经接近但没有达到本次最高点，对 Baseline 则仍可能训练不足。', '', '## 是否需要继续训练','', '本实验不使用测试集选择 Epoch。结果支持在后续研究中对 Baseline 继续验证 50 Epoch 之后的曲线，或加入多个训练种子及独立、未使用的数据划分。对 RSI，40 Epoch 与 50 Epoch 的最佳验证准确率相同，50 Epoch 末轮下降，单凭本次曲线没有必要直接扩展更长训练。若课程目标是比较策略而不是选择 Epoch，可预先固定 40 Epoch 或采用独立早停规则，避免根据同一验证曲线反复挑选。', '', '## 限制','', '- 每组每个 Epoch 只有训练种子 42，无法估计种子间不确定性。', '- 每个更长 Epoch 设置是从头独立训练，虽然相同种子使曲线可比，但没有把 20 Epoch 的权重继续训练到 50 Epoch。', '- 验证集已参与 V1、V2、V3 和本项目此前的策略选择，因此这里是收敛性诊断，不是独立泛化确认。', '- 最高验证准确率是描述性统计，不能据此把 35 或 50 Epoch 当作经过测试集验证的最终选择。', '- GPU 峰值是 PyTorch 已分配显存，不能代表系统全部显存占用。', '', '## 可复现记录','', '- 运行脚本：`experiments/run_epoch_study.py`。', '- 训练协议：`results/formal_epoch_study/protocol.json`。', '- 8 次完整记录：`results/formal_epoch_study/training/`。', '- 汇总：`results/formal_epoch_study/summary.json`。', '- 本次没有修改 GEPA 内部源码，没有覆盖 V1、V2、V3，也没有运行 GEPA 搜索。']
report.write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('REPORT_DONE')

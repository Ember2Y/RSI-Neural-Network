"""Generate a V3 report from completed V3 and V2 records without retraining."""
from pathlib import Path
import json,statistics,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,read_json
P=ROOT/'results/formal_v3'; final=read_json(P/'final/summary.json'); groups=final['groups']; pilot=read_json(P/'pilot/summary.json'); s={e:read_json(P/f'search_{e}/summary.json') for e in (10,20)}; evaluations={e:read_json(P/f'search_{e}/evaluations.json') for e in (10,20)}; review={e:read_json(P/f'review/{e}epoch/selection.json') for e in (10,20)}
output=ROOT/'report/formal_v3_report.md'; figpath=P/'figures/search_trajectories.png';figpath.parent.mkdir(exist_ok=True)
if output.exists() or figpath.exists():raise FileExistsError('Output exists, preserve earlier report')
fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True,layout='constrained')
for ax,ep in zip(axes,(10,20)):
 rr=[r for r in evaluations[ep] if r['trained']]; ys=[100*r['validation_accuracy'] for r in rr]; best=[]
 for y in ys:best.append(max(best[-1],y) if best else y)
 ax.plot(range(len(ys)),ys,'o-',label='Candidate');ax.plot(range(len(ys)),best,'-',label='Best so far');ax.set_title(f'{ep}-epoch search');ax.set_xlabel('Successful evaluation index');ax.set_ylabel('Validation accuracy (%)');ax.grid(alpha=.2);ax.legend()
fig.savefig(figpath,dpi=160);plt.close(fig)
def fmt(x):return f'{x*100:.4f}%'
def pp(x):return f'{x*100:+.4f}'
def ci(x):return f'[{x[0]*100:+.4f}, {x[1]*100:+.4f}]'
def stat(vals):
 m=statistics.mean(vals);sd=statistics.stdev(vals);h=2.7764451051977987*sd/math.sqrt(len(vals));return m,sd,(m-h,m+h)
def results(key):return [read_json(P/'final'/'training'/key/f'seed_{seed}'/'result.json')['test_accuracy'] for seed in (42,43,44,45,46)]
bc=[x-y for x,y in zip(results(groups['B']['rsi_key']),results(groups['C']['rsi_key']))];bcm,bcs,bcci=stat(bc)
interaction=[x-y for x,y in zip(groups['A']['paired_differences'],groups['C']['paired_differences'])];im,isd,ici=stat(interaction)
lines=['# Formal Experiment V3 实验报告','', '## 研究问题与结论边界','', '本研究考察 GEPA 搜索训练轮数与最终训练轮数的组合，并以已有 V2 最佳验证策略作为搜索起点。A 组为 10→10，B 组为 20→20，C 组为 10→20。A、C 共用同一次搜索及同一选中策略，用于观察同一策略在不同最终训练轮数下相对 Baseline 的差异。B、C 具有相同最终训练轮数，可描述不同搜索轮数所得策略的结果差异。', '', '三组观察来自一次 10 Epoch 搜索和一次 20 Epoch 搜索，无法把两次具体搜索的差异完全归因于 Epoch，LLM 提案及训练随机性也可能影响结果。搜索起点已经在 V2 共用验证集上选择，V3 的验证指标存在既有选择偏差风险。', '', '## 数据与方案','',f"Fashion-MNIST 搜索训练集 48,000、验证集 12,000，最终训练集 60,000、测试集 10,000。所有组使用 V2 原始分层划分，划分 ID 为 `{pilot['split_id']}`。搜索期间不读取测试集，复核后先冻结所有策略，再进行最终测试。训练采用 DataLoader、FP32、顺序执行及 4GB 显卡限制，每次训练均保存训练历史和峰值显存。",'',f"预实验以 V2 最佳策略分别训练 10 和 20 Epoch，用时 {pilot['results'][0]['training_time']:.2f} 和 {pilot['results'][1]['training_time']:.2f} 秒，最大已分配显存分别为 {pilot['results'][0]['peak_gpu_bytes']/1024**2:.1f} 和 {pilot['results'][1]['peak_gpu_bytes']/1024**2:.1f} MiB。两次训练与验证损失从第一轮到末轮均下降。正式搜索因此确定为每种搜索轮数 12 次真实训练，包含初始策略。显存值为 PyTorch 峰值分配量，驱动显示的总占用可能不同。",'', '原始 V2 Baseline 用作最终对照，V2 GEPA 最佳策略用作搜索起点。各搜索用训练种子 42，历史最佳策略和初始策略再分别用种子 42、43 在原验证集重新训练复核。以两种子验证准确率均值选择，平局保留初始策略。最终模型按种子 42–46 配对。A、C 的搜索记录共享，B、C 在相同最终 Epoch 和相同 Baseline 配置下共用对应 Baseline 训练结果。相同策略与最终 Epoch 的重复训练也仅执行一次并复用。', '', '## GEPA 搜索与候选复核','', '![两种搜索训练预算的候选和历史最佳](../results/formal_v3/figures/search_trajectories.png)','', '| 搜索 Epoch | 实际训练次数 | 成功 / 失败 | GEPA 指标调用 | 反思提案 | API HTTP 请求 / 对话调用 | 初始验证准确率 | 历史最佳验证准确率 |','|---:|---:|---:|---:|---:|---:|---:|---:|']
for ep in (10,20):
 x=s[ep];rr=[r for r in evaluations[ep] if r['trained']];count=x['api_request_counts'];lines.append(f"| {ep} | {x['real_training_attempts']} | {x['successful']} / {x['failed']} | {x['gepa_metric_calls']} | {x['reflection_proposals']} | {count['http_requests']} / {count['chat_calls']} | {fmt(rr[0]['validation_accuracy'])} | {fmt(x['best_record']['validation_accuracy'])} |")
lines+=['','API 数量与真实训练次数分开记录。失败候选及原因保存在各搜索的 `evaluations.json` 与相应训练目录。以下表格中的均值是两次验证复核结果，种子 42 同时参与搜索，因此该复核并非完全独立的确认集。','', '| 搜索 Epoch | 配置 | 种子 42 验证准确率 | 种子 43 验证准确率 | 两种子均值 | 两种子平均验证损失 |','|---:|---|---:|---:|---:|---:|']
for ep in (10,20):
 for label in ('initial','search_best'):
  rr=[r for r in review[ep]['rows'] if r['label']==label];lines.append(f"| {ep} | {label} | {fmt(rr[0]['validation_accuracy'])} | {fmt(rr[1]['validation_accuracy'])} | {fmt(statistics.mean(r['validation_accuracy'] for r in rr))} | {statistics.mean(r['validation_loss'] for r in rr):.5f} |")
for ep in (10,20):
 x=review[ep];i=[r for r in x['rows'] if r['label']=='initial'];b=[r for r in x['rows'] if r['label']=='search_best'];delta=[b[j]['validation_accuracy']-i[j]['validation_accuracy'] for j in range(2)]
 lines+=['',f"{ep} Epoch 搜索中，历史最佳相对初始策略在种子 42 和 43 的复核差值分别为 {pp(delta[0])} 和 {pp(delta[1])} 个百分点，最终选择 `{x['chosen']}`。初始配置为 `{json.dumps(i[0]['candidate'],ensure_ascii=False,sort_keys=True)}`，搜索历史最佳配置为 `{json.dumps(b[0]['candidate'],ensure_ascii=False,sort_keys=True)}`。"]
lines+=['','两种子均值减少了单一训练种子对选择的直接依赖，但这里只比较两个种子、一个划分及少量最终候选，无法证明排序噪声的方差已经降低，也无法消除反复使用验证集的选择偏差。日志记录的种子间差值可用于描述一致或变化的排序。','', '## 最终配对测试','', '| 组 | 搜索 → 最终 Epoch | Baseline 均值 ± 样本标准差 | RSI 均值 ± 样本标准差 | 平均配对差，百分点 | 配对差样本标准差，百分点 | 95% 配对 t 区间，百分点 |','|---|---|---:|---:|---:|---:|---:|']
for name,setting in [('A','10 → 10'),('B','20 → 20'),('C','10 → 20')]:
 x=groups[name];lines.append(f"| {name} | {setting} | {fmt(x['baseline_mean'])} ± {x['baseline_sample_sd']*100:.4f} | {fmt(x['rsi_mean'])} ± {x['rsi_sample_sd']*100:.4f} | {pp(x['mean_difference'])} | {x['difference_sample_sd']*100:.4f} | {ci(x['confidence_interval_95'])} |")
lines+=['','所有差值为 RSI 减 Baseline，置信区间按五个种子差值、样本标准差和自由度 4 的双侧 Student t 计算。区间描述固定测试集及已选策略条件下种子差异，依赖小样本近似正态等假设，不包含测试集抽样或策略搜索的不确定性。区间包含零时，不能证明存在差异，也不能证明等效。','', '| 训练种子 | A 配对差 | B 配对差 | C 配对差 |','|---:|---:|---:|---:|']
for j,seed in enumerate((42,43,44,45,46)):lines.append(f"| {seed} | {pp(groups['A']['paired_differences'][j])} | {pp(groups['B']['paired_differences'][j])} | {pp(groups['C']['paired_differences'][j])} |")
lines+=['', '表中差值单位为百分点。', '', '## 关于匹配与泛化的比较', '',f"B 与 C 在最终 20 Epoch 下的 RSI 准确率配对差为 {pp(bcm)} 个百分点，探索性 95% 配对 t 区间为 {ci(bcci)} 个百分点。它比较两次搜索所选策略，包含搜索过程和策略差异，不能单独识别搜索 Epoch 的因果效应。",'',f"A 相对 C 的配对差值之差为 {pp(im)} 个百分点，探索性 95% 配对 t 区间为 {ci(ici)} 个百分点。该量比较同一 RSI 策略相对其各自 Baseline 的优势在最终训练 10 与 20 Epoch 时的变化，并非对所有可能搜索策略的总体结论。",'', '这两个比较与各组内比较共用种子和测试集，均属探索性分析，未作多重比较校正。A/B 均为匹配而 C 为不匹配，但最终 Epoch 和搜索策略同时变化，无法由这三组单独识别纯粹的匹配效应。统计区间包含零时，结果不足以确定变化方向。测试结果没有用于选择或迭代策略。', '', '## 局限与后续研究', '', '- 验证集在 V2 与 V3 多次参与搜索和选择，可能出现验证集过拟合及多重比较偏差。现有日志不能量化这些偏差。','- 每个搜索候选在 GEPA 内仅以一个训练种子反馈，最终两种子复核只能减少最终选择对单一评估的依赖，不能消除搜索过程中的反馈噪声。','- 每种搜索轮数只有一次搜索和 12 次候选训练，两次搜索所见策略有限。需要多次独立搜索、多个训练种子和独立验证划分才能更可靠地评估稳定性。','- 五个最终配对、固定测试集和小样本 t 区间限制了结论精度。建议预设最小有意义效应、样本量及因子实验，包括 20→10 组合。','- 本实验仅支持所用数据、结构、预算和候选空间中的结论。性能不佳并不意味着 GEPA 在其他设置无效。','', '## 数据与可复现性', '', '- `results/formal_v3/pilot/summary.json` 保存预实验结果。','- `results/formal_v3/search_10/` 与 `search_20/` 保存逐候选配置、真实训练曲线、反馈、GEPA 反思事件、API 与训练计数。','- `results/formal_v3/review/` 保存初始和历史最佳策略的两种子复核及验证选择。','- `results/formal_v3/final/frozen_protocol.json` 记录测试前冻结的策略，`final/summary.json` 和各训练结果保存最终配对测试。','- `experiments/run_formal_v3.py` 实施实验，`experiments/report_formal_v3.py` 从结果生成本报告。历史 V1、V2 日志仅供读取。']
text='\n'.join(lines)+'\n'
text=text.replace('## ?????', '????A?B ? RSI ???????? Baseline?C ??? Baseline????????? 95% ????????????????? RSI ?????????? Baseline?B ?? C ? RSI ???? '+pp(bcm)+' ????????????? 95% ????? '+ci(bcci)+' ??????????????????????????\n\n## ?????')
output.write_text(text,encoding='utf-8');print('REPORT',output)

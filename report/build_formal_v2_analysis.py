from pathlib import Path
import json, statistics as st, math, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import accumulate
P=Path('.')
paths=[P/'results/metrics/delivery_manifest.json',P/'results/metrics/final_test_latest.json',P/'results/metrics/gepa_rsi_latest.json',P/'results/formal_v2/summary/split.json',P/'results/formal_v2/summary/selected_strategy.json',P/'results/formal_v2/final_comparison/summary.json']+[P/f'results/formal_v2/search_{s}/{f}' for s in (2026,2027,2028) for f in ('evaluations.json','summary.json')]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
v1=read(paths[1]); v2=read(paths[5]); runs={s:read(P/f'results/formal_v2/search_{s}/evaluations.json') for s in (2026,2027,2028)}
records=v2['records']; seeds=sorted({r['seed'] for r in records}); pairs=[]
for seed in seeds:
 b=next(r for r in records if r['seed']==seed and r['experiment']=='Baseline'); g=next(r for r in records if r['seed']==seed and r['experiment']=='RSI'); pairs.append((seed,b['test_accuracy']*100,g['test_accuracy']*100,(g['test_accuracy']-b['test_accuracy'])*100))
d=[r[3] for r in pairs]; mean=st.mean(d); sd=st.stdev(d); margin=2.7764451051977987*sd/math.sqrt(len(d)); lo,hi=mean-margin,mean+margin
assert len(d)==5 and abs(mean-v2['mean_difference']*100)<1e-10 and abs(lo-v2['confidence_interval_95'][0]*100)<1e-8 and abs(hi-v2['confidence_interval_95'][1]*100)<1e-8
outs=[P/'report/formal_v2_analysis.md',P/'report/defense_summary.md',P/'results/formal_v2/figures/analysis_search_stability.png',P/'results/formal_v2/figures/analysis_paired_differences.png',P/'report/formal_v2_analysis_provenance.json']
if any(p.exists() for p in outs): raise FileExistsError('Output already exists; preserve it')
fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,sharey=True,layout='constrained')
for ax,(seed,rs) in zip(axes,runs.items()):
 y=[r['validation_accuracy']*100 for r in rs]; x=range(len(y)); ax.plot(x,y,'o-',alpha=.65,label='Candidate'); ax.plot(x,list(accumulate(y,max)),'-',linewidth=2.2,label='Best so far'); ax.axhline(y[0],color='gray',linestyle='--',label='Initial'); ax.set_title(f'Search {seed}'); ax.set_ylabel('Validation accuracy (%)'); ax.grid(alpha=.25); ax.legend(loc='lower left',fontsize=8)
axes[-1].set_xlabel('Candidate version (V0–V11)'); axes[-1].set_xticks(range(12),[f'V{i}' for i in range(12)]); fig.suptitle('GEPA search trajectories on the shared validation split'); fig.savefig(outs[2],dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5),layout='constrained'); ax.bar([str(x[0]) for x in pairs],d,color=['#cd655e' if x<0 else '#4c9c80' for x in d]); ax.axhline(0,color='black',linewidth=1); ax.axhline(mean,color='#315c9e',linestyle='--',label=f'Mean {mean:+.3f} pp'); ax.errorbar(5,mean,yerr=margin,fmt='o',capsize=6,color='#315c9e',label=f'95% paired t CI [{lo:+.3f}, {hi:+.3f}] pp'); ax.set_xticks(range(6),[str(s) for s in seeds]+['Mean and CI']); ax.set_ylabel('RSI − Baseline accuracy (percentage points)'); ax.set_xlabel('Matched training seed'); ax.grid(axis='y',alpha=.25); ax.legend(); fig.savefig(outs[3],dpi=180); plt.close(fig)
table='\n'.join(f'| {s} | {b:.2f}% | {g:.2f}% | {delta:+.2f} |' for s,b,g,delta in pairs)
rows=[]
for seed,rs in runs.items():
 for r in rs:
  c=r['candidate']; rows.append(f"| {seed} | {r['new_version']} | {r['parent_version'] or '—'} | {c['learning_rate']:g} | {c['hidden_dim']} | {c['dropout']:g} | {c['weight_decay']:g} | {c['batch_size']} | {r['validation_accuracy']*100:.4f}% | {r['validation_loss']:.5f} |")
source='\n'.join(f'- `{p.as_posix()}`' for p in paths)
report=f'''# Formal Experiment V2 科研结果分析

## 摘要

V2 选中的 GEPA-RSI 策略在验证集上由 89.5417% 升至 89.6583%，提高 0.1167 个百分点。最终五组配对测试中，Baseline 平均准确率为 88.7160%，GEPA-RSI 为 88.6720%，配对平均差为 **{mean:+.3f} 个百分点**，95% 配对 t 置信区间为 **[{lo:+.3f}, {hi:+.3f}] 个百分点**。区间包含零，现有结果没有提供 GEPA-RSI 测试准确率优于 Baseline 的统计证据，也无法证明两者等效。所有差值均按 RSI 减 Baseline 计算。

## V1 与 V2 描述性对照

| 项目 | V1 | Formal V2 |
|---|---|---|
| 搜索训练 / 验证样本 | 6,000 / 2,000 | 48,000 / 12,000 |
| 搜索训练轮数 | 2 Epoch | 10 Epoch |
| 搜索次数和真实训练预算 | 1 次，12 次训练 | 3 次，各 12 次训练 |
| 搜索初始 / 最佳验证准确率 | 80.9000% / 83.8500% | 89.5417% / 89.6583% |
| 最终训练数据 / Epoch | 60,000 / 2 | 60,000 / 20 |
| 最终测试训练种子数 | 3 | 5 |
| Baseline 测试准确率，均值 ± 样本标准差 | 85.7300% ± 0.2821 个百分点 | 88.7160% ± {st.stdev([p[1] for p in pairs]):.4f} 个百分点 |
| RSI 测试准确率，均值 ± 样本标准差 | 86.5700% ± 0.6067 个百分点 | 88.6720% ± {st.stdev([p[2] for p in pairs]):.4f} 个百分点 |
| RSI 减 Baseline 测试均值 | +0.8400 个百分点 | {mean:+.4f} 个百分点 |

两轮同时改变了搜索数据规模、搜索与最终训练 Epoch、搜索次数、策略和实验条件。该表仅描述不同设置下的观测值，不能将差异单独归因于某个变量，也不能以 V1 的结果代替 V2 的结论。V1 和 V2 最终策略不同，测试种子数也不同。

## 三次搜索及参数变化

三次运行分别使用搜索种子 2026、2027 和 2028。它们共享同一分层划分、候选训练种子 42、初始配置与验证集，且首次提出的 V1 相同。因此它们是不同搜索运行，其结果存在共同数据和训练条件带来的相关性，不能当作三个完全独立的数据集重复实验。每个候选只记录一次训练评估。

![三次搜索候选与历史最佳轨迹](../results/formal_v2/figures/analysis_search_stability.png)

| 搜索 | 初始 V0 | 历史最佳 | 最后候选 V11 | 最佳相对初始 |
|---|---:|---:|---:|---:|
''' 
for seed,rs in runs.items():
 best=max(rs,key=lambda r:r['validation_accuracy']); report+=f"| {seed} | {rs[0]['validation_accuracy']*100:.4f}% | {best['new_version']} {best['validation_accuracy']*100:.4f}% | {rs[-1]['validation_accuracy']*100:.4f}% | {(best['validation_accuracy']-rs[0]['validation_accuracy'])*100:+.4f} 个百分点 |\n"
report+='''
### Search 2026

11 个后续候选均未超过 V0，故保留初始策略。V8 仅将 weight decay 从 0.0001 改为 0，验证准确率 89.5000%，比 V0 少 0.0417 个百分点，即净少 5 个正确预测。V7 仅将 dropout 从 0.20 增至 0.25，降至 88.9250%。V10 仅将隐藏层宽度从 128 提至 256，降至 89.3583%。这些观察说明所尝试的局部变化在该次训练与划分下未改善准确率，无法证明所有附近配置都无效。V2 的验证损失略低于 V0，准确率却较低，表明两个指标的排序可能不同。

### Search 2027

V4 仅将 dropout 从 0.20 降至 0.15，验证准确率从 89.5417% 升至 89.6583%，损失从 0.28982 降至 0.28894。准确率的增量对应 12,000 个验证样本中净增 14 个正确预测。后续 V5 进一步把 dropout 降至 0.10，准确率降至 89.3917%，其余围绕 V4 的候选也未超过 V4。参数对比支持该配置在这次评估中表现较好，固定种子、随机训练过程和单一验证集仍限制了对总体效果的推断。

### Search 2028

V3 以 89.5917% 成为历史最佳，比 V0 高 0.0500 个百分点，相当于净增 6 个正确预测。它同时将 dropout 改为 0.15、weight decay 改为 0.00005、batch size 改为 64，无法确定各项的独立贡献。其验证损失从 V0 的 0.28982 上升至 0.29274，准确率和损失的改善并不一致。最后提出的 V11 准确率为 89.0083%，比 V0 低 0.5333 个百分点，比 V3 低 0.5833 个百分点。V11 相对其父策略 V3 将 weight decay 设为 0，其结果在本次评估中下降。V11 是最后候选，搜索的历史最佳仍为 V3。

## 五组配对测试

每组使用相同训练种子对照，测试集相同，配对差值单位为百分点。

| 训练种子 | Baseline | GEPA-RSI | 配对差值 |
|---|---:|---:|---:|
''' +table+f'''

Baseline 的平均值为 {st.mean([p[1] for p in pairs]):.4f}%，样本标准差为 {st.stdev([p[1] for p in pairs]):.4f} 个百分点。GEPA-RSI 的平均值为 {st.mean([p[2] for p in pairs]):.4f}%，样本标准差为 {st.stdev([p[2] for p in pairs]):.4f} 个百分点。五个配对差值的均值为 {mean:+.4f} 个百分点，样本标准差为 {sd:.4f} 个百分点。两组分别有胜负，方向随种子变化。

以种子为配对单位，采用双侧 Student t 区间，自由度为 4，计算式为均值 ± t(0.975, 4) × 差值样本标准差 / √5，得到 [{lo:+.4f}, {hi:+.4f}] 个百分点。该区间包含零，因此在通常的双侧 5% 水平下无法拒绝均值差为零的假设。区间较宽且仅有五个配对，不能据此证明等效，也无法排除区间内具有实际意义的正向或负向差异。

该区间主要描述固定测试集、固定选中策略条件下训练种子间差值的不确定性。它依赖各配对种子差值的独立性及小样本下近似正态等假设，并未涵盖测试集抽样、搜索过程或验证集选择的不确定性。

![五组配对测试差值及均值置信区间](../results/formal_v2/figures/analysis_paired_differences.png)

## 验证提升与测试表现的差异

最终策略按共享验证集的最高准确率选出，搜索阶段使用 48,000 个样本与 10 Epoch，最终训练使用完整 60,000 个训练样本与 20 Epoch。训练规模、训练时长和训练种子的变化可能改变最优 dropout 的位置，验证集上的小幅优势未必能保持。固定验证集与测试集也存在样本差异。验证阶段的 +0.1167 个百分点与最终五组测试平均的 −0.044 个百分点来自不同阶段和训练设置，不能直接解释为某一种机制的效应。

- **验证集过拟合与多重比较**。三个搜索反复依据同一验证集反馈提出并选择候选，最终又从三次最佳中选择最高值。偶然较高的验证结果更可能被选中，存在选择偏差及验证集过拟合风险。现有日志无法量化偏差，也不能证明该风险已经导致最终差异。
- **候选反馈噪声**。每种配置仅用一个共同训练种子训练一次，有限验证样本和训练随机性都会影响排序。验证准确率每变化一个样本对应约 0.00833 个百分点，14 个净正确预测的优势较小。由于没有逐样本配对预测或同配置多种子搜索结果，无法从这些日志估计该优势的不确定度。
- **搜索预算与覆盖范围**。每次只有 12 次真实训练，包含初始配置和 11 次后续提案，有限预算可能遗漏更优策略，也使邻域估计不稳定。增加预算亦会增加在同一验证集上多次选择的风险，无法保证测试性能改善。日志没有提供足够证据确定预算是主要原因。
- **指标与目标差异**。搜索以验证准确率为选择标准，损失和准确率可出现不同排序。最终测试均值差接近零且方向在种子间变化，当前数据支持谨慎报告，而非宣称改进或退化已被证实。

后续若开展新实验，可预先固定搜索和评估方案，用独立验证划分及多个训练种子评估候选，并保留独立测试集作最终一次评估。应预先确定实际意义阈值及所需样本量。上述建议没有在本次分析中执行。

## 候选明细

各候选均为 Adam，所有数字来自三次搜索的评估日志。参数顺序为学习率、隐藏层宽度、dropout、weight decay 和 batch size。

| 搜索 | 版本 | 父版本 | 学习率 | 隐藏层 | Dropout | Weight decay | Batch | 验证准确率 | 验证损失 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
'''+'\n'.join(rows)+f'''

## 数据来源与复核

以下路径相对于项目根目录。图表与统计通过 `report/build_formal_v2_analysis.py` 从这些已有记录生成，SHA-256 摘要见 `report/formal_v2_analysis_provenance.json`。最终训练使用全部训练数据，相关日志中的验证曲线为空，不能据此分析最终训练阶段的验证趋势。本次分析没有重跑搜索或训练。

{source}
'''
defense=f'''# Formal Experiment V2 答辩结果总结

## 核心结论

- 最终五组配对测试中，Baseline 平均准确率 **88.7160%**，GEPA-RSI **88.6720%**。
- RSI 减 Baseline 的平均差为 **−0.044 个百分点**，配对差值样本标准差 **{sd:.4f} 个百分点**，95% 配对 t 置信区间 **[{lo:+.3f}, {hi:+.3f}] 个百分点**。区间包含零，现有证据不足以支持 RSI 测试准确率更高，也不能证明两者等效。
- 验证集最佳结果从 89.5417% 升至 89.6583%，净增 14 个正确预测。验证提升没有在最终配对测试均值中延续。

## 实验与结果

搜索使用 48,000 个训练样本、12,000 个验证样本与 10 Epoch。三个搜索分别使用种子 2026、2027、2028，各执行 12 次真实训练。它们共享验证划分、候选训练种子和初始配置，因此统计结果并非完全独立。按验证准确率选出 2027 的 V4，其 dropout 从 0.20 调整为 0.15，其余参数与初始策略相同。最终使用全部 60,000 个训练样本训练 20 Epoch，对种子 42 至 46 进行配对测试。

| 搜索 | 历史最佳 | 相对初始 |
|---|---:|---:|
| 2026 | 89.5417% | 0.0000 个百分点 |
| 2027 | 89.6583% | +0.1167 个百分点 |
| 2028 | 89.5917% | +0.0500 个百分点 |

2028 的最后候选为 89.0083%，历史最佳仍为 V3，不能把最后一次候选当成搜索最终保留结果。2026 的全部后续候选都未超过初始策略。2027 的提升与 dropout 调整同时出现，单次固定种子结果不足以证明总体因果效果。

![搜索稳定性](../results/formal_v2/figures/analysis_search_stability.png)

| 种子 | Baseline | GEPA-RSI | 差值，百分点 |
|---|---:|---:|---:|
{table}

![配对差值](../results/formal_v2/figures/analysis_paired_differences.png)

## 与 V1 的关系及研究限制

V1 的最终测试均值为 Baseline 85.7300%、RSI 86.5700%，V2 分别为 88.7160%、88.6720%。两轮的数据规模、Epoch、搜索次数及策略等条件同时变化，不能单因素归因或将 V1 的优势推及 V2。

重复使用同一验证集进行候选比较和最终选择，可能引入验证集过拟合与多重比较偏差。每个候选只训练一次，有限样本及训练随机性可能影响排序。每次仅有 12 次训练的搜索预算也限制了覆盖范围。上述解释均为与日志相符的可能因素，现有数据无法识别其各自贡献。

区间基于五个种子、固定测试集和选中策略，依赖小样本配对 t 方法的假设。它没有覆盖搜索选择及测试集抽样的不确定性。下一步可预先固定方案，使用独立验证划分、多训练种子与保留测试集检验泛化。完整数据、候选明细和可复现来源见 `formal_v2_analysis.md`。
'''
outs[0].write_text(report,encoding='utf-8'); outs[1].write_text(defense,encoding='utf-8')
prov={'sources_sha256':{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'mean_pp':mean,'sample_sd_pp':sd,'paired_t_95_ci_pp':[lo,hi],'t_critical_df4':2.7764451051977987,'outputs':[p.as_posix() for p in outs[:-1]],'note':'Analysis of existing logs only. No training or search.'}
outs[4].write_text(json.dumps(prov,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(prov,ensure_ascii=False,indent=2))


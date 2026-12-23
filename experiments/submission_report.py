"""Offline V4-only submission builder. Reads existing results, never trains or networks."""
import re
import runpy
from common import ROOT, read_json
from experiments.v4_common import BASE
from experiments.v4_documents import ALL_FIGURES

TITLE = '基于 GEPA 的反思式神经网络训练策略优化：递归自我改进机制、训练预算依赖性与消融研究'


def epoch_section(conv):
    old = read_json(ROOT/'results/formal_epoch_study/summary.json')
    protocol = read_json(BASE/'protocol.json')
    assert old['split_id'] == protocol['data']['split_id']
    lines = ['### Epoch Study 在 V4 中的定位', '',
        '先导 Epoch Study 在同一划分上，以种子 42 对 Baseline 与历史冻结 RSI 策略分别从头训练 20、30、40、50 轮，共 8 次训练。V4 将这个问题扩展为三种冻结策略、五个训练种子各一条 50 轮轨迹，共 15 次训练。下表来自先导原始记录，仅用于收敛性背景，不增加 V4 的独立重复数，也不与 V4 合并统计。', '',
        '| 先导策略 | 总 Epoch | 末轮训练损失 | 末轮验证损失 | 末轮验证准确率 | 本次轨迹最佳验证 Epoch |',
        '|---|---:|---:|---:|---:|---:|']
    for row in old['records']:
        h = row['result']['training_history']
        last, best = h[-1], max(h,key=lambda x:x['val_accuracy'])
        lines.append(f"| {row['group']} | {row['epochs']} | {last['train_loss']:.5f} | {last['val_loss']:.5f} | {100*last['val_accuracy']:.4f}% | {best['epoch']} |")
    lines += ['', 'V4 的五种子统计如下。训练准确率含训练态 dropout，轮末验证在评估态计算，因此二者差值只作诊断。', '',
        '| V4 冻结策略 | Epoch | Train Loss 均值 | Validation Loss 均值 | Validation Accuracy 均值 |',
        '|---|---:|---:|---:|---:|']
    for label,d in conv.items():
        for e in (20,30,40,50):
            q=d['endpoints'][str(e)]
            lines.append(f"| {label} | {e} | {q['train_loss']['mean']:.5f} | {q['val_loss']['mean']:.5f} | {100*q['val_accuracy']['mean']:.4f}% |")
    lines += ['', '| V4 策略 | 20→30 验证准确率差 | 30→40 差 | 40→50 差 | 最佳验证 Epoch，种子 42–46 |', '|---|---:|---:|---:|---|']
    interpretations=[]
    for label,d in conv.items():
        diffs=[100*d['paired_epoch_changes'][t]['val_accuracy']['mean'] for t in ('30-20','40-30','50-40')]
        epochs=', '.join(str(d['best_epoch_by_seed'][str(s)]) for s in range(42,47))
        lines.append(f'| {label} | {diffs[0]:+.3f} | {diffs[1]:+.3f} | {diffs[2]:+.3f} | {epochs} |')
        h=d['paired_epoch_changes']
        dl=h['50-40']['val_loss']['mean'];dt=h['50-40']['train_loss']['mean'];gap=100*h['50-40']['generalization_gap']['mean']
        interpretations += ['',f"{label} 的 40→50 轮训练损失变化 {dt:+.4f}，验证损失变化 {dl:+.4f}，训练与验证准确率差变化 {gap:+.3f} 个百分点。"+('训练损失降低而验证损失和差距升高，存在过拟合迹象。' if dt<0<dl and gap>0 else '三项指标没有同时呈现上述过拟合模式。')]
    lines += interpretations
    lines += ['', '差值单位为百分点。20 轮后仍有小幅准确率变化，不能笼统称为完全收敛。应同时查看验证损失是否恶化与跨种子波动，继续降低训练损失不等于改善泛化。50 轮轨迹是已完成的预注册收敛分析，本次整理没有新增训练，也没有用测试集选择轮数。逐种子及逐轮原始记录见附录链接。', '',
        '[先导 Epoch Study 原始日志](../results/formal_epoch_study/summary.json) · [先导协议](../results/formal_epoch_study/protocol.json) · [V4 收敛日志](../results/formal_v4/convergence/summary.json)', '']
    return '\n'.join(lines)


def main():
    runpy.run_module('experiments.complete_v4_report',run_name='__main__')
    conv=read_json(BASE/'convergence/analysis.json')['strategies']
    text=(ROOT/'report/formal_v4_report.md').read_text(encoding='utf-8')
    text=re.sub(r'^# .*','# '+TITLE,text,count=1)
    text=re.sub(r'## 8\. V1、V2、V3 历史实验.*?(?=## 9\.)',
        '## 8. 研究演进背景\n\nV1 完成最小闭环，V2 扩大训练预算后未获得确定的测试收益，V3 探索搜索与最终训练预算一致性。历轮实验同时存在数据规模、训练轮数或条件变化，不能作单因素归因。本报告仅以 V4 作为正式实验体系，历史代码和日志完整保留，不与 V4 合并推断。\n\n',text,flags=re.S)
    text=re.sub(r'## 附录 A\. 历史实验的配对结果.*?(?=## 附录 B\.)','',text,flags=re.S)
    for old,new in zip('BCDEFGH','ABCDEFG'):
        text=text.replace('## 附录 '+old+'.','## 附录 '+new+'.')
    text=text.replace('[冻结协议](v4_experimental_protocol.md) · ', '')
    text=text.replace('[收敛分析](v4_convergence.md)', '本节与收敛专章数据一致，完整逐轮记录见附录')
    text=text.replace('[预算专章](v4_budget_analysis.md)给出主效应、交互图和基线校正细节。','')
    text=text.replace('[消融专章](v4_ablation.md)提供逐搜索指标和实现说明。','')
    text=text.replace('## 10. V4 长周期搜索',epoch_section(conv)+'\n## 10. V4 长周期搜索')
    text=text.replace('## 1. 摘要','提交版本仅整理已有记录。审计范围与未解决事项见 [提交审计](submission_audit.md)，环境与重建步骤见 [复现说明](reproducibility.md)。\n\n## 1. 摘要',1)
    text+='\n## 附录 H. 完整图表索引\n\n'
    for name in ALL_FIGURES:
        text+=f'- [{name}](../results/formal_v4/figures/{name})\n'
    text+='\n## 附录 I. 三类结论的边界\n\n- **RSI 闭环实现成功。** 在冻结策略空间内，真实反馈、反思提案、重新训练与历史最优选择均有日志证据。\n- **搜索策略性能优势尚未得到统计确认。** GEPA 未显著优于 Global Random Search，不能把闭环实现成功解释为准确率必然提升。No Diagnostic Feedback 的负向对比与宽区间均保留。\n- **适用范围有限。** 结论限于 Fashion-MNIST、MLP、预设搜索空间、三个搜索区组、给定训练预算和曾被历史实验使用的官方测试集。没有全研究周期完全独立的确认集。\n'
    (ROOT/'report/final_course_report.md').write_text(text,encoding='utf-8')
    # These generated chapter files are intermediate duplicates. The final report is self-contained.
    for name in ('formal_v4_report.md','v4_ablation.md','v4_budget_analysis.md','v4_convergence.md','v4_experimental_protocol.md'):
        path=ROOT/'report'/name
        if path.exists(): path.unlink()
    # Retire superseded drafts and V1-V3 analysis writeups, retaining their source code and raw logs.
    retired=('defense_summary.md','development_summary.md','epoch_convergence_analysis.md',
        'final_course_report_pre_v4.md','formal_experiment_analysis.md','formal_experiment_report.md',
        'formal_reproducibility.md','formal_v2_analysis.md','formal_v3_report.md',
        'gepa_api_inspection.md','report_outline.md')
    for name in retired:
        path=ROOT/'report'/name
        if path.exists(): path.unlink()
    print('V4-only submission generated offline. No training or API calls.')


if __name__=='__main__':
    main()

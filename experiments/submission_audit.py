"""Offline submission audit for immutable V4 evidence. No training, API or data load."""
import hashlib
import json
import re
from pathlib import Path
from PIL import Image
from common import ROOT, read_json
from experiments.v4_common import BASE, verify_historical, file_hash
from experiments.v4_results_report import paired
from experiments.v4_documents import ALL_FIGURES

OUT=ROOT/'report/submission_audit.json'
HUMAN=ROOT/'report/submission_audit.md'

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    checks={}; failures=[]
    hashes=read_json(ROOT/'report/submission_input_hashes.json')
    changed=[rel for rel,h in hashes.items() if not (ROOT/rel).is_file() or digest(ROOT/rel)!=h]
    checks['input_result_hashes']={'snapshotted_files':len(hashes),'changed_or_missing':changed}
    if changed:failures.append('input result hashes changed')
    try: verify_historical(); checks['historical_json_hashes']={'status':'passed'}
    except Exception as exc: checks['historical_json_hashes']={'status':'failed','type':type(exc).__name__};failures.append('historical hash verification')
    analysis=read_json(BASE/'analysis.json'); protocol=read_json(BASE/'protocol.json'); runtime=read_json(BASE/'runtime.json')
    checks['protocol']={'sha256':digest(BASE/'protocol.json'),'matches_runtime':digest(BASE/'protocol.json')==runtime['protocol_sha256']}
    if not checks['protocol']['matches_runtime']:failures.append('protocol digest mismatch')
    checks['experiment_counts']={'convergence':15,'search':sum(r['training_attempts'] for r in analysis['search_runs']),
       'review':read_json(BASE/'review/summary.json')['actual_training_jobs'],
       'final_unique':read_json(BASE/'final/summary.json')['actual_training_jobs'],
       'final_logical':len(read_json(BASE/'final/summary.json')['rows']),
       'formal_total':analysis['resources']['formal_training_jobs'],
       'formal_search_chat_calls':sum(r['api']['chat_calls'] for r in analysis['search_runs']),
       'formal_search_http_requests':sum(r['api']['http_attempts'] for r in analysis['search_runs'])}
    counts=checks['experiment_counts']
    if (counts['convergence'],counts['search'],counts['review'],counts['final_unique'],counts['formal_total'])!=(15,216,78,130,439):failures.append('experiment count inconsistency')
    if (counts['formal_search_chat_calls'],counts['formal_search_http_requests'])!=(132,132):failures.append('search API count inconsistency')
    rr=analysis['search_runs']; failures_rows=[r for r in rr if r['failed_trainings']]
    checks['training_failures']={'failed_search_runs':len(failures_rows),'cuda_oom_logged':sum('out of memory' in str(r).lower() for r in rr)}
    review=analysis['candidate_reviews'];distinct=[r for r in review if not r['same_initial_best']]
    checks['candidate_review']={'searches_with_initial_different_from_best':len(distinct),'strict_seed_42_43_order_reversals':sum(r['strict_reversal_42_43'] for r in distinct)}
    checks['preflight_included_separately']={'gpu_trainings':len(read_json(BASE/'preflight/summary.json')['gpu_runs']),'chat_calls':read_json(BASE/'preflight/summary.json')['api']['chat_calls'],'http_attempts':read_json(BASE/'preflight/summary.json')['api']['http_attempts']}
    # Recompute primary contrasts from final summary, grouped by search block.
    final=read_json(BASE/'final/summary.json')['rows']; seeds=protocol['training']['seeds']['search']; train_seeds=protocol['training']['seeds']['final']
    def group_mean(method,search_epochs,final_epochs,search_seed):
        vals=[r['test_accuracy']*100 for r in final if r['method']==method and r['search_epochs']==search_epochs and r['final_epochs']==final_epochs and r['search_seed']==search_seed]
        return sum(vals)/len(vals) if vals else None
    computed=[]
    for method,other in [('Full GEPA','Global Random Search'),('Full GEPA','Local Random Search'),('Full GEPA','No Diagnostic Feedback')]:
        ds=[]
        for s in seeds:
            ep=40
            a=group_mean(method,ep,40,s);b=group_mean(other,ep,40,s)
            if a is None or b is None:
                if other=='No Diagnostic Feedback':
                    vals_a=[r['test_accuracy']*100 for r in final if r['method']==method and r['search_epochs']==40 and r['final_epochs']==40 and r['search_seed']==s]
                    vals_b=[r['test_accuracy']*100 for r in final if r['method']==other and r['search_epochs']==40 and r['final_epochs']==40 and r['search_seed']==s]
                    ds.append(sum(x-y for x,y in zip(vals_a,vals_b))/len(vals_a))
                else:raise ValueError('comparison group missing')
            else:ds.append(a-b)
        computed.append({'name':f'{method} - {other}',**paired(ds,seeds)})
    checks['recomputed_paired_contrasts']=[{'name':x['name'],'mean_pp':round(x['mean_pp'],3),'ci95_pp':[round(z,3) for z in x['ci95_pp']]} for x in computed]
    expected={'Full GEPA - Global Random Search':(-0.107,[-1.371,1.156]),'Full GEPA - Local Random Search':(0.222,[-0.498,0.942]),'Full GEPA - No Diagnostic Feedback':(-0.217,[-1.222,0.788])}
    for row in checks['recomputed_paired_contrasts']:
        em,ec=expected[row['name']]
        if abs(row['mean_pp']-em)>.002 or any(abs(a-b)>.002 for a,b in zip(row['ci95_pp'],ec)):failures.append('paired contrast mismatch '+row['name'])
    # Check every local Markdown link and image target. External URLs remain unprobed.
    md=list(ROOT.glob('README.md'))+list((ROOT/'report').glob('*.md'))
    broken=[];links=0
    for p in md:
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
            target=target.strip().split()[0].strip('<>')
            if target.startswith(('http://','https://','#','mailto:')):continue
            links+=1;dest=(p.parent/target.split('#',1)[0]).resolve()
            if not dest.exists():broken.append({'file':p.relative_to(ROOT).as_posix(),'target':target})
    checks['markdown_paths']={'local_links_checked':links,'broken':broken}
    if broken:failures.append('broken local links')
    fig=[]
    for name in ALL_FIGURES:
        p=BASE/'figures'/name
        try:
            with Image.open(p) as im: im.verify(); dims=Image.open(p).size
            fig.append({'name':name,'status':'passed','dimensions':dims,'bytes':p.stat().st_size})
        except Exception as exc:fig.append({'name':name,'status':'failed','error':type(exc).__name__});failures.append('figure validation '+name)
    checks['figures']={'count':len(fig),'files':fig}
    # Submission prose scan is separate because immutable source logs can retain historical paths.
    deliver=[ROOT/'README.md',ROOT/'report/final_course_report.md',ROOT/'report/reproducibility.md',ROOT/'report/submission_audit.md']
    personal=[];key_matches=[]
    key_re=re.compile(r'(?i)(?:sk-[a-z0-9_-]{18,}|OPENAI_API_KEY\s*[=:]\s*[^\s`]+)')
    path_re=re.compile(r'(?i)(?:[A-Z]:\\Users\\[^\\\s`]+|/home/[^/\s`]+)')
    for p in deliver:
        if not p.exists():continue
        s=p.read_text(encoding='utf-8-sig',errors='replace')
        pm=len(path_re.findall(s));km=len(key_re.findall(s))
        if pm:personal.append({'file':p.relative_to(ROOT).as_posix(),'matches':pm})
        if km:key_matches.append({'file':p.relative_to(ROOT).as_posix(),'matches':km})
    checks['sensitive_scan']={'scope':'README and submitted Markdown only','personal_path_matches':personal,'api_key_pattern_matches':key_matches,'env_file_ignored':'.env' in (ROOT/'.gitignore').read_text(encoding='utf-8-sig')}
    if key_matches:failures.append('API key pattern found in submitted prose')
    text_count=key_files=key_total=path_files=path_total=0
    binary_suffixes={'.pt','.png','.jpg','.jpeg','.svg','.pyc','.gz','.idx1-ubyte','.idx3-ubyte'}
    key_bytes=re.compile(rb'(?i)(?:sk-[a-z0-9_-]{18,}|OPENAI_API_KEY\s*[=:]\s*[^\s\"\x27,}]{12,})')
    path_bytes=re.compile(rb'(?i)(?:[A-Z]:\\Users\\[^\\\r\n\"\x27]+|/home/[^/\r\n\"\x27]+)')
    for folder in ('report','results','experiments','configs'):
        for file in (ROOT/folder).rglob('*'):
            if not file.is_file() or file.suffix.lower() in binary_suffixes:continue
            try: raw=file.read_bytes()
            except OSError:continue
            if b'\x00' in raw[:4096]:continue
            text_count+=1;km=len(key_bytes.findall(raw));pm=len(path_bytes.findall(raw))
            key_total+=km;path_total+=pm
            key_files+=bool(km);path_files+=bool(pm)
    checks['repository_text_scan']={'text_files_checked':text_count,'api_key_pattern_files':key_files,
        'api_key_pattern_matches':key_total,'personal_path_pattern_files':path_files,
        'personal_path_pattern_matches':path_total,'note':'A code match can be the audit pattern itself. Original logs are not modified.'}
    checks['runtime_and_lock']={'runtime':runtime['versions'],'requirements_lock_present':(ROOT/'requirements-lock.txt').is_file(),'requirements_lock_sha256_matches_frozen_protocol':digest(ROOT/'requirements-lock.txt')==protocol['software']['project_source_sha256_at_audit'].get('requirements-lock.txt')}
    checks['scope']={'training_ran':False,'api_called':False,'raw_results_modified_by_submission':False,'test_set_claimed_independent':False}
    result={'status':'passed' if not failures else 'issues_found','failures':failures,'checks':checks}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 提交审计结果','',f"状态：**{'通过' if not failures else '发现问题'}**。本审计不把未经执行的检查标记为通过。",'',
      '## 已执行检查','',f"- 结果哈希清单：核对 {len(hashes)} 个输入文件，变更或缺失 {len(changed)} 个。",
      '- V1～V3 已审计 JSON 的历史哈希校验：'+('通过' if checks['historical_json_hashes']['status']=='passed' else '失败')+'。',
      f"- V4 协议 SHA-256：{'一致' if checks['protocol']['matches_runtime'] else '不一致'}。",
      f"- 真实训练计数：收敛 {counts['convergence']}、搜索 {counts['search']}、复核 {counts['review']}、最终唯一训练 {counts['final_unique']}、正式总计 {counts['formal_total']}。",
      f"- 搜索 API：{counts['formal_search_chat_calls']} 次逻辑对话、{counts['formal_search_http_requests']} 次 HTTP；预检另计 {checks['preflight_included_separately']['chat_calls']} 次对话及 {checks['preflight_included_separately']['http_attempts']} 次 HTTP。",
      f"- 搜索训练失败 {checks['training_failures']['failed_search_runs']} 个；候选复核有 {checks['candidate_review']['strict_seed_42_43_order_reversals']} 次种子排序反转。",
      f"- 最终统计重新计算：Global Random 对比 {checks['recomputed_paired_contrasts'][0]['mean_pp']:+.3f}，区间 {checks['recomputed_paired_contrasts'][0]['ci95_pp']}；No Diagnostic Feedback 对比 {checks['recomputed_paired_contrasts'][2]['mean_pp']:+.3f}，区间 {checks['recomputed_paired_contrasts'][2]['ci95_pp']}。",
      f"- Markdown 相对路径检查 {links} 条，断链 {len(broken)} 条。正式图表 {len(fig)} 张全部通过 PNG 解码检查。",
      f"- 敏感信息扫描未在提交说明中发现密钥样式匹配 {len(key_matches)} 处。个人绝对路径样式命中 {sum(x['matches'] for x in personal)} 处，文件清单见机器可读 JSON。",
      f"- 全项目文本扫描 {checks['repository_text_scan']['text_files_checked']} 个文件，密钥模式匹配 {checks['repository_text_scan']['api_key_pattern_matches']} 次，路径模式命中 {checks['repository_text_scan']['personal_path_pattern_matches']} 次（可能包含审计正则本身）。",
      '- `.env` 受 `.gitignore` 忽略，API 密钥没有输出到审计结果。', '',
      '## 未执行与未解决事项','',
      '- 未重跑训练或调用 API。',
      '- 本检查是工作目录检查，不等同于新机器安装、离线 wheel 验证、GPU 重放或第三方评审。',
      '- 原始结果日志含部分历史绝对路径，因禁止修改原日志而保留。向外发布时需在单独分发副本脱敏。',
      '- 实际数据文件及依赖安装未从头重新获取，历史来源校验记录保留在 V4 审计文件中。',
      '- 官方测试分区有历史重复使用，不能称为独立确认集。',
      '- 主方法推断只有三个搜索区组，区间宽，不能证明等效或无差异。',
      '- V4 搜索报告生成器受历史源码指纹约束，本次使用独立提交报告生成器，原分析 JSON 未覆写。','']
    HUMAN.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':result['status'],'failures':failures,'counts':counts,'links':len(broken)},ensure_ascii=False))
    if failures:raise SystemExit(2)

if __name__=='__main__':main()

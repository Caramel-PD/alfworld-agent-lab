"""Build the final editable course report only from complete audited suites.

Run this authoring script with the Codex bundled Python (python-docx).
Scientific plots are produced separately with report/figures.py.
"""
from __future__ import annotations
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report.docx_utils import clean_document,paragraph,caption,picture,table,equation,final_sanitize
from tools.analyze_results import read_suite
from report.trace_review import validate_reviewed_cases

NAMES={'react':'逐步重规划','fixed_k3':'固定 k=3','fixed_k5':'固定 k=5','naive_event':'朴素事件','event':'增强事件',
       'without_target_discovery':'移除目标发现 T2','without_no_progress':'移除无进展 T4','without_plan_contract':'移除计划契约 T6'}
TASKS={'pick_and_place_simple':'普通放置','pick_two_obj_and_place':'双物品放置','pick_clean_then_place_in_recep':'清洁后放置',
       'pick_heat_then_place_in_recep':'加热后放置','pick_cool_then_place_in_recep':'冷却后放置','look_at_obj_in_light':'灯下观察'}
ORDER=['react','fixed_k3','fixed_k5','naive_event','event']
SUITES={'seen':('final_seen',60),'unseen':('final_unseen',30),'ablation':('final_ablation',30),'sensitivity':('sensitivity_dev',12)}

def pct(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.1f} 个百分点'
def interval(a,percent=True):
    return f'[{100*a[0]:.1f}%, {100*a[1]:.1f}%]' if percent else f'[{a[0]:.2f}, {a[1]:.2f}]'

def diff_interval(a,unit=True):
    return f'[{100*a[0]:.1f}, {100*a[1]:.1f}]'+(' 个百分点' if unit else '')


def load_bundle():
    protocol=json.loads(Path('configs/protocol_frozen_v5.json').read_text(encoding='utf-8'))
    result={'protocol':protocol}
    for label,(folder,n) in SUITES.items():
        root=Path('results')/folder
        spec,rows,metrics=read_suite(root)
        meta=json.loads((root/'suite_metadata.json').read_text(encoding='utf-8'))
        if meta['identity']['source_hashes']!=protocol['source_hashes']:raise ValueError('Formal suite source differs from frozen protocol')
        if any(len(r)!=n for r in rows.values()):raise ValueError('Wrong evaluation scope')
        data=json.loads((root/'analysis/extra_statistics.json').read_text(encoding='utf-8'))
        qualitative=json.loads((root/'analysis/qualitative_evidence.json').read_text(encoding='utf-8'))
        result[label]=dict(root=root,spec=spec,rows=rows,metrics=metrics,extra=data,qualitative=qualitative)
    result['repeat']=json.loads(Path('results/final_ablation/analysis/repeat_consistency.json').read_text(encoding='utf-8'))
    benchmark=json.loads(Path('results/rule_benchmark.json').read_text(encoding='utf-8'))
    if benchmark['source_hashes']!=protocol['source_hashes']:raise ValueError('Rule benchmark source mismatch')
    result['benchmark']=benchmark
    _,dev_rows,_=read_suite(Path('results/dev_comparison_v5'))
    result['development_rows']=dev_rows
    result['data_fingerprints']=json.loads(Path('docs/data_fingerprints.json').read_text(encoding='utf-8'))
    notes=json.loads(Path('docs/reviewed_case_notes.json').read_text(encoding='utf-8'))
    result['reviewed_cases']=validate_reviewed_cases(notes,{label:result[label]['rows'] for label in SUITES})
    return result

def summary_table(d,metrics,names=None):
    names=names or [n for n in ORDER if n in metrics]+[n for n in metrics if n not in ORDER]
    rows=[]
    for name in names:
        m=metrics[name];rows.append([NAMES.get(name,name),f"{m['successes']}/{m['episodes']}",pct(m['success_rate']),f"{m['llm_calls_avg']:.2f}",f"{m['steps_avg']:.2f}",f"{m['latency_avg_per_episode']:.2f}"])
    table(d,['策略','成功任务','成功率','模型调用','执行步数','推理秒数'],rows,[1.30,.77,.85,1.02,1.02,1.08])

def list_case(d,left,right,title):
    d.add_heading(title,2)
    paragraph(d,f"任务：{right['task_desc']}。类型：{TASKS[right['task_type']]}。逐步策略 {'成功' if left['success'] else '失败'}，{left['steps']} 步、{left['llm_calls']} 次请求；增强事件 {'成功' if right['success'] else '失败'}，{right['steps']} 步、{right['llm_calls']} 次请求。")
    paragraph(d,'案例按照两策略成功差异和调用差异排序选取，用来解释行为，不代表随机样本。完整轨迹保留在结果浏览器和原始 JSONL 中。')
    selected=right['records'][:5]
    table(d,['步','执行动作','是否请求模型','主原因'],[[x['step'],x['action'],'是' if x['llm_called'] else '否',x['trigger'] or '沿用计划'] for x in selected],[.35,3.0,1.0,1.69],alignments=['center','left','center','left'])
    identifier=right['game_file'].split('/valid_')[-1]
    paragraph(d,'任务标识：'+identifier.replace('/trial_','/\ntrial_'),'Small Text')

def build(output):
    bundle=load_bundle();seen=bundle['seen'];unseen=bundle['unseen'];ablation=bundle['ablation'];sensitivity=bundle['sensitivity']
    protocol=bundle['protocol'];metrics=seen['metrics'];full=metrics['event'];base=metrics['react']
    extra=seen['extra'];effect=extra['pairs_vs_reference']['event'];d=clean_document()
    figs=Path('report/figures/final')
    required=['method','seen_main','seen_tradeoff','seen_resources','seen_types','seen_triggers','case_timeline','generalization','ablation','sensitivity']
    for name in required:
        if not (figs/(name+'.png')).exists():raise FileNotFoundError('Missing final figure '+name)
    scope=json.loads((figs/'scope.json').read_text(encoding='utf-8'))
    if scope.get('development') or scope['seen_episodes']!=60:raise ValueError('Development figures must not enter final report')
    d.add_heading('基于 ALFWorld 的\n智能体事件触发式推理',0)
    paragraph(d,'机器学习课程实验报告','Subtitle')
    paragraph(d,'公开状态契约与计划感知调度    2026 年 11 月 18 日','Small Text')
    d.add_heading('摘要',1)
    saving=1-full['llm_calls_avg']/base['llm_calls_avg']
    best_cost=min(metrics,key=lambda name:metrics[name]['llm_calls_avg'])
    best_success=max(metrics,key=lambda name:metrics[name]['successes'])
    paragraph(d,f"本实验研究文字交互式智能体如何决定何时重新调用语言模型。在官方 ALFWorld 环境中，固定同一个 Qwen2.5-7B-Instruct 量化模型、公开观察记忆、动作守卫和短计划提示，仅改变推理调度方式。增强方法根据动作失败、目标发现、无进展、下一动作不合法和计划契约冲突刷新计划，预期内成功操作不机械地触发重新推理。在独立的 60 个 seen 任务上，增强事件成功 {full['successes']}/60，逐步重规划成功 {base['successes']}/60；模型平均调用分别为 {full['llm_calls_avg']:.2f} 和 {base['llm_calls_avg']:.2f} 次，调用节省为 {pct(saving)}。所有条件中，{NAMES[best_cost]}平均调用最低，为 {metrics[best_cost]['llm_calls_avg']:.2f} 次；{NAMES[best_success]}完成任务最多，为 {metrics[best_success]['successes']}/60，显示不同调度存在取舍。另完成 30 个 unseen 任务、30 个成对消融任务和开发集阈值敏感性分析。报告同时给出调用成本分解、置信区间、失败案例与复现审计，区分开发结果和最终评测，结论限于本次冻结的模型与任务范围。")
    paragraph(d,'关键词：ALFWorld；语言模型智能体；事件触发；计划契约；可复现实验','Small Text')

    d.add_heading('1 研究任务与比较对象',1)
    paragraph(d,'智能体接收自然语言目标和房间描述，通过 go to、take、move、heat、cool、clean、use 等文字命令完成家庭任务。环境返回观察和合法动作列表，并独立给出任务成功判定。项目的重点是推理调用的时机，不涉及从零训练语言模型或模型微调。')
    paragraph(d,'ALFWorld 提供文本与具身环境对齐的任务平台 [1]。ReAct 将推理与动作交替组织 [2]；ADaPT 按需要进行分解和规划 [3]，启发了本项目对反馈驱动重规划的关注。本实验实现的是课程框架下的可控比较，不声称复现这些论文的原始分数或全部算法。')
    table(d,['对照条件','刷新计划的规则','比较目的'],[
        ['逐步重规划','每个环境动作前刷新，仅执行新计划首步','高频反馈基线'],
        ['固定 k=3 / k=5','达到间隔或计划用尽时刷新','固定低频基线'],
        ['朴素事件','失败、目标发现、成功子目标、无进展、动作不合法','普通规则组合对照'],
        ['增强事件','计划感知事件与契约检查，成功但预期内的操作继续执行','本文方法']], [1.25,3.0,1.79],alignments=['left','left','left'])
    paragraph(d,'为隔离调度差异，所有条件使用同一短计划接口；逐步条件也生成短计划，但每次只消费首步。因此本文将其称为“ReAct 式逐步重规划”，不是原论文单步提示的逐字复现。调用数、输出 token 和耗时必须联合理解。')

    d.add_heading('2 方法与实现',1)
    picture(d,figs/'method.png','图1 公开观察、低开销调度、模型规划与共享执行器的信息流')
    d.add_heading('2.1 公开记忆与共享动作守卫',2)
    paragraph(d,'本文把能从任务文字和公开反馈检查的约束称为目标契约。例如“把加热杯子放进柜子”要求先确认加热成功再放置，且目的地类型必须是柜子。契约可发现某些计划错误，不会告诉模型尚未找到的杯子在哪里。')
    paragraph(d,'记忆只根据任务文本、已看到的观察和合法动作维护当前位置、持有物、已搜索位置、关闭容器、目标物品位置、灯具位置以及处理和放置状态。公开目标解析覆盖官方六类任务的十二种标准句式，包括“cool some tomato and put it in garbagecan”这样的代词表达。加热与冷却状态互斥，清洁状态独立保存。')
    paragraph(d,'执行器保留物品编号和目的地语义。旧式 put 可归一化为 move；需要把目的地或物品改掉才合法的动作会被拒绝，不能用字符串相似度把“送到边桌”修成“放回餐桌”。共享目标契约也拒绝无关处理、未完成所需处理就放置、错误目的地类型和撤销已正确放置物品的动作。拒绝后的观察回退计入步数，原始请求、拒绝原因和执行值均保存。')
    paragraph(d,'探索候选统一排除有未搜索地点时的已知空位置；已知目标所在位置和持物后的有效运输路线仍保留。光照任务拿到目标但尚未找到灯时，继续探索缺失前提。这些约束不提供隐藏物品的位置，也不替模型选择未知地点。所有调度器使用完全相同的执行器和候选过滤。')
    d.add_heading('2.2 统一短计划接口',2)
    paragraph(d,'每次调用输出简短理由、当前action字段和最多六项的原始plan数组。JSON Schema将action限制在当前候选列表中，后续计划动作可依赖前序动作建立条件。当action与plan首项不一致时，共同适配器把action补到队头，执行缓冲最多七项；不会悄悄把原计划首项改成另一个动作。每次刷新都替换完整旧计划，首动作校验、失败请求和回退成本均不隐去。')
    paragraph(d,'共享提示包含五个手工操作示例，覆盖双物品、加热、光照、普通放置和冷却。示例是一般操作知识，不是评测场景答案。提示要求计划停在未知发现边界，避免想象尚未看见的物品编号；因此搜索阶段常常只能生成一步计划，这同时限制了该阶段可复用的计划长度。')
    paragraph(d,'示意输出如下，物品和位置必须来自公开观察；此段是格式示例，不是某个评测任务的答案。')
    paragraph(d,'{"thought":"先冷却，再送到目标位置。",\n "action":"go to fridge 1",\n "plan":["go to fridge 1", "cool potato 1 with fridge 1",\n         "go to diningtable 1", "move potato 1 to diningtable 1"]}','Code')
    d.add_heading('2.3 计划感知的事件判定',2)
    table(d,['事件','低开销判定','增强策略的处理'],[
        ['T1 失败','失败文本或上次守卫拒绝','重新推理'],
        ['T2 目标发现','首次出现目标且下一计划动作未利用发现','重新推理，抑制预期发现'],
        ['T3 子目标成功','take/open/process 等动作成功','朴素对照触发；增强不机械触发'],
        ['T4 无进展','达到阈值或动作与观察形成重复二周期','重新推理'],
        ['T5 物理不可执行','下一计划动作不在合法列表中','重新推理'],
        ['T6 契约冲突','动作物理合法，但违反公开目标或探索约束','执行前重新推理'],
        ['计划用尽','没有剩余动作','补充计划']], [1.2,2.55,2.29],alignments=['left','left','left'])
    equation(d,'trigger',1)
    paragraph(d,'式（1）中，u 表示是否调用模型，E 是当前满足的触发事件集合，P 是剩余计划。初始计划为空时也调用模型。若多个事件同时满足，日志同时记录全部事件，并按代码中的固定优先级选出一条主原因。规则只有字符串匹配、集合判断和计数，没有额外的模型裁判。')
    paragraph(d,'T6提前处理“环境允许、但与当前目标或探索约束冲突”的缓存动作。目标契约冲突也会被共享执行守卫拦下，T6可提前刷新以避免回退；过时的探索动作则可能仍在环境合法列表中，固定策略会继续执行到下一个刷新点。这里复用所有策略共有的候选生成器判定计划是否过时，贡献需通过去掉T6、保持其他组件不变的实验检验。')
    paragraph(d,'触发标签用于调度和日志，没有为增强策略另加一套诊断提示。每次模型仍看到相同模板组织的任务、公开记忆、执行历史、最新观察和实际校验反馈。这个控制有利于隔离调用时机，也意味着检测到循环后再次请求模型，本身不保证产生不同的恢复计划。')
    bench=bundle['benchmark'];bs=bench['summary']
    paragraph(d,f"为检查规则开销，精确重放12个开发任务的 {bench['public_states']} 个公开状态，并逐步核对观察和调度决定。每个状态进行 {bench['batches']} 组、每组 {bench['iterations']} 次CPU批量计时。事件调度的状态中位耗时为 {bs['scheduler_us']['median_us']:.2f} 微秒，状态中位耗时的95分位为 {bs['scheduler_us']['p95_context_median_us']:.2f} 微秒；共享候选过滤的对应中位耗时为 {bs['candidate_filter_us']['median_us']:.2f} 微秒。该微基准不调用模型，不包含环境步进、完整智能体运行开销或GPU推理；95分位是描述量而非置信区间。")

    d.add_heading('3 实验协议与评价指标',1)
    table(d,['项目','冻结设置'],[
        ['模型','Qwen2.5-7B-Instruct，7.6B，Q4_K_M'],['推理服务','Ollama 0.5.13，兼容 OpenAI 接口'],
        ['硬件','Intel Core i9-13900H；RTX 4060 Laptop GPU 8GB；内存约16GB'],
        ['软件','Python 3.11.18；ALFWorld 0.4.2；TextWorld 1.7.0'],
        ['解码','temperature=0，模型seed=42，最大生成256 token'],['预算','每任务最多50个环境动作'],
        ['任务抽样','固定manifest；抽样seed=20261118；环境seed=42'],['调度参数','k=3/5；默认无进展阈值6步'],
        ['执行方式','同一GPU串行任务；预热单独记录；保留重试请求计数']], [1.2,4.84],alignments=['left','left'])
    paragraph(d,'模型清单摘要为 '+protocol['model']['digest'][:16]+'；完整 digest、容器镜像和任务/提示哈希在 protocol_frozen_v5.json 中。构建使用固定镜像 digest 和已与实际容器逐项核对的 Python 依赖锁。')
    table(d,['用途','任务数','任务类型覆盖','独立性'],[
        ['开发集',12,'每类2个','用于诊断与方法确定'],['最终 seen',60,'每类10个','与开发集及先前调试任务无重叠'],
        ['最终 unseen',30,'每类5个','官方未见场景划分'],['消融子集',30,'每类5个','预先从60个seen中固定，不按结果挑选'],
        ['阈值敏感性',12,'开发任务重复比较','不当作独立泛化证据']], [1.05,.65,1.5,2.84],alignments=['left','center','left','left'])
    paragraph(d,'官方环境的任务筛选固定在智能体运行之前，采用其可解且受支持的六类任务。seen 五条件共300局、unseen 三条件90局、消融四条件120局、开发阈值三条件36局，共546局正式及补充运行。不同条件不合并成一个“总成功率”。')
    paragraph(d,'每类任务数相同，因此总体成功率也是六类等权的样本平均。它描述本次均衡抽样的任务范围，与按官方全划分自然任务占比统计的成功率不同，不能直接拿来对比论文中的分数。')
    equation(d,'metrics',2)
    paragraph(d,'式（2）中 s 为环境成功标志，c 为实际模型请求次数，N 为任务数。执行步数与推理耗时同样按任务求均值。请求次数包括初始规划和实际重试；耗时为模型请求入口至输出返回的累计时间，不含环境操作。冷启动与预热单列，成功响应的 token 使用服务端 usage，不推断不可见的失败响应 token。')
    paragraph(d,'成功率给出95% Wilson区间。策略差异采用同一任务索引的5000次配对 bootstrap，固定统计seed=20261118；另用房间聚类重采样检查场景相关性的影响。McNemar精确检验仅为探索性辅助，未校正多个检验，不凭单个p值作强结论。共同成功任务子集是结果条件化诊断，不能取代全任务指标。')
    paragraph(d,'seen条件按预先固定的逐步、固定3、固定5、朴素事件、增强事件顺序串行运行，没有随机交错。单独预热可排除显著冷启动，但无法消除所有缓存与后台负载差异，因此将耗时视为本机设置下的辅助指标，与调用和token同时报告。')

    d.add_heading('4 独立 seen 主实验',1)
    caption(d,'表1 同一60个seen任务上的结果，调用、步数和耗时均为每任务均值')
    summary_table(d,metrics)
    picture(d,figs/'seen_main.png','图2 独立seen任务的成功率与模型调用；误差线为95% Wilson区间')
    paragraph(d,f"增强事件成功率为 {pct(full['success_rate'])}，逐步重规划为 {pct(base['success_rate'])}，差异 {pp(full['success_rate']-base['success_rate'])}；调用节省比例为 {pct(saving)}。这一调用差异的配对95%区间为 {interval(effect['all_tasks']['call_saving_ci95'])}，成功率差的配对区间为 {diff_interval(effect['all_tasks']['success_delta_ci95'])}。区间包含零时不能认定存在稳定优势，也不能据此证明成功率等效或非劣。")
    comparison=[]
    for name in ['react','fixed_k3','fixed_k5','naive_event']:
        e=extra['event_vs_each'][name]['all_tasks']
        comparison.append([NAMES[name],f"{100*e['success_delta']:+.1f}",diff_interval(e['success_delta_ci95'],unit=False),pct(e['call_saving_fraction']),interval(e['call_saving_ci95'])])
    table(d,['相对基线','成功率差\n百分点','95%区间\n百分点','调用节省','节省95%区间'],comparison,[1.1,1.15,1.25,1.05,1.49])
    paragraph(d,'正的调用节省表示增强方法请求更少，正的成功率差表示增强方法成功率更高。表中差异基于同一组任务，不是拿论文中不同模型的分数作跨设置比较。')
    picture(d,figs/'seen_tradeoff.png','图3 seen成功率与调用成本的取舍；误差线为成功率的95% Wilson区间，点估计排序不代表稳定最优')
    paragraph(d,f"固定k=5平均请求 {metrics['fixed_k5']['llm_calls_avg']:.2f} 次、完成 {metrics['fixed_k5']['successes']}/60；朴素事件为 {metrics['naive_event']['llm_calls_avg']:.2f} 次、完成 {metrics['naive_event']['successes']}/60。增强事件处于两者之间的成本与成功率取舍，未在所有指标上领先。相对固定间隔所增加的成功任务需要付出更多请求，不能只挑与逐步策略的比较。")
    paragraph(d,f"与逐步策略配对时，本样本中逐步单独成功 {effect['all_tasks']['reference_only_success']} 个、增强单独成功 {effect['all_tasks']['new_only_success']} 个。某方向不一致样本为零时，普通bootstrap不会产生未观测到的该方向配对；区间边界为零不能据此当作成功率非劣的证明。")
    picture(d,figs/'seen_resources.png','图4 模型请求耗时与输入token；延迟仍可能受缓存和系统负载影响')
    d.add_heading('4.1 调用成本的变化',2)
    equation(d,'decomposition',3)
    dec=effect['cost_decomposition'];common=effect['common_success']['decomposition']
    paragraph(d,f"式（3）中 C 是总请求数，S 是总环境步数，下标E和R分别代表增强事件与逐步重规划。实际总请求比为 {dec['call_ratio']:.3f}，可分解为总步数比 {dec['step_ratio']:.3f} 与请求密度比 {dec['request_density_ratio']:.3f} 的乘积。增强方法每个环境动作实际请求 {dec['new_requests_per_step']:.3f} 次，逐步方法为 {dec['reference_requests_per_step']:.3f} 次。成本差异同时包含更少重复动作和更低推理频率，不能全部归因于频率。")
    if common['n']:
        paragraph(d,f"双方都成功的 {common['n']} 个任务中，逐步和增强方法平均请求分别为 {common['reference_calls_per_task']:.2f} 和 {common['new_calls_per_task']:.2f} 次，调用节省 {pct(1-common['call_ratio'])}。该子集控制了失败耗尽50步预算的一部分影响，但按结果筛选本身有选择效应，只作机制诊断。")
    clustered=effect['scene_cluster_sensitivity']
    paragraph(d,f"按公开房间编号聚类，样本涉及 {clustered['room_count']} 个房间组。房间重采样下，调用节省95%区间为 {interval(clustered['call_saving_ci95'])}，成功率差区间为 {diff_interval(clustered['success_delta_ci95'])}。这是相关性敏感性分析，不是额外独立任务的证据。")
    d.add_heading('4.2 六类任务分项',2)
    picture(d,figs/'seen_types.png','图5 分任务类型的成功数，每种条件每类10个任务；小样本分项只作描述')
    paragraph(d,'相同成功率下仍应比较执行步数、模型调用和失败模式。任务搜索所需信息不在当前观察中时，即使触发规则正确，模型仍可能消耗较多探索步骤；少调用并不自动意味着更高成功率。')

    d.add_heading('5 未见场景与规则消融',1)
    d.add_heading('5.1 unseen 泛化',2)
    summary_table(d,unseen['metrics'],['react','fixed_k3','event'])
    picture(d,figs/'generalization.png','图6 seen与unseen成功率，两个划分任务不同，不能把跨划分差直接当成配对差')
    ue=unseen['extra']['pairs_vs_reference']['event']['all_tasks']
    paragraph(d,f"在30个unseen任务中，增强事件完成 {unseen['metrics']['event']['successes']}/30；相对同组逐步策略的调用节省为 {pct(ue['call_saving_fraction'])}，配对区间 {interval(ue['call_saving_ci95'])}。成功率差为 {pp(ue['success_delta'])}，区间 {diff_interval(ue['success_delta_ci95'])}。这些结果约束结论的适用范围，不意味着能推广到真实机器人或任意自然语言任务。")
    um=unseen['metrics']
    paragraph(d,f"同组固定k=3完成 {um['fixed_k3']['successes']}/30，平均调用 {um['fixed_k3']['llm_calls_avg']:.2f} 次；增强事件为 {um['event']['llm_calls_avg']:.2f} 次。增强的成功数点估计更高，固定间隔仍更省请求，因此未见场景也不支持增强策略在所有指标上占优。")
    d.add_heading('5.2 逐项移除事件',2)
    summary_table(d,ablation['metrics'])
    picture(d,figs/'ablation.png','图7 在同一30个预先固定任务上的消融，执行器、模型和提示保持不变')
    for name in ['without_target_discovery','without_no_progress','without_plan_contract']:
        e=ablation['extra']['pairs_vs_reference'][name]['all_tasks']
        paragraph(d,f"{NAMES[name]}：相对完整增强事件，成功率差 {pp(e['success_delta'])}，95%区间 {diff_interval(e['success_delta_ci95'])}；调用节省 {pct(e['call_saving_fraction'])}，区间 {interval(e['call_saving_ci95'])}。")
    ar=ablation['rows'];overlap=[]
    for event in ['T2_target_discovered','T4_no_progress','T6_plan_contract']:
        relevant=[rec for row in ar['event'] for rec in row['records'] if event in rec.get('events',[])]
        overlap.append(f"{event.split('_')[0]}满足{len(relevant)}次，其中{sum(len(rec['events'])>1 for rec in relevant)}次与其他刷新原因重叠")
    paragraph(d,'原始轨迹能解释消融差异为何很小：完整方法中，'+'；'.join(overlap)+'。移除一个事件时，计划用尽或其他事件仍可能在同一步调用模型，触发频次不能直接当作该规则的独立贡献。')
    same_outcomes=all([r['success'] for r in group]==[r['success'] for r in ar['event']] for group in ar.values())
    if same_outcomes:
        paragraph(d,'四个条件逐任务成功标志完全一致，既没有移除后丢失的成功，也没有新增成功。成功率差的bootstrap区间退化为[0,0]，只是当前配对样本没有不一致结果，不能证明总体等效或规则没有价值。')
    changed=[]
    for name in ['without_target_discovery','without_no_progress','without_plan_contract']:
        n=sum(a['llm_calls']!=b['llm_calls'] or [r['action'] for r in a['records']]!=[r['action'] for r in b['records']] for a,b in zip(ar['event'],ar[name]))
        changed.append(f'{NAMES[name]}为{n}/30局')
    paragraph(d,'执行动作序列或请求数发生变化的任务数为：'+'；'.join(changed)+'。这些证据支持将方法视为有冗余保护的规则组合，尚不足以把每个组件写成已证实的关键创新。')
    d.add_heading('5.3 阈值和重复运行',2)
    picture(d,figs/'sensitivity.png','图8 无进展阈值3/6/9的开发集敏感性，默认6在最终评测前已冻结')
    srows=[]
    for key,m in sorted(sensitivity['metrics'].items(),key=lambda kv:int(kv[0].rsplit('_',1)[1])):
        srows.append([key.rsplit('_',1)[1],f"{m['successes']}/{m['episodes']}",f"{m['llm_calls_avg']:.2f}",f"{m['steps_avg']:.2f}"])
    table(d,['阈值','成功任务','平均请求','平均步数'],srows,[1.0,1.4,1.8,1.84])
    t4_counts={name:sum('T4_no_progress' in rec.get('events',[]) for row in group for rec in row['records']) for name,group in sensitivity['rows'].items()}
    if not any(t4_counts.values()):
        paragraph(d,'三个阈值条件的全部日志中，T4满足次数均为零；本组任务没有激活被改变的无进展判定，因此成功率和请求数一致不能证明参数在困难循环场景中稳健。这是敏感性实验覆盖不足的明确限制，不能将平坦曲线写成广泛鲁棒性的证据。')
    repeat=bundle['repeat']
    paragraph(d,f"主实验与消融完整方法在重叠的 {repeat['n']} 个任务上重复运行。成功判定一致率为 {pct(repeat['agreement']['same_success'])}，动作轨迹完全一致率为 {pct(repeat['agreement']['same_action_trace'])}，模型原文完全一致率为 {pct(repeat['agreement']['same_model_outputs'])}。此检查不等价于多个独立模型种子的统计重复，也不把相同任务重复计入独立样本量。")

    d.add_heading('6 触发频次与行为案例',1)
    picture(d,figs/'seen_triggers.png','图9 增强事件在seen主实验中的重规划主原因；同一步其他满足事件另存于日志')
    ranked=extra['matched_cases_ranked'];chosen=ranked[0]['index']
    left=seen['rows']['react'][chosen];right=seen['rows']['event'][chosen]
    list_case(d,left,right,'6.1 成对任务轨迹')
    picture(d,figs/'case_timeline.png','图10 同一解释性案例中模型调用与沿用计划的时间线')
    cases=[r for r in seen['rows']['event'] if not r['success']]
    case_source='seen'
    if not cases:cases=[r for r in unseen['rows']['event'] if not r['success']];case_source='unseen'
    d.add_heading('6.2 失败与预算边界',2)
    if cases:
        failure=max(cases,key=lambda r:(r['steps'],r['llm_calls']))
        paragraph(d,f"从{case_source}增强事件失败任务中按步数和调用数选取一例：{failure['task_desc']}。该任务使用 {failure['steps']} 步、{failure['llm_calls']} 次请求仍未完成。末尾执行动作如下；仅凭重复动作或拒绝计数不能确定全部根因，还需对照原始模型输出和观察。")
        table(d,['步','执行动作','反馈摘要'],[[x['step'],x['action'],x['observation'][:100]] for x in failure['records'][-4:]],[.35,2.7,2.99],alignments=['center','left','left'])
    else:
        boundary=max(seen['rows']['event']+unseen['rows']['event'],key=lambda r:r['steps'])
        paragraph(d,f"本次seen和unseen增强事件任务中未观测到失败，不能据此声称无失败风险。最接近预算边界的任务使用 {boundary['steps']} 步、{boundary['llm_calls']} 次请求：{boundary['task_desc']}。更多未知位置或更自由的表达可能使探索和文本解析失效。")
    t6_case=None
    for row in seen['rows']['event']:
        for i,rec in enumerate(row['records']):
            if 'T6_plan_contract' in rec.get('events',[]) and i>0:
                previous=row['records'][i-1]
                if previous['plan_remaining']:
                    t6_case=(row,rec,previous['plan_remaining'][0]);break
        if t6_case:break
    if t6_case:
        row,rec,old=t6_case
        paragraph(d,f"一条实际T6记录中，旧计划下一步为“{old}”，调度器在执行前刷新，实际执行“{rec['action']}”。任务为“{row['task_desc']}”，发生在第{rec['step']}步。该局部记录说明触发时机，整体价值仍以消融结果为准。")
    paragraph(d,'开发过程也保留了任务代词解析、冷热状态和设备混淆等失败记录。这些修复发生在冻结前；早期轮次因主动中止而样本不同，不能把它们画成可比的性能提升曲线。')
    for note in bundle['reviewed_cases']:
        label=paragraph(d,note['title']);label.paragraph_format.keep_with_next=True
        for run in label.runs:run.bold=True
        for text in note['paragraphs']:paragraph(d,text)
    d.add_heading('6.3 过度触发的局部证据',2)
    matches=seen['qualitative']['matched_t3_next_action_unchanged']
    if matches:
        example=matches[0]
        paragraph(d,f"按冻结清单顺序选取第一条符合条件的局部例子：任务“{example['task']}”，第 {example['step']} 步。两策略此前动作与反馈一致，上一动作是“{example['preceding_action']}”。朴素策略因T3子目标完成重新请求模型，执行“{example['executed_action']}”；该动作正是其旧计划的下一步。增强策略在相同历史下沿用计划，也执行相同动作。")
        paragraph(d,'这个例子说明预期内成功不一定需要立刻重新决定下一动作，是过度触发的一条候选证据。新计划仍可能改善更远的步骤，不能据下一动作未变化就证明整次调用无用。此为评测后的描述性轨迹检查，案例按明确规则挑选，用完整任务结果和消融检验整体效果。')
    else:
        paragraph(d,'本次seen轨迹中，没有找到满足“相同行动与反馈前缀、朴素T3刷新未改变旧计划下一动作、增强策略该步沿用计划”全部条件的局部例子。不能仅凭调用频次就确定哪些刷新是多余的，过度触发问题仍需结合计划和对照数据审阅。')
    d.add_heading('6.4 搜索阶段的机制边界',2)
    expensive=max(bundle['development_rows']['event'],key=lambda r:r['llm_calls'])
    exhausted=expensive.get('trigger_counts',{}).get('plan_exhausted',0)
    paragraph(d,f"冻结版本的一个开发案例是“{expensive['task_desc']}”：虽最终成功，仍使用 {expensive['steps']} 步和 {expensive['llm_calls']} 次模型请求，其中 {exhausted} 次以计划用尽为主原因。公开轨迹显示搜索期间模型多次只生成一步计划，发现目标后才复用运输计划。因此没有状态意外也可能频繁调用，事件调度并不能消除所有搜索成本。此例是开发机制诊断，不计入最终60个任务的主表。")
    paragraph(d,'后续可单独研究受预算限制的探索子程序或可验证宏动作，但应重新定义公平基线，在新的开发任务上设计，再用新的评测集检验。本次冻结实验不根据最终结果追加这类改动。')

    d.add_heading('7 复现与审计',1)
    paragraph(d,'每局JSONL记录环境任务标识、成功标志、步数、请求、耗时和每步轨迹；每步包含模型原文、原始请求、执行动作、校验原因、触发集合、计划版本和token。触发发生在该步执行之前，依据此前反馈；该步的observation是执行之后的反馈。每局结束强制落盘，恢复时验证源码、配置和任务顺序。已完成任务的恢复实测未重复调用模型。')
    formats=seen['qualitative']['planning_format']
    paragraph(d,f"另对seen各条件合计 {sum(x['logical_outputs'] for x in formats.values())} 个逻辑模型输出做格式核验：无法解析成JSON对象的数量为 {sum(x['non_json_objects'] for x in formats.values())}，action与原始plan首项不一致的数量为 {sum(x['action_plan_head_mismatches'] for x in formats.values())}，观察到的原始plan最大长度为 {max(x['max_raw_plan_length'] for x in formats.values())}，刷新后含已执行首步的最大缓冲长度为 {max(x['max_refreshed_buffer_length'] for x in formats.values())}。格式合法不代表后续计划可执行；逻辑输出数也不等同于含重试的实际请求数。")
    paragraph(d,'每个条件保存run_metadata.json和source_snapshot.zip。分析器核对归档源码和manifest字节哈希、完整任务覆盖、模型/策略/参数、预算与套件完成标记。技术错误、缺任务、缩小任务集、源代码混用或改标签不能通过正式审计。分层抽样读取文件名类别只用于离线抽样与指标，策略本身不读取专家计划、PDDL facts或隐藏目标字段。')
    fingerprints=bundle['data_fingerprints']
    paragraph(d,f"交付准备阶段另行记录{fingerprints['unique_tasks']}个不同任务的{len(fingerprints['files'])}个数据/逻辑文件及{len(fingerprints['download_archives'])}份官方下载压缩包的本地SHA256，保存在docs/data_fingerprints.json。历史调试轨迹与最终seen清单逐ID比较，未发现重叠。指纹用于检查重下载后的字节一致性，是补充的本地校验记录，不冒充实验前的注册或发布者提供的校验值。")
    table(d,['复现动作','入口'],[
        ['查看冻结协议','configs/protocol_frozen_v5.json'],['运行主实验','python tools/run_suite.py --suite configs/suites/seen.json'],
        ['检查数据并统计','python tools/analyze_results.py --suite-dir results/final_seen'],
        ['查看完整行为','离线结果浏览器或各条件trace_*.jsonl'],['运行回归测试','python -m pytest tests/ -q'],
        ['环境和演示','工作区根目录一键启动实验.cmd']], [1.3,4.74],alignments=['left','left'])
    paragraph(d,'具体安装、恢复、数据下载、现场演示和文件清单见单独的验收说明。正式结果目录应只读保留；新增运行使用独立目录，不能覆盖已交付的数据。')

    d.add_heading('8 局限与结论',1)
    paragraph(d,'本实验覆盖官方六类标准文本任务和固定量化7B模型。公开目标解析与契约并不是开放自然语言理解器；首动作约束和共享记忆增强了所有基线，不能把这些共同工程改进归为事件调度贡献。使用统一短计划接口有利于隔离调度，但也限制了与原论文单步ReAct提示的直接可比性。')
    paragraph(d,'任务级置信区间不包含模型权重、提示选择与所有硬件变化的总体不确定性。房间聚类和重复一致性仅作敏感性检查。推理耗时会受到缓存、GPU状态和后台负载影响；调用数、token和环境步数提供不同角度的证据。消融样本只有30个，阈值敏感性只有12个开发任务，不能过度解释小幅差异。')
    paragraph(d,f"在冻结seen任务上，增强事件取得 {full['successes']}/60 成功，平均调用 {full['llm_calls_avg']:.2f} 次；相对逐步策略的调用节省为 {pct(saving)}，成功率差为 {pp(full['success_rate']-base['success_rate'])}。固定k=5请求更少，朴素事件成功数更多；unseen增强事件完成 {um['event']['successes']}/30，但同组固定k=3仍更省请求。消融未改变逐任务成功标志，开发阈值比较未激活T4，因此不声称各规则的必要性或广泛参数稳健性。本项目的课程贡献是把公开任务契约与计划有效性检查接入低开销调度，并提供可审计、可复现的真实实验；不宣称事件触发规划的文献首创或普遍最优。")
    d.add_heading('参考文献',1)
    references=[
        '[1] Shridhar M, et al. ALFWorld: Aligning Text and Embodied Environments for Interactive Learning. ICLR, 2021. https://arxiv.org/abs/2010.03768',
        '[2] Yao S, et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR, 2023. https://arxiv.org/abs/2210.03629',
        '[3] Prasad A, et al. ADaPT: As-Needed Decomposition and Planning with Language Models. Findings of NAACL, 2024. https://aclanthology.org/2024.findings-naacl.264/',
        '[4] ALFWorld official repository. https://github.com/alfworld/alfworld',
        '[5] Ollama. Structured outputs. 2024-12-06. https://ollama.com/blog/structured-outputs']
    for ref in references:paragraph(d,ref,'Small Text')
    final_sanitize(d);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);d.save(output)
    manifest=dict(report=str(output),frozen_protocol_sha256=hashlib.sha256(Path('configs/protocol_frozen_v5.json').read_bytes()).hexdigest(),
        reviewed_cases_sha256=hashlib.sha256(Path('docs/reviewed_case_notes.json').read_bytes()).hexdigest(),
        data_fingerprints_sha256=hashlib.sha256(Path('docs/data_fingerprints.json').read_bytes()).hexdigest(),
        figure_sha256={name:hashlib.sha256((figs/(name+'.png')).read_bytes()).hexdigest() for name in required},
        scope={k:{'episodes_per_condition':n,'suite':folder} for k,(folder,n) in SUITES.items()},
        input_statistics_sha256={label:hashlib.sha256((data['root']/'analysis/extra_statistics.json').read_bytes()).hexdigest() for label,data in bundle.items() if label in SUITES})
    (output.parent/'report_build_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Built audited final report:',output)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='delivery/实验报告.docx');args=parser.parse_args();build(args.output)

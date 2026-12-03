"""Build a data-bound Chinese course report after auditing the complete formal runs."""
from collections import Counter
import json
from pathlib import Path
from report.docx_utils import clean_document, paragraph, table, picture, final_sanitize
from revision.analyze import analyze, NAMES, TASKS, ROOT, read_games, summary

def load(name):
    return json.loads((ROOT/name).read_text(encoding="utf8"))

def pct(x):
    return "样本不足" if x is None else f"{100*x:.1f}%"

def fmt(x):
    return "样本不足" if x is None else f"{x:.2f}"

def diff(stat):
    return f"{stat['delta']:+.2f} [{stat['ci'][0]:+.2f}, {stat['ci'][1]:+.2f}]"

def table_main(doc,rows):
    table(doc,["策略","成功","成功率区间","调用/局","步/局","推理秒/局"],
          [[NAMES[p],f"{v['wins']}/{v['n']}",f"{100*v['ci'][0]:.0f}–{100*v['ci'][1]:.0f}%",
            fmt(v["mean"]["calls"]),fmt(v["mean"]["steps"]),fmt(v["mean"]["inference"])] for p,v in rows.items()],
          [1.54,.65,1.02,.88,.76,1.05])

def leaf_table(model):
    """Combine repeated numeric splits into exact intervals for this integer-valued tree."""
    import math
    names=("plan_left","deviation","since_call")
    rows=[]
    def walk(node, bounds):
        if "risk" in node:
            cells=[]
            for feature in names:
                low,high=bounds.get(feature,(0,None))
                if high is None:
                    cells.append("任意" if low==0 else f"≥ {low}")
                else:
                    cells.append(str(low) if low==high else f"{low}–{high}")
            rows.append([*cells,node["rows"],pct(node["risk"])])
            return
        feature=node["feature"]
        if feature not in names:
            raise ValueError("A new tree feature needs a table heading: "+feature)
        threshold=math.floor(node["threshold"])
        low,high=bounds.get(feature,(0,None))
        walk(node["left"],{**bounds, feature:(low,min(high,threshold) if high is not None else threshold)})
        walk(node["right"],{**bounds, feature:(max(low,threshold+1),high)})
    walk(model["tree"],{})
    return rows


def tree_section(doc):
    """This complete page depends only on measured training data and can be rendered independently."""
    doc.add_heading("八　决策树的六条判断路径",level=1)
    add=lambda t:paragraph(doc,t)
    hdr=lambda t:doc.add_heading(t,level=2)
    model=load("trigger.json")
    leaves=leaf_table(model)
    add("一条路径表示一组同时成立的条件。把行动前的普通计划长度、偏差信号和距上次调用的步数代入下表，就能找出该状态的风险估计。树使用探索概率倒数加权，风险是该叶的加权近期故障比例。")
    table(doc,["普通计划余步","偏差信号","距上次调用步数","拟合样本","叶内风险"],leaves,[1.23,1.06,1.56,1.04,1.12])
    add("普通计划和搜索地点清单分别计数。树的第一条路径包含普通计划已空、仍可按清单移动的状态。偏差信号为 0 表示没有检测到偏差，1 表示局部开门，2 表示有可选触发信号。必须马上重规划的状态进入硬触发流程。")
    add("包含 748 个拟合样本的叶子估计风险为零。另一条路径只有 10 个拟合样本，估计风险为 74.1%。两者的样本支持相差很大，阅读预测概率时应同时看拟合数量。")
    hdr("用留出任务读一次树")
    add("留出轨迹里有一局要求把洗净的餐刀放进抽屉。第 24 步洗刀前，用当时的特征离线评分得到 50% 风险。洗刀和走到抽屉前都顺利，环境随后说抽屉已开，缓存却还要求开抽屉，第 26 步只好重新规划。")
    add("标签记录的是这两步结束前后暴露的缓存问题，出错的具体动作是开抽屉。菜单 18 的 CPU 演示可以重训得到同一棵树，并展示这段真实反馈。")


def build():
    full=analyze()
    stats=load("analysis/results.json")
    summaries=stats["summaries"]
    seen=summaries["seen"]
    u=summaries["unseen"]
    pairs=stats["paired"]
    fit=load("training/metrics.json")
    test=fit["parts"]["test"]
    gates=fit["gates"]
    diagnosis=load("legacy_diagnosis.json")
    frozen=load("formal_freeze.json")
    dev={k:summary(read_games("dev",k,"pilot2")) for k in ("rule","react")}
    es=full["seen"]["rule"]
    doc=clean_document()
    doc.core_properties.title="ALFWorld 家居智能体的搜索执行与重规划"
    doc.core_properties.subject="机器学习课程大作业　策略实现与配对实验"
    doc.add_paragraph("ALFWorld 家居智能体的搜索执行与重规划",style="Title")
    doc.add_paragraph("机器学习课程实验报告",style="Subtitle")
    add=lambda t:paragraph(doc,t)
    hdr=lambda t:doc.add_heading(t,level=2)
    page=lambda t:(doc.add_page_break(),doc.add_heading(t,level=1))
    hdr("摘要")
    rule,react,fixed=seen["rule"],seen["react"],seen["fixed5"]
    add(f"文字家居任务要求智能体按顺序找物品、处理物品并完成放置。每次询问模型都会消耗显卡时间。我们让模型一次给出搜索地点清单，让程序执行能从公开反馈判断的步骤。在 60 个已见房间任务上，手写事件规则完成 {rule['wins']} 个，逐步重规划完成 {react['wins']} 个，固定间隔 k=5 完成 {fixed['wins']} 个。三者平均每局分别调用模型 {rule['mean']['calls']:.2f}、{react['mean']['calls']:.2f}、{fixed['mean']['calls']:.2f} 次。")
    add(f"第二个问题是能否从实际行动记录学习何时重新规划。用官方训练划分的 102 局收集决策，拟合一棵深度上限为 4 的决策树。在新抽取的 30 个未见房间任务中，学习触发器的中档设置完成 {u['learn_balanced']['wins']} 个，手写规则完成 {u['rule']['wins']} 个。搜索执行器稳定减少了调用，但在已见房间牺牲了成功率。学习中档在已见房间挽回一部分成功任务，在未见房间又低于手写规则。")
    hdr("怎样理解一局任务")
    add("以“把加热过的杯子放进柜子”为例，系统要找到杯子，拿到手，走到微波炉前加热，再把同一个杯子送进指定类型的柜子。每走一步，ALFWorld 会返回一段文字并列出下一步能做的动作。成功由环境判定，每局最多 50 步。这个循环也适用于清洁、冷却、普通放置、双物品放置和灯下查看。")
    add("建议先打开随包的结果浏览器，选择同一任务左右对照。实心点代表本步请求了模型，空心点代表执行器使用了已有信息。点任意一步可查看动作、实际反馈、候选动作、清单和调用原因。")
    demo_id=load("manifests/demo.json")["game_files"][0]
    demo_rows=[]
    for key,label in (("react","pilot2"),("rule","pilot2"),("learn_balanced","dev_model_v6")):
        ep=next(x for x in read_games("dev",key,label) if x["game_file"]==demo_id)
        demo_rows.append([NAMES[key],ep["steps"],ep["llm_calls"],"成功" if ep["success"] else "失败"])
    hdr("同一只杯子，分别问了几次模型")
    table(doc,["开发任务中的策略","环境动作","模型请求","结局"],demo_rows,[2.54,1.14,1.14,1.11])
    add("这个开发任务就是菜单 15 至 17 的演示。动作数告诉我们杯子经过了多少步才放好，调用数告诉我们哪些步骤还需要模型出主意。第五节比较的是另外 60 个已见任务和 30 个未见任务。")

    page("一　为什么先改搜索")
    e=diagnosis["event"]
    a=diagnosis["react_agreement"]
    add(f"旧版手写事件策略的 60 局共有 {e['pre_take_calls']+e['delivery_calls']} 次调用。把首次成功拿起目标的动作也计入搜索阶段，前半段占 {e['pre_take_calls']} 次调用、{e['pre_take_steps']} 步，平均每步 {e['pre_take_calls']/e['pre_take_steps']:.2f} 次。其余 {e['delivery_steps']} 步有 {e['delivery_calls']} 次调用。这个划分可以直接从动作与实际拿取反馈复算。")
    add(f"按“上一步走到某处且反馈包含 is closed，下一步询问模型并打开同一处”的严格相邻条件，拿取前为 {e['pre_take_call_open_after_closed']} 次，整局合计 {e['call_open_immediately_after_arrival_closed']} 次。旧版逐步策略的原始 JSON 在拿取前有 {a['pre_take_available']} 个可比较的有效计划尾部，其中 {a['pre_take_same']} 个与下次实际动作一致。拿取后为 {a['delivery_same']}/{a['delivery_available']}。缺少计划尾部的转换未进入一致率分母。")
    hdr("对一次真实开发轨迹的观察")
    pilot=read_games("dev","rule","pilot2")
    example=next(ep for ep in pilot if any(r["origin"]=="local_open" for r in ep["records"]) and ep["success"])
    add(example["task_desc"]+f"　这局共用 {example['steps']} 步，调用 {example['llm_calls']} 次。")
    table(doc,["步","实际动作","动作来源","模型请求"],[[r["step"],r["action"],{"model":"模型","local_open":"程序开门","plan":"计划","search_list":"搜索清单"}[r["origin"]],r["attempts"]] for r in example["records"][:7]],[.45,2.98,1.30,1.10])
    add("新版按行动前的信息统计搜索阶段。目标位置未知时进入搜索，找到目标后回到拿取与搬运。双物品任务可在交付第一件后再次进入搜索，灯下任务也可能因灯的位置未知而重新搜索。旧版诊断采用首次拿取界线，两个口径分别报告。")

    page("二　智能体怎样决定下一步")
    add("每次请求共享同一套提示。模型提供眼前能做的一个动作、最多六步的普通计划，以及至多八个按优先级排列的待查地点。记忆只记录公开的地点、搜过的位置、见过的目标、持有物、已处理物体及放置记录。对所有策略应用相同的合法动作列表和任务约束，例如要求加热的杯子必须已成功加热才能交付。")
    table(doc,["情况","执行器或调度器的决定"],[
        ["计划仍可执行","先执行普通计划，搜索时可沿有序地点清单继续走，跳过已搜地点。"],
        ["抵达关着的容器","需要查看内部或开门才能放置时，先开门并保留剩余计划。"],
        ["缓存为空、下一步不合法、上一步失败","事件策略立即请求新计划。硬触发在规则和学习策略中共用。"],
        ["发现目标、路线过时、反馈偏差、循环或任务约束冲突","手写策略重新请求。学习策略依据同一时刻的状态风险决定。"],
        ["当前任务结束或已走满 50 步","记录环境判定与成本，终止本局。"]],[2.32,3.67])
    hdr("公平比较")
    add("逐步策略每步询问一次。固定间隔策略在缓存耗尽或 k 步到期时询问，期间按普通计划执行。各策略共用提示模板和输出格式。各自行动后看到的状态可能不同，因此模型给出的实际回答也会不同。固定间隔加同款执行器这一对照也能使用搜索清单与自动开门，便于单独考察调度。移除清单的规则版本保留自动开门。")
    add("模型为本机 Ollama 0.5.13 上的 Qwen2.5-7B-Instruct，Q4_K_M 量化。温度 0，种子 42，输出上限 256 token，请求次数包含重试。运行前检查权重摘要，实验记录保存输入输出 token、逐次耗时、原始模型输出与环境反馈。训练收集使用官方接口，关闭专家动作请求。")

    page("三　学习触发器如何获得监督")
    add(f"从官方 train 中按六种任务各取 17 局。用手写规则运行，遇到可选软触发时按固定散列以 30% 概率继续执行。实际遇到这类选择 {fit['exploration_eligible']} 次，继续执行 {fit['exploration_continued']} 次。训练轨迹含 {fit['training_calls']} 次行为模型请求，另有 {fit['shadow_calls']} 次影子请求，只记录它建议的动作。")
    add("在实际沿用缓存的决策上，追踪最多两个连续的缓存动作。动作被拒绝、环境明确提示失败、出现重复的两步循环或下一缓存动作不合法，记为代理标签 1。顺利观察两步或提前获胜记为 0。后续先发生新的规划而观察仍不完整时，记为删失。决策前特征和事后标签分别保存。该标签能捕捉近期故障，也会漏掉合法却走远路的情况。")
    table(doc,["分区","整局数","可决策状态","有标签","正例"],[[{"fit":"拟合","cal":"阈值标定","test":"留出诊断"}[k],v["games"],v["eligible"],v["observed"],v["positives"]] for k,v in fit["parts"].items()],[1.28,.88,1.30,1.18,1.03])
    add("按整局和任务类型分层划分，每类 11 局拟合、3 局标定、3 局诊断。用继续概率的倒数加权已观察动作，这能校正随机探索的选择概率。因缓存耗尽而不可观察的长期结果仍然未知。树使用当时的动作类型、来源、搜索阶段、剩余路线、距上次调用步数、近期进展与软规则标志。")
    rows=[]
    for k in ("tree","logistic","rule","always","never","prevalence"):
        v=test["weighted"].get(k,{})
        rows.append([{"tree":"决策树","logistic":"逻辑回归","rule":"手写规则","always":"始终触发","never":"从不触发","prevalence":"拟合集正例率"}[k],fmt(v.get("ap")),fmt(v.get("brier")),pct(v.get("average_risk"))])
    table(doc,["留出诊断","平均精确率 AP","Brier 分数","平均预测风险"],rows,[1.62,1.55,1.30,1.50])
    add("AP 衡量把少数正例排在前面的能力，越高越好。Brier 是预测概率与标签的均方误差，越低越好。完整逐局划分、未加权结果和逻辑回归参数随包提供。")

    ci=load("training/classifier_intervals.json")["paired"]
    add(f"留出组只有 {test['positives']} 个正例。按完整房间任务成对重采样 2000 次，树相对逻辑回归的 AP 差为 {ci['ap']['tree_minus_logistic']:+.3f}，95% 区间 [{ci['ap']['ci95'][0]:+.3f}, {ci['ap']['ci95'][1]:+.3f}]。Brier 差的区间为 [{ci['brier']['ci95'][0]:+.3f}, {ci['brier']['ci95'][1]:+.3f}]。两项区间都跨过零，模型的相对优势仍有较大不确定性。")

    page("四　阈值与评测设计")
    add("选取训练标定区所有非硬触发状态上的风险分位数，得到三档目标调用率。多个状态落在相同树叶时，用公开初始观察与步号生成固定散列值，按表中比例处理阈值上的并列。阈值确定后保留所有档位。测试集实际触发率由执行后的状态分布决定。")
    table(doc,["档位","风险阈值","并列触发率","主测试实际触发率"],[[k,fmt(gates[key]["threshold"]),pct(gates[key]["tie_fraction"]),pct(seen["learn_"+key]["eligible_rate"])] for key,k in [("economy","20%"),("balanced","40%"),("safe","60%")]],[1.02,1.19,1.58,2.08])
    add(f"开发集包含 12 局。规则完成 {dev['rule']['wins']} 局，每局搜索请求 {dev['rule']['mean']['search_calls']:.2f} 次。逐步策略完成 {dev['react']['wins']} 局，每局搜索请求 {dev['react']['mean']['search_calls']:.2f} 次。开发中发现旧推理服务对空数组长度约束的处理异常，改为显式常量空数组。失败运行单列保留。")
    table(doc,["用途","任务来源","规模与对照"],[["训练与内部诊断","官方 train","102 局，各任务类型 17 局"],["正式主实验","valid_seen","60 局 × 7 种策略"],["新场景","valid_unseen","30 局 × 4 种策略，每类 5 局"],["执行器消融","主实验预先固定的 30 局","新增 2 种条件，并与完全相同任务编号的 3 种主实验轨迹配对"]],[1.38,1.47,3.16])
    add("主实验沿用旧版同一批房间，旧版表现此前已被查看。额外的 30 个未见房间在新版运行前抽定，编号与已保存旧实验互斥。各条件采用同一任务顺序。成功率使用 Wilson 95% 区间，差值使用固定种子按任务配对重采样 10000 次。区间反映按任务抽样的不确定性，同一房型间可能有相关性。")
    add("正式冻结时间（UTC）　"+frozen["when"][:19]+"。冻结文件登记源码、模型、阈值及任务清单的 SHA256。正式轨迹审计核验任务顺序、模型调用总数、token、步数及实际文件摘要。")

    page("五　已见与未见房间的结果")
    hdr("已见房间")
    table_main(doc,seen)
    hdr("新抽取的未见房间")
    table_main(doc,u)
    d=pairs["seen"]["rule-react"]
    add(f"在已见房间中，手写规则相对逐步策略的每局调用差为 {diff(d['calls'])} 次，正负号均按手写减逐步计算。平均少调用 {100*(1-rule['mean']['calls']/react['mean']['calls']):.1f}%。两个方法均成功的 {d['both_won']} 局中，调用差仍为 {fmt(d['calls_on_both_won'])} 次。仅手写成功和仅逐步成功分别有 {d['discordant'][0]}、{d['discordant'][1]} 局。成功率差 {100*d['success']['delta']:+.1f} 个百分点，配对 95% 区间为 [{100*d['success']['ci'][0]:+.1f}, {100*d['success']['ci'][1]:+.1f}]。")
    add(f"按房间编号整组重采样时，已见集共有 {d['room_clusters']} 个不同场景。手写相对逐步的调用差区间为 [{d['calls']['room_ci'][0]:+.2f}, {d['calls']['room_ci'][1]:+.2f}] 次。")
    add(f"在已见房间，学习中档比手写规则多完成 {seen['learn_balanced']['wins']-rule['wins']} 局，每局调用差为 {diff(pairs['seen']['learn_balanced-rule']['calls'])} 次。换到未见房间，手写规则和固定 k=5 都完成了 {u['rule']['wins']}/30，前者平均调用 {u['rule']['mean']['calls']:.2f} 次，后者 {u['fixed5']['mean']['calls']:.2f} 次。两批任务难度可能不同，跨批成功数无法直接比较泛化能力。")
    page("六　调用成本花在哪里")
    picture(doc,ROOT/"analysis/phase_cost.png","图 1　已见房间每局调用数按行动前的公开状态分解")
    picture(doc,ROOT/"analysis/tradeoff.png","图 2　相同设置下的成本和成功率。点号依次对应主结果表的七行，连线连接三档学习策略。")
    add(f"手写规则平均每局执行 {rule['mean']['local_open']:.2f} 次局部开门和 {rule['mean']['route_actions']:.2f} 次清单移动。每次请求的输出变长也可能增加推理时间。已见房间中，逐步与手写每局输出 token 分别为 {react['mean']['tokens_out']:.0f} 和 {rule['mean']['tokens_out']:.0f}。全部输入 token、推理耗时、实际墙钟时间及重试见逐局 CSV。")
    reasons=fixed["triggers"]
    add(f"固定 k=5 的 5 是普通计划足够时允许的最长调用间隔。已见组的 {sum(reasons.values())} 次调用里，{reasons['empty']} 次首要原因是没有普通计划可接着走（含初始步），{reasons['interval']} 次是走到了间隔上限。这解释了为什么这种策略平均走 {fixed['mean']['steps']:.2f} 步，仍需询问 {fixed['mean']['calls']:.2f} 次。")

    page("七　哪些改动贡献了收益")
    ab=summaries["ablation"]
    table_main(doc,ab)
    for key,text in [("rule-no_list","手写规则相对移除搜索清单"),("fixed5_repair-fixed5","固定 k=5 启用同款执行器后相对普通固定策略"),("rule-fixed5_repair","共用执行器时手写调度相对固定调度"),("learn_balanced-rule","共用执行器时学习中档相对手写调度")]:
        v=pairs["ablation"][key]
        add(f"{text}，每局调用差 {diff(v['calls'])} 次，行动步数差 {diff(v['steps'])}。")
    hdr("六类任务")
    table(doc,["类型","逐步","固定 5","手写","学习中档"],[[name,*[f"{seen[k]['task'][t][0]}/{seen[k]['task'][t][1]}" for k in ("react","fixed5","rule","learn_balanced")]] for t,name in TASKS.items()],[1.48,1.03,1.03,1.03,1.19])
    add(f"在同款执行器上，手写与固定间隔的调用差区间跨零。移除搜索清单后，平均调用增加，但完成数也从 {ab['rule']['wins']}/30 升至 {ab['no_list']['wins']}/30。清洁是手写损失较多的一类，逐步完成 8/10，手写完成 6/10。每类只有 10 局。")

    doc.add_page_break()
    tree_section(doc)
    page("九　风险排序能贡献多少")
    add("三档风险阈值实际都为 0。相等时以不同概率处理，这部分调用具有随机抽样的性质。为区分风险排序和调用比例，在查看正式实验结果前，依据训练标定另登记 30 局补充对照。它保留同一个执行器和硬触发，用相同散列在所有可选步骤上以 40% 概率请求模型。")
    random=load("analysis/random40.json")
    random_row=random["summary"]
    compared={"learn_balanced":ab["learn_balanced"],"uniform":random_row}
    table(doc,["选择依据","成功","每局调用","每局步数","可选步骤调用率"],
          [["模型风险与并列抽样" if k=="learn_balanced" else "统一 40% 抽样",f"{r['wins']}/{r['n']}",fmt(r["mean"]["calls"]),fmt(r["mean"]["steps"]),pct(r["eligible_rate"])] for k,r in compared.items()],
          [1.80,.70,1.09,1.05,1.42])
    c=random["paired"]["learn_balanced_minus_random"]
    delta=c["success"]
    add(f"相同的 30 个任务里，学习中档相对均匀抽样的每局调用差为 {diff(c['calls'])} 次。成功率差 {100*delta['delta']:+.1f} 个百分点，95% 配对区间为 [{100*delta['ci'][0]:+.1f}, {100*delta['ci'][1]:+.1f}]。40% 是标定目标，实际触发率随走过的状态变化。")
    if all(c[key]["ci"][0]<=0<=c[key]["ci"][1] for key in ("calls","success")):
        add("两项差值的区间都包含零。单看这批任务，尚难分辨哪些收益来自树的风险排序，哪些来自以相近比例重新询问模型。")
    bench=load("training/trigger_cost.json")
    tm=bench["microseconds_per_state"]
    add(f"在本机 CPU 上重放 {bench['states']} 个已记录状态，9 轮计时的每状态中位数为手写 {tm['rule']['median_us']:.2f} 微秒、学习中档 {tm['learn_balanced']['median_us']:.2f} 微秒。这里仅计特征准备完毕后的规则、树和散列判定。模型推理秒数在主表另列。")
    hdr("实际报警的覆盖范围")
    ar=load("training/rule_replay_all.json")
    table(doc,["规则","实际出现","可判两步","出现故障","走离可取目标或灯"],
          [[name,v["fires"],v["known"],v["bad"],v["walks_away"]] for key,name in [("discovery","发现目标"),("contract","任务约束"),("effect_mismatch","反馈偏差"),("no_progress","停滞或循环"),("stale_route","旧搜索路线")] for v in [ar["counts"][key]]],
          [1.26,1.03,1.02,1.07,1.64])
    add(f"本表是全部 102 个训练房间的执行器重放，覆盖 {ar['total_soft']} 个软触发点。发现目标的 112 次报警中，沿用缓存会在 104 次离开可取物体或可用灯。100 次能判定两步标签的分支里没有近期故障。这说明两步动作合法仍可能走错方向。反馈偏差规则没有自然样本，无法估计其精确率。")

    page("十　哪些触发值得信任")
    def cn(x):
        return {"discovery":"发现目标","no_progress":"循环或停滞","contract":"目标约束","effect_mismatch":"反馈偏差","stale_route":"旧搜索路线","any":"任一软规则"}.get(x,x)
    table(doc,["软规则","出现","有标签","精确率","漏报率","静默中故障"],[[cn(k),v["eligible_fires"],v["observed_fires"],pct(v["positive_precision"]),pct(v["missed_fraction"]),pct(v["bad_among_quiet"])] for k,v in test["rules"].items()],[1.26,.66,.78,1.09,1.12,1.10])
    add("上表来自留出的训练房间。精确率是规则报警中有故障的比例，漏报率是全部故障里规则没有报警的比例，末列是在规则保持静默的状态中故障占比。估计采用探索权重。没有足够有标签事件时只报样本量，按整局重采样的区间随 metrics.json 提供。")
    fired=test["rules"]["any"]
    add(f"留出轨迹一共出现 {fired['eligible_fires']} 次可选软报警，按实际走过的后续步骤能获得完整标签的有 {fired['observed_fires']} 次。上表的漏报率只对已有标签的故障成立。另用官方模拟器重放被中断的候选动作，以补充这些原本难以观察的状态。")
    cross=test["shadow_cross"]
    add(f"留出诊断中有 {test['shadow_count']} 次影子询问，其中 {test['shadow_observed']} 次也取得了两步标签。有故障的状态中，影子与缓存意见相同 {cross.get('label1_disagree0',0)} 次、不同 {cross.get('label1_disagree1',0)} 次。无故障的状态中分别为 {cross.get('label0_disagree0',0)} 和 {cross.get('label0_disagree1',0)} 次。仅凭换了一个建议动作，很难充当故障的真值。")
    replay=load("training/replay_metrics.json")
    add(f"另在 {replay['games']} 个留出训练房间重放公开动作前缀，强制尝试缓存动作两步，全程新增模型调用 0 次。{replay['eligible']} 个候选点里，事实标签和重放标签均可判断的有 {replay['paired']} 个，一致 {replay['agreement']} 个。这个诊断也包含原策略决定重规划的候选点。")
    why={"empty":"缓存用尽","initial":"初始规划","inadmissible":"候选不合法","previous_rejection":"上步被拒","discovery":"发现目标","no_progress":"无进展","contract":"目标约束","effect_mismatch":"反馈偏差","stale_route":"旧路线失效"}
    add("主实验手写策略实际请求原因（一个请求只计其首要原因）　"+"，".join(f"{why.get(k,k)} {v}" for k,v in sorted(rule["triggers"].items(),key=lambda item:-item[1]))+"。同时出现的多个事件另存于 results.json。")
    examples=[json.loads(x) for x in (ROOT/"training/replay_examples.jsonl").read_text(encoding="utf8").splitlines()]
    for label,cond in [("漏报实例",lambda r:not r["soft"] and r["counterfactual"]==1),("可能的误报",lambda r:r["soft"] and r["counterfactual"]==0)]:
        rec=next((r for r in examples if cond(r)),None)
        if rec:
            tail=" → ".join(x["action"] for x in rec["replay"])
            reason={"next_inadmissible":"下一条缓存动作已经不在环境允许的动作里","two_steps_observed":"两步均被环境接受","timeout":"达到步数上限","win":"已完成任务","empty_before_two_steps":"未走满两步时缓存已用尽"}[rec["reason"]]
            add(f"{label}　{rec['game'].split('/')[-2]} 第 {rec['step']} 步，缓存分支执行 {tail}。重放结果为{reason}。"+("该标签无法识别长期绕路。" if rec["counterfactual"]==0 else "当时没有软规则提前报警。"))
        else:
            add(f"{label}　在本次留出重放中没有满足定义的样本。")

    page("十一　同一场景的两种选择")
    add("我们从相同任务的第 1 步开始比对动作与环境原文。只要双方执行不同动作或收到不同反馈，就停止对齐。此前的公开环境状态相同，两种调度器可能已经形成不同的内部缓存。我们比较主实验的手写与学习中档，以及消融子集的手写与固定间隔同款执行器。")
    cases=load("analysis/matched_examples.json")
    for kind,title in (("same_action","询问后仍给出相同动作"),("missed_call","沿用缓存的一方最终失败")):
        hdr(title)
        item=cases[kind]
        add(f"满足条件的配对步骤有 {item['opportunities']} 个，来自 {item['distinct_games']} 个不同任务。")
        case=item["case"]
        if not case:
            add("这些配对前缀里没有符合定义的实例。上一节保留了训练留出重放中的局部判定。")
            continue
        observation=case['prior_observation']
        excerpt=observation if len(observation)<=160 else observation[:160].rsplit(" ",1)[0]+"…"
        add(f"任务为 {case['task']}　编号 {case['game'].split('/')[-2]}，第 {case['step']} 步。上一条公开反馈为 {excerpt}")
        table(doc,["策略","本步选择","实际动作","本局结局"],
              [[NAMES[case["caller"]],"请求模型",case["caller_action"],"成功" if case["caller_won"] else "失败"],
               [NAMES[case["reuser"]],"沿用缓存",case["cached_action"],"成功" if case["reuser_won"] else "失败"]],
              [1.64,.90,2.77,.72])
        if kind=="same_action":
            add("请求前双方缓存候选也相同。这一次询问没有改变眼前执行的动作，更新的后续计划仍可能影响之后的表现。")
        else:
            add("两种选择从同一公开状态走出不同轨迹。沿用缓存的一方最终失败，后续许多决定也发生了变化，单个案例无法确定哪一步造成最终失败。")
    add("改进方向是将“眼前有可拿取目标却准备离开”独立记录，与真正不可执行的动作分别统计。这样能追踪绕路代价，也能检查为一次额外询问付出的时间是否值得。")

    page("十二　局限与复现")
    # Explicit rule: among rule failures that the stepwise agent solves, pick the most repeated action.
    baseline={ep["game_file"]:ep for ep in full["seen"]["react"]}
    lost=[ep for ep in es if not ep["success"] and baseline[ep["game_file"]]["success"]]
    focus=max(lost,key=lambda ep:max(Counter(r["action"] for r in ep["records"]).values())) if lost else es[0]
    frequent,nrepeat=Counter(r["action"] for r in focus["records"]).most_common(1)[0]
    add(f"主实验案例　{focus['task_desc']}　手写规则在 {focus['steps']} 步使用 {focus['llm_calls']} 次请求，环境判定为"+("成功。" if focus["success"] else "未完成。"))
    table(doc,["步","最后三步实际动作","来源","推理秒数"],[[s["step"],s["action"],"模型" if s["llm_called"] else "缓存",fmt(s["latency"])] for s in focus["records"][-3:]],[.42,3.05,1.28,1.15])
    b=baseline[focus["game_file"]]
    add(f"这局取自在逐步策略中成功、在手写策略中失败的任务，按单一动作重复次数最多选出。{frequent} 执行了 {nrepeat} 次，手写策略没有拿起雕像。逐步策略则在第 {b['steps']} 步拿到雕像并获胜。开灯的反馈符合动作预期，任务仍无进展。后续可以让动作约束检查连续开灯时手上是否有目标物。")
    add("耗时是这台机器上按条件依次运行的一次观测，包含服务负载变化。跨策略的调用数比绝对秒数更易复算。")
    audit=load("analysis/official_replay.json")
    add(f"独立重放用官方环境重新初始化每个任务并逐步执行，仅从原始记录读入当时的模型回答。共核对 {audit['games']} 局、{audit['steps']} 个环境动作，逐步比对实际反馈、缓存和搜索清单、调用决定、风险分数及终局胜负。重放新增模型请求为零。")
    hdr("运行和证据文件")
    add("从一键启动实验.cmd 进入菜单。14 对照逐步轨迹，15 至 17 在同一任务运行三种策略，18 用 CPU 重训两种模型并核对留出成绩。新机器先选 12 准备环境。完整命令见 revision/README.md，评测前登记的文件摘要见 revision/formal_freeze.json。")
    table(doc,["目录","可核查内容"],[["revision/manifests","训练、开发、已见、未见和消融任务的固定编号"],["revision/runs","实际反馈、模型原文、调用成本与源码快照"],["revision/training","训练分组、决策样本、拟合模型与两步重放"],["revision/analysis","逐局 CSV、配对区间、事件统计与全程重放"]],[2.28,3.74])
    hdr("资料来源")
    paragraph(doc,"Shridhar 等，ALFWorld，ICLR 2021。https://alfworld.github.io/","Small Text")
    paragraph(doc,"Qwen 团队，Qwen2.5-7B-Instruct 官方模型卡。https://huggingface.co/Qwen/Qwen2.5-7B-Instruct","Small Text")
    final_sanitize(doc)
    doc.save("delivery/新版实验报告.docx")
    from revision.handout import build as build_handout
    build_handout()
if __name__=="__main__":
    build()

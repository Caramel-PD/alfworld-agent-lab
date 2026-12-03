"""Prepare the short, evidence-linked demonstration notes after all experiments finish."""
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def build():
    results=read("revision/analysis/results.json")
    formal=results["summaries"]
    tree=read("revision/training/metrics.json")["parts"]["test"]
    uniform=read("revision/analysis/random40.json")
    audit=read("revision/analysis/official_replay.json")
    seen=formal["seen"]
    unseen=formal["unseen"]
    content=[
        "# ALFWorld 课程作业演示与验收",
        "项目研究在文字家居任务中什么时候值得再次询问语言模型。可以先用回放讲清楚一个动作，再用整批任务的配对结果回答这种改动是否值得。",
        "## 三分钟演示",
        "1. 打开[新版结果浏览器](新版结果浏览器.html)，进入已见房间的主实验。左侧选逐步重规划，右侧选搜索清单与手写规则。选一个加热后放置任务，点“下一步”。观察一次沿清单移动、一次开门和发现目标后的决定。",
        "2. 在右侧切换到学习触发 40%。选一个有缓存候选的步骤，读出树的风险、阈值和执行动作。软触发由 CPU 上的树判断，训练阶段的影子询问另行计数。",
        "3. 现场想演示训练时，运行根目录的一键启动实验.cmd，选 18。它会用已保存的 102 局重新拟合两种分类器，核对参数、分组、阈值和留出成绩。菜单 15、16、17 可在同一个开发任务上运行真实模型。",
        "## 结果怎么说",
        f"60 个已见房间任务中，逐步策略完成 {seen['react']['wins']} 个，平均每局调用 {seen['react']['mean']['calls']:.2f} 次。固定 k=5 完成 {seen['fixed5']['wins']} 个，调用 {seen['fixed5']['mean']['calls']:.2f} 次。手写规则完成 {seen['rule']['wins']} 个，调用 {seen['rule']['mean']['calls']:.2f} 次。比较时同时报成功数和成本。",
        f"30 个独立抽取的未见房间任务中，手写规则完成 {unseen['rule']['wins']} 个，学习中档完成 {unseen['learn_balanced']['wins']} 个。成本、耗时和按任务配对的区间见[实验报告](新版实验报告.pdf)。",
        f"学习部分按整局划分成 66 局拟合、18 局标定、18 局诊断。留出组有 {tree['observed']} 个可判定状态，其中 {tree['positives']} 个出现近期故障。树的 AP 为 {tree['weighted']['tree']['ap']:.3f}，逻辑回归为 {tree['weighted']['logistic']['ap']:.3f}。AP 表示分类器能否把容易出错的步骤排在前面。三档风险阈值均为零，实际区别主要是阈值上并列状态的抽样比例。",
        f"让同一套执行器按 40% 的概率均匀抽样，30 局完成 {uniform['summary']['wins']} 局，每局调用 {uniform['summary']['mean']['calls']:.2f} 次。换成学习中档，完成 {formal['ablation']['learn_balanced']['wins']} 局，调用 {formal['ablation']['learn_balanced']['mean']['calls']:.2f} 次。两种方法只有一局成败不同，这批任务尚不足以证明学到的风险排序能稳定提升成功率。",
        "## 老师可以核对哪些文件",
        "| 课程要求 | 对应证据 |\n|---|---|\n| 官方环境和本地模型配置 | [运行说明](../revision/README.md)与[正式冻结记录](../revision/formal_freeze.json) |\n| 三类策略使用相同任务、模型与提示 | [固定任务清单](../revision/manifests/seen.json)、[共享提示](../revision/prompt.txt)与[调度实现](../revision/policy.py) |\n| 成功率、调用数、执行步数和推理耗时 | [逐局表格](../revision/analysis/episodes.csv)与[配对区间](../revision/analysis/results.json) |\n| 各事件触发频率和典型误判 | [训练留出诊断](../revision/training/metrics.json)与[同场景实例](../revision/analysis/matched_examples.json) |\n| 机器学习改进与可复现性 | [导出的决策树](../revision/trigger.json)、[分组编号](../revision/training/partitions.json)及菜单 18 |",
        f"独立重放用官方模拟器核对了 {audit['games']} 局、{audit['steps']} 步。六类任务、训练与正式测试的边界、可观察的两步故障定义和样本不足的规则都在报告中列明。[逐条件重放记录](../revision/analysis/official_replay.json)",
    ]
    out=Path("delivery/新版验收说明.md")
    out.write_text("\n\n".join(content)+"\n",encoding="utf8")
    # Keep the portable bundle's first page aligned with the formal evidence and the current menu.
    folder="实验题目2/alfworld_agent_lab"
    project=Path(__file__).resolve().parents[1]
    if project.parent.name!="实验题目2":
        return out
    bundle=project.parent.parent
    if not all((bundle/name).is_file() for name in ("一键启动实验.cmd","start-lab.ps1")):
        return out
    doorway=bundle/"先读我.md"
    first=[
        "# 从一局文字家居任务开始",
        "先双击同目录的“一键启动实验.cmd”，看到“ALFWorld 课程实验”就进入了菜单。在已经配置好的这台电脑上，也可以双击“启动实验菜单”快捷方式。",
        "## 先做什么",
        f"1. 选 14，或直接打开[新版结果与逐步回放]({folder}/delivery/新版结果浏览器.html)。找一个“加热后放置”任务，左右选逐步重规划和搜索清单与手写规则。每点一次“下一步”，读一次实际动作和环境反馈。",
        "2. 观察两个时刻。走到关着的柜子前，程序能否自己开门？看到了杯子以后，还要不要去清单中的下一个柜子？能用自己的话解释它们，便可以开始讲作业的创新点。",
        "3. 选 18，用已保存的 102 局重训浅层决策树和逻辑回归。选 6 可以亲自给环境下指令。选 15、16、17 可以让本机模型在同一开发任务中演示三种策略。",
        "## 作业在研究什么",
        "ALFWorld 是一个会回话的文字房间。收到“把热杯子放进柜子”的任务后，智能体需要找到杯子、拿起、加热并放进目标柜。课程作业要在同样的任务上比较每步询问模型、隔几步询问、遇到事件才询问三种做法，统计能否成功以及花了多少调用、步数和推理时间。",
        "本项目让模型一次列出多个搜索地点，让程序沿清单走、自动开门，再用手写规则或小决策树判断何时重新规划。学习部分只使用行动前已看到的信息。现场先用一局解释判断过程，再用正式结果说明收益和代价。",
        "## 准备好的软件",
        "| 软件 | 在这里做什么 | 怎么用 |\n|---|---|---|\n| Docker Desktop、Python 3.11、官方 ALFWorld | 运行文字家居环境并判定任务成败 | 本机已配置，新电脑从菜单 12 准备实验环境 |\n| Ollama 与 Qwen2.5 7B | 根据文字观察提出动作与计划 | 模型在本机运行，菜单 15 至 17 启动演示 |\n| scikit-learn | 在 CPU 上训练两种小分类器 | 菜单 18 自动选择或准备训练环境 |\n| 浏览器、PDF 阅读器 | 看逐步轨迹与实验报告 | 菜单 14、3 可离线使用 |\n| VS Code | 看或修改源代码 | 双击“打开实验代码.cmd” |",
        "## 实验流程与提交物",
        "读指导书和一局环境反馈 → 跑逐步基线 → 从轨迹定位搜索开销 → 在开发集调试搜索清单与规则 → 从官方训练划分学习触发器 → 冻结方法和任务编号 → 在相同任务上配对比较 → 检查失败案例、写报告。",
        f"主实验的 60 个已见房间任务中，手写规则完成 {seen['rule']['wins']} 个，平均每局调用 {seen['rule']['mean']['calls']:.2f} 次。逐步策略完成 {seen['react']['wins']} 个，调用 {seen['react']['mean']['calls']:.2f} 次。固定 k=5 完成 {seen['fixed5']['wins']} 个，调用 {seen['fixed5']['mean']['calls']:.2f} 次。未见房间、学习策略及随机对照分别报告。共完成 {audit['games']} 局独立环境重放核验。",
        f"- [正式报告 PDF]({folder}/delivery/新版实验报告.pdf) 和[可编辑 Word]({folder}/delivery/新版实验报告.docx)\n- [三分钟演示与验收说明]({folder}/delivery/新版验收说明.md)\n- [运行、训练与复算命令]({folder}/revision/README.md)\n- [逐局统计]({folder}/revision/analysis/episodes.csv) 和[配对区间]({folder}/revision/analysis/results.json)",
        "原课堂指导书和实验模板在“实验题目2”目录中。delivery 内带“新版”的文件属于本次改进，旧版结果保留用于追溯搜索成本的诊断。"
    ]
    doorway.write_text("\n\n".join(first)+"\n",encoding="utf-8-sig")
    return out

if __name__=="__main__":
    build()

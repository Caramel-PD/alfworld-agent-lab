# ALFWorld 智能体事件触发式推理

## 新版课程实验

从工作区根目录双击“启动实验菜单”或“一键启动实验.cmd”。菜单 14 可以比较新版不同策略在同一局的逐步动作、公开反馈、搜索路线和学习风险，菜单 1 显示已经写入磁盘的实际进度。新版运行和复算说明在 [revision/README.md](revision/README.md)。下文的 546 局及其结果属于旧版。完整正式结果以相应目录的完成标记和源码快照为准。

## 原课程实验


这个项目比较语言模型智能体“什么时候重新思考”。模型在文字家居环境里找物品、拿取、清洁、加热、冷却和放置。我们固定同一个模型、任务、提示和执行器，比较逐步重规划、固定间隔与事件触发的成功率和成本。

实现与546局真实模型实验已完成，四套结果均通过任务、模型、源码和计数审计。Windows和Linux均通过73项测试；原始课堂测试保持未修改。中文报告、离线回放和答辩说明在 `delivery/`。

主实验60个任务中，增强事件成功51/60，平均14.47次调用；逐步策略成功50/60，平均18.50次，调用减少21.8%。固定k=5调用更低（11.07次），朴素事件成功更多（52/60）；增强策略存在成本与成功率的取舍。unseen增强事件完成28/30；消融未改变逐任务成功标志，开发阈值比较未激活T4，报告如实说明这些限制。

## 本机直接使用

双击上两级目录的 `一键启动实验.cmd`。入口支持中文路径，菜单不依赖命令行经验：

1. 查看正式评测进度，不调用模型。
2. 打开离线结果浏览器，可筛选任务、并排比较策略、播放动作和导出原始 JSON。
3. 打开实验报告。
4. 运行增强事件真实模型演示。
5. 在同一开发演示任务上运行逐步重规划。
6. 亲手体验官方文字环境。

报告和浏览器可直接打开。后台运行新的评测时，菜单会阻止额外模型推理和停止服务，避免打断实验；查看进度和离线材料仍可使用。

演示采用特选的开发任务“加热杯子后放入柜子”，帮助观察模型调用和计划执行；演示不是随机抽样性能证据。每次演示使用独立目录，不覆盖正式结果。`打开实验代码.cmd` 会在 VS Code 中打开本项目。

本机已实际通过根目录CMD入口演示：增强事件7步、2次调用成功，逐步策略7步、7次调用成功。首次加载耗时会影响现场等待，演示耗时不进入正式比较。

## 环境

本机采用 Windows + Docker Desktop（WSL 2）+ Linux Python 3.11 + 官方 ALFWorld 文字环境。Ollama 提供本地 Qwen2.5-7B-Instruct Q4_K_M 模型。无需付费 API，不需要从零训练或微调模型。

实际运行设置、镜像 digest、依赖锁和模型摘要见 `configs/protocol_frozen_v5.json`、`Dockerfile`、`compose.yaml` 和 `requirements-linux.lock.txt`。这台机器的 NVIDIA 驱动为 537.70，因此采用已实测兼容的 Ollama 0.5.13；更换服务版本后要重新验证 GPU 和结果，不能把模型标签相同当成权重一定相同。

首次在另一台机器配置时，在 PowerShell 进入项目目录运行：

```powershell
docker compose build lab
docker compose run --rm lab python tools/download_data.py
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose run --rm lab python tools/check_environment.py --model
docker compose run --rm lab python -m pytest tests/ -q
```

需要 Docker Desktop 和支持 GPU 容器的 NVIDIA/WSL 环境。依赖和模型下载需要网络。数据下载脚本采用官方文字数据与逻辑文件；省略不用于本课程的三维检测器。模型运行在 Docker 原生卷 `alfworld-course-lab_ollama-models`，数据在 `data/`，结果在 `results/`。模型卷和数据下载不在提交压缩包内。

## 主要实现

| 文件 | 作用 |
|---|---|
| `agent_base.py` | 官方环境 reset、step、可选动作与成功判定 |
| `agent_loop.py` | 所有策略共享的执行器、短计划更新、观察记录和目标守卫 |
| `memory.py` | 根据公开任务和观察维护位置、持物、探索和处理状态 |
| `strategies/react.py` | 每步重新调用模型，只执行新计划第一步 |
| `strategies/fixed_interval.py` | 达到 k 步或计划用尽时重新规划 |
| `strategies/event_triggered.py` | 朴素事件与计划感知增强事件 |
| `action_parser.py` | JSON 计划解析、语义一致的动作校验与归一化 |
| `llm.py` | 结构化模型调用、重试计数、token 和耗时 |
| `prompts/unified.txt` | 全部策略共享的提示 |
| `run_experiment.py` | 逐局落盘、来源快照、恢复验证 |
| `tools/run_suite.py` | 固定任务清单的串行完整比较 |
| `tools/analyze_results.py` | 完整性审计、成对统计、CSV 和图表 |
| `report/` | 与冻结策略分离的报告、补充分析和离线浏览器构建 |

所有策略共享公开记忆、候选过滤和目标契约。增强策略额外在执行前检查剩余计划是否仍合适，区别是推理调度。字符串和集合规则本身不调用模型。策略不读取专家计划、隐藏物品位置或 PDDL facts。

## 正式实验

| 套件 | 每条件任务数 | 条件 | 运行局数 |
|---|---:|---|---:|
| `seen` | 60，六类各10 | 逐步、固定3、固定5、朴素事件、增强事件 | 300 |
| `unseen` | 30，六类各5 | 逐步、固定3、增强事件 | 90 |
| `ablation` | 30，六类各5 | 完整增强、移除 T2、移除 T4、移除 T6 | 120 |
| `sensitivity` | 12个开发任务 | 无进展阈值3、6、9 | 36 |

共546局，全部使用真实同一模型。开发任务和主实验任务不重叠；消融任务为预先固定的主实验子集。默认阈值6在正式评测前冻结。

在 Linux 实验终端中执行，或在各命令前添加 `docker compose run --rm -T lab`：

```bash
python tools/run_suite.py --suite configs/suites/seen.json
python tools/run_suite.py --suite configs/suites/unseen.json
python tools/run_suite.py --suite configs/suites/ablation.json
python tools/run_suite.py --suite configs/suites/sensitivity.json
python tools/analyze_results.py --suite-dir results/final_seen
```

套件自动预热、按条件串行运行并核对来源；全部条件完成才产生 `COMPLETE.json`。分析器还核验原始轨迹、源码快照、任务清单、参数与计数。禁止通过手写完成标记绕过审计。结果目录保留原始模型输出，不只保留汇总分数。

中断后首先确认旧进程确实停止，再用同一套件命令恢复。恢复要求源码、模型参数和清单完全相同；已完成任务不重复调用模型。改变方法请使用新输出目录，正式评测不能边看结果边改方法。

已有完整交付结果时，不直接在其目录重跑。先复制项目，在复制品中更改套件的 `out_dir`，原始交付结果作为只读证据保存。

## 单独演示与调试

以下命令在 Linux 实验终端中执行。`demo_example` 必须是新目录；需要多次运行时更换目录名：

```bash
python run_experiment.py --backend openai --strategy event --manifest configs/manifests/demo.json --out-dir results/demo_example --verbose
python -m pytest tests/ -q
```

`--backend mock` 只检查程序流程，其成功率不能用于算法报告。原始17项课堂测试已保留，新增测试覆盖计划更新、目标语义、公开状态、统计与恢复审计。测试通过说明这些行为满足检查，正式性能以实际套件结果为准。

## 成果与复现边界

最终成果集中在 `delivery/`：中文 Word/PDF 报告、离线结果浏览器、验收说明、统计与图表。`results/` 保存逐局 JSONL、实际模型输出、每次运行的元数据与源码快照。开发迭代和主动中止的诊断记录保留，不能与最终集混为一组。

报告同时分析成功率、调用次数、token、执行步数、推理耗时和失败案例。降低总调用可能同时来自更短动作路径和更低推理频率；共同成功子集只作诊断。置信区间和消融用于限定结论，不能因一次好看的演示声称方法普遍最优。

原始课堂指导书和压缩包位于项目上级目录，保持未修改。

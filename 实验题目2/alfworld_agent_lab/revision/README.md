# ALFWorld 搜索与重规划实验

第一次使用这台电脑，双击工作区根目录的“启动实验菜单”。菜单 14 打开新版离线轨迹，15、16、17 在同一个开发任务上运行不同策略。运行批量实验时，离线回放与进度查询仍然可用。换一台电脑时双击“一键启动实验.cmd”，本机快捷方式使用绝对路径。

## 任务和比较方式

以“把热杯子放进柜子”为例，智能体只能看到所在位置的文字描述和可选动作。模型可以给出接下来去哪些地方找。程序走到关着的柜子前，能够先开门，看到杯子后再决定后续动作。逐步、固定间隔与事件策略使用同一个模型及提示。学习策略用训练局中的近期故障记录学习调用时机。

## 亲手重训一次

在菜单中选 18，就能从已保存的 102 局轨迹重新拟合一棵浅层决策树和一个逻辑回归模型。这个实验只用 CPU。本机可复用已配置的训练环境。解压后的副本会用 uv 准备独立环境，也可以使用课程 Docker 容器中的 Python 3.11 与专属训练依赖卷。请在新设备首次安装依赖时联网。程序在临时目录中训练，并逐项核对树分支、风险阈值、样本分组、逻辑回归参数和留出成绩。用命令行可以运行 .venv/Scripts/python.exe -m revision.refit_check。比较 AP 时越高越好，比较 Brier 分数时越低越好。每局成功率请在轨迹浏览器里查看。

## 软件和数据

本机 Docker Desktop 运行官方 ALFWorld 0.4.2 和 TextWorld 1.7.0，课程 Ollama 镜像固定为 0.5.13。模型为 Qwen2.5-7B-Instruct 的 Q4_K_M 权重。GPU 负责模型推理，浅层树和逻辑回归在 CPU 上拟合。正式评测每个条件串行运行。模型、容器和官方场景数据可从根目录菜单 12 准备。报告渲染另外使用 LibreOffice。提交包保留轻量模型参数、程序及轨迹。

## 运行和复算

下面的命令在 alfworld_agent_lab 目录执行。在同一台已配置电脑上，Python 位于 .venv/Scripts/python.exe。新建 Python 3.11 环境时安装 revision/requirements-fit.txt 用于拟合，再安装 pytest 运行验收测试、matplotlib 生成图表、python-docx 生成 Word。运行真实环境使用 Docker 容器内的另一套固定依赖。快速数据卷是本机对官方数据的副本，省略 --volume 即使用 Compose 的原始数据目录。

```powershell
docker compose up -d ollama
docker compose run --rm -T lab python -m revision.run --split demo --policies rule --label my_demo --verbose
.venv/Scripts/python.exe -m pytest -q tests revision/test_revision.py
.venv/Scripts/python.exe -m revision.diagnose
.venv/Scripts/python.exe -m revision.analyze
.venv/Scripts/python.exe -m revision.viewer
.venv/Scripts/python.exe -m revision.figures
```

复算训练阶段可运行以下命令。已完成的评测目录会核查摘要并跳过。要重新实跑单个对照，提供新的 --label。训练编号按整局分开，测试编号从未用于拟合。原模型快照和训练输入均有独立摘要。

```powershell
.venv/Scripts/python.exe -m revision.pipeline --pilot pilot2
docker compose run --rm -T lab python -m revision.branches
```

在全新数据目录，菜单 12 完成后可用 python -m revision.prepare 在 lab 容器中核对清单。批量流程先检查 pilot2 中的 12 局配对开发结果，完整提交包内包含这批轨迹。若从零运行开发实验，使用 revision.run --split dev --policies rule react --label 指定新的目录，随后通过 --pilot 传给 pipeline。冻结源码发生变化时应选择新的实验目录并重新冻结。

## 数据如何阅读

- revision/runs 里每个条件有逐局 trace.jsonl、配置与源码快照、写全后生成的完成标记。每局记录实际动作、请求原文、模型是否被调用、动作来源、反馈及成本。
- revision/training 存放仅来自官方训练划分的样本、拟合模型、按整局划分的编号、阈值和留出诊断。影子调用不参与选择实际动作。两步标签能观测近期故障，长程搜索效率需要看整局。
- revision/analysis/episodes.csv 按原始局列出资源和结果，source 一列标出消融中按任务编号引用的主实验比较。results.json 存放完整区间和触发事件计数。
- revision/formal_freeze.json 是正式测评前生成的身份记录。revision/runs/pilot1 留有早期开发时推理服务拒绝空数组范围约束的记录。pilot2 改用常量空数组。
- 项目原来的 results 和 delivery 中未带“新版”的成果保留旧版数据口径。

## 风险排序的额外对照

训练标定后三个阈值均为零。另登记 30 局固定 40% 均匀抽样，与学习中档使用相同的任务编号、执行器和硬触发。正式套件结束后，通过 python -m revision.supplement 运行。可用 --analyze-only 复算结果，用 python -m revision.trigger_cost 单独复核 CPU 调度开销，用 python -m revision.diagnose_learning 复算分类器差值的逐局配对区间。实验设计记录在 revision/supplement.json。

## 核查逐步动作与报告

要核查网页和报告里的结局，可让官方模拟器重新执行保存的轨迹。下面的命令从每局初始房间开始，只读入已经保存的原始模型回复，重新计算每一步动作和调用决定，并与原轨迹比对。用菜单 12 配置好场景后，在项目目录中执行。

```powershell
docker compose run --rm -T lab python -u -m revision.audit_schedule
```

有多余 CPU 核心时可以在命令末尾加 `--workers 3`，让不同条件各自使用一个模拟器进程。完整核完一个条件便会写入本地进度。意外中断后加 `--resume` 可复用源码、环境版本、任务清单和轨迹摘要均一致的进度。

逐条件的局数、行动步数和轨迹摘要保存在 `revision/analysis/official_replay.json`。另有 `revision/training/replay_metrics.json` 记录训练留出任务中改走缓存动作的两步诊断。若要从统计结果重新生成可编辑报告，使用已安装 NumPy 和 python-docx 的 Python 运行 `python -m revision.report`，然后在 Word 或 LibreOffice 中打开生成的 DOCX 并导出 PDF。提交包最外层的 `SUBMISSION_MANIFEST.json` 列出了每个文件的大小和 SHA256。

## 参考资料

文字家居环境和任务来自 [ALFWorld 项目](https://alfworld.github.io/)。预训练模型的来源见 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)。树的拟合使用 [scikit-learn 决策树](https://scikit-learn.org/1.6/modules/generated/sklearn.tree.DecisionTreeClassifier.html)。

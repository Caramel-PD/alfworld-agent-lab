# 实现设计

原始项目为老师提供的 alfworld_agent_lab.zip，保留不动。改写范围已由用户的完整项目授权覆盖。

目录：agent_base.py、agent_loop.py、action_parser.py、llm.py、memory.py、metrics.py、run_experiment.py；strategies/{base,react,fixed_interval,event_triggered}.py；prompts/统一模板；tools/{make_manifest,run_suite,analyze_results}.py；tests/；docs/；results/；delivery/。

| 文件 | 改动 |
|---|---|
| strategies/base.py | AgentState 保存计划、循环计数和触发去重；on_step_result 保留历史与计数 |
| strategies/fixed_interval.py | decide 根据 interval/plan_exhausted 重规划，执行时推进指针 |
| strategies/event_triggered.py | T1–T5、朴素与增强两种模式，规则不调用 LLM |
| memory.py | observe(action,obs,admissible) 只从公开观察更新状态，render 给模型精简记忆 |
| action_parser.py | 保留课堂 repair_action 兼容测试，新增语义守卫；记录不可修复原因 |
| agent_loop.py | 统一提示、规划后替换旧计划、原始与执行动作日志、token/调用统计 |
| agent_base.py | StepRecord 扩展审计字段；支持固定 manifest；拒绝空任务集 |
| llm.py | 关闭隐式 SDK 重试，显式统计尝试次数、时延、token、错误 |
| run_experiment.py | 完整元信息、逐局 flush、快照 hash、断点续跑与错误标注 |
| tools/make_manifest.py | 官方 solvable 任务按类型分层并隔离开发集和最终集 |
| tools/run_suite.py | 串行多条件运行，记录进度和恢复状态 |
| tools/analyze_results.py | 配对统计、置信区间、图表、触发/失败分析和完整性审计 |
| tests/ | 保留原始测试，增加旧计划作废、语义目的地不漂移、计数与泄漏边界测试 |

数据已由官方发布包下载至 data。策略不得读取 traj_data、PDDL facts、expert_plan、游戏路径中的目标字段；文件仅用于环境加载和离线分层抽样，决策信息只来自环境公开文本和可选动作。

结果每个 episode 一行 JSONL：任务文件、描述、成功、步数、调用与耗时、token、每步原始模型文本、原始/执行动作、校验原因、触发集合、观察、计划版本。run metadata 保存命令、种子、模型、config、prompt 和 source hash；恢复必须匹配 hash。

顺序：完成策略与记忆→统一执行器→通过原始及新增测试→真实开发集诊断→冻结→主实验/消融/泛化→分析→报告/演示/交付审计。

迭代 2：LLMClient.chat 增加可选 allowed_actions 用于 schema，Agent 同时兼容课堂文本与结构化输出；memory 保存公开观察到的灯位置；候选过滤规则对所有策略完全相同。追加源码快照，保存初轮中止状态。

迭代 3：ObservationMemory 解析任务目的地类型、暴露完成物品集合；Agent._candidate_actions 加公开探索过滤，state.allowed_actions 更新后再 decide；Event T6 检查计划与公开约束是否冲突。约束过滤不决定未知地点的选择顺序，也不使用隐藏游戏元数据。


迭代 4：ObservationMemory 的 target 提取兼容 heat/cool/clean 起始，required_processing 包含 heat 动词；light_task 仅由公开 look/examine 任务文本确定，未发现灯时探索未搜索地点。共享执行器对全部策略一致。


迭代 5：Agent._goal_violation 是共享目标守卫，被候选生成和实际执行共同调用，保证 fixed/react/event 使用相同执行器；只根据公开目标类型/成功动作记录判断。metrics 统计所有 rejected_*，不隐去目标契约拒绝。

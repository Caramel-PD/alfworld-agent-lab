# 最终交付审计清单

目标保持原范围：高分竞争力课程项目，完整真实评测、可审阅报告、现场演示、源码与实验证据。下表以当前文件与实际执行结果为依据，不把实现了核验程序当作已通过核验。

| 课程或交付要求 | 权威证据 | 核验结果 |
|---|---|---|
| 指导书1：官方ALFWorld环境、初始化/动作/观察 | 官方0.4.2包、TextWorld1.7.0、check_environment、546局reset/step原文 | 完成；采用官方文字数据下载源 |
| 指导书2：预训练小模型与基础交互 | Qwen2.5-7B-Instruct Q4_K_M；final_runtime.json；openai轨迹 | 完成，本机GPU真实运行 |
| 指导书3：明确低开销事件机制 | strategies/event_triggered.py、memory.py、方法表、160状态精确重放微基准 | 完成，无额外模型裁判 |
| 指导书4：同任务三种策略比较 | final_seen五条件各60任务；冻结manifest与source_snapshot | 完成，另含固定3/5和朴素对照 |
| 指导书5：成功率、调用、步数、推理耗时与报告 | 四套analysis CSV/JSON、Word/PDF十图、配对区间与成本分解 | 完成，真实失败未排除 |
| 指导书6：源码、实验数据、报告 | 当前源码、原始JSONL、元数据与源码快照、delivery成果 | 完成，源码、真实数据和报告均在提交ZIP |
| 至少30个seen、六类任务、同模型提示预算 | 60个seen各类10；max50、temperature0、max_tokens256；protocol_frozen_v5 | 完成，23源文件与14冻结配置匹配 |
| 热身与重试计入 | warmup单列，实际请求与失败attempts记录；严格分析审计 | 完成 |
| 创新与公平性解释 | 公开契约、计划感知、共享候选/守卫；统一短计划基线限制 | 完成，不声称文献首创 |
| unseen泛化 | final_unseen三条件各30，环境成功标志 | 完成90局，增强28/30 |
| 规则消融 | final_ablation四条件各30，配对与事件重叠分析 | 完成120局；成功标志相同，如实限制结论 |
| 阈值与重复 | sensitivity_dev三条件各12；repeat_consistency.json | 完成36局；T4未激活、30任务重复输出一致，不冒充多种子 |
| 应触发未触发、不必要触发和失败原文 | reviewed_case_notes.json整局SHA、T6子目标契约缺口、T3匹配、搜索和循环失败 | 人工逐步审阅并入报告 |
| 规则开销 | rule_benchmark.json精确重放12任务160公开状态 | 完成，调度中位1.85微秒，明确非全系统耗时 |
| 可编辑Word及PDF排版 | 最终16页；qa_manifest、PNG哈希；原生OMML、10图 | 完成，逐页实际查看；修订3页重看 |
| 离线回放与导出 | browser_qa.json、实际Edge、嵌入546局原文逐项核对 | 完成，390px无文档横向溢出，断网导出相符 |
| 一键入口与编码问题 | ASCII CRLF CMD、BOM PS1、实际根CMD两种演示和菜单测试 | 完成，中文括号路径成功 |
| 真实现场对照演示 | demo_event_20261118_123530_997与demo_react_20261118_123623_994 | 均7步成功，分别2/7calls；特选开发任务不计主表 |
| 完整原始课堂测试 | original_classroom_template.zip与原zip同SHA，两测试字节一致 | 完成；最终实际73项全部通过 |
| 数据完整性与开发隔离 | data_fingerprints.json、audit_data.py实际复验 | 完成，102任务308文件，历史调试与最终seen零重叠 |
| 最终统一核验 | results/final_verification.json实际--record运行 | 通过；包括73测试、图/文/浏览器/模型来源 |
| 验收与答辩材料 | delivery/验收说明.md、README、根先读我 | 完成，包含五分钟展示与12项问答 |
| 私密信息排除与包完整性 | 白名单package_submission；逐文件SHA与ZIP CRC | 通过；白名单、CRC、316文件SHA逐项一致，无模型/密钥/虚拟环境 |
| 干净解压复现 | 新目录、无网络只读容器、原始测试与完整数据审计、CMD | 通过；新目录无网络只读Linux审计与73测试通过，CMD菜单0退出和Status均成功 |

报告主动说明固定k=5调用更低、朴素事件主集成功更多、消融独立贡献未证实和阈值覆盖不足；不以好看演示替代整体结果。模型缓存/下载数据不装入包，新机器推理须先下载，本机环境已配置可用。


## 干净解压实际记录

已从提交ZIP解压至本机新的空目录，先核对包外SHA、ZIP CRC及SUBMISSION_MANIFEST的全部文件字节。容器使用已配置的冻结实验镜像，网络设为none，项目只读挂载，不提供数据、模型卷、GPU或本机虚拟环境。

- `python report/verify_delivery.py`：四套546局、冻结来源、真实模型记录、两种演示、浏览器与最终16页文件全部通过。
- `python -m pytest tests/ -q -p no:cacheprovider`：Linux Python3.11.18，73 passed in 0.85s。
- 解压后的根CMD `-Action Status`：546/546，四套完整结束。
- 解压后的根CMD交互输入0：全部中文菜单正常显示并退出，exit0。
- 页面QA、浏览器原局核对、真实GPU演示和模型身份记录均已完成。最终包仅排除下载数据、模型缓存与本机环境；新机器首次推理须按README安装和下载，离线看成果无需这些依赖。

本表不宣称在另一台物理机器上重跑了546局。干净目录检查证明提交包不依赖漏打包源码，正式性能来自已保存的本机真实运行。

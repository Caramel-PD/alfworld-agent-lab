# ALFWorld 智能体推理调度课程作业

研究文字家居任务中何时需要重新询问语言模型，比较逐步重规划、固定间隔、事件规则与学习型触发器的成功率和调用成本。

## 当前版本

本仓库保存当前工作目录中的代码、实验记录和交付成果。`实验题目2/alfworld_agent_lab/v7/` 包含 v7 代码、训练模型、正式实验轨迹、分析结果和服务器运行脚本，对应根目录的 [改进方案 2.0](改进方案2.0.md)。训练产物见 [v7/training](实验题目2/alfworld_agent_lab/v7/training)，评测汇总见 [v7/analysis/results.json](实验题目2/alfworld_agent_lab/v7/analysis/results.json)，逐局记录见 [v7/runs](实验题目2/alfworld_agent_lab/v7/runs)。

`revision/` 和文件名带“新版”的报告、浏览器、提交包对应已完成的 v6。v6 已完成 630 局正式与补充实验，以及训练、开发等共 768 局的官方环境逐步重放核验。报告中的实验结论属于 v6。

## 开始使用

下载或克隆整个仓库，阅读 [先读我](先读我.md)。Windows 下双击根目录的 `一键启动实验.cmd` 打开菜单。在新电脑上运行真实环境前，安装 Docker Desktop 并保持运行，通过菜单 12 准备环境、场景数据和模型。

- 菜单 14 打开离线结果浏览器。
- 菜单 15、16、17 在同一任务上演示手写、逐步与学习策略。
- 菜单 18 用保存的训练轨迹重新拟合小分类器。

Python 环境、场景数据和大模型权重由安装流程在使用者电脑上准备。技术说明与命令见 [revision/README.md](实验题目2/alfworld_agent_lab/revision/README.md)。

## 报告与证据

- [v6 实验报告 PDF](实验题目2/alfworld_agent_lab/delivery/新版实验报告.pdf) 与 [Word](实验题目2/alfworld_agent_lab/delivery/新版实验报告.docx)
- [v6 离线回放 HTML](实验题目2/alfworld_agent_lab/delivery/新版结果浏览器.html)，下载后用浏览器打开
- [三分钟演示说明](实验题目2/alfworld_agent_lab/delivery/新版验收说明.md)
- [v6 提交包](实验题目2/alfworld_agent_lab/delivery/ALFWorld新版课程作业.zip)
- [逐局统计](实验题目2/alfworld_agent_lab/revision/analysis/episodes.csv) 与 [官方环境重放记录](实验题目2/alfworld_agent_lab/revision/analysis/official_replay.json)

60 个已见任务上，v6 手写规则平均每局调用 6.48 次，完成 50 局。逐步策略调用 20.08 次，完成 56 局。报告同时说明调用节省、成功率变化、消融和学习策略的局限。

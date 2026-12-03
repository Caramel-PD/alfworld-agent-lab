# 报告与离线结果构建

本目录只做已完成实测结果的后处理，不改变智能体策略，也不调用模型。模型实验依赖与报告依赖分开，避免画图软件升级影响冻结运行。

`build_artifacts.py` 要求四套正式/补充实验全部完整，并核对冻结源码、真实任务清单与模型参数；不完整结果会被拒绝。开发预览必须使用独立目录和开发标记。

## 构建

准备含 matplotlib、python-docx 的独立 Python 环境。本文档构建实际使用 matplotlib 3.11.2、NumPy 2.4.6；模型实验容器仍使用其冻结依赖锁。将下方两个解释器路径换成实际路径：

```powershell
& $plotPython report/build_artifacts.py --document-python $documentPython
& $plotPython report/build_acceptance.py
```

本次在Codex内制作Word时，使用工作区依赖工具返回的bundled Python运行 `build_report.py`。图表使用独立绘图环境；不将额外报告依赖装入模型容器。

先运行以下无模型微基准，再构建报告：

```powershell
docker compose run --rm -T lab python report/benchmark_rules.py
```

此脚本精确重放12个开发任务，只使用已记录的动作和公开环境反馈，核对状态后计时调度与共享候选过滤。它不生成新模型性能结果。

数据完整性与调试任务隔离另可运行：

```powershell
& $plotPython report/audit_data.py
```

此命令在下载数据后核对提交包内的本地数据指纹，同时逐ID核对历史调试任务未进入最终seen评测。指纹在交付准备阶段记录，不能当作实验前预注册或官方发布校验值。原始早期mock和真实smoke轨迹保留用于审计，均不混入最终性能统计。

## 渲染与检查

本次Windows工作区的文档渲染器缺少LibreOffice，已保留实际诊断并采用独立Linux渲染镜像。`render_with_container.py` 导入规范 `render_docx.py`，只适配PDF转换后端；OOXML准备和PNG生成仍由规范渲染器完成。可通过 `CODEX_DOCX_RENDERER` 指向当前工作区的规范脚本，不能假设另一台机器的Codex路径相同。

```powershell
docker build -f report/Dockerfile -t alfworld-report-renderer:ubuntu24 report
& $documentPython report/render_with_container.py delivery/实验报告.docx --output_dir report/qa/final --emit_pdf
```

镜像同时安装Writer和Math；缺少Math会让原生Word公式在PDF中空白。渲染时只读挂载Windows字体，不控制用户的Office窗口。

另一台不使用Codex的机器，也可以用已安装LibreOffice直接将Word转为PDF，或用这个独立镜像的 `--convert-to pdf` 功能。转换完成后必须检查每一页，尤其是公式、中文、表格换页、图例和长任务ID；不能把“命令成功”当作视觉检查通过。

最终PDF从已检查的渲染输出复制到 `delivery/实验报告.pdf`。页面PNG、开发预览和诊断文件留在 `report/qa/`，不装入提交包。

## 打包

正式实验结束后，先实测两种真实模型演示，再立即记录模型运行状态到 `results/final_runtime.json`。记录应包含实际UTC时间，以及Ollama `/api/version` 的 `server`、`/api/tags` 中所用Qwen条目的 `model`、`/api/ps` 中同一条目的 `loaded_model`。这份实际查询记录用于核对最终权重digest和GPU分配，不能从协议文件复制数值假装在线查询。

逐页检查最终报告后，在 `delivery/qa_manifest.json` 记录实际检查的DOCX摘要、PDF摘要、页数、检查清单及 `all_pages_visually_inspected`。这个标记由真正的视觉检查产生，不能由构建程序自动宣称通过。

```powershell
& $plotPython report/verify_delivery.py --record
& $plotPython report/package_submission.py
```

`verify_delivery.py` 重新核对当前源码/冻结配置、四套真实轨迹、浏览器中嵌入的数据、原课堂测试、现场演示、模型运行摘要及文档审阅hash。`--record` 还实际执行回归测试，并保存输出到 `results/final_verification.json`。它只检查已有证据，不调用模型；代码校验通过不能替代人工逐页视觉审阅。

打包程序再次审计结果，并要求视觉检查摘要与最终Word一致。明确排除模型缓存、下载数据、个人服务密钥、本机虚拟环境和QA中间文件。包内 `SUBMISSION_MANIFEST.json` 提供逐文件SHA256，包外校验文件核对完整ZIP。

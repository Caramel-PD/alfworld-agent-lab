# 在 GPU 服务器上复现正式实验

正式结果在一台 Linux A40 服务器上用这些脚本跑出。模型为官方 bf16 Qwen2.5-7B-Instruct，服务端是 vLLM 0.11.0，每张卡约需 20 GB 显存。

1. 准备环境：Python 3.11，`pip install vllm==0.11.0 transformers==4.57.1 alfworld==0.4.2 openai pyyaml`。
2. 下载模型到 `models/Qwen2.5-7B-Instruct`，可以从 hf-mirror 下载，再用 `sha256sum -c Qwen2.5-7B-Instruct.sha256` 核对。
3. 下载 ALFWorld 数据（`python tools/download_data.py --data-dir data`），设置 `ALFWORLD_DATA`。
4. 先修改 `serve.sh` 和 `job.sh` 开头的工作目录。然后对每个条件运行一个任务：

```bash
bash job.sh GPU PORT NAME -- --manifest v7/manifests/seen_s0.json --policy learn_balanced --label formal
```

`job.sh` 启动一个私有的 vLLM，只绑定 127.0.0.1，跑完后关闭它。`worker.sh` 按队列依次运行这些任务。`v7/run.py` 可以断点续跑；源代码哈希一旦变化，它会拒绝写进旧目录。

5. 跑完后运行 `python -m v7.analyze` 得到 `v7/analysis/results.json`。

关键设置：structured outputs 使用 guidance 后端并开启 `disable_any_whitespace`。xgrammar 后端在本机只有约 4.7 token/s。另外 temperature 0、max_tokens 256、seed 42，每局最多 50 步。即使设置完全相同，换了显卡或批大小，vLLM 的输出也可能有极少差异。

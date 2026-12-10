# e054 · only-you · run-002

4 张 H200，种子 42。第 3972 步首次达到验证 loss 3.271993358，正式用时 140.570638 秒。合成数据预热和状态恢复另耗时 112.199907 秒，共 25 个捕图预热步骤。[本次运行日志](reference/only-you__model-e054__data-base__params-e054__run-002.txt)

## 复现

在已配置 e054 依赖的四卡 Hopper 节点上，从仓库根目录运行以下命令。本次成功环境使用支持 CUDA 13.2 的驱动。CUDA 12.8 组在首次调用 FlashAttention 扩展时报告驱动版本不足。[依赖安装说明](../README.md#准备原生环境)

```bash
python3.12 e054/run-002/launch.py --data /path/to/fineweb10B --run-dir /path/to/new-run
python3.12 e054/run-002/launch.py --verify /path/to/new-run --data /path/to/fineweb10B
```

训练从随机权重开始。合成输入用于捕获训练图和无梯度验证前向。脚本恢复模型、优化器、稀疏表、调度器及随机数状态，重建 FP8 权重，在各进程同步后、首次读取正式训练数据前开表。每次验证从原始 GPT-2 分片 `fineweb_val_000000.bin` 的起点读取；最后一个批次按各进程对应的全局偏移裁剪逐目标 loss。首次平均 loss ≤ 3.28 的验证完成时记录正式用时。

`course_log.py` 将实测预热数据和恢复项写在 Description 内，将实际启动命令写在 Command 行。从 [Code] 到 [Training] 之间，每一行都是包含 path 和 contents 的源码 JSON。参考 TXT 保留了该次实际执行的源码快照；目录中的日志生成器已包含赛后修复。

共享盘权重位于 `submissions/only-you/run-002/model`，推理入口位于 `submissions/only-you/run-002/infer.py`。在相同四卡环境中，从共享盘 run-002 目录运行：

```bash
TIKTOKEN_CACHE_DIR="$PWD/model/tiktoken-cache" python3.12 -m torch.distributed.run --standalone --nproc-per-node=4 infer.py model --prompt "Once upon a time"
```

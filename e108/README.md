# e108 双卡实测与四张 H200 启动说明

本机两张 NVIDIA L20Z，从零训练 697 步，正式用时 **29.352388 秒**，末步验证 loss **3.278203820**，独立单卡加载复测 **3.278203360**。四张 H200 尚未实测，提交时需在目标机器上重新从零训练并验证。训练模型参数 1,896,378,307，拟合张量另见 [training.txt](reference/697/training.txt)。预热及初始化 133.66 秒，已与正式计时分开。正式计时覆盖训练分片读取、索引、训练、门控拟合、验证和跨卡归约。

[优化历程和对照结果](experiments.md) · [分项计时](reference/697/validations.jsonl) · [独立复测](reference/697/replay.json)

## 单机四卡启动

从仓库根目录执行以下命令。请先激活 [e101 原生环境](../e101/README.md)，准备 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6、anvil_fa3、Rust 工具链、C++20 编译器和 tiktoken 的 GPT-2 缓存。需有充足的 CPU 和共享内存。离线环境提前缓存 Cargo.lock 依赖。只在单节点的主进程执行一次。

```bash
cd e108
export PYTHON="$(command -v python3.12)"
export DATA_PATH=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-/tmp/data-gym-cache}"
"$PYTHON" tools/verify_data.py "$DATA_PATH"
PYO3_PYTHON="$PYTHON" bash src/build_index.sh
bash run_h200.sh 697
```

脚本会检查四张 H200、保留调度器的可见设备并启动四个进程。默认写入 ../runs/e108/h200-697-时间戳-PID。可以设置 RUN_DIR 指向尚未创建的持久目录。正式跑次结束后会自动单卡复测和核对双卡参考，达标且通过核验时生成 submission/training.txt。提交前同时保留 model/、fit-state.pt、源码和日志，确认共享盘路径可读。仓库未包含权重、数据或本地编译产物。

## 对齐与排查

- 推理和验证统一将 softcap 后的 logits 乘以 1.02。这个常量来自 e106 在第二个训练分片上 625,152 个预测目标的[校准记录](metadata/calibration-e106.csv)，未用验证目标拟合。文档匹配额外使用大小写、空格等归一化的上下文及跳词模式，预测仍使用原始 GPT-2 词表。
- GPT-2 原始分片，按顺序只评测 fineweb_val_000000.bin 前 10,000,000 个 next-token 目标。验证缓冲填充至 10,002,432，末尾 2,432 项不计分。所有拟合只使用训练分片。文档内投票只引用已出现的词，遇到新文档或 512 个 token 的块边界重置。
- 每步 131,072 个 token，4 个逻辑组各 32,768 个，本机每卡两组，四卡每卡一组。只使用第 697 步的正式验证。保持 seed、候选词表、分片数和启用步数。可额外用 `"$PYTHON" tools/check_layout.py 687` 在 CPU 对照两种切分。
- `HINT_STEPS` 的字段顺序是 2、6、3。按实际启用顺序，零起始步号为二元 150、六元 400、三元 525。索引按相同顺序在正式开表后构建。四卡可能更早到达启用步，若尚未就绪会等待。优先检查 console.txt 各 rank 的 wait 和 validations.jsonl 中的 index_ready、training_hints。各线程等待会重叠，不能直接加到 wall_clock_seconds 上。
- comparison.txt 比较源码摘要、运行配置、四组输入、目标、候选词表及检索提示的 CRC、启用位置与训练 loss。若结果不同，先确认训练分片、CPU 构建线程和源码。即使上述数据一致，浮点归约差异也会影响 loss。以四卡实际跑出的 training.txt 与 replay.json 为准。
- 支持在原生环境下执行 `PYTHONPATH=src "$PYTHON" tools/check_document_keys.py` 和 `PYTHONPATH=src "$PYTHON" tools/check_neighbors.py` 检查合成样本上的前缀概率与因果性。
- 在原生环境中执行 `PYTHONPATH=src "$PYTHON" tools/check_group_scale.py` 可核对两卡与四卡的梯度缩放。
- 本机参考在 [reference/697](reference/697/)，方法和来源见 [PROVENANCE.md](src/PROVENANCE.md)。

# e088 双卡预训练竞速

**本机 2×NVIDIA L20Z 从零训练，第 710 步验证 loss 为 3.278784631，用时 30.749626 秒。** 使用课程 GPT-2 tokenizer，按原始分片顺序评测前 10,000,000 个 next-token 目标。正式用时覆盖训练语料索引构建、模型训练、门控拟合和验证。开表前的准备和合成预热合计 234.511 秒，日志记录了两张卡的状态恢复检查。[课程格式日志](reference/training.txt) · [验证记录](reference/validations.jsonl) · [预热记录](reference/warmup.json)

模型总参数为 1,900,048,323。训练采用采样输出头时，每张卡将目标分成两组，每组独立构造包含全部正例的候选词表。正式验证使用完整词表。主调度 700 步，扩展 10 步，rank 0 峰值已分配显存为 42.28 GiB。[运行配置](src/recipe.json) · [来源与许可](src/PROVENANCE.md)

独立进程重载权重并重建检索索引后，在相同 10,000,000 个目标上的 loss 为 **3.278785635**。[复测记录](reference/replay.json) · [权重及门控校验和](reference/summary.json)

## 原生环境与启动

以下命令在仓库根目录执行。参考环境为 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0、固定版本的 FA3、C++20 编译器和 Rust 1.90。PyTorch、FA3 与驱动兼容库的安装命令见 [原生环境说明](../e054/README.md#准备原生环境)。训练使用包含 103 个训练分片和 1 个验证分片的课程数据目录。离线机器需提前准备 GPT-2 的 tiktoken 缓存和 Cargo.lock 对应的依赖。

```bash
export DATA_PATH=/path/to/fineweb10B
export CUDA_VISIBLE_DEVICES=0,1
export TIKTOKEN_CACHE_DIR=/path/to/tiktoken-cache
export PYO3_PYTHON="$(command -v python)"
python tools/verify_data.py "$DATA_PATH"
python -c 'import tiktoken; tiktoken.get_encoding("gpt2")'
bash e088/src/build_index.sh
export RUN_DIR="$PWD/runs/e088/run-001"
python e088/launch.py
```

启动器创建新目录，并在 `$RUN_DIR/console.txt` 输出进度。训练完成后，神经权重和稀疏表保存在 `model/`，门控保存在 `fit-state.pt`。GitHub 提供源码、提交日志、复测记录和权重校验和。参考权重的本地共享盘目录为 `/prodcpfs/user/zhouyukai/test/tuyouhua/speedrun_2b/runs/e088-grouped-candidates/20261211-153012-187230`。[权重清单与 SHA-256](reference/checkpoint-config.json)

## 复测并生成提交日志

在同一个原生环境执行。复测只需一张 GPU，会读取原始训练分片重建检索索引，核对验证分片 SHA-256，并从保存的权重生成文本。最后一条命令将本次源码、逐步 loss 和实测时间打包为课程要求的 `training.txt`。

```bash
export PYTHONPATH="$HOME/.cache/tuyouhua/anvil-fa3:${PYTHONPATH:-}"
RUNTIME=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$HOME/.cache/tuyouhua/compat13/unpacked/usr/local/cuda-13.0/compat:$RUNTIME/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
CUDA_VISIBLE_DEVICES=0 python "$RUN_DIR/source/infer.py" \
  --model-dir "$RUN_DIR/model" --data "$DATA_PATH" \
  --val-file "$DATA_PATH/fineweb_val_000000.bin" \
  --prompt "Once upon a time" --max-new-tokens 1 --report "$RUN_DIR/replay.json"
python e088/course_log.py "$RUN_DIR" "$RUN_DIR/submission/training.txt"
```

## 启智四卡对照

4 × H200、每卡一组、全局四组的第 710 步 val loss 为 **3.288582439**，正式开训至验证结束耗时 **20.579620 秒**，未达到 3.28。[三组实测对照、差异分析与四卡源码补丁](reference/qizhi-4xh200-710-g1/README.md)

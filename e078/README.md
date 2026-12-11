# e078 双卡预训练竞速

**32.076228 秒，验证 loss 3.274925776。** 在两张 NVIDIA L20Z 上从零训练，第 735 步完成唯一一次正式验证。使用课程 GPT-2 tokenizer 和原始验证分片，按顺序计算前 10,000,000 个 next-token 预测目标。正式用时包含训练语料索引构建、模型训练、门控拟合和最终验证。开表前准备和合成预热另用 297.821 秒，执行了模型、优化器及随机状态恢复。[课程格式日志](reference/training.txt) · [正式验证](reference/validations.jsonl) · [预热记录](reference/warmup.json)

模型有 11 层，主干宽度为 512。双卡稀疏 n-gram 表有 6,701,056 行，每行 256 维，查表后经共享的可训练线性投影升至 512 维。稀疏表含 1,715,470,336 个参数，连同 184,709,059 个稠密参数共 1,900,179,395 个。使用 sub7 的复制头与计数门控、sub6 的 FP8 训练内核及优化器融合，按步数执行 725 个主调度步和 10 个扩展步。rank 0 的峰值已分配显存为 41.52 GiB。[来源与许可](src/PROVENANCE.md) · [运行配置](src/recipe.json)

独立进程重载权重并重建检索索引后，在相同 10,000,000 个目标上的 loss 为 **3.274925883**。[复测记录](reference/replay.json) · [权重及门控校验和](reference/summary.json)

## 原生环境与启动

以下命令在仓库根目录执行。参考环境为 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0、固定版本的 FA3、C++20 编译器和 Rust 1.90。PyTorch、FA3 与驱动兼容库的安装命令见 [原生环境说明](../e054/README.md#准备原生环境)。训练使用包含 103 个训练分片和 1 个验证分片的课程数据目录。离线机器需提前准备 GPT-2 的 tiktoken 缓存和 Cargo.lock 对应的依赖。

```bash
export DATA_PATH=/path/to/fineweb10B
export CUDA_VISIBLE_DEVICES=0,1
export TIKTOKEN_CACHE_DIR=/path/to/tiktoken-cache
export PYO3_PYTHON="$(command -v python)"
python tools/verify_data.py "$DATA_PATH"
python -c 'import tiktoken; tiktoken.get_encoding("gpt2")'
bash e078/src/build_index.sh
export RUN_DIR="$PWD/runs/e078/run-001"
python e078/launch.py
```

启动器创建新目录，并在 `$RUN_DIR/console.txt` 输出进度。训练完成后，神经权重和稀疏表保存在 `model/`，门控保存在 `fit-state.pt`。GitHub 提供源码、提交日志、复测记录和权重校验和。参考权重的本地共享盘目录为 `/prodcpfs/user/zhouyukai/test/tuyouhua/speedrun_2b/runs/e078-projected-rows/20261211-144743-189675`。[权重清单与 SHA-256](reference/checkpoint-config.json)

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
python e078/course_log.py "$RUN_DIR" "$RUN_DIR/submission/training.txt"
```

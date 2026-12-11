# e064 双卡预训练竞速

**39.337 秒，验证 loss 3.257886586。** 跑次 `20261211-114309-568291` 在两张 NVIDIA L20Z 上从随机权重开始训练，第 820 步完成唯一一次正式验证。按原始 GPT-2 分片顺序累计前 10,000,000 个 next-token 预测目标。独立进程重载权重、重建索引后得到 3.257886914。正式时间包含建索引、训练、门控拟合和验证。开表前的准备与合成预热另用 218.125 秒。[下载 training.txt](reference/training.txt) · [原始验证](reference/validations.jsonl) · [独立复测](reference/replay.json)

此版本从课程 sub7 的四卡实现移植，保留训练时的检索提示、可学习的文档复制头和按上下文拟合的概率门控。双卡版在两个 GPU 间交错分配 3,350,528 行稀疏表，扩大每卡候选词表以容纳全部正例。主干为 11 层、512 维，神经网络和嵌入表合计 1,900,048,323 个参数。训练运行 810 个主调度步及 10 个扩展步。[来源与许可](src/PROVENANCE.md) · [训练配置](src/recipe.json) · [逐步 loss](reference/training_lines.txt)

## 原生环境与启动

以下命令在仓库根目录执行。参考环境为 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0、固定版本的 FA3、C++20 编译器和 Rust 1.90。PyTorch、FA3 与驱动兼容库的安装命令见 [原生环境说明](../e054/README.md#准备原生环境)。训练使用包含 103 个训练分片和 1 个验证分片的课程数据目录。离线机器需提前准备 GPT-2 的 tiktoken 缓存和 Cargo.lock 对应的依赖。

```bash
export DATA_PATH=/path/to/fineweb10B
export CUDA_VISIBLE_DEVICES=0,1
export TIKTOKEN_CACHE_DIR=/path/to/tiktoken-cache
export PYO3_PYTHON="$(command -v python)"
python tools/verify_data.py "$DATA_PATH"
python -c 'import tiktoken; tiktoken.get_encoding("gpt2")'
bash e064/src/build_index.sh
export RUN_DIR="$PWD/runs/e064/run-001"
python e064/launch.py
```

启动器创建新目录，并在 `$RUN_DIR/console.txt` 输出进度。训练完成后，神经权重和稀疏表保存在 `model/`，门控保存在 `fit-state.pt`。GitHub 提供源码、提交日志、复测记录和权重校验和。参考权重的本地共享盘目录为 `/prodcpfs/user/zhouyukai/test/tuyouhua/speedrun_2b/runs/e064-cplm-dual/20261211-114309-568291`。[权重清单与 SHA-256](reference/checkpoint-config.json)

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
python e064/course_log.py "$RUN_DIR" "$RUN_DIR/submission/training.txt"
```

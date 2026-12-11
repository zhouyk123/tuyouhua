# e060 双卡预训练竞速

可直接交付的 [training.txt](reference/training.txt) 来自跑次 `20261211-100620-954065`。两张 NVIDIA L20Z 从随机初始化训练 1,961,377,267 个参数，第 1,608 步在课程指定的 10,000,000 个 next-token 目标上首次测得 **val loss 3.2781740863**，开训至验证结束 **114.338548 秒**。保存权重后，独立进程重载复测得到 **3.2781774959**。[正式验证](reference/validations.jsonl) · [复测结果](reference/verification.json)

模型将神经网络与基于训练语料的因果后缀检索相结合。相同验证中，单独使用神经网络的 loss 是 3.433341。分词使用 GPT-2，验证保持原始分片顺序。合成数据预热用了 164.480 秒，恢复状态后开表；对 103 个训练分片建立索引的 48.215 秒与正式训练重叠，已计入 114.339 秒。[运行摘要](reference/summary.json) · [预热记录](reference/warmup.json) · [建索引记录](reference/retrieval.json)

## 启动与交付

在仓库根目录操作。原生 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0 和固定版本的 FA3 扩展可按 [e054 环境说明](../e054/README.md#准备原生环境) 安装。后缀索引还需要支持 OpenMP 的 C++17 编译器及约 26 GiB 可用的 `/dev/shm`。准备课程原始的 103 个训练分片和 1 个验证分片，然后启动双卡训练。

```bash
export FINEWEB_DIR=/path/to/fineweb10B
python tools/verify_data.py "$FINEWEB_DIR"
export CUDA_VISIBLE_DEVICES=0,1
RUN="$PWD/runs/e060-001"
python e060/launch.py --data "$FINEWEB_DIR" --run-dir "$RUN"
```

启动器创建新的运行目录。训练期间可在另一个终端用 `tail -f runs/e060-001/console.txt` 查看进度。成功结束后，该目录的 `training.txt` 可用于交付。文件内记录运行时的显卡信息、实际源码与配置、每步 loss、验证结束时间和退出状态。训练数据、权重保存在运行机器上。参考权重所在的共享目录为 `/prodcpfs/user/zhouyukai/test/tuyouhua/speedrun_2b/runs/e060-short-schedule/20261211-100620-954065`。

## 重载复测与推理

用两张卡重新验证保存的权重，结果写入运行目录的 `verification.json`。推理同样依赖训练分片，以便重建后缀索引。离线环境可将 `TIKTOKEN_CACHE_DIR` 指向已有的 GPT-2 tokenizer 缓存。

```bash
python e060/launch.py --data "$FINEWEB_DIR" --verify "$RUN"
export DATA_PATH="$FINEWEB_DIR"
RUNTIME=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$HOME/.cache/tuyouhua/compat13/unpacked/usr/local/cuda-13.0/compat:$RUNTIME/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
python -m torch.distributed.run --standalone --nproc-per-node=2 "$RUN/source/infer.py" "$RUN" --prompt "Once upon a time" --tokens 6
```

[原始训练入口](src/train_gpt.py) · [推理入口](src/infer.py) · [来源说明](src/PROVENANCE.md) · [逐步训练 loss](reference/train_losses.jsonl)

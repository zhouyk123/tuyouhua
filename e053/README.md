# e053 双卡预训练竞速

两张 NVIDIA L20Z 从随机初始化训练 **1,823,818,890 个参数**，第 **2,500 步**首次测得完整验证 loss **3.279128018**，用时 **569.49 秒**。重新启动两个进程，加载稠密权重和两份 trigram 分片，按验证文件的绝对偏移独立读取全部 **10,420,224** 个目标，复现了相同的 loss。[训练日志](reference/training.txt) · [验证记录](reference/validations.jsonl) · [汇总](reference/summary.json) · [复测结果](reference/verification.json)

| 优化器步数 | 累计训练 token | 完整验证 loss | 开训至验证结束 |
|---:|---:|---:|---:|
| 2,400 | 613,416,960 | 3.294719 | 528.40 秒 |
| 2,460 | 637,009,920 | 3.284927 | 552.34 秒 |
| 2,500 | 652,738,560 | 3.279128 | 569.49 秒 |

正式时钟包含数据读取、训练和三次验证。开训前另用 84.01 秒在合成 token 和一次性权重上预编译并重新建模，随后从头创建训练数据游标。保存权重发生在达标验证之后。日志记录的 rank 0 峰值 allocated 为 54.35 GiB。[环境与计时参数](reference/manifest.json)

## 准备环境和数据

在仓库根目录用原生 Linux 环境运行。实测环境为 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0、NumPy 1.26.4。启动器启动两个 NCCL 进程，每卡一个。选用支持 FP8 和所列 FA3 内核的 Hopper GPU。

~~~bash
git clone https://github.com/zhouyk123/tuyouhua.git
cd tuyouhua
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 huggingface_hub

export CUDA_VISIBLE_DEVICES=0,1
export E051_FA3_PATH="$HOME/.cache/tuyouhua-fa3/build/torch210-cxx11-cu128-x86_64-linux"
hf download varunneal/flash-attention-3 --revision de87b9b5af06dd9984df595bef90b2eba44b181a \
  --include 'build/torch210-cxx11-cu128-x86_64-linux/flash_attention_3/*' \
  --local-dir "$HOME/.cache/tuyouhua-fa3"
PYTHONPATH="$E051_FA3_PATH" python -c 'import torch, triton, flash_attention_3; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.device_count() == 2'
~~~

已有相同版本的本机环境可以直接使用。参考机器的 `E051_FA3_PATH` 为 `/root/.cache/tuyouhua/fa3-de87b9b5`，该目录直接包含 `flash_attention_3/`。

设置课程 FineWeb GPT-2 二进制数据目录。有数据时直接执行校验，首次准备可运行下载命令。完整数据含 103 个训练分片和一个验证分片。

~~~bash
export FINEWEB_DIR="$PWD/data/fineweb10B"
# 首次准备数据时执行
python tools/download_data.py "$FINEWEB_DIR"
python tools/verify_data.py "$FINEWEB_DIR"
~~~

## 启动和复测

以下命令使用新的输出目录。两步短测会执行两次真实更新和一次完整验证，首次运行需要编译。正式运行会在固定步数验证，首次低于 3.28 即保存权重并退出。

~~~bash
python e053/launch.py --data "$FINEWEB_DIR" --run-dir runs/e053-smoke --steps 2
python e053/launch.py --data "$FINEWEB_DIR" --run-dir runs/e053-001
~~~

参考环境中，发布入口两步短测的 train loss 分别为 16.97053146、16.86194038，第 2 步完整验证 loss 为 9.147214。正式训练的前两步记录可直接逐项对照。

另开终端可以跟踪运行。达标后执行独立复测，结果写入运行目录中的 `verification.json`。

~~~bash
tail -f runs/e053-001/training.txt
# 退出 tail 后执行
python e053/launch.py --data "$FINEWEB_DIR" --verify runs/e053-001
~~~

参考权重位于共享盘。目录中包含 `model.pt`、`rows-0.pt`、`rows-1.pt`、运行源码和元数据。可访问共享盘的机器可以直接执行下列命令。迁移时复制整次运行目录，并将 `--data` 指向目标机器上的课程分片。

~~~bash
RUN=/prodcpfs/user/zhouyukai/test/tuyouhua/speedrun_2b/runs/e053-paired-ema/20261210-113300-852463
CHECKSUMS="$PWD/e053/reference/checkpoints.sha256"
(cd "$RUN" && sha256sum -c "$CHECKSUMS")
python e053/launch.py --data "$FINEWEB_DIR" --verify "$RUN"
~~~

## 按步数调度

主训练计划 2,520 步，另有 40 个扩窗步。每步累积两个微批。完整验证计划在 2,400、2,460、2,500、2,520 和 2,560 步结束后进行。

| 优化器步数（从 1 开始） | 每卡每微批 token | 每步全局 token | 训练输出词表 |
|---|---:|---:|---|
| 1–840 | 32,768 | 131,072 | 16,384 候选 |
| 841–1,260 | 65,536 | 262,144 | 24,576 候选 |
| 1,261–1,680 | 65,536 | 262,144 | 完整输出头 |
| 1,681–2,520 | 98,304 | 393,216 | 完整输出头 |
| 2,521–2,560（扩窗） | 98,304 | 393,216 | 完整输出头 |

主干为 11 层、宽 768，使用 FP8 输出头、分阶段多 token 预测、NorMuon/Adam 和按行更新的 10,000,000 × 128 trigram 表。主阶段进度达到约 45% 时开始学习率衰减，达到 72% 后每四步更新一次稠密参数 EMA，衰减为 0.90。验证采用稠密 EMA 权重和当前稀疏表，对原始 50,257 词计算下一 token 交叉熵。早期训练日志含多目标和候选词表损失，应使用完整验证列比较模型质量。[训练实现](src/race.py) · [上游代码来源和许可证](PROVENANCE.md)

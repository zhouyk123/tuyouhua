# e047 · 按步数调度的预训练竞速

e047 在单机两张 NVIDIA L20Z 上从零训练，总参数 **1,963,155,990**。参考运行第 **4,150 步**首次测得完整验证 loss **3.276866**，开训至验证结束共 **18 分 38.84 秒**，包含三次完整验证。重载权重后复现同一结果，固定训练集前缀 loss 为 **3.291307**。[逐次验证](reference/validations.jsonl) · [运行汇总](reference/summary.json) · [独立复测](reference/verification.json)

## 1. 准备原生环境

以下命令从仓库根目录执行。参考环境使用 Linux、Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0、FlashAttention 2.8.3 和 Liger Kernel 0.8.0。每张 GPU 均需支持这里使用的 CUDA FP8 矩阵乘和 FlashAttention 2，并支持 NCCL 通信。参考运行每卡训练峰值 allocated 约 48.4 GiB，reserved 最高约 61.2 GiB。给正式运行的输出目录预留至少 35 GiB，数据空间另计。

~~~bash
git clone https://github.com/zhouyk123/tuyouhua.git
cd tuyouhua
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 PyYAML==6.0.3 liger-kernel==0.8.0 packaging ninja setuptools wheel psutil
python -m pip install --no-build-isolation flash-attn==2.8.3
export CUDA_VISIBLE_DEVICES=0,1
python -c 'import torch, flash_attn, triton, liger_kernel; print(torch.__version__, torch.version.cuda, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.device_count() in (2, 4) and torch.distributed.is_nccl_available()'
~~~

已有匹配环境可直接激活并选择 GPU。若 FlashAttention 需要从源码编译，请准备与 PyTorch 匹配的 CUDA 12.8 工具链（含 nvcc）和 C++ 编译器。

## 2. 准备 FineWeb 数据

使用课程 FineWeb 10B GPT-2 二进制分片，词表为 50,257。已有数据时，将 `FINEWEB_DIR` 设为直接包含 `fineweb_train_000001.bin` 和 `fineweb_val_000000.bin` 的目录，直接执行校验命令即可。

~~~bash
export FINEWEB_DIR="$PWD/data/fineweb10B"
# 仅在缺少数据时下载，约 20.71 GB
python tools/download_data.py "$FINEWEB_DIR"
python tools/verify_data.py "$FINEWEB_DIR"
~~~

完整数据应通过 104 个分片的头部和 SHA-256 校验。训练只读 train 分片。完整验证固定取验证分片前 10,420,224 个目标 token，序列长度 2,048。

## 3. 启动训练

先用两步短测检查本机的 FP8 输出头、梯度和双卡训练。短测最后验证一批（49,152 个目标 token），跳过权重保存。本机实测前两步 train loss 依次为 10.681667 和 10.592900。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 python e047/launch.py --data "$FINEWEB_DIR" --run-dir runs/e047-smoke --smoke
~~~

正式竞速执行下行。每次指定新的输出目录。启动器先做输出头数值检查，再通过 torchrun 为每张卡启动一个训练进程，并保存实际使用的源码和配置。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 python e047/launch.py --data "$FINEWEB_DIR" --run-dir runs/e047-001
~~~

在单机 4 张 H200 上从零训练，启动器会按卡数折算每卡微批。序列长度为 2,048，梯度累积为 1。

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python e047/launch.py --gpus 4 --data "$FINEWEB_DIR" --run-dir runs/e047-h200
~~~

| 优化器步数（含两端） | 两卡每卡序列 | 四卡每卡序列 | 每步全局 token |
|---|---:|---:|---:|
| 1–940 | 32 | 16 | 131,072 |
| 941–1,879 | 48 | 24 | 196,608 |
| 1,880–4,400 | 64 | 32 | 262,144 |

另开终端可查看对应运行目录中的训练日志。

~~~bash
tail -f runs/e047-001/training.txt
~~~

第 1,880 步起，有注意力的层扩窗至 2,048。输出头采用 FP8 和完整词表，主干使用 BF16。前段混合未来 token 的预测目标，`metrics.jsonl` 分别记录混合训练 loss 和下一词 CE。第一次完整验证安排在第 3,650 步，达到阈值后停训保存。当前配方最多训练 4,400 步。第 2,129 步学习率首次降低，随后按步线性退火。EMA 从第 2,209 步启用，每 4 步更新一次，首次更新为第 2,212 步。训练日志中的秒数用于衡量竞速成绩。文首和 reference/ 中的达标成绩来自原墙钟调度版本，新配方尚未实跑。[完整配置](config.yaml)

## 4. 重载检查点并复测

正式训练完成后，保留整个运行目录和数据路径。以下命令重载稠密权重和各卡的记忆表分片，在完整验证集与等长的固定训练前缀上复算下一词 loss。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 python -m torch.distributed.run --standalone --nproc-per-node=2 e047/verify.py runs/e047-001
# 对应上面的四卡运行
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=2 python -m torch.distributed.run --standalone --nproc-per-node=4 e047/verify.py runs/e047-h200
~~~

| 运行目录中的文件 | 用途 |
|---|---|
| `preflight.txt`、`training.txt` | 输出头检查和训练日志 |
| `metrics.jsonl`、`validations.jsonl` | 逐步训练指标、完整验证 loss 和累计秒数 |
| `summary.json`、`verification.json` | 达标时间和独立复测结果 |
| `checkpoints/dense.pt`、`checkpoints/rows-rank<rank>.pt` | 稠密模型、优化器状态和各卡的记忆表分片 |

[reference/](reference/) 收录达标运行的日志和结果。约 30 GiB 的检查点由正式训练命令在本地生成。

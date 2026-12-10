# e054 双卡预训练竞速

**四卡课程跑次 run-002** 在 4×H200 上完成，按原序评测前 10,000,000 个预测目标，第 3,972 步首次达标，loss 为 **3.271993358**，正式用时 **140.570638 秒**。 [代码与运行记录](run-002/README.md)

两张 NVIDIA L20Z 从随机初始化训练 **1,961,377,267 个参数**，在第 3,972 步首次测得完整验证 loss **3.268923142**，用时 **279.875 秒（4 分 39.87 秒）**。新进程从保存的权重重建完整 n-gram 表，按原始分片偏移独立读取全部 10,420,224 个目标，得到 **3.268918837**，绝对差 0.000004305。相同两卡上 e053 的达标时间为 569.489 秒，e054 将正式用时缩短了 50.9%。[逐次验证](reference/validations.jsonl) · [独立复测](reference/verification.json) · [e053 实测](../e053/README.md)

| 完成步数 | 累计训练 token | 完整验证 loss | 正式累计秒 |
|---:|---:|---:|---:|
| 3,610 | 481,689,600 | 3.340006 | 237.34 |
| 3,820 | 519,634,944 | 3.305588 | 260.64 |
| 3,932 | 537,985,024 | 3.292486 | 274.13 |
| 3,972 | 542,572,544 | 3.268923 | 279.87 |

正式计时从首次读取真实训练数据之前开始，一直计到达标验证结束，涵盖四轮完整验证。根据运行目录和日志时间戳估算，本次进程启动及合成数据预热另用了约 284 秒，从启动到达标约 **9 分 23 秒**。保存权重在验证结束后进行。rank 0 的 PyTorch 峰值 allocated 为 35.25 GiB。这是一次种子 42 的训练记录。[计时估算](reference/launch_timing.json) · [训练输出](reference/training.txt) · [逐步训练 loss](reference/train_losses.jsonl)

## 准备原生环境

以下命令在仓库根目录执行。参考环境为 Linux x86-64、Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6.0、CUDA 12.8 开发头文件和支持混合头宽 FA3 的 Hopper GPU。CE 内核在本机运行时编译，`CUDA_HOME` 指向含 `include/cuda_bf16.h` 的工具链。

~~~bash
git clone https://github.com/zhouyk123/tuyouhua.git
cd tuyouhua
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 tiktoken==0.13.0 nvidia-cuda-runtime==13.0.96 huggingface_hub
export CUDA_HOME=/usr/local/cuda
test -f "$CUDA_HOME/include/cuda_bf16.h"
~~~

混合 Q/K/V 头宽使用固定版本的 FA3 扩展。下载后将构建目录链接为代码使用的 Python 包名。导入时会核验扩展的 SHA-256。

~~~bash
CACHE="$HOME/.cache/tuyouhua"
BUILD=build/torch-stable-abi29-cu128-x86_64-linux
mkdir -p "$CACHE/anvil-fa3"
hf download devenpzak/flash-attn3-12864 --revision 64c1e6d1f2780e7931839f41426ddcdb564a7cb9 \
  --include "$BUILD/*" --local-dir "$CACHE/fa3-pinned"
# 已安装相同构建的机器可以直接复用现有包
if [ ! -e "$CACHE/anvil-fa3/anvil_fa3" ]; then
  ln -s "$CACHE/fa3-pinned/$BUILD" "$CACHE/anvil-fa3/anvil_fa3"
fi
~~~

参考机器使用 R535 驱动，通过 NVIDIA 的 CUDA 13 前向兼容库加载扩展。下列命令对应 Ubuntu 22.04 x86-64，将库解包到用户目录。驱动已原生支持该 CUDA 13 扩展的机器可跳过此步。启动器为子进程配置库搜索路径。

~~~bash
mkdir -p "$CACHE/compat13"
curl -fL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-13-0_580.196.11-1ubuntu1_amd64.deb \
  -o "$CACHE/compat13/compat.deb"
echo "a5be2f03bd67550f7264e6b44863c5252d3e9be82bbfefe504a73ee389990aa2  $CACHE/compat13/compat.deb" | sha256sum -c -
dpkg-deb -x "$CACHE/compat13/compat.deb" "$CACHE/compat13/unpacked"
~~~

## 启动、跟踪与复测

使用课程原始 FineWeb GPT-2 分片。已有数据时将变量指向包含 .bin 文件的目录，直接校验。完整数据包含 103 个训练分片和 1 个验证分片。

~~~bash
export FINEWEB_DIR="$PWD/data/fineweb10B"
# 首次准备数据时执行
python tools/download_data.py "$FINEWEB_DIR"
python tools/verify_data.py "$FINEWEB_DIR"

export CUDA_VISIBLE_DEVICES=0,1
RUN="$PWD/runs/e054-001"
python e054/launch.py --data "$FINEWEB_DIR" --run-dir "$RUN"
~~~

启动器创建全新的运行目录，并在其中保存训练源码、配置和日志。另开终端可跟踪预热、训练及验证进度。

~~~bash
tail -f runs/e054-001/training.txt
~~~

达标后使用新进程复测。训练和复测均使用原始 50,257 词表计算完整验证的下一词交叉熵。复测会校验验证分片 SHA-256，并保存 verification.json。

~~~bash
python e054/launch.py --data "$FINEWEB_DIR" --verify "$RUN"
~~~

共享盘上的参考权重可直接复测。向其他机器迁移时复制整个运行目录，数据路径可重新指定。GitHub 保存源码、日志、校验和及复测结果，约 3.7 GiB 的权重保存在共享盘。

~~~bash
RUN=/prodcpfs/user/zhouyukai/test/tuyouhua/speedrun_2b/runs/e054-anvil-dual/20261210-122549-670203
SUMS="$PWD/e054/reference/checkpoints.sha256"
(cd "$RUN" && sha256sum -c "$SUMS")
python e054/launch.py --data "$FINEWEB_DIR" --verify "$RUN"
~~~

## 训练配方

11 层、宽 768 的主干使用混合头宽 FA3、FP8 投影、ANVIL 优化器和 CUDA Graph。两卡按行分片的 bigram/trigram 哈希表共 2,162,688 × 768，在训练中预取并合并行更新。前期使用逐步扩大的候选词表训练，最后使用完整输出头。全程训练目标为下一 token。验证使用原始验证分片的连续前缀，每行 2,048 个输入，并保留文档边界。[训练实现](src/train_gpt.py) · [上游来源](PROVENANCE.md) · [MIT 许可证](LICENSE)

主调度参数为 3,900 步，另加 52 个增长步及 20 个扩窗步。按阶段，每步两卡全局 token 数依次为 65,536、131,072、196,608、163,840、65,536。最终验证采用末段权重平均和扩窗。这些变化一起生效，单项收益尚未做消融。[配置](src/track_1_short/config.py) · [末段权重平均](src/track_1_short/tail_average.py) · [达标运行汇总](reference/summary.json)

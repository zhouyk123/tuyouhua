# tuyouhua

**e108 双卡达标用时 29.352 秒。** 2×L20Z 从零训练 697 步，验证 loss 为 3.278204，独立重载复测为 3.278203。四张 H200 尚未实测。[四卡启动说明](e108/README.md) · [双卡训练日志](e108/reference/697/training.txt) · [e102 至 e108 实验复盘](e108/experiments.md)

[两卡预训练竞速复盘：从输出层优化到 30.750 秒达标](docs/pretraining-speedrun-retrospective.md)

**e101 双卡与四卡迁移** 见 [4×H200 启动说明](e101/README.md)。2×L20Z 实测 [710 步](e101/reference/710/training.txt) 用时 32.039 秒，验证 loss 3.278283。[760 步](e101/reference/760/training.txt) 用时 33.977 秒，验证 loss 3.267232。建议首次上四卡先跑 760 步。

**双卡 e088** 在 2×L20Z 上训练 710 步，首次验证 loss **3.278784631**，正式用时 **30.750 秒**。[训练日志](e088/reference/training.txt) · [启动与复测](e088/README.md)

**双卡 e078** 在 2×L20Z 上从零训练，第 735 步完成前 10,000,000 个预测目标的验证，loss **3.274925776**，正式用时 **32.076 秒**。[训练日志](e078/reference/training.txt) · [启动与复测](e078/README.md)

**双卡 e064** 来自 sub7 的双卡移植。2×L20Z 从零训练，第 820 步在原始验证分片前 10,000,000 个预测目标上取得 loss **3.257886586**，正式用时 **39.337 秒**。独立重载复测为 3.257886914。[提交日志](e064/reference/training.txt) · [启动与复测](e064/README.md)

**双卡 e060** 在 2×L20Z 上从零训练。第 1,608 步完成前 10,000,000 个预测目标的验证，loss **3.278174086**，正式用时 **114.339 秒**。[课程提交日志](e060/reference/training.txt) · [复现说明](e060/README.md)

**四卡课程跑次 run-002** 在 4×H200 上完成，按原序评测前 10,000,000 个预测目标，第 3,972 步首次达标，loss 为 **3.271993358**，正式用时 **140.570638 秒**。 [代码与运行记录](e054/run-002/README.md)

**两卡 e054** 在 2×L20Z 上从零训练 19.61 亿参数，第 3,972 步完整验证 loss **3.268923**，正式用时 **279.87 秒（4 分 39.87 秒）**。独立重载复测为 3.268919。安装、启动、计时范围及逐步结果见 [e054 复现说明](e054/README.md)。

**两卡 e053** 在 2×L20Z 上从零训练 18.24 亿参数，第 2,500 步完整验证 loss 为 **3.279128**，正式用时 **569.49 秒（9 分 29 秒）**。独立重载完整权重复现了该结果。启动命令、数据准备、分阶段全局 token 数及按步验证记录见 [e053 复现说明](e053/README.md)。

**两卡 e047** 在 2×L20Z 上从零训练 19.63 亿参数，第 4,150 步完整验证 loss 为 **3.276866**，累计 **18 分 38.84 秒**。原生环境安装、两步短测、正式训练和检查点复测见 [e047 启动说明](e047/README.md)。

在一台四卡 NVIDIA GPU 服务器上从零训练一个 526,576,642 参数的因果语言模型。默认实验使用 12 层主干、bigram/trigram 记忆和 Muon + AdamW。仓库提供训练、验证、推理、GPT-2 tokenizer 和可选的输出层重算短测。无需预训练权重。FineWeb 数据、历史日志和模型权重不随仓库分发。

## 1. 准备服务器

基准环境为单机 4×H200、Linux x86-64、Python 3.12 和 NVIDIA PyTorch 25.06。建议使用已有 CUDA、NCCL、编译工具和 PyTorch 的训练镜像。若服务器支持 NVIDIA Container Toolkit，可从宿主机启动：

```bash
git clone https://github.com/zhouyk123/tuyouhua.git
cd tuyouhua
docker run --rm -it --gpus all --shm-size=32g \
  -v "$PWD:/work/tuyouhua" -w /work/tuyouhua nvcr.io/nvidia/pytorch:25.06-py3 bash
```

以下命令都在仓库根目录执行。已有合适镜像或集群容器时，可跳过 Docker 步骤。若数据在仓库外，请把数据盘也挂进容器。

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.device_count()); assert torch.cuda.device_count() >= 4 and torch.distributed.is_nccl_available() and torch.cuda.is_bf16_supported()'
```

## 2. 准备并核验 FineWeb

若已有课程分片，直接将 `FINEWEB_DIR` 设为包含 `.bin` 的目录，无需复制或重新下载。以下为仓库内的默认位置：

```bash
export FINEWEB_DIR="$PWD/data/fineweb10B"
# 仅当缺少数据时执行。需要 curl 和约 20.71 GB 可用写入配额，另留训练输出空间。
python tools/download_data.py "$FINEWEB_DIR"
# 已有数据也应执行此行
python tools/verify_data.py "$FINEWEB_DIR"
```

下载器优先访问 [Hugging Face 数据集](https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/tree/889765ea1f903759787add96995d81171b632d0c)，失败后尝试同一版本的 hf-mirror。中断可重新执行，下载器在单个分片通过 SHA-256 后才把临时文件改为正式文件名。

**怎样判断数据完全一致？** 校验器读取随仓库提供的 `metadata/course.sha256`，该清单由课程原盘分片逐个计算。它检查文件名集合、1024 字节分片头、uint16 数据长度和每个文件的 SHA-256。完整匹配应输出：

```text
PASS: 104 course shards, 20,710,754,582 bytes; headers and SHA-256 match.
```

训练分片为 `fineweb_train_000001.bin` 至 `fineweb_train_000103.bin`。验证仅用 `fineweb_val_000000.bin` 前 10,420,224 个目标 token。缺片、多余的 .bin 或哈希不符都会使校验失败。只有部分分片时不能宣称通过全量一致性检查。

## 3. 检查并启动训练

```bash
python src/check.py
python -m torch.distributed.run --standalone --nproc-per-node=4 src/check.py --four-rank
bash src/formal.sh ctx-001
```

前两条是 CPU 小模型与四进程 Gloo 检查，可在分配 GPU 前完成。第三条才启动四卡训练。每次使用新的运行名；启动脚本不覆盖同名目录。它会保存运行源码、tokenizer 和启动日志。训练只读取 `fineweb_train_*.bin`。

| 阶段 | 每卡批量 × 长度 | 学习率 |
|---|---|---|
| 第 1–1000 步 | 48 × 1024 | 前 50 步预热，随后保持峰值 |
| 第 1001–2000 步 | 24 × 2048 | 保持峰值 |
| 第 2001–4400 步 | 24 × 2048 | 线性退火至峰值的 5% |

四卡每步共 196,608 token，种子 42。Muon 峰值学习率 0.02，记忆表 0.01，输出层 0.001，其余 AdamW 参数 0.0004。验证始终使用长度 2048。首次验证在第 1000 步，验证 loss ≤ 3.34 后每 100 步检查；≤ 3.28 时保存并停止，否则在第 4400 步保存最终权重。

```bash
tail -f runs/ctx-001/training.txt
# 训练完成后，在仓库根目录运行
python runs/ctx-001/infer.py --model-dir runs/ctx-001 --prompt 'Hello' --max-new-tokens 32
```

`result.jsonl` 存放各次验证，`result.json` 是最终记录，`result.pt` 是对应权重。产出均位于该次运行目录。

## 换服务器后做 100 / 500 步 loss 对照

完成环境和数据校验后，在仓库根目录任选一条运行。建议先做 100 步。

```bash
bash cases/run.sh 100
bash cases/run.sh 500
```

两组都用四张 GPU 从种子 42 独立启动，沿用正式训练前缀的每卡 48 × 1024、数据顺序、50 步预热和优化器。短跑只核对训练 loss，不做完整验证或保存权重。参考文件 `cases/ctx1024-reference.csv` 逐步摘自课程四卡 H200 的 `shallow-ctx1024-1209a/training.txt`。该次第 100 步和第 500 步训练 loss 分别为 5.76534033 和 4.37394619。正式训练首次完整验证在第 1000 步，历史 val_loss 为 4.009254839060。

脚本会保存原始日志，并比较第 81–100 步的平均训练 loss。500 步用例还比较第 481–500 步。每个窗口的绝对差不超过 0.05 则输出 PASS。这个容差用于排查迁移问题，尚未用多次独立重跑校准。超出时先核对数据哈希、GPU 数、软件版本和训练配置。

## 可选吞吐短测

```bash
bash benchmarks/head-checkpoint/run.sh head-bench-001
```

同一节点依次测试开启和关闭词表输出层的梯度检查点，每卡 24×2048，每组预热 20 步、计量 100 步。比较 `runs/head-bench-001/on.json` 和 `off.json` 中的 tokens/s、每步秒数和单卡峰值显存。短测不做课程验证，不产出正式模型。

## 文件位置

- `src/` 包含模型、数据读取、优化器、正式训练、CPU 检查和推理。
- `benchmarks/head-checkpoint/` 包含可独立运行的短测入口和模型版本。
- `tools/` 与 `metadata/` 用于准备、校验数据。
- `tokenizer/` 为 [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2) 的课程配套文件，可离线推理。

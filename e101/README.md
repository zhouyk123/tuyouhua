# e101 双卡与四卡实测

**启智四卡优化后，760 步用时 17.308 秒，验证 loss 为 3.272202359。** 静态索引提前启动、缩小构建范围并推迟启用后，三次等待合计从 7.146 秒降到约 15 微秒。[改进方法、实验对照和复现补丁](reference/qizhi-tuning/)

**原始四卡基线** 710 步用时 24.303 秒，验证 loss 为 3.278237353。760 步用时 24.945 秒，验证 loss 为 3.267037771。两版共享同一份源码，均从零训练，各自使用完整的学习率调度。[四卡原始日志、阶段耗时和索引等待分析](reference/qizhi-4xh200/)

| 版本 | 主调度 + 扩展 | 双卡验证 loss | 双卡正式用时 | 单卡独立复测 loss | 记录 |
|---|---|---:|---:|---:|---|
| 760 步 | 750 + 10 | 3.267231599 | 33.977 秒 | 3.267233322 | [training.txt](reference/760/training.txt) · [配置](reference/760/config.json) · [复测](reference/760/replay.json) |
| 710 步 | 700 + 10 | 3.278283472 | 32.039 秒 | 3.278281841 | [training.txt](reference/710/training.txt) · [配置](reference/710/config.json) · [复测](reference/710/replay.json) |

以上为本机 2×NVIDIA L20Z 各一次实测。使用 GPT-2 tokenizer，按原始顺序计算 `fineweb_val_000000.bin` 前 10,000,000 个 next-token 预测目标的平均 loss。仅在末步验证，正式时间包括训练、检索索引构建及等待、门控拟合和验证。合成数据预热及状态恢复见 [760 步预热记录](reference/760/warmup.json) 和 [710 步预热记录](reference/710/warmup.json)。

## 四张 H200 启动

### 1. 准备原生环境

所有命令在仓库根目录执行。启智上可沿用 e088 的原生环境，先激活对应的 `e054-env/activate.sh`。新环境参照 [e054 原生环境说明](../e054/README.md#准备原生环境)，使用 Python 3.12、PyTorch 2.10.0+cu128、Triton 3.6、固定版本 FA3、C++20 编译器和 Rust 1.90。需要足够的主机内存和共享内存用于检索索引。离线机器请先准备 GPT-2 的 tiktoken 缓存和 Cargo.lock 依赖。

在目标机器上首次使用或更新源码后，执行一次以下命令。若启智已设置缓存目录，请保留原值。

```bash
export PYTHON="$(command -v python3.12)"
export DATA_PATH=/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-/tmp/data-gym-cache}"
"$PYTHON" tools/verify_data.py "$DATA_PATH"
PYO3_PYTHON="$PYTHON" bash e101/src/build_index.sh
```

数据校验应显示 104 个分片全部通过。构建脚本会针对当前 CPU 和 Python 编译 Rust 检索扩展。GitHub 仓库不包含本地编译产物、训练数据和模型权重。

### 2. 选择一个版本

在单机四卡任务中只执行一次启动命令。保留调度器分配的可见设备，脚本会检查四张 H200，内部自行启动四个进程。无需额外调用 torchrun。

**760 步，首次迁移推荐**

```bash
bash e101/run_h200.sh 760
```

**710 步，缩短用时**

```bash
bash e101/run_h200.sh 710
```

脚本接受总步数，自动扣除 10 步扩展。默认将每次运行放在独立的 `runs/e101/h200-<总步数>-<时间>-<PID>/`。如需指定持久化位置，给单次命令设置一个尚不存在的目录，例如 `RUN_DIR="$HOME/runs/e101-760-01" bash e101/run_h200.sh 760`。同一目录不能重复使用。

### 3. 复测与交付

启动脚本会输出 `RUN_DIR` 的实际路径，训练进度写入其中的 `console.txt`。训练完成后自动独立重载权重、重建索引复测、对照同步数双卡记录，然后生成课程日志。下表路径均相对于本次运行目录。

| 文件 | 用途 |
|---|---|
| `validations.jsonl` | 末步验证 loss、正式用时、索引就绪时间与检索启用步 |
| `streams-*.json`、`comparison.txt` | 按逻辑组核对输入、标签、候选词、检索提示 CRC32，检查配置和源码 |
| `model/`、`fit-state.pt` | 神经权重、稀疏表分片、门控与计数拟合状态，须一起保留 |
| `replay.json` | 独立复测结果、目标数和验证分片 SHA-256 |
| `submission/training.txt` | 本次课程格式日志，含实际配置、源码、GPU 记录、预热信息和逐步 loss |

脚本在训练或复测超过 3.28、二者相差超过 0.00002、日志不完整或迁移检查失败时会停止生成提交日志。迁移检查属于本项目的自查。若需单独排查，可设置 `RUN_DIR` 为上面打印的实际路径，在同一环境中执行以下命令。

```bash
bash e101/replay.sh
python3.12 e101/compare.py "$RUN_DIR"
python3.12 e101/course_log.py "$RUN_DIR" "$RUN_DIR/submission/training.txt"
```

提交时使用四卡本次实际生成的日志与权重。脚本不会自动上传到课程网站。

## 双卡复现与调度

本地两卡在准备环境后设置本机 `DATA_PATH`，按需将 `CUDA_VISIBLE_DEVICES` 设为两张可见卡。以下命令运行 760 步。710 步使用 `NUM_SCHEDULED_ITERATIONS=700` 并更换输出目录。

```bash
export RUN_DIR="$PWD/runs/e101/local-760-$(date +%Y%m%d-%H%M%S)"
NPROC_PER_NODE=2 NUM_SCHEDULED_ITERATIONS=750 HINT_STEPS=180,440,590 TRAIN_SEED=2 AI_BUILD_THREADS=16 python3.12 e101/src/launch.py
```

可按上面的复测命令核对结果。训练前还可用 `python3.12 e101/tools/check_layout.py 750` 或 `python3.12 e101/tools/check_layout.py 700` 在 CPU 上逐步检查两卡、四卡切分后的输入、目标、候选词与 n-gram 行号。该检查不运行四卡 GPU 内核。

两种设备布局都固定四个逻辑组，每组每步 32,768 个预测目标，合计 131,072 个。两卡每卡两组，四卡每卡一组。文档截断、末位标签、候选词轮转、检索流及 n-gram 哈希边界按组确定。FP8 动态缩放和浮点归约顺序仍可能影响结果。

`HINT_STEPS=180,440,590` 按 2、6、3 token 的顺序，分别在训练日志第 181、441、591 步启用静态检索。若索引尚未就绪，程序会在正式计时内等待。排查时查看 `timeline.training_hints`、`index_ready`、`lookup_wait` 和各进程的等待记录。后台线程等待可能与 GPU 计算重叠，总时间以 `wall_clock_seconds` 为准。

## 为什么固定检索启用步数

[旧 e088 四卡记录](../e088/reference/qizhi-4xh200-710-g1/README.md) 的 710 步验证 loss 为 3.288582。旧代码根据索引是否就绪决定实际启用步数，GPU 与 CPU 的相对速度会改变部分训练输入。根据旧四卡训练曲线反推启用时机，在本机双卡将 `HINT_STEPS` 设为 `258,710,710`，获得 3.287656。该对照用于解释差异，不能预测跨机器误差上限。

![双卡与历史四卡训练 loss 的差值](curve.png)

相同种子下仅将检索启用步改为 `180,440,590`，710 步验证 loss 降低 0.009373。四组的输入、标签及候选词校验值相同，检索提示均发生变化。这个对照没有单独隔离三种检索长度的贡献。

[训练配置](src/recipe.json) · [四卡启动脚本](run_h200.sh) · [来源与许可](src/PROVENANCE.md)

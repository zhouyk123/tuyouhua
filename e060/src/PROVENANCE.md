此实验以 KellerJordan/modded-nanogpt 的 MIT 授权 track_1_short 为基础，源提交为 4ea6b937337a4889b8cfe3f38a93d120048d8f71，保留 LICENSE。结构、ANVIL、融合算子、分片请求预取与 CUDA Graph 来自公开实现。sub3 提供 4×H200 的对照。这里改为双卡半全局批量、2,162,688 行分片表、单目标训练、本机原生 CUDA 二进制、固定行边界与原词表验证。编译使用合成数据，正式计时覆盖从首批训练数据到完整验证结束。复测直接读取原始验证分片并独立收集完整稀疏表。

上游固定版本见 [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71)。独立分发的 FA3 二进制及其许可见 [devenpzak/flash-attn3-12864](https://huggingface.co/devenpzak/flash-attn3-12864/tree/64c1e6d1f2780e7931839f41426ddcdb564a7cb9)。仓库中的 src 保留达标运行的训练、模型、算子和复测源码。外层 launch.py 提供仓库相对路径和达标配方默认值。

e055 以仓库提交 d26c209 的 e054/run-002 为起点，复用原始 GPT-2 验证分片前 10,000,000 个目标、状态恢复及正式时钟，改回本机双卡。对照组保持 e054 单目标；实验组恢复上游 track_1_short/config.py 的前两阶段多 token 权重，缩短主调度，prefix 目标权重始终为零。正式模型、数据和优化器均从初始状态开始。

e056 在 e055 之上加入训练语料续写的非参数概率模型。检索方向参考 sub4 的训练语料后缀匹配，context_index.cpp 的两张直接映射表、候选选择和 retrieval.py 中的归一化输出混合为本项目实现。神经模型及其上游模块沿用上述 MIT 来源。

首轮主调度 2,280 步、前期多 token 目标在第 8 步记录 NaN 后终止，未到验证阶段。第二轮采用纯下一词目标，前 24 步按 (step + 1) / 24 放大学习率系数到 1。每次运行保留独立源码快照和原始日志。

e058 借鉴 sub4 在长上下文查找已见续词的想法。这里沿用 e056 的归一化预测接口，独立实现按八个分片分组的桶存储、原始 token 确认与行内因果匹配位置延续。神经训练从随机权重开始，索引从原始训练语料重建。

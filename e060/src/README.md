# e060 双 L20Z 短调度

沿用 e058 的模型、检索、种子和五阶段全局 batch，默认 1,536 主步加 72 扩展步，末步验证。正式时钟从首次读取训练数据和建立索引前起算，直到顺序前 10,000,000 个预测目标验证结束。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 /usr/local/bin/python speedrun_2b/experiments/e060-short-schedule/launch.py
~~~

启动器打印独立运行目录。训练与验证记录保存在 training.txt 和 validations.jsonl，源码快照中的 verify.py 和 infer.py 分别用于独立复测与生成。运行环境与 e058 相同。

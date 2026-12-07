# 训练结束后如何查看效果

先看验证集交叉熵，再用多组提示词检查续写。观察语句是否通顺、人物和事件是否连贯、是否反复重复。当前模型训练的是 TinyStories 英文故事，适合输入英文故事开头。

## 云端运行

训练权重未上传到 GitHub。先把已有模型放入 `checkpoints/pretrain_40k.pt`，或使用 `train.py` 自行训练。以下以本次云端训练的模型为例，进入项目中的 `assignment1/`：

```bash
cd Learn-CS336/assignment1
```

先按仓库 README 创建 `.venv` 并安装依赖；云端已有 CUDA PyTorch 时，可以复用服务器环境。运行：

```bash
.venv/bin/python generate.py \
  --checkpoint checkpoints/pretrain_40k.pt \
  --device cuda \
  --num-heads 16 \
  --context-length 256 \
  --prompt "Once upon a time, there was a little rabbit who" \
  --max-new-tokens 256 \
  --temperature 0.8 \
  --top-p 0.9 \
  --seed 42 \
  --output generations/rabbit.txt
```

屏幕和输出文件都包含提示词及续写。遇到训练语料的结束符 `<|endoftext|>` 会提前停止，展示时隐藏结束符。

- `--prompt`：换一个故事开头，如 `Lily found a small key under a tree. She decided to`。
- `--max-new-tokens`：最多新生成多少个 token，不包括提示词；一个 token 不一定是一个单词。
- `--kv-cache` / `--no-kv-cache`：启用 / 关闭每层独立的 KV cache，默认关闭。Python 调用使用 `generate_tokens(..., use_cache=True)` 或 `use_cache=False`。
- `--temperature`：大于 0 时采样，较小的值倾向高概率词；设为 `0` 时每步选择概率最高的词，即贪心解码。
- `--top-p`：保留概率从高到低、累计达到该值的候选集合，再从中采样；`1` 表示不做这一步筛选。
- `--seed`：换种子可获得其他采样结果，相同设备和设置下便于复现。

比较模型效果时固定几组提示词和生成参数，并检查多个样本；单条续写不能代表整体质量。

运行结束后，stderr 会输出耗时和生成速度，stdout 仍只输出正文。格式示例（数值仅示意）：

```text
generation_time_s=2.0000; tokens_per_second=64.00; end_to_end_time_s=3.5000
```

- `generation_time_s`：生成循环的耗时，包含 prefill、逐 token 解码、采样和窗口重建，不包含模型加载、提示词分词及最终文本解码。
- `tokens_per_second`：实际新增 token 数（含 EOS、不含 prompt）除以生成耗时，提前遇到 EOS 时按实际生成数计算。生成数为 0 时速度为 0。
- `end_to_end_time_s`：从进入 `main()` 开始，到正文输出和可选文件保存结束，包含参数解析、模型与分词器加载、输入准备、生成和解码；不包含 Python 启动与模块导入。

CUDA/MPS 会在生成计时前后同步设备，确保计入实际计算时间。当前没有额外预热，首次生成的初始化开销也计入生成耗时；比较 KV cache 开关时应固定设备、提示词和生成参数。

## 推理循环做了什么

1. 用训练时同一个 `tokenizer.json` 把提示词编码为整数 ID，构成 `(1, S)` 输入。
2. 模型输出 `(1, S, vocab_size)` logits，取最后一个位置的 logits 预测下一个 token。
3. 选出一个 token，追加到输入末尾，再执行下一轮。启用 KV cache 时保存各层返回的缓存，窗口内的后续轮次只输入最新 token，形状为 `(1, 1)`。
4. 达到生成上限或生成故事结束符后，把完整 ID 序列解码为文字。

推理使用 `model.eval()` 和 `torch.inference_mode()`，不计算梯度、不更新参数。模型内部仍使用因果掩码。

关闭 KV cache 时，每步重新计算当前上下文；启用时，首先对提示词执行 prefill，随后在窗口内增量解码。两种模式都只使用最近一个上下文窗口，当前云端模型的窗口长度为 256。

为保持现有窗口行为，缓存填满后会清空历史缓存，用最新窗口重新 prefill，并将 RoPE 位置重新从 0 开始。仅删除最旧的 KV 无法复现重新计算窗口的结果。因此窗口填满后，每次滑动都需要重建缓存，长续写阶段的加速收益有限。

## checkpoint 与配置

`generate.py` 直接加载模型权重，不需要恢复优化器。它从权重读取层数、隐藏维度和词表大小，因此不受本机 `train.py` 的小模型默认配置影响。

现有 checkpoint 没有保存头数和上下文长度；两者需要按训练配置提供，当前云端分别为 `16` 和 `256`。尤其注意：头数即使填错，也可能通过权重形状检查，但会改变模型计算。RoPE 的 theta 延续现有模型代码中的 `10000`。

本机推理需要先下载云端 checkpoint，使用同一分词器和上述配置，把 `--device cuda` 改为 `--device mps`。仅有本机源码不能恢复云端训练得到的权重。

## 查看训练日志

```bash
tail -n 30 logs/pretrain_40k.log
```

`train_loss` 是最近一次训练 batch 的损失，`val_loss` 是随机采样多个验证 batch 的平均损失，都会有波动。当前训练脚本固定覆盖最新 checkpoint，没有单独保存历史最优版本，因此日志中损失最低的一步未必还能恢复。

分词器不同会改变每个 token 携带的信息量；当前词表大小为 50,257，不宜直接用作业中 10,000 词表的损失阈值判断效果。

## 本次实测结果

已确认云端 checkpoint 完成了 40,000 次更新，模型有 64,048,640 个参数。

- 训练日志最后一次验证损失：`1.4248`，随机采样 10 个 batch。
- 加载最终 checkpoint 重新验证：`1.395812`，随机种子 2026，50 个 batch，每批 32 条、每条 256 个 token；对应困惑度 `exp(loss) ≈ 4.04`。这仍是抽样评估。
- `generations/key.txt`：采样生成 75 个新 token，遇到结束符停止。
- `generations/greedy.txt`：贪心生成 160 个新 token，完成 Tom 帮小鸟找食物的故事。
- `generations/rabbit.txt`：达到 256 个新 token 的上限；可读，但存在重复、情节跳跃，且末句被生成上限截断。

当前模型已经能续写简单英文故事，长文本一致性仍有提升空间。完整评估参数和结果保存在云端 `generations/evaluation.json`。

# Learn-CS336

CS336 学习记录与作业实现。目前包含 Assignment 1：从基础组件搭建一个 Transformer 语言模型，完成 TinyStories 预训练与英文故事续写。

## 已实现内容

- 基础组件：Linear、Embedding、RMSNorm、SwiGLU、RoPE。
- 因果多头注意力、Pre-Norm Transformer Block、完整 TransformerLM。
- 数值稳定的 softmax、交叉熵、AdamW、学习率调度、全局梯度裁剪。
- 数据采样、checkpoint 保存与恢复、训练和验证循环。
- 文本预处理，以及支持温度、top-p 和贪心解码的自回归生成。
- 可选的每层独立 KV cache，支持 prompt prefill、逐 token 增量解码和窗口溢出后的缓存重建。
- 推理生成耗时、tokens/s 和端到端耗时监控，支持 CUDA/MPS 设备同步计时。
- 组件与生成流程的 pytest 测试。

分词器使用 Hugging Face `tokenizers` 的 BPE 实现。`GQA.py` 目前是预留的空文件。

## 目录

```text
assignment1/
├── bpe/                     # BPE 脚本与分词器文件
├── model/
│   ├── TransformerLM.py     # 完整语言模型
│   └── modules/             # 基础组件、注意力与 Transformer Block
├── optimizer/AdamW.py       # 手写 AdamW
├── preprocess.py           # 原始文本 → 一维 .npy token 数组
├── data_loader.py          # 采样 next-token prediction 的输入与目标
├── checkpoint.py           # 保存与恢复训练状态
├── train.py                # 配置、训练循环与验证
├── generate.py             # 加载权重、可选 KV cache 续写与推理计时
├── requirements.txt        # 依赖
├── INFERENCE.md            # 推理说明与训练实测结果
└── tests/                  # 测试及运行说明
```

## 安装与测试

已使用本机 PyTorch 2.10.0，以及云端 PyTorch 2.8.0+cu128 运行。建议 Python 3.12 或 3.13，并使用独立虚拟环境：

```bash
git clone https://github.com/LeoHhhhh/Learn-CS336.git
cd Learn-CS336/assignment1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

云端已有 CUDA PyTorch 时，可使用 `python -m venv --system-site-packages .venv` 复用服务器环境，再安装其余依赖。

测试使用小模型与临时数据，不需要下载完整语料或训练权重。最近一次本机测试为 **172 passed、2 skipped**；设备相关用例根据当前环境决定是否运行。详见 [测试说明](assignment1/tests/README.md)。

## 准备数据

数据不包含在仓库中。请自行准备以下 TinyStories 文件，放到 `assignment1/`：

```text
TinyStoriesV2-GPT4-train.txt
TinyStoriesV2-GPT4-valid.txt
```

从 `assignment1/` 运行预处理，默认使用仓库中的 `bpe/bpe_tokenizer/tokenizer.json`：

```bash
python preprocess.py
```

输出为 `data/train_tokens.npy`、`data/val_tokens.npy` 以及对应元数据。先用少量文档检查流程：

```bash
python preprocess.py --max-documents 100 --output-dir data/smoke
```

## 训练

编辑 `train.py` 中的 `TrainConfig`，配置设备、模型规模、数据路径和训练步数，再运行：

```bash
python -u train.py
```

源码默认保留本机 MPS 的小模型调试配置。本次 A800 实验采用以下配置，复现实验时需手动调整：

| 配置项 | A800 实验值 |
| --- | --- |
| device / dtype | `cuda` / `torch.float32` |
| vocab_size | 50,257 |
| num_layer / d_model / num_head | 4 / 512 / 16 |
| context_length / batch_size | 256 / 32 |
| total_steps / warmup_steps / decay_end_step | 40,000 / 1,000 / 40,000 |
| max_lr / min_lr | 3e-4 / 3e-5 |
| checkpoint_path | `PROJECT_DIR / "checkpoints" / "pretrain_40k.pt"` |

该模型有 64,048,640 个参数。40,000 步结束时日志中的验证损失为 1.4248；加载最终权重、重新抽样 50 个验证 batch 的平均损失为 1.3958。模型能够续写简单英文故事，较长文本仍有重复和情节跳跃。

训练日志输出最近一次训练 batch 的损失、当前学习率和定期验证损失。当前脚本覆盖保存最新 checkpoint，未单独保存历史最优版本。

## 推理

训练权重不包含在仓库中。先自行训练，或把已有的 `pretrain_40k.pt` 放入 `assignment1/checkpoints/`。使用与训练时相同的分词器、注意力头数和上下文长度：

```bash
python generate.py \
  --checkpoint checkpoints/pretrain_40k.pt \
  --device auto \
  --num-heads 16 \
  --context-length 256 \
  --kv-cache \
  --prompt "Once upon a time, there was a little rabbit" \
  --max-new-tokens 128 \
  --temperature 0.8 \
  --top-p 0.9 \
  --seed 42 \
  --output generations/my_story.txt
```

`--device auto` 优先使用 CUDA，其次是 MPS，均不可用时使用 CPU；也可以显式指定设备。`--max-new-tokens` 控制新增 token 数，`--context-length` 控制单次预测的上下文窗口，二者含义不同。详细参数及生成原理见 [推理说明](assignment1/INFERENCE.md)。

### KV cache

`--kv-cache` 启用缓存，`--no-kv-cache` 显式关闭；省略开关时默认关闭。Python 接口使用 `generate_tokens(..., use_cache=True)` 或 `use_cache=False`。

开启后，首先对提示词执行 prefill，保存各层独立的 K/V；后续在窗口内只输入最新 token，复用对应层的历史缓存。KV cache 不改变模型参数，已有 checkpoint 可以直接使用，无需重新训练；训练和验证集 loss 评估仍使用默认的无缓存路径。

当前两种推理模式都采用最近窗口策略。窗口填满后，启用缓存的模式会清空所有层的缓存，用最近一个窗口重新 prefill，并将 RoPE 位置重新从 0 开始，以保持与无缓存模式相同的计算语义。因此，窗口外的早期 token 无法被直接读取，窗口填满后的持续续写也无法保持单 token 增量解码的加速收益。

### 推理计时

运行结束后，stderr 自动输出以下指标；stdout 和 `--output` 文件仍只包含正文：

| 指标 | 含义 |
| --- | --- |
| `generation_time_s` | 生成循环耗时，包含 prefill、decode、采样和窗口重建，不含模型加载及最终文本解码 |
| `tokens_per_second` | 实际新增 token 数除以生成耗时，包含 EOS、不计 prompt |
| `end_to_end_time_s` | 从进入 `main()` 到正文输出和可选文件保存结束，包含模型与分词器加载、输入准备、生成和解码，不含 Python 启动及模块导入 |

CUDA/MPS 在生成计时前后同步设备，当前不额外执行预热。

### 本机 KV cache 对照实测

以下为 MacBook Air 上使用 MPS 的单次终端对照：checkpoint 为 `pretrain_40k.pt`，模型为 4 层、512 维、16 头，上下文长度 256。提示词为 `Once upon a time, there was a little rabbit`，两次均新增 128 个 token，使用 `temperature=0.8`、`top_p=0.9`、`seed=42`，未使用 `--output`。

| 指标 | 关闭 KV cache | 开启 KV cache |
| --- | ---: | ---: |
| 生成速度（tokens/s） | 29.13 | 35.30 |
| 生成耗时（秒） | 4.3939 | 3.6256 |
| 端到端耗时（秒） | 5.0671 | 4.7423 |

本次两种模式生成的文本相同，开启缓存后生成吞吐提升约 21.2%（约 1.21 倍），生成耗时减少约 17.5%。这是一组未额外预热的单次测量；模型加载、初始化和系统状态会影响结果，稳定性能应通过多次测量取中位数评估。

## 仓库收录范围

包含源码、测试、说明文档，以及预处理和推理所需的 BPE 分词器文件。原始语料、`.npy` 数组、模型权重、训练日志、生成结果、缓存和上传压缩包均通过 `.gitignore` 排除，本地文件仍保留。

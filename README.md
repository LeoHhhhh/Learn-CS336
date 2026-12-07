# Learn-CS336

CS336 学习记录与作业实现。目前包含 Assignment 1：从基础组件搭建一个 Transformer 语言模型，完成 TinyStories 预训练与英文故事续写。

## 已实现内容

- 基础组件：Linear、Embedding、RMSNorm、SwiGLU、RoPE。
- 因果多头注意力、Pre-Norm Transformer Block、完整 TransformerLM。
- 数值稳定的 softmax、交叉熵、AdamW、学习率调度、全局梯度裁剪。
- 数据采样、checkpoint 保存与恢复、训练和验证循环。
- 文本预处理，以及支持温度、top-p 和贪心解码的自回归生成。
- 组件与生成流程的 pytest 测试。

分词器使用 Hugging Face `tokenizers` 的 BPE 实现。`GQA.py` 目前是预留的空文件；生成流程支持可选的每层独立 KV cache。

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
├── generate.py             # 加载训练权重并续写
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
  --device cuda \
  --num-heads 16 \
  --context-length 256 \
  --prompt "Lily found a small key under a tree. She decided to" \
  --max-new-tokens 256 \
  --temperature 0.8 \
  --top-p 0.9 \
  --seed 43 \
  --output generations/my_story.txt
```

本机可将设备改为 `mps` 或 `cpu`。添加 `--kv-cache` 可启用 KV cache，`--no-kv-cache` 可显式关闭，默认关闭。详细参数及生成原理见 [推理说明](assignment1/INFERENCE.md)。

## 仓库收录范围

包含源码、测试、说明文档，以及预处理和推理所需的 BPE 分词器文件。原始语料、`.npy` 数组、模型权重、训练日志、生成结果、缓存和上传压缩包均通过 `.gitignore` 排除，本地文件仍保留。

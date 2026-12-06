# 组件测试怎么用

这里使用 `pytest` 测试自己实现的组件，目前包含 `Linear`、`Embedding`、`RMSNorm`、`SwiGLU`、`RoPE`、`MHA`、`TransformerBlock`、完整 `TransformerLM`、`AdamW`、文本预处理和推理生成的测试。测试主要在 CPU 上运行，AdamW 另有自动检测的 MPS/CUDA 用例，不需要下载数据或进行长时间训练。

## 目录关系

```text
assignment1/
├── preprocess.py             # 原始文本编码为 .npy token 数组
├── train.py                  # 训练循环
├── generate.py               # 加载 checkpoint 并自回归续写
├── data_loader.py            # 从 token 数组采样 batch
├── checkpoint.py             # 保存和恢复训练状态
├── pytest.ini                 # 告诉 pytest 去哪里找测试，以及如何导入组件
├── model/
│   ├── TransformerLM.py       # 完整语言模型
│   └── modules/
│       ├── LinearModel.py     # 线性层实现
│       ├── Embedding.py       # Embedding 实现
│       ├── RMSNorm.py         # RMSNorm 实现
│       ├── SwiGLU.py          # SwiGLU FFN 实现
│       ├── RoPE.py            # RoPE 实现
│       ├── MHA.py             # 因果多头注意力实现
│       └── TransformerBlock.py # Transformer Block 实现
├── optimizer/
│   └── AdamW.py               # 手写 AdamW 优化器
└── tests/
    ├── README.md              # 本说明
    ├── test_linear.py         # 线性层测试
    ├── test_embedding.py      # Embedding 测试
    ├── test_rmsnorm.py        # RMSNorm 测试
    ├── test_swiglu.py         # SwiGLU FFN 测试
    ├── test_rope.py           # RoPE 测试
    ├── test_mha.py            # MHA 测试
    ├── test_transformer_block.py # Transformer Block 测试
    ├── test_transformer_lm.py # 完整语言模型测试
    ├── test_adamw.py          # AdamW 优化器测试
    ├── test_preprocess.py     # 文本编码和 .npy 文件测试
    └── test_generate.py       # 推理生成、采样和 checkpoint 加载测试
```

实现文件负责完成计算；测试文件导入实现，用已知答案或明确的性质检查计算结果。

## 运行测试

在终端中进入 `assignment1` 目录后运行。使用安装了 `torch` 和 `pytest` 的同一个 Python 环境：

```bash
cd Learn-CS336/assignment1
python3 -m pytest
```

`pytest.ini` 中的 `testpaths = tests` 指定默认测试目录，`pythonpath = .` 让测试能导入这里的 `model` 目录。

请从 `assignment1` 目录运行上述命令：上层学习目录里有一个 `re.py`，从上层运行 Python 时，它可能覆盖 Python 标准库的 `re` 模块。

常用命令：

```bash
# 只测试 Linear，并显示每个测试的名称和结果
python3 -m pytest tests/test_linear.py -v

# 只测试 Embedding
python3 -m pytest tests/test_embedding.py -v

# 只测试 RMSNorm
python3 -m pytest tests/test_rmsnorm.py -v

# 只测试 SwiGLU
python3 -m pytest tests/test_swiglu.py -v

# 只测试 RoPE
python3 -m pytest tests/test_rope.py -v

# 只测试 MHA
python3 -m pytest tests/test_mha.py -v

# 只测试 TransformerBlock
python3 -m pytest tests/test_transformer_block.py -v

# 只测试完整 TransformerLM
python3 -m pytest tests/test_transformer_lm.py -v

# 只测试 AdamW（自动运行当前环境可用的设备用例）
python3 -m pytest tests/test_adamw.py -v

# 只测试预处理（使用很小的临时语料，不转换完整数据集）
python3 -m pytest tests/test_preprocess.py -v

# 只测试推理（不需要已训练的 checkpoint）
python3 -m pytest tests/test_generate.py -v

# 只运行“已知输入输出”这个测试
python3 -m pytest tests/test_linear.py::test_forward_known_values -v

# 第一次失败时停止，方便集中处理一个问题
python3 -m pytest -x
```

## 怎么读结果

- `PASSED`：该测试通过。
- `FAILED`：该测试失败；查看失败函数名、行号和 `AssertionError` 的具体信息。
- `ERROR`：测试没能正常执行，例如导入路径或依赖有问题，需要先处理这个错误。

张量比较使用 `torch.testing.assert_close(actual, expected)`，失败时会报告差异。浮点计算通常允许微小误差；测试中可精确表示的手算例子使用了零容差。

## 一个测试在做什么

先读 `test_forward_known_values`，它只有三个步骤：

1. 准备固定权重、输入和可以手算的预期结果。
2. 调用自己的 `Linear`。
3. 用断言检查实际结果与预期结果一致。

其他测试分别检查参数注册、不同输入形状、反向传播、初始化和重新初始化。

Embedding 可以从 `test_lookup_known_values` 开始读：小词表的每一行都是固定值，输入 ID 后检查是否取出了正确的行。梯度测试还会检查重复 ID 的梯度累加，并执行一次 SGD 更新，证明词向量确实能学习。这里的 SGD 只是测试工具，不替代作业中需要实现的优化器。

RMSNorm 可以从 `test_forward_known_values_with_learnable_scale` 开始读，先核对手算结果，再看小数值和低精度大数值的测试。测试还用 PyTorch 的 `F.rms_norm` 作为独立参考，比较不同形状的输出以及输入、权重的梯度；内置函数只出现在测试里。

SwiGLU 可以从 `test_forward_known_values` 开始读：固定两个升维投影和一个降维投影，手算门控后的输出。其他测试检查 SiLU、默认和指定前馈维度、两个分支是否使用独立参数、不同输入形状，以及输入和三个投影的梯度。参考实现仅在测试中使用内置 `F.linear` 和 `F.silu`。

RoPE 可以从 `test_forward_known_rotation_and_interleaved_order` 开始读，先检查二维旋转及交错合并的顺序，再看位置广播测试。当前测试按 `(B,H,S,D)` 输入约定编写，覆盖 `(S,)` 和 `(B,S)` 两种位置形状，包括 batch 数等于 head 数时不容易发现的错误。测试用独立的 2×2 旋转矩阵比较输出和输入梯度，还检查位置零不变、向量长度不变和输出 dtype。当前未覆盖构造参数 `device` 的生效情况及更通用的输入布局。

MHA 可以从 `test_zero_queries_and_keys_produce_causal_prefix_means` 开始读：将 Q/K 投影置零，V/O 设置为恒等变换，每个位置的输出就应该是它及之前输入的平均值。其他测试比较不同形状、dtype 的结果和梯度，检查未来 token 不能影响过去，以及不同 batch 样本相互独立。参考实现复用已独立测试的 RoPE，投影使用 `F.linear`，注意力使用 `F.scaled_dot_product_attention(..., is_causal=True)`。当前测试在 CPU 上运行。

TransformerBlock 可以从 `test_pre_norm_and_residual_order_with_simple_modules` 开始读：用乘 2、乘 3 的简单模块代替归一化，用恒等变换代替 MHA 和 FFN，手算两条残差后应得到 `12*x`。这只用于验证组装顺序，真实计算仍通过内置算子的参考 Block 检查。其他测试覆盖默认和指定 `d_ffn`、不同形状和 dtype、因果性、输入不被修改，以及两组 RMSNorm 和所有投影的梯度。

TransformerLM 可以从 `test_known_embeddings_identity_blocks_and_output_logits` 开始读：将各 Block 的分支输出置零，让残差保留 Embedding，再手算最终 RMSNorm 和词表投影；结果含负数及大于 1 的值，检查输出确实是 logits。其他测试验证多层参数独立、不同输入形状、因果性、短前缀与长序列结果一致，以及一次下一 token 预测的交叉熵反向传播和参数更新。交叉熵和 SGD 只在测试中用作验证工具，不替代后续手写实现。当前测试在 CPU 上运行，按模型现有的默认 FFN 宽度构造小模型。

AdamW 可以从 `test_first_step_matches_hand_calculation` 开始读：先手算一组参数的更新、epsilon 分母和权重衰减，再对照实现。其他测试利用恒定梯度的闭式解验证多步更新，检查零梯度、`grad=None`、各参数的独立状态、参数组超参数、原参数对象的更新，以及 `state_dict` 恢复后继续训练。当前实现按 Spring 2025 作业的公式，先做梯度更新再衰减；内置 AdamW 对照限定在 `eps=0`、`weight_decay=0`，避开公式写法上的细节差异，epsilon 和衰减则由手算用例单独验证。CPU 设备用例始终运行，MPS/CUDA 用例在对应设备可用时运行，否则显示 `SKIPPED`，表示未在该设备验证。

预处理测试使用小词表和临时文本，验证文档边界、Unicode、末尾 EOT、编码结果、整数存储范围、文档数量限制、已有输出保护，以及命令行生成的训练/验证文件和分词器指纹。运行完整数据转换使用 `python3 preprocess.py`；已有输出需要明确传入 `--overwrite` 才会替换。可以先用 `python3 preprocess.py --max-documents 100 --output-dir data/smoke` 生成单独的调试数据。两份完整语料的输出分别是 `data/train_tokens.npy` 和 `data/val_tokens.npy`，同名 `.json` 保存来源、token 数量和分词器 SHA256 等信息。

`MHA.py` 底部还有一个不依赖 pytest 的简单案例，从 `assignment1` 目录执行：

```bash
python3 -m model.modules.MHA
```

它会打印输入输出形状和第一个样本的输出，并检查输出形状、数值是否有限，以及输入是否能得到梯度。

两个 pytest 写法：

- `@pytest.fixture`：准备可复用的测试对象。测试函数声明 `linear` 或 `embedding` 参数，pytest 就会为它创建一份新的对象；各个测试不会共用上一次修改后的权重或梯度。
- `@pytest.mark.parametrize`：让同一个测试使用多组输入分别运行。例如，Linear 的形状测试列了四组输入，所以会显示为四个测试用例。目前 Linear 合计九个用例，Embedding 合计十二个用例，RMSNorm 合计十六个用例，SwiGLU 合计十五个用例，RoPE 合计十八个用例，MHA 合计十五个用例，TransformerBlock 合计十四个用例，TransformerLM 合计十四个用例，AdamW 合计十九个用例（其中 MPS/CUDA 两项根据设备可用性运行或跳过），预处理合计十三个用例。

## 后续怎么添加组件测试

后续写好交叉熵、学习率调度等训练工具后，在这里创建相应的 `test_*.py` 文件，导入自己的实现，添加名称以 `test_` 开头的测试函数即可。pytest 会自动发现并运行，不需要修改 `pytest.ini`。

建议先用很小的固定例子验证答案，再检查批量形状、梯度和边界情况。预期结果应来自手算、定义或独立的参考实现，避免把被测代码复制一份充当答案。

这些是针对当前实现的开发测试，并非课程官方验收测试。后续对接官方测试时，还需要使用官方提供的测试文件和 adapter 接口。

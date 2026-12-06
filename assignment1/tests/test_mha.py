"""因果 MHA 的开发测试：手算输出、形状、因果性和梯度。"""

import pytest
import torch
import torch.nn.functional as F

from model.modules.MHA import MultiHeadAttention


def _reference_forward(layer, x):
    """复用已经独立测试的 RoPE，以内置投影和因果注意力检查 MHA 的组合。"""
    batch, sequence, dimension = x.shape
    projections = [
        F.linear(x, projection.weight)
        .reshape(batch, sequence, layer.num_head, layer.d_head)
        .transpose(1, 2)
        for projection in (layer.wq, layer.wk, layer.wv)
    ]
    q, k, v = projections
    positions = torch.arange(sequence, device=x.device)
    q, k = layer.rope(q, positions), layer.rope(k, positions)
    attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
    merged = attended.transpose(1, 2).reshape(batch, sequence, dimension)
    return F.linear(merged, layer.wo.weight)


def test_projection_parameters_are_registered():
    """四个投影各有独立的无 bias 权重，RoPE 不增加可训练参数。"""
    layer = MultiHeadAttention(num_head=2, d_model=8, max_seq_len=16, dtype=torch.float64)
    parameters = dict(layer.named_parameters())

    assert set(parameters) == {"wq.weight", "wk.weight", "wv.weight", "wo.weight"}
    assert len({parameter.data_ptr() for parameter in parameters.values()}) == 4
    for parameter in parameters.values():
        assert parameter.shape == (8, 8)
        assert parameter.dtype == torch.float64
        assert parameter.requires_grad


def test_zero_queries_and_keys_produce_causal_prefix_means():
    """Q/K 全为零时，可见位置等权；V/O 为恒等变换，答案可以手算。"""
    layer = MultiHeadAttention(num_head=2, d_model=4, max_seq_len=8, dtype=torch.float64)
    with torch.no_grad():
        layer.wq.weight.zero_()
        layer.wk.weight.zero_()
        layer.wv.weight.copy_(torch.eye(4, dtype=torch.float64))
        layer.wo.weight.copy_(torch.eye(4, dtype=torch.float64))
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0],
                       [3.0, 4.0, 5.0, 6.0],
                       [5.0, 6.0, 7.0, 8.0]]], dtype=torch.float64)

    actual = layer(x)

    # 三个位置分别得到：第一个向量、前两个的均值、前三个的均值。
    expected = torch.tensor([[[1.0, 2.0, 3.0, 4.0],
                              [2.0, 3.0, 4.0, 5.0],
                              [3.0, 4.0, 5.0, 6.0]]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch,sequence,dimension,heads", [
    (2, 3, 8, 2),
    (1, 5, 12, 3),
    (2, 4, 16, 4),
    (2, 1, 8, 2),
])
def test_forward_matches_pytorch_causal_attention(batch, sequence, dimension, heads, dtype):
    """覆盖不同 batch、序列长度和头数，以及单 token 输入。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = MultiHeadAttention(heads, dimension, max_seq_len=16, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, steps=batch * sequence * dimension, dtype=dtype)
    x = x.reshape(batch, sequence, dimension)

    actual = layer(x)
    expected = _reference_forward(layer, x)

    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_future_tokens_do_not_change_previous_outputs():
    """改变位置 2 及之后的输入，不应影响位置 0、1 的输出。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = MultiHeadAttention(num_head=2, d_model=8, max_seq_len=16)
    x = torch.linspace(-1.0, 1.0, steps=80).reshape(2, 5, 8)
    modified = x.clone()
    modified[:, 2:] += 10.0

    with torch.no_grad():
        before = layer(x)
        after = layer(modified)

    torch.testing.assert_close(before[:, :2], after[:, :2], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(before[:, 2:], after[:, 2:])


def test_samples_in_batch_do_not_affect_each_other():
    """注意力只在单个样本内部计算，不能混合不同 batch 样本。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = MultiHeadAttention(num_head=2, d_model=8, max_seq_len=16)
    x = torch.linspace(-1.0, 1.0, steps=48).reshape(2, 3, 8)
    modified = x.clone()
    modified[1] += 10.0

    with torch.no_grad():
        before = layer(x)
        after = layer(modified)

    torch.testing.assert_close(before[0], after[0], rtol=1e-5, atol=1e-6)


def test_one_instance_accepts_different_sequence_lengths():
    """B、S 来自当前输入，同一个 MHA 可以处理不同长度的数据。"""
    layer = MultiHeadAttention(num_head=2, d_model=8, max_seq_len=16)
    for batch, sequence in [(2, 3), (1, 5), (1, 1)]:
        x = torch.ones(batch, sequence, 8)
        assert layer(x).shape == x.shape


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_input_and_all_projection_gradients_match_pytorch(dtype):
    """检查输入和 Q/K/V/O 四套投影的梯度，与独立注意力实现比较。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = MultiHeadAttention(num_head=2, d_model=8, max_seq_len=16, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, steps=48, dtype=dtype).reshape(2, 3, 8).requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    coefficients = torch.linspace(-0.5, 0.75, steps=48, dtype=dtype).reshape_as(x)
    parameters = tuple(layer.parameters())

    loss = (layer(x) * coefficients).sum()
    reference_loss = (_reference_forward(layer, reference_x) * coefficients).sum()
    actual_gradients = torch.autograd.grad(loss, (x, *parameters))
    expected_gradients = torch.autograd.grad(reference_loss, (reference_x, *parameters))

    # 手写 softmax 与内置注意力的计算顺序不同，float32 梯度允许微小舍入差异。
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-6, 1e-7)
    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

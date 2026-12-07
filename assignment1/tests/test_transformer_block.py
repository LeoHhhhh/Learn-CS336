"""TransformerBlock 的开发测试：Pre-Norm、残差、因果性和梯度。"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules.TransformerBlock import TransformerBlock


def _make_block(d_model=8, num_head=2, d_ffn=None, dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return TransformerBlock(
            d_model=d_model, num_head=num_head, max_seq_len=16,
            d_ffn=d_ffn, device="cpu", dtype=dtype,
        )


def _reference_norm(x, norm):
    """使用内置 RMSNorm 检查归一化，并遵循中间 float32 的约定。"""
    normalized = F.rms_norm(x.float(), normalized_shape=(x.shape[-1],), eps=norm.eps)
    return (normalized * norm.weight).to(x.dtype)


def _reference_forward(block, x):
    """使用内置算子计算参考 Block；只复用已独立测试的 RoPE。"""
    batch, sequence, dimension = x.shape
    attention = block.attn_block
    normalized = _reference_norm(x, block.rms_bef_attn)
    q, k, v = [
        F.linear(normalized, projection.weight)
        .reshape(batch, sequence, attention.num_head, attention.d_head)
        .transpose(1, 2)
        for projection in (attention.wq, attention.wk, attention.wv)
    ]
    positions = torch.arange(sequence)
    q, k = attention.rope(q, positions), attention.rope(k, positions)
    attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
    merged = attended.transpose(1, 2).reshape(batch, sequence, dimension)
    after_attention = x + F.linear(merged, attention.wo.weight)

    normalized = _reference_norm(after_attention, block.rms_bef_ffn)
    ffn = block.swiglu_ffn
    gated = F.silu(F.linear(normalized, ffn.gate_up.weight))
    values = F.linear(normalized, ffn.value_up.weight)
    return after_attention + F.linear(gated * values, ffn.down.weight)


@pytest.mark.parametrize("d_ffn", [None, 17])
def test_submodule_parameters_and_feedforward_dimension(d_ffn):
    """两组 RMSNorm 独立，所有子模块参数已注册，前馈维度配置正确传递。"""
    block = _make_block(d_ffn=d_ffn, dtype=torch.float64)
    parameters = dict(block.named_parameters())

    assert set(parameters) == {
        "rms_bef_attn.weight", "rms_bef_ffn.weight",
        "attn_block.wq.weight", "attn_block.wk.weight",
        "attn_block.wv.weight", "attn_block.wo.weight",
        "swiglu_ffn.gate_up.weight", "swiglu_ffn.value_up.weight",
        "swiglu_ffn.down.weight",
    }
    assert block.rms_bef_attn.weight is not block.rms_bef_ffn.weight
    assert block.swiglu_ffn.d_ffn == (21 if d_ffn is None else 17)
    for parameter in parameters.values():
        assert parameter.requires_grad
        assert parameter.dtype == torch.float64
        assert parameter.device.type == "cpu"


class _Multiply(nn.Module):
    """仅用于测试组装顺序的简单模块，不是真实 RMSNorm。"""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x * self.factor


class _IdentityAttention(nn.Module):
    """仅用于无缓存的残差顺序测试，兼容 Attention 的关键字参数。"""

    def forward(self, x, *, past_key_value=None, use_cache=False):
        assert past_key_value is None, "此替代模块不读取历史 KV"
        assert not use_cache, "此替代模块不生成 KV cache"
        return x


def test_pre_norm_and_residual_order_with_simple_modules():
    """用可手算的替代模块检查顺序：先得到 3x，再得到 12x。"""
    block = _make_block()
    block.rms_bef_attn = _Multiply(2)
    block.attn_block = _IdentityAttention()
    block.rms_bef_ffn = _Multiply(3)
    block.swiglu_ffn = nn.Identity()
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)

    actual = block(x)

    # 第一部分：x + 2x = 3x；第二部分：3x + 3*(3x) = 12x。
    torch.testing.assert_close(actual, 12 * x, rtol=0, atol=0)


def test_zero_sublayer_outputs_leave_input_unchanged():
    """两个分支的输出投影为零时，两条残差应完整保留输入。"""
    block = _make_block()
    with torch.no_grad():
        block.attn_block.wo.weight.zero_()
        block.swiglu_ffn.down.weight.zero_()
    x = torch.linspace(-2.0, 2.0, steps=48).reshape(2, 3, 8)

    actual = block(x)

    torch.testing.assert_close(actual, x, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch,sequence,dimension,heads,d_ffn", [
    (2, 3, 8, 2, 17),
    (1, 5, 12, 3, None),
    (2, 1, 8, 2, None),
])
def test_forward_matches_reference_block(batch, sequence, dimension, heads, d_ffn, dtype):
    """比较不同形状和 dtype，包括自定义 FFN 宽度以及非全 1 的缩放参数。"""
    block = _make_block(d_model=dimension, num_head=heads, d_ffn=d_ffn, dtype=dtype)
    with torch.no_grad():
        block.rms_bef_attn.weight.copy_(torch.linspace(0.5, 1.5, dimension, dtype=dtype))
        block.rms_bef_ffn.weight.copy_(torch.linspace(1.25, 2.0, dimension, dtype=dtype))
    x = torch.linspace(-1.0, 1.0, steps=batch * sequence * dimension, dtype=dtype)
    x = x.reshape(batch, sequence, dimension)

    actual = block(x)
    expected = _reference_forward(block, x)

    assert actual.shape == x.shape
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_future_tokens_do_not_change_previous_outputs():
    """Block 内的归一化、FFN 和残差不能破坏 MHA 的因果性。"""
    block = _make_block()
    x = torch.linspace(-1.0, 1.0, steps=80).reshape(2, 5, 8)
    modified = x.clone()
    modified[:, 2:] += 10.0

    with torch.no_grad():
        before, after = block(x), block(modified)

    torch.testing.assert_close(before[:, :2], after[:, :2], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(before[:, 2:], after[:, 2:])


def test_forward_does_not_modify_input():
    """残差连接不能意外修改调用方传入的张量。"""
    block = _make_block()
    x = torch.linspace(-1.0, 1.0, steps=48).reshape(2, 3, 8)
    original = x.clone()

    block(x)

    torch.testing.assert_close(x, original, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_input_and_all_parameter_gradients_match_reference(dtype):
    """包括两组 RMSNorm 在内，所有参数都必须参与前向并得到正确梯度。"""
    block = _make_block(d_ffn=17, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, steps=48, dtype=dtype).reshape(2, 3, 8).requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    coefficients = torch.linspace(-0.5, 0.75, steps=48, dtype=dtype).reshape_as(x)
    parameters = tuple(block.parameters())

    loss = (block(x) * coefficients).sum()
    reference_loss = (_reference_forward(block, reference_x) * coefficients).sum()
    actual_gradients = torch.autograd.grad(loss, (x, *parameters))
    expected_gradients = torch.autograd.grad(reference_loss, (reference_x, *parameters))

    # RMSNorm 中间使用 float32，且参考算子的运算顺序不同，允许微小舍入差异。
    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

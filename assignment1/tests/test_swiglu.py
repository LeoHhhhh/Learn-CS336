"""SwiGLU FFN 的开发测试：激活、门控、维度和梯度。"""

import math

import pytest
import torch
import torch.nn.functional as F

from model.modules.SwiGLU import SwiGLU_FFN


def _reference_forward(layer, x):
    """只在测试中使用内置算子，独立检查自定义组件。"""
    gate = F.linear(x, layer.gate_up.weight)
    value = F.linear(x, layer.value_up.weight)
    return F.linear(F.silu(gate) * value, layer.down.weight)


@pytest.mark.parametrize("d_ffn", [None, 17])
def test_projection_dimensions_and_independent_parameters(d_ffn):
    """检查默认和指定前馈维度，以及三个独立、无 bias 的投影。"""
    layer = SwiGLU_FFN(d_model=10, d_ffn=d_ffn, device="cpu", dtype=torch.float64)
    hidden_dim = 26 if d_ffn is None else 17
    parameters = dict(layer.named_parameters())

    assert layer.d_ffn == hidden_dim
    assert set(parameters) == {"gate_up.weight", "value_up.weight", "down.weight"}
    assert layer.gate_up.weight.shape == (hidden_dim, 10)
    assert layer.value_up.weight.shape == (hidden_dim, 10)
    assert layer.down.weight.shape == (10, hidden_dim)
    assert layer.gate_up.weight.data_ptr() != layer.value_up.weight.data_ptr()
    for parameter in parameters.values():
        assert parameter.requires_grad
        assert parameter.device.type == "cpu"
        assert parameter.dtype == torch.float64


def test_silu_matches_pytorch():
    """覆盖负数、零、正数和较大绝对值。"""
    layer = SwiGLU_FFN(d_model=2, d_ffn=2, dtype=torch.float64)
    x = torch.tensor([-100.0, -2.0, -1.0, 0.0, 1.0, 2.0, 100.0], dtype=torch.float64)

    actual = layer.silu(x)

    torch.testing.assert_close(actual, F.silu(x))


def test_forward_known_values():
    """用小矩阵手算，验证两条不同投影、SiLU、逐元素乘法和降维。"""
    layer = SwiGLU_FFN(d_model=2, d_ffn=2, dtype=torch.float64)
    with torch.no_grad():
        layer.gate_up.weight.copy_(torch.eye(2, dtype=torch.float64))
        layer.value_up.weight.copy_(
            torch.tensor([[2.0, 0.0], [0.0, 3.0]], dtype=torch.float64)
        )
        layer.down.weight.copy_(
            torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
        )
    x = torch.tensor([[1.0, -1.0], [0.0, 2.0]], dtype=torch.float64)

    actual = layer(x)

    # 第一行门控后为 [a, b]，第二行为 [0, c]。
    a = 2.0 / (1.0 + math.exp(-1.0))
    b = 3.0 / (1.0 + math.exp(1.0))
    c = 12.0 / (1.0 + math.exp(-2.0))
    # down 将 [u, v] 映射为 [u+v, u-v]。
    expected = torch.tensor([[a + b, a - b], [c, -c]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("input_shape", [(4,), (3, 4), (2, 3, 4), (2, 3, 2, 4), (0, 4)])
def test_forward_matches_pytorch_for_different_shapes_and_dtypes(input_shape, dtype):
    """FFN 只改变中间特征维度；输出形状与输入一致，也支持空 batch。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = SwiGLU_FFN(d_model=4, d_ffn=7, device="cpu", dtype=dtype)
    x = torch.linspace(-2.0, 2.0, steps=math.prod(input_shape), dtype=dtype).reshape(input_shape)

    actual = layer(x)
    expected = _reference_forward(layer, x)

    assert actual.shape == input_shape
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)


def test_input_and_all_projection_gradients_match_pytorch():
    """确认输入以及 gate、value、down 三套参数都得到正确梯度。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = SwiGLU_FFN(d_model=4, d_ffn=7, dtype=torch.float64)
    x = torch.linspace(-2.0, 2.0, steps=24, dtype=torch.float64).reshape(2, 3, 4)
    x.requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    parameters = tuple(layer.parameters())
    coefficients = torch.linspace(-0.5, 0.5, steps=24, dtype=torch.float64).reshape(2, 3, 4)

    loss = (layer(x) * coefficients).sum()
    reference_loss = (_reference_forward(layer, reference_x) * coefficients).sum()
    # autograd.grad 返回梯度而不累加到 .grad，便于独立比较两次计算。
    actual_gradients = torch.autograd.grad(loss, (x, *parameters))
    expected_gradients = torch.autograd.grad(reference_loss, (reference_x, *parameters))

    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual, expected)

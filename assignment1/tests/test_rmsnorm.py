"""RMSNorm 的开发测试：手算结果、参考实现、梯度和数值稳定性。"""

import math

import pytest
import torch
import torch.nn.functional as F

from model.modules.RMSNorm import RMSNorm


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weight_is_registered_and_initialized_to_ones(dtype):
    """缩放参数可训练，遵循构造参数，并且初始值为全 1。"""
    norm = RMSNorm(d_model=4, eps=1e-4, device="cpu", dtype=dtype)
    parameters = dict(norm.named_parameters())

    assert set(parameters) == {"weight"}
    assert parameters["weight"] is norm.weight
    assert norm.weight.requires_grad
    assert norm.weight.shape == (4,)
    assert norm.weight.device.type == "cpu"
    assert norm.weight.dtype == dtype
    assert norm.eps == 1e-4
    torch.testing.assert_close(norm.weight, torch.ones(4, dtype=dtype), rtol=0, atol=0)


def test_forward_known_values_with_learnable_scale():
    """用手算答案检查每行单独归一化，以及逐特征缩放。"""
    eps = 1e-4
    norm = RMSNorm(d_model=2, eps=eps, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, -0.5]))
    x = torch.tensor([[3.0, 4.0], [0.0, -2.0]])

    actual = norm(x)

    # 第一行的均方是 (9+16)/2=12.5，第二行的均方是 (0+4)/2=2。
    expected = torch.tensor(
        [[6.0 / math.sqrt(12.5 + eps), -2.0 / math.sqrt(12.5 + eps)],
         [0.0, 1.0 / math.sqrt(2.0 + eps)]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("input_shape", [(4,), (2, 4), (2, 3, 4), (2, 3, 2, 4), (0, 4)])
def test_forward_matches_pytorch_for_different_shapes(input_shape):
    """只归一化最后一维，并保留向量、批量、序列和四维输入的形状。"""
    eps = 1e-4
    norm = RMSNorm(d_model=4, eps=eps, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, 1.0, -2.0, 0.0]))
    x = torch.linspace(-2.0, 3.0, steps=math.prod(input_shape)).reshape(input_shape)

    actual = norm(x)
    # 内置函数只作为测试中的参考，不用于自己的组件实现。
    expected = F.rms_norm(x, normalized_shape=(4,), weight=norm.weight, eps=eps)

    assert actual.shape == input_shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("value", [0.0, 1e-4])
def test_zero_and_small_inputs(value):
    """全零输入应有限；小输入能区分 eps 放在根号内外的差别。"""
    eps = 1e-6
    norm = RMSNorm(d_model=4, eps=eps, dtype=torch.float32)
    x = torch.full((2, 4), value, dtype=torch.float32)

    actual = norm(x)

    expected_value = value / math.sqrt(value * value + eps)
    expected = torch.full_like(x, expected_value)
    assert torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_large_inputs_are_stable_and_output_dtype_is_preserved(dtype):
    """1000 的平方会超出 float16 范围；内部应提升精度，输出恢复原 dtype。"""
    # 参数保持 float32，额外检查混合 dtype 时输出不会意外变成参数 dtype。
    norm = RMSNorm(d_model=4, eps=1e-6, dtype=torch.float32)
    x = torch.full((2, 4), 1000.0, dtype=dtype)

    actual = norm(x)

    assert actual.dtype == dtype
    assert torch.isfinite(actual).all().item()
    torch.testing.assert_close(actual, torch.ones_like(x), rtol=1e-3, atol=1e-3)


def test_input_and_weight_gradients_match_pytorch():
    """不仅比较输出，还验证输入和可学习缩放参数的反向传播。"""
    eps = 1e-4
    norm = RMSNorm(d_model=4, eps=eps, dtype=torch.float32)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, 1.5, -2.0, 0.0]))
    x = torch.tensor(
        [[1.0, -2.0, 3.0, -4.0], [0.5, 1.0, -0.5, 2.0]], requires_grad=True
    )
    reference_x = x.detach().clone().requires_grad_()
    reference_weight = norm.weight.detach().clone().requires_grad_()
    coefficients = torch.tensor([[1.0, -0.5, 2.0, 3.0], [-2.0, 1.0, 0.5, -1.0]])

    (norm(x) * coefficients).sum().backward()
    reference_output = F.rms_norm(
        reference_x, normalized_shape=(4,), weight=reference_weight, eps=eps
    )
    (reference_output * coefficients).sum().backward()

    assert x.grad is not None
    assert norm.weight.grad is not None
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(norm.weight.grad, reference_weight.grad, rtol=1e-5, atol=1e-6)


def test_reset_parameters_restores_ones_without_replacing_parameter():
    """重新初始化将缩放恢复为 1，同时保留已经注册的参数对象。"""
    norm = RMSNorm(d_model=4, dtype=torch.float32)
    parameter = norm.weight
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, 3.0, 4.0, 5.0]))

    norm.reset_parameters()

    assert norm.weight is parameter
    torch.testing.assert_close(norm.weight, torch.ones(4), rtol=0, atol=0)

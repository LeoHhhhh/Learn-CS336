"""Linear 的开发测试：用已知答案和可检查的性质验证组件行为。"""

import math

import pytest
import torch

from model.modules.LinearModel import Linear


@pytest.fixture
def linear():
    """多个测试共用这组权重；每个测试都会得到一个新的 Linear。"""
    layer = Linear(input_dim=3, output_dim=2, device="cpu", dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]], dtype=torch.float64)
        )
    return layer


def test_weight_is_registered_parameter(linear):
    """权重必须能被 model.parameters() 找到，优化器才能更新它。"""
    parameters = dict(linear.named_parameters())

    assert set(parameters) == {"weight"}  # 只有权重，没有 bias。
    assert parameters["weight"] is linear.weight
    assert linear.weight.requires_grad
    assert linear.weight.shape == (2, 3)
    assert linear.weight.dtype == torch.float64
    assert linear.weight.device.type == "cpu"


def test_forward_known_values(linear):
    """准备输入 → 调用组件 → 与手算答案比较。"""
    x = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 0.0, 1.0]], dtype=torch.float64)

    actual = linear(x)

    # 第一行：[1+4+9, -1+0+6]；第二行：[-2+0+3, 2+0+2]。
    expected = torch.tensor([[14.0, 5.0], [1.0, 4.0]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("input_shape", [(3,), (4, 3), (2, 4, 3), (0, 3)])
def test_forward_supports_different_input_shapes(linear, input_shape):
    """同一个测试分别检查单向量、批量、序列和空 batch。"""
    x = torch.ones(input_shape, dtype=torch.float64)

    actual = linear(x)

    expected_shape = input_shape[:-1] + (2,)
    # 每个输入向量都是 [1, 1, 1]，手算输出是 [6, 1]。
    expected = torch.tensor([6.0, 1.0], dtype=torch.float64).expand(expected_shape)
    assert actual.shape == expected_shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_backward_known_gradients(linear):
    """前向能运行还不够：输入和权重都必须得到正确梯度。"""
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)

    loss = linear(x).sum()
    loss.backward()

    # loss = y1 + y2，因此每行权重的梯度都等于输入 x。
    expected_weight_grad = torch.tensor(
        [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.float64
    )
    # 输入的梯度是权重按列求和：[1-1, 2+0, 3+2]。
    expected_input_grad = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float64)
    assert linear.weight.grad is not None
    assert x.grad is not None
    torch.testing.assert_close(linear.weight.grad, expected_weight_grad, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, expected_input_grad, rtol=0, atol=0)


def test_initialization_follows_specification():
    """检查截断范围和大致分布，能发现全零、标准差用错等初始化问题。"""
    input_dim, output_dim = 64, 128
    sigma = math.sqrt(2.0 / (input_dim + output_dim))
    # 固定种子便于复现；退出后恢复随机状态，不影响其他测试。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = Linear(input_dim, output_dim, device="cpu", dtype=torch.float64)
    weights = layer.weight.detach()

    assert torch.isfinite(weights).all().item()
    assert (weights >= -3 * sigma).all().item()
    assert (weights <= 3 * sigma).all().item()
    # 截断后实际标准差会略小于 sigma，这里使用宽松容差。
    assert abs(weights.mean().item()) < 0.1 * sigma
    assert 0.9 * sigma < weights.std(unbiased=False).item() < 1.1 * sigma


def test_reset_parameters_updates_existing_parameter(linear):
    """重新初始化应修改参数值，同时保留已注册的 Parameter 对象。"""
    parameter = linear.weight
    previous_values = parameter.detach().clone()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        linear.reset_parameters()

    assert linear.weight is parameter
    assert not torch.equal(linear.weight.detach(), previous_values)

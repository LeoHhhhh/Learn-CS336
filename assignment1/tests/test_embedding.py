"""Embedding 的开发测试：查表、形状、参数学习和初始化。"""

import pytest
import torch

from model.modules.Embedding import Embedding


@pytest.fixture
def embedding():
    """使用小词表和固定向量，让预期结果可以直接手算。"""
    layer = Embedding(vocab_size=4, d_model=3, device="cpu", dtype=torch.float64)
    with torch.no_grad():
        layer.weights.copy_(
            torch.tensor(
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],
                 [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                dtype=torch.float64,
            )
        )
    return layer


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_weights_are_registered_trainable_parameters(dtype):
    """权重能够交给优化器，并遵循指定的形状、设备和数据类型。"""
    layer = Embedding(vocab_size=4, d_model=3, device="cpu", dtype=dtype)
    parameters = dict(layer.named_parameters())

    assert set(parameters) == {"weights"}
    assert parameters["weights"] is layer.weights
    assert layer.weights.requires_grad
    assert layer.weights.shape == (4, 3)
    assert layer.weights.device.type == "cpu"
    assert layer.weights.dtype == dtype
    assert layer(torch.tensor([0, 3], dtype=torch.long)).dtype == dtype


def test_lookup_known_values(embedding):
    """检查首尾 ID、输入顺序和重复 ID，而非只检查输出形状。"""
    token_ids = torch.tensor([[2, 0], [3, 2]], dtype=torch.long)

    actual = embedding(token_ids)

    expected = torch.tensor(
        [[[7.0, 8.0, 9.0], [1.0, 2.0, 3.0]],
         [[10.0, 11.0, 12.0], [7.0, 8.0, 9.0]]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("input_shape", [(), (3,), (2, 3), (2, 1, 3), (0,), (2, 0)])
def test_lookup_supports_different_input_shapes(embedding, input_shape):
    """输出在 ID 张量最后增加向量维度，也支持标量和空序列。"""
    token_ids = torch.zeros(input_shape, dtype=torch.long)

    actual = embedding(token_ids)

    expected_shape = input_shape + (3,)
    # 所有 ID 都为 0，所以所有输出向量都是固定的第 0 行。
    expected = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64).expand(expected_shape)
    assert actual.shape == expected_shape
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_repeated_ids_accumulate_gradients_and_weights_update(embedding):
    """同一 ID 的梯度累加，未使用行的查表梯度为零，向量可以被更新。"""
    token_ids = torch.tensor([2, 0, 2], dtype=torch.long)
    # 此处使用内置 SGD，仅用于验证 Embedding 是否可训练。
    optimizer = torch.optim.SGD(embedding.parameters(), lr=0.1)

    loss = embedding(token_ids).sum()
    loss.backward()

    # ID 0 出现一次，ID 2 出现两次，其他行未被查表。
    expected_grad = torch.tensor(
        [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0],
         [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    assert embedding.weights.grad is not None
    torch.testing.assert_close(embedding.weights.grad, expected_grad, rtol=0, atol=0)

    optimizer.step()

    # SGD 更新为原值减去 0.1 倍梯度；没有权重衰减，未使用行保持原值。
    expected_weights = torch.tensor(
        [[0.9, 1.9, 2.9], [4.0, 5.0, 6.0],
         [6.8, 7.8, 8.8], [10.0, 11.0, 12.0]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(embedding.weights, expected_weights)


def test_initialization_follows_specification():
    """检查标准差约为 1、截断范围为 [-3, 3]，避免照搬 Linear 的初始化。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        layer = Embedding(vocab_size=256, d_model=32, device="cpu", dtype=torch.float64)
    weights = layer.weights.detach()

    assert torch.isfinite(weights).all().item()
    assert (weights >= -3.0).all().item()
    assert (weights <= 3.0).all().item()
    # 用大矩阵和宽松容差检查分布；截断后实际标准差会略小于 1。
    assert abs(weights.mean().item()) < 0.1
    assert 0.9 < weights.std(unbiased=False).item() < 1.1


def test_reset_parameters_updates_existing_parameter(embedding):
    """重新初始化改变向量值，但保留优化器引用的 Parameter 对象。"""
    parameter = embedding.weights
    previous_values = parameter.detach().clone()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        embedding.reset_parameters()

    assert embedding.weights is parameter
    assert not torch.equal(embedding.weights.detach(), previous_values)

"""RoPE 的开发测试：当前输入约定为 (B,H,S,D)，位置为 (S,) 或 (B,S)。"""

import math

import pytest
import torch

from model.modules.RoPE import RoPE


def _reference_rotation(x, token_positions, theta):
    """用显式 2×2 旋转矩阵作参考，不使用被测缓存或奇偶切片算法。"""
    batch_size, _, seq_length, d_head = x.shape
    result = torch.empty_like(x, dtype=torch.float64)
    for batch in range(batch_size):
        for sequence in range(seq_length):
            if token_positions.ndim == 1:
                position = token_positions[sequence].item()
            else:
                position = token_positions[batch, sequence].item()
            for pair in range(d_head // 2):
                angle = position * theta ** (-2 * pair / d_head)
                c, s = math.cos(angle), math.sin(angle)
                rotation = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
                values = x[batch, :, sequence, 2 * pair:2 * pair + 2].to(torch.float64)
                result[batch, :, sequence, 2 * pair:2 * pair + 2] = values @ rotation.T
    return result.to(x.dtype)


def test_cache_matches_known_angles():
    """d_head=8 时，四对维度的频率应为 1、0.1、0.01、0.001。"""
    rope = RoPE(d_head=8, max_seq_len=4)
    angles = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0],
         [1.0, 0.1, 0.01, 0.001],
         [2.0, 0.2, 0.02, 0.002],
         [3.0, 0.3, 0.03, 0.003]],
        dtype=torch.float32,
    )

    assert rope.cos_cache.shape == (4, 4)
    assert rope.sin_cache.shape == (4, 4)
    torch.testing.assert_close(rope.cos_cache, angles.cos())
    torch.testing.assert_close(rope.sin_cache, angles.sin())


def test_tables_are_nonpersistent_buffers_without_trainable_parameters():
    """缓存属于模型，但不会交给优化器，也不保存进 state_dict。"""
    rope = RoPE(d_head=8, max_seq_len=4)
    buffers = dict(rope.named_buffers())

    assert set(buffers) == {"cos_cache", "sin_cache"}
    assert buffers["cos_cache"] is rope.cos_cache
    assert buffers["sin_cache"] is rope.sin_cache
    assert not rope.cos_cache.requires_grad
    assert not rope.sin_cache.requires_grad
    assert list(rope.parameters()) == []
    assert not rope.state_dict()


def test_forward_known_rotation_and_interleaved_order():
    """[1,0] 旋转为 [cos,sin]；[0,1] 旋转为 [-sin,cos]。"""
    rope = RoPE(d_head=4, max_seq_len=3)
    x = torch.tensor([[[[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]]])
    positions = torch.tensor([1, 2])

    actual = rope(x, positions)

    # 两对维度的频率分别为 1 和 0.01。
    expected = torch.tensor(
        [[[[math.cos(1.0), math.sin(1.0), -math.sin(0.01), math.cos(0.01)],
           [math.cos(2.0), math.sin(2.0), -math.sin(0.02), math.cos(0.02)]]]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_position_zero_leaves_vectors_unchanged():
    """位置为零时，所有角度均为零，所以每个向量应保持不变。"""
    rope = RoPE(d_head=8, max_seq_len=4)
    x = torch.linspace(-2.0, 2.0, steps=192).reshape(2, 3, 4, 8)

    actual = rope(x, torch.zeros(4, dtype=torch.long))

    torch.testing.assert_close(actual, x, rtol=0, atol=0)


@pytest.mark.parametrize("theta", [100.0, 10000.0])
@pytest.mark.parametrize("heads", [2, 3])
@pytest.mark.parametrize("batched_positions", [False, True])
def test_forward_matches_rotation_matrices(theta, heads, batched_positions):
    """覆盖共享位置、不同 batch 的位置，以及 B=H 时可能隐藏的广播错误。"""
    rope = RoPE(d_head=8, max_seq_len=16, theta=theta)
    x = torch.linspace(-2.0, 2.0, steps=2 * heads * 3 * 8).reshape(2, heads, 3, 8)
    positions = (
        torch.tensor([[0, 2, 4], [7, 8, 9]])
        if batched_positions else torch.tensor([1, 3, 5])
    )

    actual = rope(x, positions)
    expected = _reference_rotation(x, positions, theta)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_output_preserves_input_dtype(dtype):
    """float32 缓存参与计算后，输出仍应恢复为输入的 dtype。"""
    rope = RoPE(d_head=8, max_seq_len=8)
    x = torch.linspace(-1.0, 1.0, steps=64).reshape(1, 2, 4, 8).to(dtype)
    positions = torch.tensor([1, 3, 5, 7])

    actual = rope(x, positions)
    expected = _reference_rotation(x, positions, rope.theta)

    assert actual.dtype == dtype
    assert torch.isfinite(actual).all().item()
    tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_rotation_preserves_vector_lengths():
    """旋转改变方向，但不改变每个头、每个 token 向量的长度。"""
    rope = RoPE(d_head=8, max_seq_len=16)
    x = torch.linspace(-2.0, 2.0, steps=192).reshape(2, 3, 4, 8)
    positions = torch.tensor([[0, 1, 2, 3], [5, 7, 9, 11]])

    actual = rope(x, positions)

    torch.testing.assert_close(
        actual.square().sum(dim=-1), x.square().sum(dim=-1), rtol=1e-5, atol=1e-6
    )


def test_input_gradient_matches_rotation_matrices():
    """RoPE 没有可训练参数，但梯度仍应正确传回输入 Q/K。"""
    rope = RoPE(d_head=8, max_seq_len=16, theta=1000)
    x = torch.linspace(-1.0, 1.0, steps=96).reshape(2, 2, 3, 8).requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    positions = torch.tensor([[0, 2, 4], [5, 7, 9]])
    coefficients = torch.linspace(-0.5, 0.75, steps=96).reshape_as(x)

    (rope(x, positions) * coefficients).sum().backward()
    (_reference_rotation(reference_x, positions, rope.theta) * coefficients).sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all().item()
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=1e-5, atol=1e-6)

"""手写 AdamW 的开发测试：按作业的 epsilon 位置和先更新、再衰减的顺序验证。"""

import copy
import math

import pytest
import torch

from model.modules.LinearModel import Linear
from optimizer.AdamW import AdamW


def test_first_step_matches_hand_calculation():
    """用可精确表示的数手算，检查 epsilon 位置、偏差修正和衰减顺序。"""
    parameter = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    optimizer = AdamW(
        [parameter], lr=0.25, betas=(0.5, 0.75), eps=2.0, weight_decay=0.5
    )
    parameter.grad = torch.tensor(4.0, dtype=torch.float64)

    optimizer.step()

    # m=2，v=4，修正系数=0.25，梯度更新后为 2-0.25*2/(2+2)=1.875。
    # 再衰减：(1-0.25*0.5)*1.875=1.640625。
    torch.testing.assert_close(
        parameter, torch.tensor(1.640625, dtype=parameter.dtype), rtol=0, atol=0
    )
    state = optimizer.state[parameter]
    assert state["t"] == 1
    torch.testing.assert_close(state["m"], torch.tensor(2.0, dtype=parameter.dtype))
    torch.testing.assert_close(state["v"], torch.tensor(4.0, dtype=parameter.dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(), (3,), (2, 3)])
def test_constant_gradient_matches_closed_form_over_multiple_steps(shape, dtype):
    """恒定梯度有闭式解，无需复制被测实现的动量递推过程。"""
    count = math.prod(shape)
    initial = torch.linspace(-1.0, 1.0, count, dtype=dtype).reshape(shape)
    gradient = torch.linspace(0.1, 0.6, count, dtype=dtype)
    gradient[::2] *= -1
    gradient = gradient.reshape(shape)
    parameter = torch.nn.Parameter(initial.clone())
    lr, beta1, beta2, eps, decay = 0.02, 0.6, 0.8, 0.01, 0.03
    optimizer = AdamW(
        [parameter], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=decay
    )
    expected = initial.clone()

    for step in range(1, 6):
        parameter.grad = gradient.clone()
        optimizer.step()

        # 对恒定 g，m=g*(1-beta1**t)，v=g**2*(1-beta2**t)。
        # 代入作业公式，梯度更新量可化简为下面的闭式表达式。
        update = lr * gradient / (gradient.abs() + eps / math.sqrt(1 - beta2**step))
        expected = (expected - update) * (1 - lr * decay)
        torch.testing.assert_close(parameter, expected)
        state = optimizer.state[parameter]
        assert state["t"] == step
        torch.testing.assert_close(state["m"], gradient * (1 - beta1**step))
        torch.testing.assert_close(state["v"], gradient.square() * (1 - beta2**step))


@pytest.mark.parametrize("betas", [(0.9, 0.999), (0.5, 0.75), (0.0, 0.9)])
def test_changing_gradients_match_pytorch_without_epsilon_or_decay(betas):
    """eps=0、衰减=0 时与内置 AdamW 对照，覆盖梯度变号和历史动量。"""
    initial = torch.tensor([[1.0, -1.0], [2.0, -2.0]], dtype=torch.float64)
    parameter = torch.nn.Parameter(initial.clone())
    reference = torch.nn.Parameter(initial.clone())
    optimizer = AdamW([parameter], lr=0.03, betas=betas, eps=0, weight_decay=0)
    builtin = torch.optim.AdamW(
        [reference], lr=0.03, betas=betas, eps=0, weight_decay=0, foreach=False
    )
    # 第一轮各元素梯度均非零，保证 eps=0 时二阶动量的分母不为零。
    gradients = [
        [[0.5, -0.25], [1.0, -2.0]],
        [[0.0, 0.75], [-0.5, 0.0]],
        [[-1.0, 0.25], [0.0, 1.0]],
        [[0.25, -0.5], [2.0, -0.25]],
    ]

    for step, values in enumerate(gradients, start=1):
        gradient = torch.tensor(values, dtype=parameter.dtype)
        parameter.grad = gradient.clone()
        reference.grad = gradient.clone()
        optimizer.step()
        builtin.step()

        torch.testing.assert_close(parameter, reference)
        state, builtin_state = optimizer.state[parameter], builtin.state[reference]
        assert state["t"] == step
        torch.testing.assert_close(state["m"], builtin_state["exp_avg"])
        torch.testing.assert_close(state["v"], builtin_state["exp_avg_sq"])
        torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)


@pytest.mark.parametrize("decay", [0.0, 0.2])
def test_zero_gradients_stay_finite_and_only_apply_weight_decay(decay):
    """首次零梯度不能产生 NaN；有衰减时应按固定比例向零收缩。"""
    initial = torch.tensor([[1.0, -2.0], [0.0, 0.5]], dtype=torch.float64)
    parameter = torch.nn.Parameter(initial.clone())
    optimizer = AdamW([parameter], lr=0.1, weight_decay=decay)

    for step in range(1, 4):
        parameter.grad = torch.zeros_like(parameter)
        optimizer.step()

        assert torch.isfinite(parameter).all().item()
        torch.testing.assert_close(parameter, initial * (1 - 0.1 * decay)**step)
        state = optimizer.state[parameter]
        assert state["t"] == step
        torch.testing.assert_close(state["m"], torch.zeros_like(parameter), rtol=0, atol=0)
        torch.testing.assert_close(state["v"], torch.zeros_like(parameter), rtol=0, atol=0)


def test_missing_gradients_are_skipped_and_states_are_independent():
    """grad=None 时不更新或衰减参数，各参数只累计自己的实际更新步数。"""
    first = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    second = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    optimizer = AdamW([first, second], weight_decay=0.5)
    original_second = second.detach().clone()
    first.grad = torch.tensor([0.2, -0.4])
    optimizer.step()

    torch.testing.assert_close(second, original_second, rtol=0, atol=0)
    assert second not in optimizer.state
    saved_first = first.detach().clone()
    saved_state = copy.deepcopy(optimizer.state[first])

    first.grad = None
    second.grad = torch.tensor([-0.3, 0.7])
    optimizer.step()

    torch.testing.assert_close(first, saved_first, rtol=0, atol=0)
    assert optimizer.state[first]["t"] == saved_state["t"] == 1
    for key in ("m", "v"):
        torch.testing.assert_close(optimizer.state[first][key], saved_state[key], rtol=0, atol=0)
        assert optimizer.state[first][key].data_ptr() != optimizer.state[second][key].data_ptr()

    first.grad = torch.tensor([-0.2, 0.4])
    second.grad = None
    optimizer.step()
    assert optimizer.state[first]["t"] == 2
    assert optimizer.state[second]["t"] == 1


def test_parameter_groups_use_overrides_and_defaults():
    """两组参数使用不同的超参数，手算一次更新，检查默认值与覆盖值。"""
    first = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    second = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
    optimizer = AdamW(
        [
            {"params": [first], "lr": 0.25, "betas": (0.0, 0.0), "eps": 0.0},
            {"params": [second]},
        ],
        lr=0.5, betas=(0.5, 0.75), eps=2.0, weight_decay=0.5,
    )
    first.grad = torch.tensor(4.0, dtype=first.dtype)
    second.grad = torch.tensor(4.0, dtype=second.dtype)

    optimizer.step()

    # 第一组：(2-0.25*4/4)*(1-0.25*0.5)=1.53125。
    # 第二组：(2-0.5*2/(2+2))*(1-0.5*0.5)=1.3125。
    torch.testing.assert_close(first, torch.tensor(1.53125, dtype=first.dtype), rtol=0, atol=0)
    torch.testing.assert_close(second, torch.tensor(1.3125, dtype=second.dtype), rtol=0, atol=0)


def test_backward_updates_original_model_parameter_and_reduces_loss():
    """实际反向传播后，模型权重原地更新，且优化器状态不构建求导图。"""
    model = Linear(1, 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(2.0)
    original = model.weight
    pointer = original.data_ptr()
    optimizer = AdamW(model.parameters(), lr=0.05, weight_decay=0)
    inputs = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    initial_loss = model(inputs).square().mean().item()

    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        assert model.weight.grad is None
        loss = model(inputs).square().mean()
        loss.backward()
        assert model.weight.grad is not None
        optimizer.step()

        assert model.weight is original is optimizer.param_groups[0]["params"][0]
        assert model.weight.data_ptr() == pointer
        assert model.weight.requires_grad and model.weight.is_leaf
        assert model.weight.grad_fn is None
        for key in ("m", "v"):
            assert not optimizer.state[original][key].requires_grad
            assert optimizer.state[original][key].grad_fn is None

    assert model(inputs).square().mean().item() < initial_loss


def test_state_dict_resume_preserves_the_next_update():
    """加载优化器状态后，下一步应与未中断训练一致，包含 m/v/t 和超参数。"""
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optimizer = AdamW([parameter], lr=0.03, betas=(0.8, 0.95), eps=0.01, weight_decay=0.1)
    for gradient in ([0.5, -0.25], [-0.1, 0.75]):
        parameter.grad = torch.tensor(gradient, dtype=parameter.dtype)
        optimizer.step()

    saved = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = AdamW([restored_parameter], lr=0.9)
    restored.load_state_dict(saved)
    assert restored.param_groups[0]["lr"] == 0.03
    assert restored.state[restored_parameter]["t"] == 2

    gradient = torch.tensor([0.2, -0.5], dtype=parameter.dtype)
    parameter.grad = gradient.clone()
    restored_parameter.grad = gradient.clone()
    optimizer.step()
    restored.step()

    torch.testing.assert_close(parameter, restored_parameter, rtol=0, atol=0)
    assert optimizer.state[parameter]["t"] == restored.state[restored_parameter]["t"] == 3
    for key in ("m", "v"):
        torch.testing.assert_close(
            optimizer.state[parameter][key], restored.state[restored_parameter][key], rtol=0, atol=0
        )


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="当前测试环境没有可用 MPS"
    )),
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="当前测试环境没有可用 CUDA"
    )),
])
def test_updates_and_state_follow_parameter_device(device):
    """使用 float32，CPU 必测，MPS/CUDA 可用时自动检查参数和状态的设备。"""
    initial = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=torch.float32)
    gradient = torch.tensor([[0.5, -0.25], [0.75, -1.0]], dtype=torch.float32)
    parameter = torch.nn.Parameter(initial.to(device))
    optimizer = AdamW([parameter], lr=0.01, weight_decay=0.1)
    expected = initial.clone()

    for step in range(1, 4):
        parameter.grad = gradient.to(device).clone()
        optimizer.step()
        update = 0.01 * gradient / (gradient.abs() + 1e-8 / math.sqrt(1 - 0.999**step))
        expected = (expected - update) * (1 - 0.01 * 0.1)
        torch.testing.assert_close(parameter.detach().cpu(), expected, rtol=1e-5, atol=1e-6)
        for key in ("m", "v"):
            state_tensor = optimizer.state[parameter][key]
            assert state_tensor.device == parameter.device
            assert state_tensor.dtype == parameter.dtype
            assert state_tensor.shape == parameter.shape
            assert torch.isfinite(state_tensor).all().item()

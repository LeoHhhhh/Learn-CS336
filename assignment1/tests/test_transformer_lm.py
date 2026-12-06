"""完整语言模型的开发测试：token ID 到 logits、因果性和端到端训练。"""

import math

import pytest
import torch
import torch.nn.functional as F

from model.TransformerLM import TransformerLM


def _make_model(num_layer=2, d_model=8, num_head=2, vocab_size=17, dtype=torch.float32):
    """使用小模型检查接口，避免每次测试都创建正式训练规模的模型。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return TransformerLM(
            num_layer=num_layer, d_model=d_model, num_head=num_head,
            max_seq_len=8, vocab_size=vocab_size, device="cpu", dtype=dtype,
        )


def test_all_layers_are_registered_and_have_independent_parameters():
    """各个 Block 以及输入、输出层的参数独立，优化器能找到所有权重。"""
    model = _make_model(num_layer=3)
    parameters = dict(model.named_parameters())
    blocks = list(model.transformer_layers)

    assert len(blocks) == 3
    assert len({id(block) for block in blocks}) == 3
    assert len(parameters) == 3 + 9 * 3  # Embedding、最终 RMSNorm、输出层，加每层九组参数。
    assert {"embedding_layer.weights", "final_rmsnorm.weight", "to_logits.weight"} <= parameters.keys()
    for index in range(3):
        assert f"transformer_layers.{index}.rms_bef_attn.weight" in parameters
        assert f"transformer_layers.{index}.swiglu_ffn.down.weight" in parameters
    parameter_sets = [{id(parameter) for parameter in block.parameters()} for block in blocks]
    for first in range(3):
        for second in range(first + 1, 3):
            assert parameter_sets[first].isdisjoint(parameter_sets[second])
    assert model.embedding_layer.weights.data_ptr() != model.to_logits.weight.data_ptr()
    assert all(parameter.requires_grad for parameter in parameters.values())


def test_known_embeddings_identity_blocks_and_output_logits():
    """将 Block 变为恒等映射，手算 Embedding、最终 RMSNorm 和输出投影。"""
    model = _make_model(num_layer=2, d_model=2, num_head=1, vocab_size=3)
    with torch.no_grad():
        model.embedding_layer.weights.copy_(
            torch.tensor([[2.0, 2.0], [3.0, -3.0], [-4.0, 4.0]])
        )
        for block in model.transformer_layers:
            block.attn_block.wo.weight.zero_()
            block.swiglu_ffn.down.weight.zero_()
        model.final_rmsnorm.weight.copy_(torch.tensor([2.0, 0.5]))
        model.to_logits.weight.copy_(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        )
    token_ids = torch.tensor([[0, 1, 2], [2, 0, 1]], dtype=torch.long)

    actual = model(token_ids)

    eps = model.final_rmsnorm.eps
    a = 2.0 / math.sqrt(4.0 + eps)
    b = 3.0 / math.sqrt(9.0 + eps)
    c = 4.0 / math.sqrt(16.0 + eps)
    logits_0 = [2 * a, 0.5 * a, 1.5 * a]
    logits_1 = [2 * b, -0.5 * b, 2.5 * b]
    logits_2 = [-2 * c, 0.5 * c, -2.5 * c]
    expected = torch.tensor([[logits_0, logits_1, logits_2], [logits_2, logits_0, logits_1]])
    # 预期中有负数和大于 1 的值，也能发现模型末尾误加 softmax。
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("layers,batch,sequence,dimension,heads,vocab", [
    (1, 2, 3, 8, 2, 17),
    (2, 1, 5, 12, 3, 23),
    (3, 2, 1, 8, 2, 19),
    (4, 1, 8, 8, 2, 17),
])
def test_logits_shape_and_dtype(layers, batch, sequence, dimension, heads, vocab, dtype):
    """覆盖多层、不同 batch/序列长度和词表，包含单 token 和缓存上限长度。"""
    model = _make_model(layers, dimension, heads, vocab, dtype)
    token_ids = torch.arange(batch * sequence).reshape(batch, sequence) % vocab

    logits = model(token_ids)

    assert logits.shape == (batch, sequence, vocab)
    assert logits.dtype == dtype
    assert torch.isfinite(logits).all().item()


def test_future_token_ids_do_not_change_previous_logits():
    """改变未来 token ID，不能影响之前位置预测下一个 token 的 logits。"""
    model = _make_model()
    token_ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
    modified = token_ids.clone()
    modified[:, 2:] += 5

    with torch.no_grad():
        before, after = model(token_ids), model(modified)

    torch.testing.assert_close(before[:, :2], after[:, :2], rtol=1e-5, atol=1e-6)
    assert not torch.allclose(before[:, 2:], after[:, 2:])


def test_batch_samples_do_not_affect_each_other():
    """修改第二个样本，不能影响第一个样本的词表分数。"""
    model = _make_model()
    token_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    modified = token_ids.clone()
    modified[1] += 5

    with torch.no_grad():
        before, after = model(token_ids), model(modified)

    torch.testing.assert_close(before[0], after[0], rtol=1e-5, atol=1e-6)


def test_short_prefix_matches_corresponding_part_of_long_sequence():
    """无 KV cache 时输入完整前缀，已存在位置的输出应与长序列一致。"""
    model = _make_model()
    token_ids = torch.tensor([[1, 2, 3, 4, 5]])

    with torch.no_grad():
        full_logits = model(token_ids)
        for length in (1, 3):
            prefix_logits = model(token_ids[:, :length])
            torch.testing.assert_close(
                prefix_logits, full_logits[:, :length], rtol=1e-5, atol=1e-6
            )


def test_cross_entropy_backward_and_parameter_update():
    """下一 token 预测损失能传回所有层，优化器能够更新 Embedding 和输出层。"""
    model = _make_model()
    # 每行是长度 S+1 的训练窗口，输入与目标错开一个位置。
    windows = torch.tensor([[1, 2, 3, 4], [4, 1, 5, 6]], dtype=torch.long)
    token_ids, targets = windows[:, :-1], windows[:, 1:]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    original_ids = token_ids.clone()
    original_embedding = model.embedding_layer.weights.detach().clone()
    original_head = model.to_logits.weight.detach().clone()

    logits = model(token_ids)
    # 内置交叉熵与 SGD 仅用于测试模型，不替代作业后续的手写实现。
    loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), targets.reshape(-1))
    assert torch.isfinite(loss).item()
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"{name} 没有参与损失计算"
        assert torch.isfinite(parameter.grad).all().item(), f"{name} 的梯度包含非有限值"
    # token 0 没有用于输入；输入 Embedding 未与输出层共享，故该行梯度应为零。
    torch.testing.assert_close(
        model.embedding_layer.weights.grad[0], torch.zeros(model.d_model), rtol=0, atol=0
    )
    optimizer.step()

    assert not torch.equal(model.embedding_layer.weights.detach(), original_embedding)
    assert not torch.equal(model.to_logits.weight.detach(), original_head)
    torch.testing.assert_close(token_ids, original_ids, rtol=0, atol=0)

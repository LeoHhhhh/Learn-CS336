"""检查生成时的因果续写、停止条件、采样分布和 checkpoint 加载。"""

import pytest
import torch

from generate import generate_tokens, load_model, sample_next_token
from model.TransformerLM import TransformerLM


class ToyLM(torch.nn.Module):
    """每次把最后一个 token 加一，便于独立检查续写循环。"""

    max_seq_len = 3

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x):
        assert not self.training
        assert not torch.is_grad_enabled()
        self.inputs.append(x.clone())
        logits = torch.full((*x.shape, 11), -100.0)
        logits.scatter_(-1, ((x + 1) % 11).unsqueeze(-1), 100.0)
        return logits


def test_generation_uses_last_position_and_sliding_context():
    model = ToyLM()
    prompt = torch.tensor([0, 1, 2, 3])
    output = generate_tokens(model, prompt, max_new_tokens=3, temperature=0)

    assert output.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert [x.tolist() for x in model.inputs] == [
        [[1, 2, 3]], [[2, 3, 4]], [[3, 4, 5]],
    ]
    assert prompt.tolist() == [0, 1, 2, 3]


def test_generation_stops_on_eos_without_an_extra_forward():
    model = ToyLM()
    output = generate_tokens(
        model, torch.tensor([2]), max_new_tokens=20, temperature=0, eos_token_id=4,
    )
    assert output.tolist() == [2, 3, 4]
    assert len(model.inputs) == 2


def test_zero_new_tokens_preserves_prompt_without_forward():
    model = ToyLM()
    assert generate_tokens(model, torch.tensor([2]), max_new_tokens=0).tolist() == [2]
    assert not model.inputs


@pytest.mark.parametrize("temperature,top_p,expected", [
    (1.0, 0.65, [2 / 3, 1 / 3, 0]),
    (1.0, 0.01, [1, 0, 0]),  # 至少保留概率最高的一个 token。
    (1.0, 1.0, [0.6, 0.3, 0.1]),
    (0.5, 1.0, [36 / 46, 9 / 46, 1 / 46]),
])
def test_sampling_distribution(monkeypatch, temperature, top_p, expected):
    # logits 按非排序顺序提供，检查 top-p 排序后能映射回原来的 token ID。
    logits = torch.tensor([0.3, 0.1, 0.6]).log()

    def fake_multinomial(probabilities, num_samples):
        actual = probabilities if top_p < 1 else probabilities[[2, 0, 1]]
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float32))
        assert num_samples == 1
        return torch.tensor([0 if top_p < 1 else 2])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    assert sample_next_token(logits, temperature, top_p).tolist() == [2]


@pytest.mark.parametrize("temperature,top_p", [(-1, 0.9), (float("nan"), 0.9), (1, 0), (1, 1.1)])
def test_invalid_sampling_arguments(temperature, top_p):
    with pytest.raises(ValueError):
        sample_next_token(torch.zeros(5), temperature, top_p)


def test_load_checkpoint_restores_logits_and_infers_architecture(tmp_path):
    original = TransformerLM(
        num_layer=2, d_model=8, num_head=2, max_seq_len=5, vocab_size=17,
        device="cpu", dtype=torch.float32,
    ).eval()
    path = tmp_path / "model.pt"
    torch.save({"model": original.state_dict(), "optimizer": {}, "iteration": 37}, path)
    restored, iteration = load_model(path, num_heads=2, context_length=5, device="cpu")
    assert iteration == 37
    assert (restored.num_layer, restored.d_model, restored.vocab_size) == (2, 8, 17)
    assert not restored.training
    x = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(restored(x), original(x), rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in restored.parameters())

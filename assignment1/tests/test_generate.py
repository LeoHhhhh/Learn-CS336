"""检查生成时的因果续写、停止条件、采样分布和 checkpoint 加载。"""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import generate
from generate import generate_tokens, load_model, sample_next_token, synchronize_device
from model.TransformerLM import TransformerLM


class ToyLM(torch.nn.Module):
    """每次把最后一个 token 加一，便于独立检查续写循环。"""

    max_seq_len = 3

    def __init__(self):
        super().__init__()
        self.inputs = []
        self.past_lengths = []
        self.cache_flags = []

    def forward(self, x, *, past_key_values=None, use_cache=False):
        assert not self.training
        assert not torch.is_grad_enabled()
        self.inputs.append(x.clone())
        self.past_lengths.append(
            0 if past_key_values is None else past_key_values[0][0].shape[-2]
        )
        self.cache_flags.append(use_cache)
        logits = torch.full((*x.shape, 11), -100.0)
        logits.scatter_(-1, ((x + 1) % 11).unsqueeze(-1), 100.0)
        if use_cache:
            # 测试替身用 token ID 表示 KV，只检查缓存长度与传递。
            values = x[:, None, :, None].float()
            if past_key_values is not None:
                values = torch.cat((past_key_values[0][0], values), dim=-2)
            assert values.shape[-2] <= self.max_seq_len
            return logits, [(values, values.clone())]
        return logits


@pytest.mark.parametrize("use_cache", [False, True])
def test_generation_uses_last_position_and_sliding_context(use_cache):
    model = ToyLM()
    prompt = torch.tensor([0, 1, 2, 3])
    output = generate_tokens(
        model, prompt, max_new_tokens=3, temperature=0, use_cache=use_cache,
    )

    assert output.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert [x.tolist() for x in model.inputs] == [
        [[1, 2, 3]], [[2, 3, 4]], [[3, 4, 5]],
    ]
    assert prompt.tolist() == [0, 1, 2, 3]
    assert model.cache_flags == [use_cache] * 3
    assert model.past_lengths == [0, 0, 0]


@pytest.mark.parametrize("use_cache", [False, True])
def test_generation_stops_on_eos_without_an_extra_forward(use_cache):
    model = ToyLM()
    output = generate_tokens(
        model, torch.tensor([2]), max_new_tokens=20, temperature=0, eos_token_id=4,
        use_cache=use_cache,
    )
    assert output.tolist() == [2, 3, 4]
    assert len(model.inputs) == 2
    assert model.past_lengths == ([0, 1] if use_cache else [0, 0])


@pytest.mark.parametrize("use_cache", [False, True])
def test_zero_new_tokens_preserves_prompt_without_forward(use_cache):
    model = ToyLM()
    assert generate_tokens(
        model, torch.tensor([2]), max_new_tokens=0, use_cache=use_cache,
    ).tolist() == [2]
    assert not model.inputs


def test_cached_generation_uses_incremental_inputs_and_rebuilds_full_window():
    model = ToyLM()
    output = generate_tokens(
        model, torch.tensor([0]), max_new_tokens=5, temperature=0, use_cache=True,
    )

    assert output.tolist() == [0, 1, 2, 3, 4, 5]
    assert [x.tolist() for x in model.inputs] == [
        [[0]], [[1]], [[2]], [[1, 2, 3]], [[2, 3, 4]],
    ]
    assert model.past_lengths == [0, 1, 2, 0, 0]
    assert model.cache_flags == [True] * 5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("prompt", [[1, 2], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7]])
def test_real_model_cached_generation_matches_uncached_through_window_overflow(dtype, prompt):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        model = TransformerLM(
            num_layer=2, d_model=8, num_head=2, max_seq_len=5, vocab_size=17,
            device="cpu", dtype=dtype,
        )
    prompt_ids = torch.tensor(prompt, dtype=torch.long)

    uncached = generate_tokens(
        model, prompt_ids, max_new_tokens=8, temperature=0, use_cache=False,
    )
    cached = generate_tokens(
        model, prompt_ids, max_new_tokens=8, temperature=0, use_cache=True,
    )

    assert torch.equal(cached, uncached)
    assert prompt_ids.tolist() == prompt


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


@pytest.mark.parametrize("device", ["cpu", "cuda:1", "mps"])
def test_timing_synchronizes_only_the_requested_device(monkeypatch, device):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("cuda", device)))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(("mps", None)))

    synchronize_device(device)

    expected = {
        "cpu": [],
        "cuda:1": [("cuda", torch.device("cuda:1"))],
        "mps": [("mps", None)],
    }
    assert calls == expected[device]


@pytest.fixture
def inference_files(tmp_path):
    """创建总是优先预测 EOS 的小模型，检查实际生成数而非请求上限。"""
    tokenizer = Tokenizer(WordLevel(
        {"<unk>": 0, "<|endoftext|>": 1, "hello": 2, "world": 3},
        unk_token="<unk>",
    ))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens(["<|endoftext|>"])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        model = TransformerLM(
            num_layer=2, d_model=4, num_head=1, max_seq_len=4, vocab_size=4,
            device="cpu", dtype=torch.float32,
        )
    with torch.no_grad():
        model.embedding_layer.weights.fill_(1)
        for layer in model.transformer_layers:
            layer.attn_block.wo.weight.zero_()
            layer.swiglu_ffn.down.weight.zero_()
        model.to_logits.weight.zero_()
        model.to_logits.weight[1].fill_(1)
    checkpoint_path = tmp_path / "model.pt"
    torch.save({"model": model.state_dict(), "iteration": 3}, checkpoint_path)
    return checkpoint_path, tokenizer_path


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("max_new_tokens", [0, 8])
def test_cli_reports_actual_token_throughput_and_end_to_end_time(
    monkeypatch, capsys, tmp_path, inference_files, use_cache, max_new_tokens,
):
    checkpoint_path, tokenizer_path = inference_files
    output_path = tmp_path / "generations" / "story.txt"
    monkeypatch.setattr(generate.sys, "argv", [
        "generate.py", "--checkpoint", str(checkpoint_path),
        "--tokenizer", str(tokenizer_path), "--device", "cpu",
        "--num-heads", "1", "--context-length", "4", "--prompt", "hello world",
        "--temperature", "0", "--max-new-tokens", str(max_new_tokens),
        "--kv-cache" if use_cache else "--no-kv-cache",
        "--output", str(output_path),
    ])
    generation_seconds = 2.0 if max_new_tokens else 0.0
    clock_values = iter([100.0, 110.0, 110.0 + generation_seconds, 113.0])
    events = []

    def clock():
        events.append("clock")
        return next(clock_values)

    def synchronize(device):
        assert device == torch.device("cpu")
        events.append("synchronize")

    monkeypatch.setattr(generate, "perf_counter", clock)
    monkeypatch.setattr(generate, "synchronize_device", synchronize)

    generate.main()

    captured = capsys.readouterr()
    generated_tokens = 1 if max_new_tokens else 0
    assert captured.out == "hello world\n"
    assert output_path.read_text(encoding="utf-8") == "hello world\n"
    assert f"kv_cache={use_cache}" in captured.err
    assert f"generated_tokens={generated_tokens}" in captured.err
    assert f"generation_time_s={generation_seconds:.4f}" in captured.err
    assert f"tokens_per_second={0.5 if max_new_tokens else 0.0:.2f}" in captured.err
    assert "end_to_end_time_s=13.0000" in captured.err
    assert events == ["clock", "synchronize", "clock", "synchronize", "clock", "clock"]

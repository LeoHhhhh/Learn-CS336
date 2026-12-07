"""加载训练好的 checkpoint，自回归续写。用法见 INFERENCE.md。"""

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from tokenizers import Tokenizer

from model.TransformerLM import TransformerLM


PROJECT_DIR = Path(__file__).resolve().parent


def load_model(
    checkpoint_path: Path,
    *,
    num_heads: int,
    context_length: int,
    device: str,
) -> tuple[TransformerLM, int]:
    """从权重读取词表大小、隐藏维度和层数；头数必须与训练时一致。"""
    # mmap 按需读取，推理只用 model 权重，不恢复 optimizer 的两个动量张量。
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True,
    )
    weights = checkpoint["model"]
    vocab_size, d_model = weights["embedding_layer.weights"].shape
    layer_indices = {
        int(key.split(".")[1])
        for key in weights if key.startswith("transformer_layers.")
    }
    if layer_indices != set(range(len(layer_indices))) or not layer_indices:
        raise ValueError("checkpoint 中的 Transformer 层编号必须从 0 连续开始")
    if num_heads <= 0 or d_model % num_heads or (d_model // num_heads) % 2:
        raise ValueError("num_heads 必须整除 d_model，且每头维度必须为偶数")
    if context_length <= 0:
        raise ValueError("context_length 必须大于 0")

    model = TransformerLM(
        num_layer=len(layer_indices),
        d_model=d_model,
        num_head=num_heads,
        max_seq_len=context_length,
        vocab_size=vocab_size,
        device="cpu",
        dtype=weights["embedding_layer.weights"].dtype,
    )
    model.load_state_dict(weights, strict=True)
    model = model.to(device)
    model.eval()
    return model, int(checkpoint["iteration"])


def sample_next_token(
    logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.9,
) -> torch.Tensor:
    """从最后一个位置的 (vocab_size,) logits 选出一个 token，返回形状 (1,)。"""
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是有限的非负数；0 表示贪心解码")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p 必须满足 0 < top_p <= 1")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1:
        sorted_probs, sorted_ids = torch.sort(probabilities, descending=True)
        # 保留累计概率达到 top_p 的那一个 token，再去掉它之后的候选。
        remove = torch.cumsum(sorted_probs, dim=-1) > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum()
        sampled_rank = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_ids[sampled_rank]
    return torch.multinomial(probabilities, num_samples=1)


@torch.inference_mode()
def generate_tokens(
    model: TransformerLM,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    eos_token_id: int | None = None,
    use_cache: bool = False,
) -> torch.Tensor:
    """单条提示词续写，返回包含原始提示词的一维 token ID 张量。

    默认不启用 KV cache；启用后在窗口内增量解码，窗口满时重新 prefill，
    保持与无缓存模式相同的最近窗口和位置编码语义。
    """
    if prompt_ids.ndim != 1 or prompt_ids.numel() == 0:
        raise ValueError("prompt_ids 必须是非空的一维 token ID 张量")
    if prompt_ids.dtype != torch.long:
        raise TypeError("prompt_ids 的 dtype 必须为 torch.long")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 不能小于 0")

    model.eval()
    token_ids = prompt_ids.clone()
    past_key_values = None
    for _ in range(max_new_tokens):
        if use_cache:
            cache_length = (
                0 if past_key_values is None else past_key_values[0][0].shape[-2] # (B, H, S, d_head)
            )
            if past_key_values is None or cache_length >= model.max_seq_len:
                # 首次 prefill，或窗口滑动后重建缓存；RoPE 位置重新从 0 开始。
                x = token_ids[-model.max_seq_len:].unsqueeze(0)
                past_key_values = None
            else:
                # 最新采样的 token 尚未进入缓存，形状 (1, 1)。
                x = token_ids[-1:].unsqueeze(0)
            logits, past_key_values = model(
                x, past_key_values=past_key_values, use_cache=True,
            )
        else:
            # 无 KV cache：每步重新计算最近一个上下文窗口，B=1。
            x = token_ids[-model.max_seq_len:].unsqueeze(0)
            logits = model(x)                   # (1, S, vocab_size)
        last_logits = logits[0, -1, :]          # 只用最后一个位置预测下一个 token。
        next_token = sample_next_token(last_logits, temperature, top_p)
        token_ids = torch.cat((token_ids, next_token))
        if eos_token_id is not None and next_token.item() == eos_token_id:
            break
    return token_ids


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize_device(device: str | torch.device) -> None:
    """等待指定设备的异步计算结束，使墙钟计时覆盖实际执行。"""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    end_to_end_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_DIR / "checkpoints" / "pretrain_40k.pt")
    parser.add_argument("--tokenizer", type=Path,
                        default=PROJECT_DIR / "bpe" / "bpe_tokenizer" / "tokenizer.json")
    parser.add_argument("--prompt", default="Once upon a time, there was a little rabbit who")
    parser.add_argument("--num-heads", type=int, default=16,
                        help="必须与训练时相同；当前云端模型为 16，权重形状无法推断此值")
    parser.add_argument("--context-length", type=int, default=256,
                        help="当前云端模型训练时的上下文长度为 256")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--kv-cache", dest="use_cache", action=argparse.BooleanOptionalAction,
                        default=False, help="启用每层独立的 KV cache；默认关闭")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="可选：把提示词和续写保存成 UTF-8 文本")
    args = parser.parse_args()

    device = choose_device(args.device)
    model, iteration = load_model(
        args.checkpoint, num_heads=args.num_heads,
        context_length=args.context_length, device=device,
    )
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != model.vocab_size:
        raise ValueError("分词器词表大小与模型不一致，请使用训练时的 tokenizer.json")
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not prompt_ids:
        raise ValueError("提示词编码后为空，请输入一段故事开头")
    eos_token_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_token_id is None:
        raise ValueError("分词器缺少训练时的故事结束符 <|endoftext|>")

    # 在模型加载后设随机种子，方便用相同提示词和参数复现采样。
    torch.manual_seed(args.seed)
    x = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    synchronize_device(x.device)
    generation_start = perf_counter()
    output_ids = generate_tokens(
        model, x, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_p=args.top_p, eos_token_id=eos_token_id,
        use_cache=args.use_cache,
    )
    synchronize_device(x.device)
    generation_seconds = perf_counter() - generation_start
    generated_tokens = output_ids.numel() - x.numel()
    tokens_per_second = (
        generated_tokens / generation_seconds if generation_seconds > 0 else 0.0
    )
    text = tokenizer.decode(output_ids.tolist(), skip_special_tokens=True)
    print(
        f"checkpoint step={iteration}; device={device}; "
        f"layers={model.num_layer}; d_model={model.d_model}; heads={model.num_head}; "
        f"kv_cache={args.use_cache}; "
        f"generated_tokens={generated_tokens}",
        file=sys.stderr,
    )
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    end_to_end_seconds = perf_counter() - end_to_end_start
    print(
        f"generation_time_s={generation_seconds:.4f}; "
        f"tokens_per_second={tokens_per_second:.2f}; "
        f"end_to_end_time_s={end_to_end_seconds:.4f}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

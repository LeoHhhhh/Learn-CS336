"""
训练循环
从 assignment1 目录运行：python3 train.py
"""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from checkpoint import load_checkpoint, save_checkpoint
from data_loader import get_batch
from model.TransformerLM import TransformerLM
from model.modules.tools import (
    cosine_lr_scheduler,
    cross_entropy,
    gradient_clipping,
)
from optimizer.AdamW import AdamW


PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class TrainConfig:
    """集中管理配置"""

    # 由 preprocess.py 生成的一维整数 token ID 数组。
    train_tokens_path: Path = PROJECT_DIR / "data" / "train_tokens.npy"
    val_tokens_path: Path | None = PROJECT_DIR / "data" / "val_tokens.npy"  # 设为 None 可暂时跳过验证。

    # 小模型调试配置；vocab_size 要与实际分词器及 token ID 范围匹配。
    device: str = "mps"
    dtype: torch.dtype = torch.float32
    vocab_size: int = 50257
    num_layer: int = 2
    d_model: int = 64
    num_head: int = 4
    context_length: int = 64  # 同时用作模型的 max_seq_len。
    batch_size: int = 4

    # 训练步数与学习率。step 从 0 开始，completed_steps 表示已完成更新次数。
    total_steps: int = 1000
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    decay_end_step: int = 1000
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_norm: float = 1.0

    # 日志、验证与保存。
    seed: int = 42
    log_every: int = 10
    eval_every: int = 100
    eval_batches: int = 10
    save_every: int = 100
    checkpoint_path: Path = PROJECT_DIR / "checkpoints" / "debug.pt"
    resume_path: Path | None = None  # 继续训练时，填写已有 checkpoint 路径。


def load_token_data(path: Path) -> np.ndarray:
    """读取已经分词并保存为 .npy 的一维 token ID 数组，返回一维整数 token 数组，形状为 (N,)。"""
    # mmap_mode="r" 按需读取数据
    tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1:
        raise ValueError("token 数据必须是一维数组，形状为 (N,)")

    if not np.issubdtype(tokens.dtype, np.integer):
        raise TypeError("token ID 必须是整数类型")

    return tokens


def build_model_and_optimizer(config: TrainConfig) -> tuple[TransformerLM, AdamW]:
    """创建模型并放到目标设备，再用它的参数创建 AdamW。"""
    # 1. 调用 TransformerLM，构造参数从 config 中读取
    # 2. 调用 model.to(config.device)，将参数和 RoPE buffer 一起迁移
    # 3. 调用手写 AdamW，params 使用 model.parameters()
    #    lr 使用 config.max_lr，其他参数使用 config，后续每一步会用调度器重新设置 lr
    # 4. 返回 (model, optimizer)
    model = TransformerLM(
                num_layer=config.num_layer,
                d_model=config.d_model,
                num_head=config.num_head,
                max_seq_len=config.context_length,
                vocab_size=config.vocab_size,
                device=config.device,
                dtype=config.dtype
            )
    # 迁移模型参数和注册的buffer
    model = model.to(config.device)

    optimizer = AdamW(
                    model.parameters(),
                    lr = config.max_lr,
                    betas = config.betas,
                    eps = config.eps,
                    weight_decay=config.weight_decay
                )

    return model, optimizer


def train_step(
    step: int,
    model: TransformerLM,
    optimizer: AdamW,
    train_tokens: np.ndarray, # 一维整数token IDs
    config: TrainConfig,
) -> tuple[torch.Tensor, float]:
    """完成一次参数更新，返回 (已 detach 的标量损失, 当前学习率)。"""
    # 不加 @torch.no_grad()，训练需要记录求导图。
    # 1. 调用 cosine_lr_scheduler(step, ...)，得到当前 lr。
    #    遍历 optimizer.param_groups，把每组的 ["lr"] 设置为该值。
    # 2. 调用 get_batch，获得 x/y，形状都应为 (batch_size, context_length)。
    # 3. 调用 optimizer.zero_grad()，清除上一轮的梯度。
    # 4. 调用 model(x)，得到形状为 (B, S, vocab_size) 的 logits。
    # 5. 调用 cross_entropy(logits, y)，得到标量 loss。
    # 6. 调用 loss.backward()，计算各个模型参数的梯度。
    # 7. 调用 gradient_clipping(model.parameters(), config.max_norm)。
    # 8. 调用 optimizer.step()，更新模型参数。
    # 9. 返回 (loss.detach(), lr)。detach 后，日志不会保留本轮计算图。
    cur_lr = cosine_lr_scheduler(
                step=step,
                max_lr=config.max_lr,
                min_lr=config.min_lr,
                warmup_steps=config.warmup_steps,
                decay_end_step=config.decay_end_step
            )
    for group in optimizer.param_groups:
        group["lr"] = cur_lr

    x, y = get_batch(
            train_tokens,
            batch_size=config.batch_size,
            context_length=config.context_length,
            device=config.device
        )

    optimizer.zero_grad()
    logits = model(x)
    loss = cross_entropy(logits=logits, targets=y)
    loss.backward()
    gradient_clipping(model.parameters(), max_norm=config.max_norm)
    optimizer.step()

    return loss.detach(), cur_lr


@torch.no_grad()
def evaluate(model: TransformerLM, val_tokens: np.ndarray, config: TrainConfig) -> float:
    """计算若干验证 batch 的平均交叉熵，只评估，不更新参数。"""
    # main 已负责切换 model.eval()/model.train()；本函数不需要再切换模式。
    # 1. 从 val_tokens 采样 config.eval_batches 个 batch。
    # 2. 每个 batch 执行前向传播和 cross_entropy，收集 loss.item()。
    # 3. 返回这些损失的平均值（Python float）。
    # 不调用 backward、梯度裁剪或 optimizer.step。
    total_loss = 0.0

    for _ in range(config.eval_batches):
        val_x, val_y = get_batch(
            val_tokens,
            batch_size=config.batch_size,
            context_length=config.context_length,
            device=config.device,
        )

        pred_logits = model(val_x)
        pred_loss = cross_entropy(pred_logits, val_y)
        total_loss += pred_loss.item()

    return total_loss / config.eval_batches


def main() -> None:
    config = TrainConfig()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    # 准备数据
    train_tokens = load_token_data(config.train_tokens_path)
    val_tokens = (
        load_token_data(config.val_tokens_path)
        if config.val_tokens_path is not None
        else None
    )

    # 准备模型与优化器
    model, optimizer = build_model_and_optimizer(config)

    # 恢复训练：load_checkpoint 返回的是已经完成的参数更新次数
    start_iteration = 0
    if config.resume_path is not None:
        start_iteration = load_checkpoint(config.resume_path, model, optimizer)

    model.train()
    for step in range(start_iteration, config.total_steps):
        # 参数更新。
        loss, lr = train_step(step, model, optimizer, train_tokens, config)
        completed_steps = step + 1

        if completed_steps % config.log_every == 0:
            print(f"step={completed_steps} train_loss={loss.item():.4f} lr={lr:.3e}")

        # 验证后恢复训练模式。
        if val_tokens is not None and completed_steps % config.eval_every == 0:
            model.eval()
            val_loss = evaluate(model, val_tokens, config)
            model.train()
            print(f"step={completed_steps} val_loss={val_loss:.4f}")

        # 更新完成后再保存 最后一步也保存
        if completed_steps % config.save_every == 0 or completed_steps == config.total_steps:
            config.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(model, optimizer, completed_steps, config.checkpoint_path)
            print(f"saved checkpoint: {config.checkpoint_path}")


if __name__ == "__main__":
    main()

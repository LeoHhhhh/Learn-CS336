"""BPE 分词器的数据读取、训练、编码示例与评估。"""

import os
import random
import time
from collections.abc import Iterable, Iterator
from typing import BinaryIO

import psutil
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


END_OF_TEXT_TOKEN = "<|endoftext|>"
SPECIAL_TOKENS = [
    END_OF_TEXT_TOKEN,
    "<|unk|>",
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
]
DEFAULT_VOCAB_SIZE = 50_257
DEFAULT_CHUNK_SIZE = 1_000_000
BYTES_PER_MB = 1024 * 1024


# 运行状态监控
def get_memory_mb() -> float:
    """返回当前进程的常驻内存大小，单位为 MB。"""
    return psutil.Process(os.getpid()).memory_info().rss / BYTES_PER_MB


def log_status(prefix: str, bytes_processed: int, start_time: float) -> None:
    """打印内存占用、已处理数据量与平均吞吐量。"""
    elapsed = time.time() - start_time
    processed_mb = bytes_processed / BYTES_PER_MB
    throughput = processed_mb / elapsed if elapsed > 0 else 0.0

    print(
        f"{prefix} | "
        f"mem={get_memory_mb():7.1f} MB | "
        f"data={processed_mb:8.1f} MB | "
        f"speed={throughput:6.2f} MB/s"
    )


# 数据读取
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """将二进制文件的分块边界对齐到特殊 Token 的起始位置。

    边界重叠时，实际块数可能少于预期。此工具独立于下方的流式训练读取。
    """
    assert isinstance(split_special_token, bytes), (
        "必须使用字节串（bytes）表示特殊 Token"
    )

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks
    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size
    search_size = 4096

    for index in range(1, len(boundaries) - 1):
        position = boundaries[index]
        file.seek(position)

        while True:
            data = file.read(search_size)
            if not data:
                boundaries[index] = file_size
                break

            token_offset = data.find(split_special_token)
            if token_offset != -1:
                boundaries[index] = position + token_offset
                break

            position += search_size

    return sorted(set(boundaries))


def iter_text_chunks_with_monitor(
    file_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    log_every: int = 5,
) -> Iterator[str]:
    """按完整行累积文本块，并定期打印读取状态。

    chunk_size 为每块的目标字符数；完整行可能使块大小超过该值。
    日志中的数据量按 UTF-8 字节数统计。
    """
    start_time = time.time()
    bytes_processed = 0
    chunk_count = 0

    with open(file_path, "r", encoding="utf-8") as file:
        buffer: list[str] = []
        buffer_size = 0

        for line in file:
            buffer.append(line)
            buffer_size += len(line)
            bytes_processed += len(line.encode("utf-8"))

            if buffer_size >= chunk_size:
                yield "".join(buffer)
                buffer = []
                buffer_size = 0
                chunk_count += 1

                if chunk_count % log_every == 0:
                    log_status(
                        prefix="📘 分词器流式处理",
                        bytes_processed=bytes_processed,
                        start_time=start_time,
                    )

        if buffer:
            yield "".join(buffer)


def load_stories(file_path: str, num_samples: int | None = None) -> list[str]:
    """按文档结束标记切分故事，可选随机抽样；此函数会读取整个文件。"""
    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    stories = [
        story.strip() for story in content.split(END_OF_TEXT_TOKEN) if story.strip()
    ]
    if num_samples is not None:
        stories = random.sample(stories, k=min(num_samples, len(stories)))
    return stories


# 分词器构建与训练
def create_bpe_tokenizer() -> Tokenizer:
    """构建使用 NFKC 归一化与 ByteLevel 预分词、解码的 BPE 分词器。"""
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer


def train_bpe_tokenizer(
    train_file: str,
    val_file: str | None = None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    num_chunks: int = 8,
    output_dir: str = "./bpe_tokenizer",
) -> Tokenizer:
    """从训练集及可选的验证集训练分词器，并保存 tokenizer.json。

    num_chunks 为兼容原有调用保留，当前流式读取不使用该参数。
    传入 val_file 时，其文本也会参与词表训练。
    """
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = create_bpe_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )

    def text_iterator() -> Iterator[str]:
        yield from iter_text_chunks_with_monitor(train_file, log_every=20)
        if val_file is not None:
            yield from iter_text_chunks_with_monitor(val_file, log_every=10)

    print("🚀 开始训练BPE Tokenizer...")
    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    print("✅ BPE Tokenizer训练完成")

    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)
    print(f"💾 分词器已保存至{tokenizer_path}")
    return tokenizer


# 编码示例与评估
def show_encoding_example(
    tokenizer: Tokenizer,
    text: str = " Hello, world! <|endoftext|>",
) -> None:
    """展示 Token、ID，以及将 ByteLevel 空格标记替换后的 Token。"""
    encoded = tokenizer.encode(text)
    print(encoded.tokens)
    print(encoded.ids)
    print([token.replace("Ġ", " ") for token in encoded.tokens])


def analyze_tokenizer(
    tokenizer: Tokenizer, texts: Iterable[str]
) -> dict[str, float | int]:
    """统计文本的平均与最大 Token 数，用于评估序列长度。"""
    lengths = [len(tokenizer.encode(text).ids) for text in texts]
    if not lengths:
        raise ValueError("待分析的文本不能为空")

    return {
        "avg_tokens": sum(lengths) / len(lengths),
        "max_tokens": max(lengths),
    }


def main() -> None:
    """训练 TinyStories 分词器，展示编码结果并统计抽样文本的长度。"""
    train_path = "./TinyStoriesV2-GPT4-train.txt"
    val_path = "./TinyStoriesV2-GPT4-valid.txt"

    tokenizer = train_bpe_tokenizer(
        train_file=train_path,
        val_file=val_path,
        vocab_size=DEFAULT_VOCAB_SIZE,
        output_dir="./bpe_tokenizer",
    )
    show_encoding_example(tokenizer)

    train_texts = load_stories(train_path, num_samples=20)
    val_texts = load_stories(val_path, num_samples=10)
    print(f"随机抽取的训练样本数: {len(train_texts)}")
    print(f"随机抽取的验证样本数: {len(val_texts)}")
    print("训练集统计:", analyze_tokenizer(tokenizer, train_texts))
    print("验证集统计:", analyze_tokenizer(tokenizer, val_texts))


if __name__ == "__main__":
    main()

"""将 TinyStories 文本编码成可通过 np.load(..., mmap_mode='r') 读取的数组。

完整转换：python3 preprocess.py
小规模调试：python3 preprocess.py --max-documents 100 --output-dir data/smoke
仅转换验证集：python3 preprocess.py --split val

按文档批量编码，先流式写入临时二进制文件，再分块转换为 .npy。
内存使用取决于当前批次，不需要一次保存整份文本或全部 token ID。
"""

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


PROJECT_DIR = Path(__file__).resolve().parent
END_OF_TEXT = "<|endoftext|>"


def iter_documents(path: Path) -> Iterator[str]:
    """保留文档正文和已有分隔符，末尾未结束的文档补一个分隔符。"""
    fragments = []
    with path.open("r", encoding="utf-8", newline="") as source:
        for line in source:
            pieces = line.split(END_OF_TEXT)
            fragments.append(pieces[0])
            for piece in pieces[1:]:
                yield "".join(fragments) + END_OF_TEXT
                fragments = [piece]

    tail = "".join(fragments)
    if tail.strip():
        yield tail + END_OF_TEXT


def select_storage_dtype(max_token_id: int) -> np.dtype:
    """根据最大 ID 选择存储类型，避免把大 ID 截断。"""
    if 0 <= max_token_id <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if 0 <= max_token_id <= np.iinfo(np.uint32).max:
        return np.dtype(np.uint32)
    raise ValueError(f"不支持的最大 token ID：{max_token_id}")


def preprocess_file(
    tokenizer: Tokenizer,
    source_path: Path,
    output_path: Path,
    batch_size: int = 256,
    max_documents: int | None = None,
    overwrite: bool = False,
) -> dict:
    """转换一份语料；成功后才将完整 .npy 放到目标路径。"""
    if batch_size <= 0 or (max_documents is not None and max_documents <= 0):
        raise ValueError("batch_size 和 max_documents 必须为正数")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{output_path}；需要重新生成时使用 --overwrite")

    eot_id = tokenizer.token_to_id(END_OF_TEXT)
    if eot_id is None or tokenizer.encode(END_OF_TEXT, add_special_tokens=False).ids != [eot_id]:
        raise ValueError("分词器必须将 <|endoftext|> 编码为单个特殊 token")
    vocabulary = tokenizer.get_vocab()
    max_id = max(vocabulary.values())
    dtype = select_storage_dtype(max_id)
    source_bytes = source_path.stat().st_size
    output_path.parent.mkdir(parents=True, exist_ok=True)

    started = last_log = time.monotonic()
    documents = tokens = processed_bytes = eot_count = 0
    minimum_id, maximum_id = max_id, 0
    raw_path = temporary_npy = None

    def encode_and_write(batch: list[str], destination) -> None:
        nonlocal documents, tokens, processed_bytes, eot_count, minimum_id, maximum_id, last_log
        # 每个故事独立编码；已有的 EOT 分隔符作为特殊 token 保留。
        encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
        arrays = [np.asarray(encoding.ids, dtype=dtype) for encoding in encodings]
        token_batch = np.concatenate(arrays)
        token_batch.tofile(destination)
        documents += len(batch)
        tokens += token_batch.size
        processed_bytes += sum(len(document.encode("utf-8")) for document in batch)
        eot_count += int(np.count_nonzero(token_batch == eot_id))
        minimum_id = min(minimum_id, int(token_batch.min()))
        maximum_id = max(maximum_id, int(token_batch.max()))
        now = time.monotonic()
        if now - last_log >= 10:
            fraction = min(processed_bytes / max(source_bytes, 1), 1)
            rate = tokens / max(now - started, 1e-9)
            print(
                f"{source_path.name}: {fraction:.1%} | documents={documents:,} | "
                f"tokens={tokens:,} | {rate:,.0f} tokens/s",
                flush=True,
            )
            last_log = now

    print(f"开始转换 {source_path.name} → {output_path}，dtype={dtype}", flush=True)
    try:
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".tokens.bin", delete=False) as raw:
            raw_path = Path(raw.name)
            batch = []
            for document in iter_documents(source_path):
                batch.append(document)
                if len(batch) == batch_size:
                    encode_and_write(batch, raw)
                    batch = []
                if max_documents is not None and documents + len(batch) >= max_documents:
                    break
            if batch:
                encode_and_write(batch, raw)

        if tokens == 0:
            raise ValueError(f"文本中没有可编码的文档：{source_path}")
        if eot_count != documents:
            raise ValueError(f"文档分隔符数量异常：{eot_count} 个 EOT，{documents} 篇文档")

        # .npy 头部需要最终形状；已知 token 总数后，再分块复制临时文件。
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".tmp.npy", delete=False) as temporary:
            temporary_npy = Path(temporary.name)
        mapped = np.lib.format.open_memmap(temporary_npy, mode="w+", dtype=dtype, shape=(tokens,))
        try:
            with raw_path.open("rb") as raw:
                for offset in range(0, tokens, 8_000_000):
                    count = min(8_000_000, tokens - offset)
                    block = np.fromfile(raw, dtype=dtype, count=count)
                    if block.size != count:
                        raise ValueError("临时 token 文件不完整")
                    mapped[offset:offset + count] = block
            mapped.flush()
        finally:
            del mapped
        os.replace(temporary_npy, output_path)
    finally:
        for path in (raw_path, temporary_npy):
            if path is not None:
                path.unlink(missing_ok=True)

    elapsed = time.monotonic() - started
    stats = {
        "source": str(source_path.resolve()),
        "source_bytes": source_bytes,
        "output": str(output_path.resolve()),
        "shape": [int(tokens)],
        "dtype": dtype.name,
        "documents": documents,
        "tokens": int(tokens),
        "min_token_id": minimum_id,
        "max_token_id": maximum_id,
        "vocab_size": len(vocabulary),
        "vocab_max_id": max_id,
        "eot_id": eot_id,
        "eot_count": eot_count,
        "max_documents": max_documents,
        "elapsed_seconds": round(elapsed, 3),
    }
    print(
        f"完成 {source_path.name}: {documents:,} 篇文档，{tokens:,} 个 token，"
        f"{output_path.stat().st_size / 1024**2:.1f} MiB，耗时 {elapsed:.1f}s",
        flush=True,
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=PROJECT_DIR / "bpe/bpe_tokenizer/tokenizer.json")
    parser.add_argument("--train-file", type=Path, default=PROJECT_DIR / "TinyStoriesV2-GPT4-train.txt")
    parser.add_argument("--val-file", type=Path, default=PROJECT_DIR / "TinyStoriesV2-GPT4-valid.txt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--split", choices=("both", "train", "val"), default="both")
    parser.add_argument("--batch-size", type=int, default=256, help="一次交给分词器的文档数")
    parser.add_argument("--max-documents", type=int, default=None, help="每份语料只编码前 N 篇，调试时使用")
    parser.add_argument("--overwrite", action="store_true", help="明确允许替换已有的输出数组")
    args = parser.parse_args(argv)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha256 = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    sources = []
    if args.split in ("both", "train"):
        sources.append((args.train_file, args.output_dir / "train_tokens.npy"))
    if args.split in ("both", "val"):
        sources.append((args.val_file, args.output_dir / "val_tokens.npy"))
    # 开始前检查所有路径，避免处理完整训练集后才发现验证集不存在。
    for source, output in sources:
        if not source.is_file():
            parser.error(f"找不到输入文件：{source}")
        if output.exists() and not args.overwrite:
            parser.error(f"输出已存在：{output}；重新生成请使用 --overwrite")

    for source, output in sources:
        stats = preprocess_file(
            tokenizer, source, output, args.batch_size, args.max_documents, args.overwrite
        )
        stats["tokenizer"] = str(args.tokenizer.resolve())
        stats["tokenizer_sha256"] = tokenizer_sha256
        stats["document_policy"] = "按 EOT 分文档；保留正文空白；末尾非空文档缺少 EOT 时补齐；忽略纯空白尾部"
        output.with_suffix(".json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

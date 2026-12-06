"""预处理测试：文档边界、精确编码结果、存储类型和输出文件。"""

import json

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from preprocess import END_OF_TEXT, iter_documents, main, preprocess_file, select_storage_dtype


@pytest.fixture
def tokenizer():
    tokenizer = Tokenizer(WordLevel(
        {"<unk>": 0, END_OF_TEXT: 1, "Hello": 2, "world": 3, "Goodbye": 4},
        unk_token="<unk>",
    ))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([END_OF_TEXT])
    return tokenizer


def test_document_boundaries_preserve_text_and_append_missing_final_separator(tmp_path):
    path = tmp_path / "stories.txt"
    path.write_text(f"Hello\n世界\n{END_OF_TEXT}\nGoodbye{END_OF_TEXT}Hello", encoding="utf-8")
    assert list(iter_documents(path)) == [
        f"Hello\n世界\n{END_OF_TEXT}", f"\nGoodbye{END_OF_TEXT}", f"Hello{END_OF_TEXT}",
    ]


def test_trailing_whitespace_does_not_create_an_extra_document(tmp_path):
    path = tmp_path / "stories.txt"
    path.write_text(f"Hello{END_OF_TEXT}\n\n ", encoding="utf-8")
    assert list(iter_documents(path)) == [f"Hello{END_OF_TEXT}"]


@pytest.mark.parametrize("maximum,expected", [(65535, np.uint16), (65536, np.uint32)])
def test_storage_dtype_does_not_truncate_large_ids(maximum, expected):
    assert select_storage_dtype(maximum) == np.dtype(expected)


def test_saved_array_matches_individual_document_encoding(tokenizer, tmp_path):
    documents = [f"Hello world{END_OF_TEXT}", f"\nGoodbye world{END_OF_TEXT}", f"\n世界{END_OF_TEXT}"]
    source = tmp_path / "stories.txt"
    source.write_text("".join(documents), encoding="utf-8")
    output = tmp_path / "nested" / "tokens.npy"

    stats = preprocess_file(tokenizer, source, output, batch_size=2)

    actual = np.load(output, mmap_mode="r", allow_pickle=False)
    expected = np.asarray([
        token_id for document in documents
        for token_id in tokenizer.encode(document, add_special_tokens=False).ids
    ], dtype=np.uint16)
    assert isinstance(actual, np.memmap)
    assert actual.ndim == 1 and actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected)
    assert stats["documents"] == stats["eot_count"] == 3
    assert stats["tokens"] == expected.size
    assert not list(output.parent.glob("*.tokens.bin"))
    assert not list(output.parent.glob("*.tmp.npy"))


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_document_limit_stops_at_the_requested_number(tokenizer, tmp_path, limit):
    source = tmp_path / "stories.txt"
    source.write_text(f"Hello{END_OF_TEXT}" * 5, encoding="utf-8")
    output = tmp_path / "tokens.npy"
    stats = preprocess_file(tokenizer, source, output, batch_size=2, max_documents=limit)
    assert stats["documents"] == stats["eot_count"] == limit
    np.testing.assert_array_equal(np.load(output), np.array([2, 1] * limit, dtype=np.uint16))


def test_missing_document_separator_token_is_rejected(tmp_path):
    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "Hello": 1}, unk_token="<unk>"))
    source = tmp_path / "stories.txt"
    source.write_text(f"Hello{END_OF_TEXT}", encoding="utf-8")
    with pytest.raises(ValueError, match="单个特殊 token"):
        preprocess_file(tokenizer, source, tmp_path / "tokens.npy")


@pytest.mark.parametrize("text", ["", "\n  \n"])
def test_empty_text_leaves_no_output_or_temporary_files(tokenizer, tmp_path, text):
    source = tmp_path / "stories.txt"
    source.write_text(text, encoding="utf-8")
    output = tmp_path / "tokens.npy"
    with pytest.raises(ValueError, match="没有可编码"):
        preprocess_file(tokenizer, source, output)
    assert not output.exists()
    assert not list(tmp_path.glob("*.tokens.bin"))
    assert not list(tmp_path.glob("*.tmp.npy"))


def test_existing_output_is_preserved_unless_overwrite_is_requested(tokenizer, tmp_path):
    source = tmp_path / "stories.txt"
    source.write_text(f"Hello{END_OF_TEXT}", encoding="utf-8")
    output = tmp_path / "tokens.npy"
    np.save(output, np.array([99], dtype=np.uint16))
    with pytest.raises(FileExistsError):
        preprocess_file(tokenizer, source, output)
    np.testing.assert_array_equal(np.load(output), [99])
    preprocess_file(tokenizer, source, output, overwrite=True)
    np.testing.assert_array_equal(np.load(output), [2, 1])


def test_cli_converts_both_splits_and_records_the_same_tokenizer(tokenizer, tmp_path):
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    training, validation = tmp_path / "train.txt", tmp_path / "valid.txt"
    training.write_text(f"Hello world{END_OF_TEXT}", encoding="utf-8")
    validation.write_text(f"Goodbye world{END_OF_TEXT}", encoding="utf-8")
    output_dir = tmp_path / "data"
    main([
        "--tokenizer", str(tokenizer_path), "--train-file", str(training),
        "--val-file", str(validation), "--output-dir", str(output_dir),
    ])
    train_meta = json.loads((output_dir / "train_tokens.json").read_text())
    val_meta = json.loads((output_dir / "val_tokens.json").read_text())
    assert train_meta["tokenizer_sha256"] == val_meta["tokenizer_sha256"]
    assert train_meta["max_documents"] is val_meta["max_documents"] is None
    np.testing.assert_array_equal(np.load(output_dir / "train_tokens.npy"), [2, 3, 1])
    np.testing.assert_array_equal(np.load(output_dir / "val_tokens.npy"), [4, 3, 1])

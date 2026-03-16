from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import cached_property
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Protocol

import jax.numpy as jnp

from ..configs.data import DataConfig


@dataclass(frozen=True)
class FineWebStreamConfig:
    dataset_id: str = "HuggingFaceFW/fineweb"
    name: str = "sample-10BT"
    split: str = "train"
    text_field: str = "text"
    streaming: bool = True
    cache_dir: str | None = None
    local_text_path: str | None = None
    skip_docs: int = 0


class LMTokenizer(Protocol):
    eos_token_id: int

    @property
    def vocab_size(self) -> int: ...

    @property
    def name(self) -> str: ...

    def encode(self, text: str) -> list[int]: ...

    def token_byte_length(self, token_id: int) -> int: ...


@dataclass(frozen=True)
class ByteTokenizer:
    eos_token_id: int = 256

    @property
    def vocab_size(self) -> int:
        return self.eos_token_id + 1

    @property
    def name(self) -> str:
        return "byte"

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8")) + [self.eos_token_id]

    def token_byte_length(self, token_id: int) -> int:
        return 1 if 0 <= token_id < self.eos_token_id else 0


@dataclass(frozen=True)
class GPT2BPETokenizer:
    tokenizer_path: str | None = None

    @cached_property
    def tokenizer(self):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError("tokenizers is required for pretrained FineWeb tokenization support") from exc
        return Tokenizer.from_file(str(self.resolved_tokenizer_path))

    @property
    def resolved_tokenizer_path(self) -> Path:
        if self.tokenizer_path is not None:
            return Path(self.tokenizer_path)
        return Path(__file__).resolve().parents[1] / "assets" / "gpt2_tokenizer.json"

    @property
    def eos_token_id(self) -> int:
        eos_token_id = self.tokenizer.token_to_id("<|endoftext|>")
        if eos_token_id is None:
            raise ValueError("The local GPT-2 tokenizer is missing the <|endoftext|> token.")
        return int(eos_token_id)

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())

    @property
    def name(self) -> str:
        return "gpt2_bpe"

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids + [self.eos_token_id]

    def token_byte_length(self, token_id: int) -> int:
        if token_id == self.eos_token_id:
            return 0
        return len(self.tokenizer.decode([int(token_id)], skip_special_tokens=False).encode("utf-8"))


def build_lm_tokenizer(config: DataConfig) -> LMTokenizer:
    if config.fineweb_tokenizer == "byte":
        return ByteTokenizer()
    if config.fineweb_tokenizer == "gpt2_bpe":
        return GPT2BPETokenizer()
    raise ValueError(
        f"Unsupported FineWeb tokenizer '{config.fineweb_tokenizer}'. Expected one of: byte, gpt2_bpe."
    )


def fineweb_tokenizer_vocab_size(config: DataConfig) -> int:
    return build_lm_tokenizer(config).vocab_size


def _iter_local_text_rows(path: Path, text_field: str, skip_docs: int = 0) -> Iterator[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"FineWeb local shard not found: {path}")

    seen_docs = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if seen_docs < skip_docs:
                seen_docs += 1
                continue
            seen_docs += 1
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                yield {text_field: raw_line.rstrip("\r\n")}
                continue
            if isinstance(payload, str):
                yield {text_field: payload}
                continue
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Unsupported local shard record at {path}:{line_number}. Expected JSON object or string."
                )
            if text_field in payload:
                yield payload
                continue
            if "text" in payload:
                row = dict(payload)
                row[text_field] = row["text"]
                yield row
                continue
            raise ValueError(
                f"Local shard record at {path}:{line_number} does not contain '{text_field}' or fallback 'text'."
            )


def build_fineweb_stream(config: FineWebStreamConfig):
    if config.local_text_path is not None:
        return _iter_local_text_rows(Path(config.local_text_path), text_field=config.text_field, skip_docs=config.skip_docs)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("datasets is required for FineWeb streaming support") from exc

    stream = load_dataset(
        config.dataset_id,
        name=config.name,
        split=config.split,
        streaming=config.streaming,
        cache_dir=config.cache_dir,
    )
    if config.skip_docs > 0 and hasattr(stream, "skip"):
        stream = stream.skip(config.skip_docs)
    return stream


def materialize_fineweb_shard(
    config: FineWebStreamConfig,
    output_path: str | Path,
    max_docs: int,
    overwrite: bool = False,
) -> Dict[str, Any]:
    if max_docs <= 0:
        raise ValueError(f"max_docs must be positive, got {max_docs}")

    out_path = Path(output_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing shard: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    source_config = replace(config, local_text_path=None)
    stream = build_fineweb_stream(source_config)
    docs_written = 0
    bytes_written = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for row in stream:
            text = row.get(config.text_field, "")
            if not text:
                continue
            handle.write(json.dumps({config.text_field: text}, ensure_ascii=False) + "\n")
            docs_written += 1
            bytes_written += len(text.encode("utf-8"))
            if docs_written >= max_docs:
                break

    if docs_written == 0:
        raise ValueError("No documents were written while materializing the FineWeb shard.")

    metadata = {
        "dataset_id": config.dataset_id,
        "name": config.name,
        "split": config.split,
        "text_field": config.text_field,
        "streaming": config.streaming,
        "cache_dir": config.cache_dir,
        "source_skip_docs": config.skip_docs,
        "docs_written": docs_written,
        "bytes_written": bytes_written,
        "output_path": str(out_path),
    }
    metadata_path = out_path.with_suffix(out_path.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata


def iter_fineweb_lm_batches(
    stream: Iterable[Dict[str, Any]],
    tokenizer: LMTokenizer,
    batch_size: int,
    seq_len: int,
    text_field: str = "text",
) -> Iterator[Dict[str, jnp.ndarray]]:
    token_buffer: deque[int] = deque()
    byte_buffer: deque[int] = deque()
    required = batch_size * (seq_len + 1)

    for row in stream:
        text = row.get(text_field, "")
        if not text:
            continue
        tokens = tokenizer.encode(text)
        token_buffer.extend(tokens)
        byte_buffer.extend(tokenizer.token_byte_length(token) for token in tokens)
        while len(token_buffer) >= required:
            chunk = [token_buffer.popleft() for _ in range(required)]
            byte_chunk = [byte_buffer.popleft() for _ in range(required)]
            arr = jnp.asarray(chunk, dtype=jnp.int32).reshape(batch_size, seq_len + 1)
            byte_arr = jnp.asarray(byte_chunk, dtype=jnp.float32).reshape(batch_size, seq_len + 1)
            yield {
                "x": arr[:, :-1],
                "y": arr[:, 1:],
                "mask": jnp.ones((batch_size, seq_len), dtype=jnp.float32),
                "target_byte_count": byte_arr[:, 1:],
            }


def skip_lm_batches(iterator: Iterator[Dict[str, jnp.ndarray]], num_batches: int) -> Iterator[Dict[str, jnp.ndarray]]:
    for _ in range(num_batches):
        next(iterator)
    return iterator

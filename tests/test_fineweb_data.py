import json
from pathlib import Path
from uuid import uuid4

import jax.numpy as jnp

from hybrid_geom_koopman.configs.data import DataConfig
from hybrid_geom_koopman.data.fineweb import (
    ByteTokenizer,
    FineWebStreamConfig,
    GPT2BPETokenizer,
    build_fineweb_stream,
    build_lm_tokenizer,
    iter_fineweb_lm_batches,
)


def test_iter_fineweb_lm_batches_packs_bytes_and_eos():
    stream = iter([{"text": "ab"}, {"text": "cd"}])
    tokenizer = ByteTokenizer()
    batch = next(iter_fineweb_lm_batches(stream, tokenizer=tokenizer, batch_size=1, seq_len=4))
    assert batch["x"].shape == (1, 4)
    assert batch["y"].shape == (1, 4)
    assert batch["mask"].shape == (1, 4)
    assert batch["target_byte_count"].shape == (1, 4)
    assert int(batch["x"][0, 0]) == ord("a")
    assert int(batch["y"][0, 1]) == tokenizer.eos_token_id
    assert float(jnp.sum(batch["target_byte_count"])) == 3.0


def test_build_lm_tokenizer_constructs_local_gpt2_bpe():
    tokenizer = build_lm_tokenizer(DataConfig(source="fineweb", fineweb_tokenizer="gpt2_bpe"))
    assert isinstance(tokenizer, GPT2BPETokenizer)
    assert tokenizer.vocab_size == 50257
    encoded = tokenizer.encode("hello")
    assert encoded[-1] == tokenizer.eos_token_id
    assert tokenizer.token_byte_length(encoded[0]) > 0


def test_build_fineweb_stream_reads_local_jsonl_shard():
    shard_path = Path("test_artifacts") / f"fineweb_local_shard_{uuid4().hex}.jsonl"
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    shard_path.write_text(
        "\n".join(
            [
                json.dumps({"text": "alpha"}),
                json.dumps({"text": "beta"}),
                json.dumps({"text": "gamma"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    stream = build_fineweb_stream(FineWebStreamConfig(local_text_path=str(shard_path), skip_docs=1))

    rows = list(stream)
    assert [row["text"] for row in rows] == ["beta", "gamma"]

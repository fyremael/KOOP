from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataConfig:
    source: str = "synthetic"
    fineweb_dataset_id: str = "HuggingFaceFW/fineweb"
    fineweb_name: str = "sample-10BT"
    fineweb_split: str = "train"
    fineweb_text_field: str = "text"
    fineweb_streaming: bool = True
    fineweb_cache_dir: str | None = None
    fineweb_local_text_path: str | None = None
    fineweb_tokenizer: str = "byte"
    fineweb_train_skip_docs: int = 0
    fineweb_calibration_skip_docs: int = 2048
    fineweb_eval_skip_docs: int = 4096

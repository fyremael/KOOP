from __future__ import annotations

from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import logging

from hybrid_geom_koopman.data.fineweb import FineWebStreamConfig, materialize_fineweb_shard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Materialize a local JSONL shard from FineWeb.")
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--dataset-id", type=str, default="HuggingFaceFW/fineweb")
    parser.add_argument("--fineweb-name", type=str, default="sample-10BT")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--text-field", type=str, default="text")
    parser.add_argument("--skip-docs", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=10000)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    metadata = materialize_fineweb_shard(
        FineWebStreamConfig(
            dataset_id=args.dataset_id,
            name=args.fineweb_name,
            split=args.split,
            text_field=args.text_field,
            streaming=True,
            cache_dir=args.cache_dir,
            skip_docs=args.skip_docs,
        ),
        output_path=args.output_path,
        max_docs=args.max_docs,
        overwrite=args.overwrite,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

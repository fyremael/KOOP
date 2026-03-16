from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def test_a100_colab_notebook_contains_scaleup_commands():
    notebook_path = Path("notebooks") / "fineweb_a100_scaleup.ipynb"
    payload = json.loads(notebook_path.read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in payload["cells"])

    assert "jax[cuda12]" in text
    assert "cache_fineweb_shard.py" in text
    assert "run_fineweb_multiseed.py" in text
    assert "--seq-len {BENCHMARK['seq_len']}" in text
    assert "'seq_len': 1024" in text
    assert "'embed_dim': 128" in text
    assert "'steps': 512" in text


def test_build_colab_bundle_script_dry_run_lists_runtime_files():
    result = subprocess.run(
        [sys.executable, "scripts/build_colab_bundle.py", "--dry-run"],
        check=True,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert "hybrid_geom_koopman/data/fineweb.py" in result.stdout
    assert "scripts/cache_fineweb_shard.py" in result.stdout
    assert "scripts/run_fineweb_multiseed.py" in result.stdout

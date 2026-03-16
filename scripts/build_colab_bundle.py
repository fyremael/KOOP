from __future__ import annotations

from pathlib import Path
import argparse
import zipfile


BUNDLE_ROOT = "KOOP"
INCLUDE_PATHS = (
    "pyproject.toml",
    "README.md",
    "SPEC.md",
    "hybrid_geom_koopman",
    "scripts/cache_fineweb_shard.py",
    "scripts/run_fineweb_multiseed.py",
    "scripts/run_fineweb_benchmark.py",
)


def _iter_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for include in INCLUDE_PATHS:
        path = repo_root / include
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts:
                    files.append(child)
            continue
        if path.is_file():
            files.append(path)
    return files


def build_bundle(output_path: Path) -> list[Path]:
    repo_root = Path(__file__).resolve().parents[1]
    files = _iter_files(repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in files:
            relative = file_path.relative_to(repo_root)
            archive.write(file_path, arcname=str(Path(BUNDLE_ROOT) / relative))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a slim Colab bundle for the A100 FineWeb notebook.")
    parser.add_argument("--output-path", type=str, default="notebooks/KOOP_colab_bundle.zip")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    files = _iter_files(repo_root)
    if args.dry_run:
        print(f"output_path={args.output_path}")
        for file_path in files:
            print(file_path.relative_to(repo_root).as_posix())
        return

    output_path = (repo_root / args.output_path).resolve()
    build_bundle(output_path)
    print(output_path)


if __name__ == "__main__":
    main()

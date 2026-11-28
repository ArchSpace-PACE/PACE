#!/usr/bin/env python3
"""Reassemble and SHA256-verify split checkpoint bundles from ArchSpace-PACE/PACE Releases.

Example:
    gh release download v1.0-weights --repo ArchSpace-PACE/PACE \\
      -p "MANIFEST.json" -p "SHA256SUMS" -p "pace-internlm3.tar.part*" -D ./release_weights

    python3 scripts/merge_weights.py --backbone internlm3 --input-dir ./release_weights --output-dir ./checkpoints --verify --extract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

CANONICAL_BACKBONES = (
    "internlm3",
    "qwen3.5-0.8b",
    "intern-s1-pro",
    "glm-5.3-flash",
    "qwen3.8-flash-next",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    if not path.is_file():
        return sums
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            sums[Path(parts[-1]).name] = parts[0]
    return sums


def merge_backbone(backbone: str, input_dir: Path, output_dir: Path, verify: bool, extract: bool) -> Path:
    parts = sorted(input_dir.glob(f"pace-{backbone}.tar.part*"))
    if not parts:
        raise FileNotFoundError(f"No split archives found for {backbone} in {input_dir}")

    sums = parse_sha256sums(input_dir / "SHA256SUMS")
    manifest_path = input_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}

    if verify and sums:
        for p in parts:
            expected = sums.get(p.name)
            if expected:
                actual = sha256_file(p)
                if actual != expected:
                    raise ValueError(f"SHA256 mismatch on {p.name}: expected {expected}, got {actual}")

    output_dir.mkdir(parents=True, exist_ok=True)
    tar_path = output_dir / f"pace-{backbone}.tar"
    with tar_path.open("wb") as out:
        for p in parts:
            with p.open("rb") as src:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    out.write(chunk)

    if verify:
        bundles = manifest.get("bundles", {})
        if isinstance(bundles, dict):
            bundle_meta = bundles.get(backbone, {})
        elif isinstance(bundles, list):
            bundle_meta = next((b for b in bundles if isinstance(b, dict) and b.get("backbone") == backbone), {})
        else:
            bundle_meta = {}
        expected_tar = sums.get(tar_path.name) or bundle_meta.get("tar_sha256")
        if expected_tar:
            actual_tar = sha256_file(tar_path)
            if actual_tar != expected_tar:
                raise ValueError(f"SHA256 mismatch on merged {tar_path.name}: expected {expected_tar}, got {actual_tar}")

    if extract:
        with tarfile.open(tar_path, "r") as tf:
            extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tf.extractall(output_dir, **extract_kwargs)
    return tar_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge and verify PACE split checkpoint bundles.")
    ap.add_argument("--backbone", choices=[*CANONICAL_BACKBONES, "all"], default="all")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()

    backbones = list(CANONICAL_BACKBONES) if args.backbone == "all" else [args.backbone]
    for bb in backbones:
        tar_path = merge_backbone(bb, args.input_dir, args.output_dir, args.verify, args.extract)
        print(f"Merged {bb} -> {tar_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

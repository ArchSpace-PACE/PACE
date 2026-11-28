#!/usr/bin/env python3
"""Verify exact parameter and FLOPs accounting across all 5 open-source backbones."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pace.core.accounting import MANIFEST, account, resolve_config


RESIDUAL_MAP = {
    "replace": "depth_attn_replace",
    "add": "native+depth_attn",
    "native": "native",
    "native+depth_attn": "native+depth_attn",
    "depth_attn_replace": "depth_attn_replace",
}


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    ref = manifest["reference"]
    batch, length, hist = ref["batch"], ref["length"], ref["histogram"]
    ok = 0
    for key, expected in ref["rows"].items():
        parts = key.split("/")
        backbone, variant = parts[0], parts[1]
        residual_mode, engram, early = None, False, False
        for extra in parts[2:]:
            if extra == "early":
                early = True
            elif extra in RESIDUAL_MAP:
                residual_mode = RESIDUAL_MAP[extra]
            elif extra == "engram":
                engram = True
        cfg = resolve_config(
            backbone, variant, residual_mode=residual_mode, engram_enabled=engram, manifest=manifest
        )
        k = max(1, cfg["top_k"] // 2) if early else None
        got = account(cfg, batch, length, hist, k=k)
        actual = [got["N_active"], got["N_total"], got["N_phys"], got["flops"]]
        if actual != expected:
            print(f"MISMATCH {key}: expected={expected} actual={actual}", file=sys.stderr)
            return 1
        ok += 1
    print(f"Verified {ok}/{len(ref['rows'])} backbone configurations with exact parameter and FLOPs accounting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fail fast if a run is not configured for the submitted main method."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


EXPECTED_SHA256 = {
    "totaltext": "a4a0c1bd5f1deddb0c71df73c5c7f8be37ab6c26949a925ae0bfa40409171bbd",
    "icdar2015": "5bbdcbeb11cc60d09c43ac94faa5e92b85a02ee5f6a0c14532b4e2f269524596",
    "ctw1500": "4d30bf901b879b709133883875c02349b0f17240709e72c50bbb3db1e6d776e0",
}

REQUIRED = {
    'MODE: "softchar_bigru_vsam_amgfn"',
    "USE_AMGFN: True",
    "SOFTCHAR_DETACH_VISUAL_PROBS: True",
    "SOFTCHAR_FREEZE_CONTEXT: True",
    "SOFTCHAR_POSTERIOR_ONLY: True",
    "SOFTCHAR_TRAIN_MASK_RATIO: 0.2",
    "CONDITION_ON_ENTROPY: True",
    "CONDITION_ON_SEMANTIC_CONFIDENCE: False",
    "LAMBDA_SEM: 0.05",
    "LAMBDA_SC: 0.0",
    "LAMBDA_HELPFULNESS: 0.0",
    "LAMBDA_ROUTER: 0.0",
    "LAMBDA_FUSED: 0.0",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(EXPECTED_SHA256))
    parser.add_argument("--init", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = root / "configs" / f"{args.dataset}.yaml"
    text = config.read_text(encoding="utf-8")
    missing = sorted(item for item in REQUIRED if item not in text)
    if missing:
        raise RuntimeError("configuration is not the submitted main method: " + "; ".join(missing))
    values = re.findall(r"^\s*LAMBDA_SEM:\s*([^\s#]+)", text, flags=re.MULTILINE)
    if values != ["0.05"]:
        raise RuntimeError("LAMBDA_SEM must equal 0.05")
    if not args.init.is_file():
        raise FileNotFoundError(args.init)
    observed = digest(args.init)
    expected = EXPECTED_SHA256[args.dataset]
    if observed != expected:
        raise RuntimeError(f"initialization SHA-256 mismatch: expected {expected}, got {observed}")
    print(f"verified final DeepSolo-Sem release configuration and {args.dataset} initialization")


if __name__ == "__main__":
    main()

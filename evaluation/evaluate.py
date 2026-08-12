#!/usr/bin/env python3
"""Evaluate one DeepSolo-Sem prediction JSON with the reference protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterator

RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from evaluation.lexicon_eval import apply_lexicon
from evaluation.official_eval import DATASET_EVAL_DEFAULTS, run_official_eval


PROTOCOLS = {
    "totaltext": (("none", True), ("full", True)),
    "icdar2015": (("strong", False), ("weak", False), ("generic", False), ("none", False)),
    "ctw1500": (("none", False), ("full", False)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def walk_evaluation_params(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        params = value.get("evaluationParams")
        if isinstance(params, dict):
            yield params
        for child in value.values():
            yield from walk_evaluation_params(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_evaluation_params(child)


def evaluate_setting(predictions, dataset, setting, word_spotting, output_dir, bridge_root):
    defaults = dict(DATASET_EVAL_DEFAULTS[dataset])
    defaults["word_spotting"] = word_spotting
    DATASET_EVAL_DEFAULTS[dataset] = defaults
    evaluated = predictions
    lexicon_summary = None
    if setting != "none":
        evaluated, lexicon_summary = apply_lexicon(
            predictions, dataset=dataset, setting=setting, bridge_root=bridge_root
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "lexicon_predictions.json").write_text(
            json.dumps(evaluated, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "lexicon_summary.json").write_text(
            json.dumps(lexicon_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    result = run_official_eval(
        predictions=evaluated, bridge_root=bridge_root, dataset=dataset, output_dir=output_dir
    )
    params = list(walk_evaluation_params(result["raw"]))
    if not params or any(item.get("WORD_SPOTTING") is not word_spotting for item in params):
        raise RuntimeError(f"WORD_SPOTTING verification failed for {dataset}/{setting}")
    return result, lexicon_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(PROTOCOLS))
    parser.add_argument("--prediction-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bridge-root", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_path = Path(args.prediction_json).resolve()
    output_dir = Path(args.output_dir).resolve()
    bridge_root = Path(args.bridge_root).resolve()
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    if not (bridge_root / "adet/evaluation/text_eval_script.py").is_file():
        raise FileNotFoundError("Missing the reference evaluator under --bridge-root")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    if not isinstance(predictions, list):
        raise TypeError("prediction JSON must contain a list")
    rows = []
    protocol = {
        "dataset": args.dataset,
        "prediction_json": str(prediction_path),
        "prediction_sha256": sha256(prediction_path),
        "prediction_count": len(predictions),
        "settings": {},
    }
    for setting, word_spotting in PROTOCOLS[args.dataset]:
        result, lexicon_summary = evaluate_setting(
            predictions, args.dataset, setting, word_spotting, output_dir / setting, bridge_root
        )
        e2e = result["e2e"]
        det = result["det_only"]
        rows.append({
            "dataset": args.dataset,
            "setting": setting,
            "word_spotting": word_spotting,
            "det_precision": 100.0 * float(det["precision"]),
            "det_recall": 100.0 * float(det["recall"]),
            "det_hmean": 100.0 * float(det["hmean"]),
            "e2e_precision": 100.0 * float(e2e["precision"]),
            "e2e_recall": 100.0 * float(e2e["recall"]),
            "e2e_hmean": 100.0 * float(e2e["hmean"]),
        })
        protocol["settings"][setting] = {"word_spotting": word_spotting, "lexicon": lexicon_summary}

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

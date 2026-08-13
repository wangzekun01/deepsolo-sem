#!/usr/bin/env python3
"""Build a train-only soft-character corpus from DeepSolo-format annotations."""

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract valid indexed transcripts from annotation JSON files."
    )
    parser.add_argument(
        "--annotation-json",
        action="append",
        required=True,
        help="DeepSolo-format training annotation JSON; repeat for multiple sources.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--blank-index", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 1 < args.num_classes or not 0 <= args.blank_index < args.num_classes:
        raise ValueError("invalid vocabulary or blank index")
    if args.sequence_length < 1:
        raise ValueError("sequence length must be positive")

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    records = []
    source_counts = {}
    for raw_path in args.annotation_json:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            annotations = json.load(handle).get("annotations", [])

        accepted = 0
        for annotation in annotations:
            rec = annotation.get("rec")
            if not isinstance(rec, list) or len(rec) != args.sequence_length:
                continue
            if any(not isinstance(value, int) for value in rec):
                continue
            if any(value < 0 or value >= args.num_classes for value in rec):
                continue
            if all(value == args.blank_index for value in rec):
                continue
            records.append({"rec": rec})
            accepted += 1
        source_counts[str(path)] = accepted

    if not records:
        raise RuntimeError("no valid transcripts were found")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "annotations": records,
                "metadata": {
                    "num_classes": args.num_classes,
                    "blank_index": args.blank_index,
                    "sequence_length": args.sequence_length,
                    "source_counts": source_counts,
                },
            },
            handle,
        )
    print(
        json.dumps(
            {"output": str(output), "records": len(records), "sources": source_counts},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

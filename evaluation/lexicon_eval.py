from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .ctw_word_spotting import ctw_word_spotting_output
from .official_eval import run_official_eval

try:
    from rapidfuzz import process as rapid_process
    from rapidfuzz.distance import Levenshtein as rapid_levenshtein
except ImportError:  # pragma: no cover - dependency is optional.
    rapid_process = None
    rapid_levenshtein = None


@dataclass(frozen=True)
class LexiconSetting:
    name: str
    lexicon_type: int | None
    normalized_edit_threshold: float | None = None
    lexicon_policy: str | None = None


CTW1500_FULL_NORMALIZED_EDIT_THRESHOLD = 0.3


LEXICON_SETTINGS: dict[str, dict[str, LexiconSetting]] = {
    "totaltext": {
        "none": LexiconSetting("none", None),
        "full": LexiconSetting("full", 1),
    },
    "ctw1500": {
        "none": LexiconSetting("none", None),
        "full": LexiconSetting(
            "full",
            1,
            normalized_edit_threshold=CTW1500_FULL_NORMALIZED_EDIT_THRESHOLD,
            lexicon_policy="normalized_edit_distance",
        ),
        "full_norm03": LexiconSetting(
            "full_norm03",
            1,
            normalized_edit_threshold=CTW1500_FULL_NORMALIZED_EDIT_THRESHOLD,
            lexicon_policy="normalized_edit_distance",
        ),
        "full_absolute": LexiconSetting("full_absolute", 1, lexicon_policy="absolute_nearest"),
    },
    "icdar2015": {
        "generic": LexiconSetting("generic", 1),
        "weak": LexiconSetting("weak", 2),
        "strong": LexiconSetting("strong", 3),
    },
}


def edit_distance(left: str, right: str) -> int:
    """Small dependency-free Levenshtein distance for lexicon matching."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, c_left in enumerate(left, start=1):
        current = [i]
        for j, c_right in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if c_left == c_right else 1),
                )
            )
        previous = current
    return previous[-1]


def normalized_edit_distance(left: str, right: str) -> float:
    denom = max(len(left), len(right), 1)
    return edit_distance(left, right) / denom


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]


def parse_pair_list(path: Path, *, full_lexicon_dataset: bool) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for line in read_lines(path):
        if full_lexicon_dataset:
            parts = line.split(" ")
            half = len(parts) // 2
            key = " ".join(parts[:half]).upper()
        else:
            key = line.split(" ")[0].upper()
        pairs[key] = line[len(key) + 1 :]
    return pairs


def lexicon_paths(dataset: str, bridge_root: Path) -> tuple[Path | None, Path | None, Path | None, Path | None, list[tuple[str, Path]] | None, list[tuple[str, Path]] | None]:
    root = bridge_root
    if dataset == "icdar2015":
        generic_lexicon = root / "datasets/evaluation/lexicons/ic15/GenericVocabulary_new.txt"
        generic_pairs = root / "datasets/evaluation/lexicons/ic15/GenericVocabulary_pair_list.txt"
        weak_lexicon = root / "datasets/evaluation/lexicons/ic15/ch4_test_vocabulary_new.txt"
        weak_pairs = root / "datasets/evaluation/lexicons/ic15/ch4_test_vocabulary_pair_list.txt"
        strong_lexicons = [
            (str(fid + 1), root / f"datasets/evaluation/lexicons/ic15/new_strong_lexicon/new_voc_img_{fid + 1}.txt")
            for fid in range(500)
        ]
        strong_pairs = [
            (str(fid + 1), root / f"datasets/evaluation/lexicons/ic15/new_strong_lexicon/pair_voc_img_{fid + 1}.txt")
            for fid in range(500)
        ]
        return generic_lexicon, generic_pairs, weak_lexicon, weak_pairs, strong_lexicons, strong_pairs
    if dataset == "totaltext":
        return (
            root / "datasets/evaluation/lexicons/totaltext/tt_lexicon.txt",
            root / "datasets/evaluation/lexicons/totaltext/tt_pair_list.txt",
            root / "datasets/evaluation/lexicons/totaltext/weak_voc_new.txt",
            root / "datasets/evaluation/lexicons/totaltext/weak_voc_pair_list.txt",
            None,
            None,
        )
    if dataset == "ctw1500":
        return (
            root / "datasets/evaluation/lexicons/ctw1500/ctw1500_lexicon.txt",
            root / "datasets/evaluation/lexicons/ctw1500/ctw1500_pair_list.txt",
            None,
            None,
            None,
            None,
        )
    raise ValueError(f"unsupported dataset: {dataset}")


class LexiconMatcher:
    def __init__(
        self,
        *,
        dataset: str,
        lexicon_type: int,
        bridge_root: Path,
        normalized_edit_threshold: float | None = None,
        lexicon_policy: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.lexicon_type = lexicon_type
        self.full_lexicon_dataset = dataset in {"totaltext", "ctw1500"}
        self.normalized_edit_threshold = normalized_edit_threshold
        self.lexicon_policy = lexicon_policy
        paths = lexicon_paths(dataset, bridge_root)
        generic_lexicon, generic_pairs, weak_lexicon, weak_pairs, strong_lexicons, strong_pairs = paths
        self.lexicons: list[str] | dict[str, list[str]]
        self.pairs: dict[str, str] | dict[str, dict[str, str]]
        self.lexicon_keys: list[str] | dict[str, list[str]]
        if lexicon_type in {1, 2}:
            lexicon_path = generic_lexicon if lexicon_type == 1 else weak_lexicon
            pair_path = generic_pairs if lexicon_type == 1 else weak_pairs
            if lexicon_path is None or pair_path is None:
                raise ValueError(f"{dataset} does not support lexicon_type={lexicon_type}")
            self.lexicons = read_lines(lexicon_path)
            self.lexicon_keys = [word.upper() for word in self.lexicons]
            self.pairs = parse_pair_list(pair_path, full_lexicon_dataset=self.full_lexicon_dataset)
        elif lexicon_type == 3:
            if strong_lexicons is None or strong_pairs is None:
                raise ValueError(f"{dataset} does not support strong lexicon")
            lexicons_by_image: dict[str, list[str]] = {}
            lexicon_keys_by_image: dict[str, list[str]] = {}
            pairs_by_image: dict[str, dict[str, str]] = {}
            for (image_id, lexicon_path), (_, pair_path) in zip(strong_lexicons, strong_pairs):
                if lexicon_path.exists() and pair_path.exists():
                    lexicons_by_image[image_id] = read_lines(lexicon_path)
                    lexicon_keys_by_image[image_id] = [word.upper() for word in lexicons_by_image[image_id]]
                    pairs_by_image[image_id] = parse_pair_list(pair_path, full_lexicon_dataset=False)
            self.lexicons = lexicons_by_image
            self.lexicon_keys = lexicon_keys_by_image
            self.pairs = pairs_by_image
        else:
            raise ValueError(f"unsupported lexicon_type={lexicon_type}")

    def match(self, text: str, *, image_id: str | None = None) -> str | None:
        return self.match_with_metadata(text, image_id=image_id)["word"]

    def match_with_metadata(self, text: str, *, image_id: str | None = None) -> dict[str, Any]:
        rec = str(text or "").upper()
        lexicon_keys: Iterable[str]
        pairs: dict[str, str]
        if self.lexicon_type == 3:
            assert isinstance(self.lexicons, dict)
            assert isinstance(self.lexicon_keys, dict)
            assert isinstance(self.pairs, dict)
            if image_id is None or image_id not in self.lexicons:
                return {"word": None, "filtered_reason": "missing_strong_lexicon"}
            lexicon_keys = self.lexicon_keys[image_id]
            pairs = self.pairs[image_id]
        else:
            assert isinstance(self.lexicons, list)
            assert isinstance(self.lexicon_keys, list)
            assert isinstance(self.pairs, dict)
            lexicon_keys = self.lexicon_keys
            pairs = self.pairs

        if self.dataset == "ctw1500" and self.normalized_edit_threshold is not None:
            best_key, best_dist, norm_dist = best_normalized_lexicon_match(rec, lexicon_keys)
        else:
            best_key, best_dist = best_lexicon_match(rec, lexicon_keys)
            norm_dist = normalized_edit_distance(rec, best_key) if best_key else 1.0
        if not best_key:
            return {"word": None, "filtered_reason": "empty_lexicon"}
        if self.dataset == "ctw1500" and self.normalized_edit_threshold is not None:
            if norm_dist > self.normalized_edit_threshold:
                return {
                    "word": None,
                    "best_key": best_key,
                    "edit_distance": best_dist,
                    "normalized_edit_distance": norm_dist,
                    "filtered_reason": "ctw1500_normalized_distance",
                }
        if self.full_lexicon_dataset or self.lexicon_type == 1 or best_dist < 2.5:
            word = pairs.get(best_key, best_key)
            ctw_metadata: dict[str, Any] = {}
            if self.dataset == "ctw1500":
                eligible, canonical = ctw_word_spotting_output(word)
                ctw_metadata = {
                    "ctw_word_spotting_eligible": eligible,
                    "ctw_word_spotting_text": canonical,
                }
                if eligible:
                    word = canonical
            return {
                "word": word,
                "best_key": best_key,
                "edit_distance": best_dist,
                "normalized_edit_distance": norm_dist,
                "filtered_reason": None,
                **ctw_metadata,
            }
        return {
            "word": None,
            "best_key": best_key,
            "edit_distance": best_dist,
            "normalized_edit_distance": norm_dist,
            "filtered_reason": "absolute_distance",
        }


def best_lexicon_match(rec: str, lexicon_keys: Iterable[str]) -> tuple[str, int]:
    keys = list(lexicon_keys)
    if not keys:
        return "", 10**9
    if rapid_process is not None and rapid_levenshtein is not None:
        result = rapid_process.extractOne(rec, keys, scorer=rapid_levenshtein.distance)
        if result is None:
            return "", 10**9
        key, dist, _ = result
        return str(key), int(dist)
    best_key = ""
    best_dist = 10**9
    for key in keys:
        dist = edit_distance(rec, key)
        if dist < best_dist:
            best_dist = dist
            best_key = key
    return best_key, best_dist


def best_normalized_lexicon_match(rec: str, lexicon_keys: Iterable[str]) -> tuple[str, int, float]:
    keys = list(lexicon_keys)
    if not keys:
        return "", 10**9, 1.0
    best_key = ""
    best_dist = 10**9
    best_norm = float("inf")
    for key in keys:
        if rapid_levenshtein is not None:
            dist = int(rapid_levenshtein.distance(rec, key))
        else:
            dist = edit_distance(rec, key)
        norm = dist / max(len(rec), len(key), 1)
        if (norm, dist, key) < (best_norm, best_dist, best_key):
            best_key = key
            best_dist = dist
            best_norm = norm
    return best_key, best_dist, float(best_norm)


def apply_lexicon(
    predictions: list[dict[str, Any]],
    *,
    dataset: str,
    setting: str,
    bridge_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    lexicon_setting = LEXICON_SETTINGS[dataset][setting]
    if lexicon_setting.lexicon_type is None:
        return list(predictions), {
            "dataset": dataset,
            "setting": setting,
            "input_predictions": len(predictions),
            "output_predictions": len(predictions),
            "changed": 0,
            "filtered": 0,
        }
    matcher = LexiconMatcher(
        dataset=dataset,
        lexicon_type=lexicon_setting.lexicon_type,
        bridge_root=bridge_root,
        normalized_edit_threshold=lexicon_setting.normalized_edit_threshold,
        lexicon_policy=lexicon_setting.lexicon_policy,
    )
    corrected: list[dict[str, Any]] = []
    changed = 0
    filtered = 0
    ctw1500_accepted_by_normalized_distance = 0
    ctw1500_rejected_by_normalized_distance = 0
    for item in predictions:
        image_id = str(int(item["image_id"])) if "image_id" in item else None
        match_info = matcher.match_with_metadata(str(item.get("rec", "")), image_id=image_id)
        word = match_info["word"]
        if match_info.get("filtered_reason") == "ctw1500_normalized_distance":
            ctw1500_rejected_by_normalized_distance += 1
        if word is None:
            filtered += 1
            continue
        if dataset == "ctw1500" and lexicon_setting.normalized_edit_threshold is not None:
            ctw1500_accepted_by_normalized_distance += 1
        next_item = dict(item)
        if str(next_item.get("rec", "")) != word:
            changed += 1
        next_item["rec"] = word
        corrected.append(next_item)
    summary: dict[str, Any] = {
        "dataset": dataset,
        "setting": setting,
        "input_predictions": len(predictions),
        "output_predictions": len(corrected),
        "changed": changed,
        "filtered": filtered,
    }
    if dataset == "ctw1500" and lexicon_setting.lexicon_type == 1:
        summary["ctw1500_lexicon_policy"] = lexicon_setting.lexicon_policy or "absolute_nearest"
        if lexicon_setting.normalized_edit_threshold is not None:
            summary["ctw1500_normalized_threshold"] = lexicon_setting.normalized_edit_threshold
            summary["ctw1500_accepted_by_normalized_distance"] = ctw1500_accepted_by_normalized_distance
            summary["ctw1500_rejected_by_normalized_distance"] = ctw1500_rejected_by_normalized_distance
    return corrected, summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply dataset lexicon correction and run official text spotting evaluation.")
    parser.add_argument("--prediction_json", required=True)
    parser.add_argument("--dataset", required=True, choices=sorted(LEXICON_SETTINGS))
    parser.add_argument("--setting", required=True)
    parser.add_argument("--bridge_root", required=True)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dataset_settings = LEXICON_SETTINGS[args.dataset]
    if args.setting not in dataset_settings:
        allowed = ", ".join(sorted(dataset_settings))
        raise ValueError(f"{args.dataset} supports settings: {allowed}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictions = json.loads(Path(args.prediction_json).read_text(encoding="utf-8"))
    corrected, lexicon_summary = apply_lexicon(
        predictions,
        dataset=args.dataset,
        setting=args.setting,
        bridge_root=Path(args.bridge_root),
    )
    corrected_path = out / "lexicon_predictions.json"
    corrected_path.write_text(json.dumps(corrected, ensure_ascii=False), encoding="utf-8")
    result = run_official_eval(
        predictions=corrected,
        bridge_root=args.bridge_root,
        dataset=args.dataset,
        output_dir=out,
    )
    payload = {
        "lexicon": lexicon_summary,
        "official": result,
        "prediction_json": str(Path(args.prediction_json)),
        "corrected_prediction_json": str(corrected_path),
    }
    (out / "lexicon_official_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

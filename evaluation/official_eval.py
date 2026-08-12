from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
import types
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .official_format import canonical_polygon_points


DATASET_EVAL_DEFAULTS = {
    "totaltext": {
        "threshold": 0.4,
        "word_spotting": True,
        "gt_zip": "datasets/evaluation/gt_totaltext.zip",
        "ctw": False,
    },
    "icdar2015": {
        "threshold": 0.31,
        "word_spotting": False,
        "gt_zip": "datasets/evaluation/gt_icdar2015.zip",
        "ctw": False,
    },
    "ctw1500": {
        "threshold": 0.4,
        "word_spotting": False,
        "gt_zip": "datasets/evaluation/gt_ctw1500.zip",
        "ctw": True,
    },
}


def ascii_text(text: Any) -> str:
    return "".join(ch for ch in str(text or "") if ord(ch) < 128)


def signed_area(points: list[tuple[int, int]]) -> float:
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def make_det_zip(predictions: list[dict[str, Any]], output_dir: Path, threshold: float) -> Path:
    try:
        from shapely.geometry import LinearRing as ShapelyLinearRing
        from shapely.geometry import Polygon as ShapelyPolygon
    except Exception:
        ShapelyLinearRing = None
        ShapelyPolygon = None

    raw_dir = output_dir / "temp_det_results"
    final_dir = output_dir / "final_temp_det_results"
    for path in (raw_dir, final_dir):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    by_file: dict[str, list[str]] = defaultdict(list)
    for item in predictions:
        if float(item.get("score", 0.0) or 0.0) < threshold:
            continue
        if "image_id" not in item:
            continue
        coords: list[str] = []
        for point in canonical_polygon_points(item):
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                coords.extend([str(int(float(point[0]))), str(int(float(point[1])))])
        if len(coords) < 8 or len(coords) % 2:
            continue
        filename = f"{int(item['image_id']):07d}.txt"
        by_file[filename].append(",".join(coords) + ",####" + ascii_text(item.get("rec")) + "\n")
    for filename, lines in by_file.items():
        (raw_dir / filename).write_text("".join(lines), encoding="utf-8")
    for path in sorted(raw_dir.glob("*.txt")):
        out_lines = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            coord_text, rec = line.split(",####", 1)
            coords = coord_text.split(",")
            pts = [(int(float(coords[idx])), int(float(coords[idx + 1]))) for idx in range(0, len(coords), 2)]
            if len(set(pts)) < 3:
                continue
            if ShapelyPolygon is not None and ShapelyLinearRing is not None:
                try:
                    poly = ShapelyPolygon(pts)
                except Exception:
                    continue
                if not poly.is_valid:
                    continue
                if ShapelyLinearRing(pts).is_ccw:
                    pts.reverse()
            elif signed_area(pts) > 0:
                pts.reverse()
            out_lines.append(",".join(f"{x},{y}" for x, y in pts) + ",####" + rec + "\n")
        if out_lines:
            (final_dir / path.name).write_text("".join(out_lines), encoding="utf-8")
    zip_path = output_dir / "det.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(final_dir.glob("*.txt")):
            archive.write(path, arcname=path.name)
    shutil.rmtree(raw_dir)
    shutil.rmtree(final_dir)
    return zip_path


def load_module(fullname: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(fullname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {fullname} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def load_bridge_text_eval_script(bridge_root: str | Path) -> Any:
    eval_dir = Path(bridge_root) / "adet" / "evaluation"
    adet_module = sys.modules.setdefault("adet", types.ModuleType("adet"))
    evaluation_module = sys.modules.setdefault("adet.evaluation", types.ModuleType("adet.evaluation"))
    setattr(adet_module, "evaluation", evaluation_module)
    rrc = load_module("adet.evaluation.rrc_evaluation_funcs", eval_dir / "rrc_evaluation_funcs.py")
    setattr(evaluation_module, "rrc_evaluation_funcs", rrc)
    text_eval_script = load_module("adet.evaluation.text_eval_script", eval_dir / "text_eval_script.py")
    setattr(evaluation_module, "text_eval_script", text_eval_script)
    return text_eval_script


def parse_official_result(result_text: str) -> dict[str, float]:
    template = r"(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
    groups = re.match(template, result_text).groups()
    return {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}


def run_official_eval(
    *,
    predictions: list[dict[str, Any]],
    bridge_root: str | Path,
    dataset: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    defaults = DATASET_EVAL_DEFAULTS[dataset]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    det_zip = make_det_zip(predictions, out, float(defaults["threshold"]))
    script = load_bridge_text_eval_script(bridge_root)
    result = script.text_eval_main(
        det_file=str(det_zip),
        gt_file=str(Path(bridge_root) / defaults["gt_zip"]),
        is_word_spotting=bool(defaults["word_spotting"]),
        ctw=bool(defaults.get("ctw", False)),
    )
    det_zip.unlink(missing_ok=True)
    parsed = {
        "dataset": dataset,
        "threshold": defaults["threshold"],
        "e2e": parse_official_result(result["e2e_method"]),
        "det_only": parse_official_result(result["det_only_method"]),
        "raw": result,
    }
    (out / "official_metrics.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    return parsed

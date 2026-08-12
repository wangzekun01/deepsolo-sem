from __future__ import annotations

from typing import Any


def uses_alternating_text_boundary(item: dict[str, Any], point_count: int) -> bool:
    source = str(item.get("source", "")).lower()
    return source == "ticls"


def alternating_edges_to_boundary(points: list[list[float]]) -> list[list[float]]:
    top_edge = points[0::2]
    bottom_edge = points[1::2]
    return [*top_edge, *reversed(bottom_edge)]


def canonical_polygon_points(item: dict[str, Any]) -> list[list[float]]:
    points = item.get("polys") or item.get("polygon") or []
    cleaned = [
        [float(point[0]), float(point[1])]
        for point in points
        if isinstance(point, (list, tuple)) and len(point) >= 2
    ]
    if uses_alternating_text_boundary(item, len(cleaned)) and len(cleaned) >= 6 and len(cleaned) % 2 == 0:
        return alternating_edges_to_boundary(cleaned)
    return cleaned

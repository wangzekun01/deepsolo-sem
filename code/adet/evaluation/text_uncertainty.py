"""Recognition uncertainty helpers for DeepSolo text predictions."""

import numpy as np


def recognition_uncertainty(
    rec_scores,
    rec_indices,
    blank_index,
    confidence_threshold=0.5,
    eps=1e-12,
):
    """Summarize character-probability uncertainty for one text instance.

    Args:
        rec_scores: Array with shape [num_points, num_classes].
        rec_indices: Top-1 class indices with shape [num_points].
        blank_index: First non-character index. Positions with
            ``rec_indices >= blank_index`` are excluded.
        confidence_threshold: Max-probability threshold for low-confidence ratio.
        eps: Numerical floor for entropy.

    Returns:
        Dict with mean/max entropy, mean max probability, low-confidence ratio,
        and valid character count.
    """
    scores = np.asarray(rec_scores, dtype=np.float64)
    indices = np.asarray(rec_indices)
    if scores.ndim != 2:
        raise ValueError("rec_scores must have shape [num_points, num_classes]")
    if indices.ndim != 1 or indices.shape[0] != scores.shape[0]:
        raise ValueError("rec_indices must have shape [num_points]")

    valid = indices < blank_index
    valid_count = int(valid.sum())
    if valid_count == 0:
        return {
            "char_entropy_mean": 0.0,
            "char_entropy_max": 0.0,
            "char_max_prob_mean": 0.0,
            "char_low_conf_ratio": 0.0,
            "char_valid_count": 0,
        }

    valid_scores = scores[valid]
    valid_scores = valid_scores / np.maximum(valid_scores.sum(axis=1, keepdims=True), eps)
    entropy = -(valid_scores * np.log(np.maximum(valid_scores, eps))).sum(axis=1)
    max_prob = valid_scores.max(axis=1)
    low_conf = max_prob < confidence_threshold

    return {
        "char_entropy_mean": float(entropy.mean()),
        "char_entropy_max": float(entropy.max()),
        "char_max_prob_mean": float(max_prob.mean()),
        "char_low_conf_ratio": float(low_conf.mean()),
        "char_valid_count": valid_count,
    }


def _mean_optional_numeric_list(record, key):
    values = record.get(key)
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return None
    return float(arr.mean())


def summarize_text_uncertainty(record):
    stats = recognition_uncertainty(
        record["rec_scores"],
        np.asarray(record["rec_indices"]),
        blank_index=record["blank_index"],
    )
    for source_key, out_key in (
        ("semantic_safe_score", "semantic_safe_score_mean"),
        ("layout_risk", "layout_risk_mean"),
        ("visual_semantic_consistency", "visual_semantic_consistency_mean"),
        ("semantic_residual_norm", "semantic_residual_norm_mean"),
    ):
        value = _mean_optional_numeric_list(record, source_key)
        if value is not None:
            stats[out_key] = value
    return stats

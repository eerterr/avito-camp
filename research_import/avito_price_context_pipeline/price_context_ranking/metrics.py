from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import pandas as pd

from price_retrieval.extractor import normalize_surface
from .features import target_numeric_value


def _none_scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"none_precision": precision, "none_recall": recall, "none_f1": f1}


def evaluate_predictions(df: pd.DataFrame, predictions: list[Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    rows = []
    none_tp = none_fp = none_fn = 0
    positive_tp = positive_fp = positive_fn = 0
    strict_correct = numeric_correct = 0
    positive_n = 0
    candidate_hits = 0
    vertical_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for source, pred in zip(df.to_dict("records"), predictions):
        target = str(source.get("target", "NONE"))
        is_gold_none = target.strip().upper() == "NONE"
        is_pred_none = bool(pred.is_none)
        gold_value = target_numeric_value(target, str(source["vertical"])) if not is_gold_none else None
        numeric_match = (is_gold_none and is_pred_none) or (
            not is_gold_none and not is_pred_none and pred.predicted_value is not None
            and gold_value is not None and math.isclose(pred.predicted_value, gold_value, rel_tol=1e-8, abs_tol=1e-5)
        )
        strict_match = normalize_surface(pred.predicted_text).strip() == normalize_surface(target).strip()
        strict_correct += int(strict_match)
        numeric_correct += int(numeric_match)
        if not is_gold_none:
            positive_n += 1
            if pred.ranked_candidates and any(
                c.get("value") is not None and gold_value is not None
                and math.isclose(float(c["value"]), gold_value, rel_tol=1e-8, abs_tol=1e-5)
                for c in pred.ranked_candidates
            ):
                candidate_hits += 1

        if is_gold_none and is_pred_none:
            none_tp += 1
        elif not is_gold_none and is_pred_none:
            none_fp += 1
        elif is_gold_none and not is_pred_none:
            none_fn += 1

        if not is_gold_none and not is_pred_none and numeric_match:
            positive_tp += 1
        elif is_gold_none and not is_pred_none:
            positive_fp += 1
        elif not is_gold_none and (is_pred_none or not numeric_match):
            positive_fn += 1

        v = vertical_counts[str(source["vertical"])]
        v["n"] += 1
        v["correct_numeric_or_none"] += int(numeric_match)
        v["gold_positive"] += int(not is_gold_none)
        v["gold_none"] += int(is_gold_none)
        v["pred_none"] += int(is_pred_none)
        rows.append({
            "chat_id": str(source["chat_id"]),
            "vertical": source["vertical"],
            "target": target,
            "gold_value": gold_value,
            "prediction": pred.predicted_text,
            "predicted_value": pred.predicted_value,
            "is_gold_none": is_gold_none,
            "is_pred_none": is_pred_none,
            "numeric_match": numeric_match,
            "strict_surface_match": strict_match,
            "score": pred.score,
            "none_score": pred.none_score,
            "margin": pred.margin,
            "top_candidates": pred.ranked_candidates,
        })

    p = positive_tp / (positive_tp + positive_fp) if positive_tp + positive_fp else 0.0
    r = positive_tp / (positive_tp + positive_fn) if positive_tp + positive_fn else 0.0
    positive_f1 = 2 * p * r / (p + r) if p + r else 0.0
    metrics = {
        "n_dialogues": int(len(df)),
        "numeric_or_none_accuracy": numeric_correct / max(len(df), 1),
        "strict_surface_accuracy": strict_correct / max(len(df), 1),
        "positive_exact_value_precision": p,
        "positive_exact_value_recall": r,
        "positive_exact_value_f1": positive_f1,
        "candidate_recall_positive": candidate_hits / max(positive_n, 1),
        **_none_scores(none_tp, none_fp, none_fn),
        "per_vertical": {
            vertical: {
                "n": int(v["n"]),
                "numeric_or_none_accuracy": v["correct_numeric_or_none"] / max(v["n"], 1),
                "gold_positive": int(v["gold_positive"]),
                "gold_none": int(v["gold_none"]),
                "pred_none": int(v["pred_none"]),
            }
            for vertical, v in vertical_counts.items()
        },
    }
    return metrics, pd.DataFrame(rows)

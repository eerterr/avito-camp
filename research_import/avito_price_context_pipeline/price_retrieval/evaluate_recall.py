from __future__ import annotations
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .extractor import extract_dialogue, extract_from_message, normalize_surface


def target_hit(target: str, candidates) -> bool:
    normalized_target = normalize_surface(target).strip()
    if not normalized_target or normalized_target == "none":
        return True
    return any(normalize_surface(c.text).strip() == normalized_target for c in candidates)




def numeric_equivalent_hit(target: str, candidates, vertical: str) -> bool:
    """Whether a candidate expresses the same numeric value as the gold text.

    This is diagnostic only: it does not replace exact surface-span recall.
    It catches cases such as gold "2" while the source actually says "два".
    """
    target = str(target).strip()
    if not target or target.upper() == "NONE":
        return True
    parsed_gold = extract_from_message(target, "gold", vertical, 0, False)
    values = {round(c.normalized_value, 9) for c in parsed_gold if c.normalized_value is not None}
    if not values:
        return False
    return any(c.normalized_value is not None and round(c.normalized_value, 9) in values for c in candidates)

def evaluate(path: str, sample_errors: int = 40):
    df = pd.read_csv(path, dtype={"chat_id": str})
    results = []
    by_vertical = defaultdict(lambda: {"positive": 0, "hit": 0, "equivalent_hit": 0, "misses": []})
    for row in df.itertuples(index=False):
        candidates = extract_dialogue(row)
        target = str(row.target) if hasattr(row, "target") else "NONE"
        hit = target_hit(target, candidates)
        v = by_vertical[row.vertical]
        if target.strip().upper() != "NONE":
            v["positive"] += 1
            v["hit"] += int(hit)
            equivalent = hit or numeric_equivalent_hit(target, candidates, row.vertical)
            v["equivalent_hit"] += int(equivalent)
            if not hit and len(v["misses"]) < sample_errors:
                results_text = " | ".join(f"{c.text!r}[{c.kind}:{c.normalized_value}]" for c in candidates[:30])
                v["misses"].append({"chat_id": row.chat_id, "target": target, "candidates": results_text,
                                    "buyer_seller_messages": json.loads(row.payload)})
    summary = []
    for vertical, d in by_vertical.items():
        summary.append({"vertical": vertical, "positive": d["positive"], "span_hit": d["hit"],
                        "span_miss": d["positive"] - d["hit"],
                        "span_recall": d["hit"] / d["positive"] if d["positive"] else 0,
                        "numeric_equivalent_hit": d["equivalent_hit"],
                        "numeric_equivalent_recall": d["equivalent_hit"] / d["positive"] if d["positive"] else 0})
    return pd.DataFrame(summary).sort_values("vertical"), by_vertical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="train.csv or val.csv")
    parser.add_argument("--errors", type=int, default=40)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    summary, details = evaluate(args.csv, args.errors)
    print(summary.to_string(index=False))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / f"{Path(args.csv).stem}_retrieval_recall.csv", index=False)
    misses = []
    for vertical, d in details.items():
        misses.extend(d["misses"])
    with open(out / f"{Path(args.csv).stem}_retrieval_misses.json", "w", encoding="utf-8") as f:
        json.dump(misses, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .features import target_numeric_value
from .metrics import evaluate_predictions
from .ranker import DialoguePrediction, PriceContextRanker, rule_based_scores


def load_dataset(path: str, require_target: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"chat_id": str, "target": str})
    required = {"chat_id", "vertical", "payload"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if require_target and "target" not in df:
        raise ValueError(f"Dataset {path} has no target column")
    if "target" not in df:
        df["target"] = "NONE"
    return df


def stratified_sample(df: pd.DataFrame, per_cell: int | None, seed: int) -> pd.DataFrame:
    if per_cell is None or per_cell <= 0 or len(df) <= per_cell:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df = df.copy()
    df["_is_none"] = df["target"].astype(str).str.strip().str.upper().eq("NONE")
    parts = []
    for (_vertical, _is_none), group in df.groupby(["vertical", "_is_none"], sort=True):
        n = min(per_cell, len(group))
        parts.append(group.sample(n=n, random_state=seed))
    sampled = pd.concat(parts, ignore_index=True).drop(columns=["_is_none"])
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


def candidate_recall(df: pd.DataFrame, ranker: PriceContextRanker) -> dict[str, Any]:
    n_positive = hit = 0
    miss_examples = []
    for row in df.to_dict("records"):
        target = str(row["target"])
        if target.strip().upper() == "NONE":
            continue
        n_positive += 1
        dialogue = ranker.builder.build(row)
        gold_value = target_numeric_value(target, dialogue.vertical)
        ok = gold_value is not None and any(
            abs(group.value - gold_value) <= max(1e-5, abs(gold_value) * 1e-8)
            for group in dialogue.groups
        )
        hit += int(ok)
        if not ok and len(miss_examples) < 30:
            miss_examples.append({
                "chat_id": dialogue.chat_id,
                "vertical": dialogue.vertical,
                "target": target,
                "target_value": gold_value,
                "candidate_values": [g.value for g in dialogue.groups],
            })
    return {
        "positive_dialogues": n_positive,
        "retrieved_gold_value": hit,
        "misses": n_positive - hit,
        "recall": hit / max(n_positive, 1),
        "miss_examples": miss_examples,
    }


def rule_predictions(df: pd.DataFrame, ranker: PriceContextRanker) -> list[DialoguePrediction]:
    predictions = []
    for row in df.to_dict("records"):
        dialogue = ranker.builder.build(row)
        ranked = rule_based_scores(dialogue)
        winner = ranked[0]
        none = next(x for x in ranked if x["group"] is None)
        is_none = winner["group"] is None
        group = winner["group"]
        shortlist = []
        for item in ranked[:5]:
            g = item["group"]
            shortlist.append({
                "text": "NONE" if g is None else g.display_text,
                "value": None if g is None else g.value,
                "score": item["score"],
                "buyer_mentions": 0 if g is None else int(g.features.get("n_buyer_occurrences", 0)),
                "seller_mentions": 0 if g is None else int(g.features.get("n_seller_occurrences", 0)),
            })
        predictions.append(DialoguePrediction(
            chat_id=dialogue.chat_id,
            vertical=dialogue.vertical,
            predicted_text="NONE" if is_none else group.display_text,
            predicted_value=None if is_none else group.value,
            is_none=is_none,
            score=float(winner["score"]),
            none_score=float(none["score"]),
            margin=float(winner["score"] - none["score"]),
            ranked_candidates=shortlist,
        ))
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Train and validate the contextual price ranker on a small pool.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--lexicons", default="price_context_lexicons/lexicons/all_lexicons.json")
    parser.add_argument("--train-per-cell", type=int, default=180, help="Dialogs per vertical x NONE/positive cell; 0 = full train split")
    parser.add_argument("--val-per-cell", type=int, default=30, help="Dialogs per vertical x NONE/positive cell; 0 = full validation split")
    parser.add_argument("--iterations", type=int, default=350)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/experiment")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_full = load_dataset(args.train)
    val_full = load_dataset(args.val)
    train_df = stratified_sample(train_full, args.train_per_cell or None, args.seed)
    val_df = stratified_sample(val_full, args.val_per_cell or None, args.seed + 1)
    overlap = set(train_df["chat_id"].astype(str)) & set(val_df["chat_id"].astype(str))
    if overlap:
        raise ValueError(f"Train/validation chat_id overlap: {len(overlap)}")

    print(f"Train dialogues: {len(train_df)} / {len(train_full)}")
    print(f"Validation dialogues: {len(val_df)} / {len(val_full)}")
    print("Building baseline features and fitting CatBoost ranking model...")
    ranker = PriceContextRanker(args.lexicons, random_seed=args.seed)

    # Baseline is evaluated before fitting so the first pass is transparent and
    # does not depend on a trained model.
    rule_preds = rule_predictions(val_df, ranker)
    rule_metrics, rule_table = evaluate_predictions(val_df, rule_preds)
    retrieval = candidate_recall(val_df, ranker)

    ranker.fit(train_df, iterations=args.iterations, depth=args.depth, thread_count=args.threads, verbose=False)
    model_preds = ranker.predict(val_df, top_k=5)
    model_metrics, model_table = evaluate_predictions(val_df, model_preds)
    model_metrics["candidate_recall_positive"] = retrieval["recall"]
    rule_metrics["candidate_recall_positive"] = retrieval["recall"]

    report = {
        "experiment": {
            "seed": args.seed,
            "train_per_cell": args.train_per_cell,
            "val_per_cell": args.val_per_cell,
            "train_dialogues": len(train_df),
            "validation_dialogues": len(val_df),
            "validation_by_vertical_and_target": {
                f"{vertical}|{target_type}": int(count)
                for (vertical, target_type), count in val_df.assign(
                    target_type=val_df["target"].astype(str).str.upper().eq("NONE").map({True: "NONE", False: "PRICE"})
                ).groupby(["vertical", "target_type"]).size().items()
            },
        },
        "candidate_retrieval": retrieval,
        "rule_baseline": rule_metrics,
        "catboost_ranker": model_metrics,
        "training_summary": getattr(ranker, "training_summary", {}),
    }
    # JSON keys with tuple groups become stringified by json.dump.
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    rule_table.to_csv(out / "rule_baseline_predictions.csv", index=False)
    model_table.to_csv(out / "ranker_predictions.csv", index=False)
    ranker.save(out / "model")

    # Save the most informative mistakes for manual audit.
    errors = model_table.loc[~model_table["numeric_match"]].copy()
    errors.to_json(out / "ranker_errors.json", orient="records", force_ascii=False, indent=2)
    print("\nCandidate recall:", f"{retrieval['retrieved_gold_value']}/{retrieval['positive_dialogues']} = {retrieval['recall']:.4f}")
    print("\nRule baseline:")
    print(json.dumps(rule_metrics, ensure_ascii=False, indent=2))
    print("\nCatBoost ranker:")
    print(json.dumps(model_metrics, ensure_ascii=False, indent=2))
    print(f"\nArtifacts written to: {out.resolve()}")


if __name__ == "__main__":
    main()

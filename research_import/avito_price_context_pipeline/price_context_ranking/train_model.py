from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import load_dataset, stratified_sample
from .ranker import PriceContextRanker


def main():
    parser = argparse.ArgumentParser(description="Train the contextual price ranker on the labeled train split.")
    parser.add_argument("train_csv")
    parser.add_argument("--lexicons", default="price_context_lexicons/lexicons/all_lexicons.json")
    parser.add_argument("--per-cell", type=int, default=0, help="Optional sample size per vertical x NONE/positive; 0 = full train")
    parser.add_argument("--iterations", type=int, default=450)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/model_full")
    args = parser.parse_args()

    train_df = load_dataset(args.train_csv, require_target=True)
    fit_df = stratified_sample(train_df, args.per_cell or None, args.seed)
    ranker = PriceContextRanker(args.lexicons, random_seed=args.seed)
    ranker.fit(fit_df, iterations=args.iterations, depth=args.depth, thread_count=args.threads, verbose=False)
    ranker.save(args.out)
    print(f"Trained on {len(fit_df)} dialogues; model saved to {Path(args.out).resolve()}")
    print(ranker.training_summary)


if __name__ == "__main__":
    main()

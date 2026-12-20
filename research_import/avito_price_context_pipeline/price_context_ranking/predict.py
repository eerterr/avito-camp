from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .experiment import load_dataset
from .ranker import PriceContextRanker


def main():
    parser = argparse.ArgumentParser(description="Predict buyer-acceptable prices with a trained context ranker.")
    parser.add_argument("csv", help="CSV containing chat_id, vertical, payload")
    parser.add_argument("--model", default="outputs/experiment/model")
    parser.add_argument("--lexicons", default="price_context_lexicons/lexicons/all_lexicons.json")
    parser.add_argument("--out", default="outputs/predictions.csv")
    args = parser.parse_args()

    df = load_dataset(args.csv, require_target=False)
    ranker = PriceContextRanker(args.lexicons).load(args.model)
    predictions = ranker.predict(df)
    out = pd.DataFrame({
        "chat_id": [p.chat_id for p in predictions],
        "target": [p.predicted_text for p in predictions],
        "predicted_value": [p.predicted_value for p in predictions],
        "score": [p.score for p in predictions],
        "none_margin": [p.margin for p in predictions],
    })
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Saved {len(out)} predictions to {path}")


if __name__ == "__main__":
    main()

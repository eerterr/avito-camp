"""Export all numeric candidates from a CSV split."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .extractor import extract_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="High-recall numeric candidate retrieval")
    parser.add_argument("csv", help="Input CSV with chat_id, vertical and payload")
    parser.add_argument("--out", default="outputs/candidates.csv", help="Output CSV path")
    args = parser.parse_args()

    df = pd.read_csv(args.csv, dtype={"chat_id": str})
    candidates = extract_dataframe(df)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates, columns=[
        "chat_id", "vertical", "message_index", "side", "start", "end",
        "text", "kind", "normalized_value", "components", "fuzzy",
    ]).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Dialogs: {len(df):,}")
    print(f"Candidates: {len(candidates):,}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()

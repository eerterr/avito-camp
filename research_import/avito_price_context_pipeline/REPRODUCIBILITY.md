# Reproducing the included checks

Run commands from the repository root in an activated Python virtual environment.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Unit tests

```powershell
python -m unittest discover -s price_retrieval/tests -v
python -m unittest discover -s price_context_ranking/tests -v
```

Verified while preparing this archive: 12 retrieval tests and 14 ranking/feature tests passed (26 total).

## Pilot experiment

```powershell
python -m price_context_ranking.experiment --train data/train.csv --val data/val.csv --lexicons price_context_lexicons/lexicons/all_lexicons.json --train-per-cell 300 --val-per-cell 20 --iterations 120 --depth 6 --threads 4 --out outputs/reproduced_pilot
```

This is a balanced pilot reproduction, not the official full-validation evaluation. Before using it as a new result, resolve the duplicate/conflicting labels described in `DATA_AUDIT.md` and document the exclusion/deduplication policy.

## Full training command (not run for the included checkpoint)

```powershell
python -m price_context_ranking.train_model data/train.csv --lexicons price_context_lexicons/lexicons/all_lexicons.json --per-cell 0 --iterations 450 --depth 6 --threads 4 --out outputs/model_full
```

The command is provided as an entry point, not evidence that full training has been completed.

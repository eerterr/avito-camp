# Price retrieval — iteration 1

This package performs **high-recall retrieval of numeric mentions** from Avito dialogue payloads. It deliberately keeps messages from **both buyer and seller**. It does not decide which amount represents the buyer's acceptable price; that will be the next modeling stage.

## What the retriever keeps

Each candidate stores:

- `chat_id`, `vertical`;
- `message_index` and `side` (`false` = buyer, `true` = seller);
- character offsets `start`, `end` in the original message;
- the exact original substring `text`;
- candidate `kind` (`numeric`, `word`, `mixed`);
- optional `normalized_value` and `components` for numeric comparison;
- `fuzzy`, indicating that a word-number spelling was corrected by the fuzzy lexicon.

Candidates are not filtered by speaker, price role, or dialogue outcome. Overlapping/prefix candidates are intentional: for example, `1000`, `1000 в месяц`, and `1000 в месяц +` can all be kept. The later context classifier can choose the right boundary and role.

## Retrieval strategy

1. **Digit expressions:** `500`, `500.000`, `500,000`, `500 000`, `1,5`, `1'5`, `500:000`.
2. **Compact suffixes and currency:** `500т`, `500 тыс`, `5 к`, `33k`, `6т.р.`, `7000₽/час`, plus less regular short suffixes and misspellings.
3. **Written-out numbers:** compositional Russian number components, e.g. `пятьсот`, `двести пятьдесят`, `пятьдесят тысяч`.
4. **Concatenated words:** a trie segments forms such as `двестиписят` without enumerating every possible integer.
5. **Typos:** known phonetic aliases (`пяцот`, `писят`) and conservative one-edit fuzzy lookup over the trie (`питьсот`, `двисти`).
6. **Span preservation:** source offsets and surface text are never replaced with the normalized value. Anonymization placeholders and escaped unicode sequences are masked during scanning so their digits are not treated as prices.

### Why a trie instead of a giant number dictionary?

The lexicon stores a finite set of number morphemes, inflected forms, colloquial aliases, and scale words. Larger values are composed from those parts. Trie memory is proportional to the total number of characters in that finite lexicon, not to the full numeric range or every possible misspelling. Fuzzy matching is applied only to word-like tokens and cached.

## Run from the project root

Keep the `price_retrieval/` folder beside `train.csv`, `val.csv` and `test.csv`.

```powershell
# Inspect all retrieved candidates
python -m price_retrieval.run_retrieval train.csv --out outputs/train_candidates.csv

# Evaluate candidate recall against the labels
python -m price_retrieval.evaluate_recall train.csv
python -m price_retrieval.evaluate_recall val.csv
```

The candidate CSV is an inspection artifact; the retrieval package does not create `answer.csv` and must not be used as a final price classifier yet.

## Current validation snapshot

Latest local run (non-NONE gold labels; strict exact substring coverage):

| Split | Exact span hit | Strict recall | Numeric-equivalent hit |
|---|---:|---:|---:|
| Train | 6,774 / 6,778 | **99.94%** | 6,775 / 6,778 |
| Validation | 1,263 / 1,264 | **99.92%** | 1,263 / 1,264 |

Per-vertical strict coverage:

| Vertical | Train | Validation |
|---|---:|---:|
| Goods | 1,919 / 1,921 | 315 / 315 |
| Realty | 1,337 / 1,339 | 156 / 157 |
| Services | 560 / 560 | 47 / 47 |
| Transport | 2,958 / 2,958 | 745 / 745 |

The numeric-equivalence diagnostic can count a written number such as `два` as numerically equivalent to a digit gold label `2`. This is useful for diagnosing label normalization, but it is **not** an exact surface-span match and must not be confused with the assignment's exact-text metric.

On the validation split, the current generator emits 18,049 candidates across 2,812 dialogues that contain at least one candidate (about 6.4 per such dialogue). Both speaker sides are represented. This is a high-recall retrieval stage: it intentionally still retrieves years, durations, model numbers, prices from the seller, and other numeric mentions. Candidate precision and buyer-price classification have not been evaluated yet.

Remaining strict misses include values hidden by anonymization placeholders and a few target/source formatting inconsistencies. A span retriever cannot reconstruct text that is not present in the visible payload.

## Tests

```powershell
python -m unittest discover -s price_retrieval/tests -v
```

The tests cover digit formats, scale suffixes, punctuation, slang/word numbers, typos, seller-side messages, ordinary-word false positives, and masked placeholders.

# Avito: извлечение и ранжирование цены покупателя

Проект продолжает существующий `price_retrieval` и не заменяет его новым парсером. Поверх извлечённых числовых упоминаний добавлен контекстный слой: он определяет, какая сумма в диалоге соответствует целевой цене со стороны покупателя, либо выбирает `NONE`.

## Структура

```text
price_retrieval/             исходный high-recall экстрактор (с небольшой правкой неоднозначного суффикса «т»)
price_context_lexicons/      исходные словари: shared + Goods/Realty/Services/Transport
price_context_ranking/       построение признаков, обучение, ranking и inference
data/                        исходные train / val / test CSV
outputs/selected_pilot/      выбранная пилотная модель + метрики + ошибки
outputs/experimental_v1_2/   альтернативная модель с дополнительными cross-turn признаками
```

## Идея пайплайна

1. **Retrieval.** Используется существующий экстрактор. Он извлекает числа из обеих сторон диалога, сохраняет `side`, offsets и исходный span, включая вложенные/перекрывающиеся варианты (`500`, `500 тыс`, `500 тыс руб`). На этом этапе не решается, является ли сумма ценой покупателя.
2. **Candidate grouping.** Перекрывающиеся spans одного упоминания сворачиваются, а одинаковые числовые суммы в диалоге собираются в одну candidate-группу. Все исходные упоминания при этом сохраняются: их роль, сообщение и локальный контекст не теряются.
3. **Context features.** Для каждой группы строятся признаки роли и локальной формулировки, buyer offer/budget, торга, вопроса продавца о бюджете, реакции следующего сообщения, валюты/масштаба, единиц измерения, сравнения с рынком, атрибутов товара, ancillary payments и словаря соответствующей вертикали. Lexicon matches — только признаки с локальностью, не hard filters.
4. **Ranking.** `CatBoostRanker` с `YetiRank` сравнивает кандидатов внутри каждого диалога. В каждом списке есть отдельный конкурент `NONE`. Это не бинарный классификатор «число — цена / не цена».
5. **Output.** Для каждого `chat_id` выбирается исходный span победившей суммы или `NONE`.

Важное семантическое ограничение: target — это значение из разметки задачи, а не любая цена, которую продавец назвал, или любая сумма, которую покупатель упомянул. Модель учится воспроизводить target, а не абстрактно определять «была ли сделка принята».

## Данные

| Split | Строк | NONE | Положительный target |
|---|---:|---:|---:|
| train | 19 876 | 13 098 (65,90%) | 6 778 |
| validation | 3 621 | 2 357 (65,09%) | 1 264 |
| test | 3 349 | — | — |

Вертикали: `Goods`, `Realty`, `Services`, `Transport`. `test.csv` не содержит `target`.

## Установка

Python 3.10+:

```bash
pip install -r requirements.txt
```

Для работы нужен CatBoost. Код не скачивает внешние ML-модели и не требует GPU.

## Тесты

Из корня проекта:

```bash
python -m unittest discover -s price_retrieval/tests -v
python -m unittest discover -s price_context_ranking/tests -v
```

Текущий набор: **26 тестов** (12 для retrieval и 14 для ranking/features).

## Быстрый эксперимент на небольшом пуле

```bash
python -m price_context_ranking.experiment \
  --train data/train.csv \
  --val data/val.csv \
  --lexicons price_context_lexicons/lexicons/all_lexicons.json \
  --train-per-cell 300 \
  --val-per-cell 20 \
  --iterations 120 \
  --depth 6 \
  --threads 4 \
  --out outputs/my_experiment
```

`per-cell` означает размер выборки для каждой пары `vertical × (NONE/PRICE)`. При указанных настройках получается до 2 400 train-диалогов и 160 validation-диалогов. Выборка сбалансирована намеренно — это полезно для быстрой диагностики, но не воспроизводит естественную долю `NONE`.

## Обучение на полном train

```bash
python -m price_context_ranking.train_model data/train.csv \
  --lexicons price_context_lexicons/lexicons/all_lexicons.json \
  --per-cell 0 \
  --iterations 450 \
  --depth 6 \
  --threads 4 \
  --out outputs/model_full
```

`--per-cell 0` означает весь train split. Полное обучение на 19 876 диалогах в этом задании не запускалось: в архив включён пилотный checkpoint, а не результат полного train.

## Inference для test

```bash
python -m price_context_ranking.predict data/test.csv \
  --model outputs/selected_pilot/model \
  --lexicons price_context_lexicons/lexicons/all_lexicons.json \
  --out outputs/test_predictions.csv
```

CSV на выходе содержит:
- `chat_id`
- `target` — исходная текстовая форма выбранного кандидата либо `NONE`
- `predicted_value` — числовая нормализация (пусто для `NONE`)
- `score` — score выбранного кандидата
- `none_margin` — разница между score победителя и score `NONE`

`score` и `none_margin` не являются калиброванными вероятностями.

## Выбор модели в архиве

`outputs/selected_pilot/model` — выбранный checkpoint schema 1.1.0: 2 400 train-диалогов, 160 validation-диалогов, 120 итераций. Он показал лучший результат среди сопоставимых пилотных запусков на этом маленьком balanced validation-срезе.

`outputs/experimental_v1_2/model` — эксперимент с дополнительными признаками межсообщенческого контекста (вопросы об атрибутах, recurring expenses, словах-единицах). Он сохранён для анализа, но не выбран по метрике: на том же срезе дал немного более низкий exact accuracy. Текущий код содержит эти дополнительные признаки; при новом обучении они будут доступны модели.

Сохранённые модели используют список признаков из своего `model_metadata.json`. Поэтому старый checkpoint продолжает работать с более новым builder: дополнительные признаки просто не передаются в старую модель.

## Research status and limitations (2026-12-20)

This repository is a working research prototype, not a finished or production-ready solution.

### What is implemented

- High-recall price-mention extraction, including seller and buyer messages, source spans and offsets.
- Context feature construction with buyer/seller evidence kept separate and vertical-specific lexicon signals.
- Candidate grouping and CatBoost ranking with an explicit `NONE` competitor.
- Rule baseline, pilot experiment runner, prediction script, metrics and error exports.
- Saved pilot checkpoints and a 40-row test inference smoke output.

### What the pilot numbers mean

The selected pilot used 2,400 training dialogues and a balanced validation sample of 160 dialogues (40 per vertical; 20 `NONE` and 20 positive per vertical). On that sample:

| Metric | Rule baseline | CatBoost ranker |
|---|---:|---:|
| Numeric-or-NONE accuracy | 75.63% | **89.38%** |
| Strict surface accuracy | 75.00% | **88.13%** |
| Positive exact-value precision | 78.08% | **97.01%** |
| Positive exact-value recall | 71.25% | **81.25%** |
| Positive exact-value F1 | 74.51% | **88.44%** |
| NONE F1 | 88.89% | **93.98%** |
| Candidate recall on pilot positives | 100% | 100% |

Per-vertical numeric-or-NONE accuracy for CatBoost was Goods 95.0%, Realty 95.0%, Services 77.5%, Transport 90.0% (40 dialogues per vertical).

**These are pilot-sample metrics, not the official full-validation macro-F1.** The validation sample was deliberately balanced and small. Accuracy and positive exact-value F1 must not be presented as the official competition metric. The official evaluation should be reproduced on the complete, untouched validation split, with the exact per-vertical F1 definition and macro averaging.

The alternative `experimental_v1_2` checkpoint achieved 88.75% numeric-or-NONE accuracy, 87.50% strict surface accuracy and 88.00% positive exact-value F1 on the same 160-row sample; it was not selected.

### Data quality issue discovered after the pilot

See [`DATA_AUDIT.md`](DATA_AUDIT.md). The included train split contains 10 duplicated `chat_id` groups; three have identical payloads but contradictory targets. There is no cross-split `chat_id` overlap. The existing pilot metrics predate this audit note. The duplicate/conflict policy must be implemented and the pilot/full validation rerun before relying on these numbers.

### Not completed

- Full training on all eligible train dialogues.
- Evaluation on the complete validation split using the official macro-F1.
- A final, audited policy for the three contradictory train labels and seven exact duplicate groups.
- Full inference over all 3,349 test dialogues (only a 40-row smoke run is included).
- BM25/TF-IDF or dense embeddings integrated as Avito ranking features; those remain future experiments.
- Production packaging, calibration, monitoring, and robust confidence estimation.

The model's ranking scores and `none_margin` are not calibrated probabilities. Do not interpret them as confidence percentages.

## Related coursework

Two prior retrieval lab reports are included under `references/related_coursework/`. They provide methodological background only; their benchmark metrics are not comparable to the Avito task. See [`COURSEWORK_RELEVANCE.md`](COURSEWORK_RELEVANCE.md).

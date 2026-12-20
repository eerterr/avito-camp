from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import FEATURE_VERSION, CandidateFeatureBuilder, CandidateGroup, DialogueCandidates, target_numeric_value


@dataclass
class DialoguePrediction:
    chat_id: str
    vertical: str
    predicted_text: str
    predicted_value: float | None
    is_none: bool
    score: float
    none_score: float
    margin: float
    ranked_candidates: list[dict[str, Any]]


class PriceContextRanker:
    """Listwise ranker over extracted amount groups plus an explicit NONE item."""

    def __init__(self, lexicon_path: str, random_seed: int = 42):
        self.builder = CandidateFeatureBuilder(lexicon_path)
        self.random_seed = random_seed
        self.model = None
        self.feature_names: list[str] = []
        self.model_feature_version: str | None = None

    @staticmethod
    def _label_for_group(group: CandidateGroup, gold_value: float | None, target: str) -> int:
        if gold_value is None:
            return 0
        return int(math.isclose(group.value, gold_value, rel_tol=1e-8, abs_tol=1e-5))

    def _rows_for_dialogue(self, row: Any, include_labels: bool = True):
        dialogue = self.builder.build(row)
        target = str(row.get("target", "NONE") if isinstance(row, dict) else getattr(row, "target", "NONE"))
        gold_value = target_numeric_value(target, dialogue.vertical) if include_labels else None
        target_none = target.strip().upper() == "NONE"
        matching = [g for g in dialogue.groups if self._label_for_group(g, gold_value, target) == 1]
        gold_retrieved = bool(matching)

        rows = []
        for group in dialogue.groups:
            features = dict(group.features)
            features["is_none_candidate"] = 0.0
            # These features are group-relative: a high score is not enough on
            # its own; the ranker compares it with other values and NONE.
            label = int((not target_none) and self._label_for_group(group, gold_value, target))
            rows.append({
                "chat_id": dialogue.chat_id,
                "features": features,
                "label": label,
                "group": group,
                "dialogue": dialogue,
                "is_none": False,
            })

        none_features = self.builder.none_features(dialogue)
        none_features["is_none_candidate"] = 1.0
        rows.append({
            "chat_id": dialogue.chat_id,
            "features": none_features,
            "label": int(target_none or (not gold_retrieved)),
            "group": None,
            "dialogue": dialogue,
            "is_none": True,
        })
        return rows, dialogue, target, gold_value, gold_retrieved

    def _collect_training_rows(self, df: pd.DataFrame):
        rows = []
        candidate_retrieval_misses = []
        for row in df.to_dict("records"):
            dialogue_rows, dialogue, target, gold_value, hit = self._rows_for_dialogue(row, include_labels=True)
            rows.extend(dialogue_rows)
            if target.strip().upper() != "NONE" and not hit:
                candidate_retrieval_misses.append({
                    "chat_id": dialogue.chat_id,
                    "vertical": dialogue.vertical,
                    "target": target,
                    "target_value": gold_value,
                    "n_candidates": len(dialogue.groups),
                })
        return rows, candidate_retrieval_misses

    @staticmethod
    def _matrix(rows: list[dict[str, Any]], feature_names: list[str] | None = None):
        if feature_names is None:
            feature_names = sorted(set().union(*(r["features"].keys() for r in rows)))
        x = pd.DataFrame(
            [{name: float(r["features"].get(name, 0.0)) for name in feature_names} for r in rows],
            columns=feature_names,
        ).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        y = np.asarray([int(r["label"]) for r in rows], dtype=np.float32)
        group_ids = np.asarray([str(r["chat_id"]) for r in rows], dtype=object)
        return x, y, group_ids, feature_names

    def fit(self, train_df: pd.DataFrame, iterations: int = 350, depth: int = 6, learning_rate: float = 0.055, thread_count: int = 4, verbose: bool = False):
        try:
            from catboost import CatBoostRanker
        except ImportError as exc:
            raise RuntimeError("CatBoost is required for the supervised ranker. Install requirements.txt") from exc

        rows, misses = self._collect_training_rows(train_df)
        # CatBoost ranking requires contiguous rows per group. Preserve dialogue
        # order while keeping each chat's candidate set intact.
        rows.sort(key=lambda r: r["chat_id"])
        x, y, group_ids, self.feature_names = self._matrix(rows)
        if len(set(y.tolist())) < 2:
            raise ValueError("Training data must contain at least one positive and one negative ranking item")

        self.model = CatBoostRanker(
            loss_function="YetiRank",
            eval_metric="NDCG:top=1",
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            random_seed=self.random_seed,
            l2_leaf_reg=5.0,
            random_strength=0.4,
            verbose=verbose,
            thread_count=thread_count,
            allow_writing_files=False,
        )
        self.model.fit(x, y, group_id=group_ids, verbose=verbose)
        self.training_summary = {
            "n_dialogues": int(train_df.shape[0]),
            "n_ranking_rows": int(len(rows)),
            "n_features": int(len(self.feature_names)),
            "candidate_retrieval_misses": int(len(misses)),
            "candidate_retrieval_miss_examples": misses[:30],
            "iterations": int(iterations),
            "depth": int(depth),
        }
        return self

    def _ensure_model(self):
        if self.model is None:
            raise RuntimeError("Ranker is not fitted. Call fit() or load() first.")

    def predict_dialogue(self, row: Any, top_k: int = 5) -> DialoguePrediction:
        self._ensure_model()
        rows, dialogue, _target, _gold, _hit = self._rows_for_dialogue(row, include_labels=False)
        x, _y, _groups, _ = self._matrix(rows, self.feature_names)
        scores = np.asarray(self.model.predict(x), dtype=float).reshape(-1)
        for item, score in zip(rows, scores):
            item["score"] = float(score)
        ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
        best = ranked[0]
        none_item = next(r for r in rows if r["is_none"])
        best_score = float(best["score"])
        none_score = float(none_item["score"])
        is_none = bool(best["is_none"])
        chosen_group = best["group"]

        shortlist = []
        for item in ranked:
            group = item["group"]
            shortlist.append({
                "text": "NONE" if item["is_none"] else group.display_text,
                "value": None if item["is_none"] else group.value,
                "score": float(item["score"]),
                "buyer_mentions": 0 if item["is_none"] else int(group.features.get("n_buyer_occurrences", 0)),
                "seller_mentions": 0 if item["is_none"] else int(group.features.get("n_seller_occurrences", 0)),
            })
            if len(shortlist) >= top_k:
                break
        return DialoguePrediction(
            chat_id=dialogue.chat_id,
            vertical=dialogue.vertical,
            predicted_text="NONE" if is_none else chosen_group.display_text,
            predicted_value=None if is_none else chosen_group.value,
            is_none=is_none,
            score=best_score,
            none_score=none_score,
            margin=best_score - none_score,
            ranked_candidates=shortlist,
        )

    def predict(self, df: pd.DataFrame, top_k: int = 5) -> list[DialoguePrediction]:
        return [self.predict_dialogue(row, top_k=top_k) for row in df.to_dict("records")]

    def save(self, directory: str | Path):
        self._ensure_model()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(directory / "catboost_ranker.cbm"))
        (directory / "model_metadata.json").write_text(json.dumps({
            "feature_version": FEATURE_VERSION,
            "feature_names": self.feature_names,
            "training_summary": getattr(self, "training_summary", {}),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, directory: str | Path):
        from catboost import CatBoostRanker
        directory = Path(directory)
        meta = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
        self.feature_names = list(meta["feature_names"])
        self.model_feature_version = str(meta.get("feature_version", "unknown"))
        self.training_summary = meta.get("training_summary", {})
        self.model = CatBoostRanker()
        self.model.load_model(str(directory / "catboost_ranker.cbm"))
        return self


def rule_based_scores(dialogue: DialogueCandidates) -> list[dict[str, Any]]:
    """Transparent baseline used to inspect errors before supervised ranking."""
    scored = []
    for group in dialogue.groups:
        f = group.features
        buyer = f.get("occ_max_role_buyer", 0.0)
        seller = f.get("occ_max_role_seller", 0.0)
        offer = max(f.get("occ_max_cue_buyer_offer", 0.0), f.get("occ_max_cue_buyer_budget", 0.0))
        money = max(f.get("occ_max_has_currency_or_scale_surface", 0.0), f.get("occ_max_local_currency", 0.0))
        price_construction = max(f.get("occ_max_prefix_za", 0.0), f.get("occ_max_prefix_do", 0.0), f.get("occ_max_prefix_not_more", 0.0))
        bargaining = f.get("occ_max_cue_bargaining", 0.0)
        attribute = max(f.get("occ_max_lex_negative_total", 0.0), f.get("occ_max_cue_explicit_unrelated", 0.0))
        ancillary = max(f.get("occ_max_lex_ancillary_total", 0.0), f.get("occ_max_cue_ancillary", 0.0))
        score = (
            1.45 * buyer + 0.12 * seller
            + 1.25 * offer + 0.75 * money + 0.8 * price_construction
            + 0.35 * bargaining + 0.22 * f.get("is_max_buyer_value", 0.0)
            + 0.55 * f.get("is_last_buyer_value", 0.0)
            + 0.85 * f.get("is_last_buyer_offer_value", 0.0)
            + 0.95 * f.get("occ_max_candidate_buyer_answer_to_price_question", 0.0)
            + 0.40 * f.get("occ_max_cue_price_per_unit", 0.0)
            - 1.55 * attribute - 1.15 * ancillary
            - 2.00 * f.get("occ_max_dimension_pair_near", 0.0)
            - 2.00 * f.get("occ_max_model_identifier_near", 0.0)
            - 1.00 * f.get("occ_max_bare_scale_surface", 0.0)
            - 0.55 * f.get("occ_max_date_like_surface", 0.0)
            - 1.00 * f.get("occ_max_prefix_discount_delta", 0.0)
            - 1.20 * f.get("occ_max_hypothetical_or_quote", 0.0)
            - 0.80 * f.get("occ_max_ambiguous_t_scale", 0.0)
        )
        scored.append({"group": group, "score": score})
    # NONE competes explicitly against amount candidates. This prior is
    # deliberately moderate; supervised ranking will learn it from labels.
    scored.append({"group": None, "score": 1.55})
    return sorted(scored, key=lambda x: x["score"], reverse=True)

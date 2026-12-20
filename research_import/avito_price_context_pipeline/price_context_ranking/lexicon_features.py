from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


STRENGTH_WEIGHTS = {
    "direct_money": 1.00,
    "strong_positive": 1.00,
    "medium_positive": 0.62,
    "ambiguous_money": 0.22,
    "medium_negative": -0.75,
    "strong_attribute": -1.00,
    "medium_attribute": -0.60,
    "weak_attribute": -0.22,
    "medium_other_money": -0.78,
    "ambiguous_other_money": -0.36,
    "weak_context": -0.12,
}


def _locality(distance: int) -> float:
    if distance <= 4:
        return 1.00
    if distance <= 12:
        return 0.82
    if distance <= 28:
        return 0.58
    if distance <= 55:
        return 0.32
    return 0.14


@dataclass(frozen=True)
class CompiledEntry:
    scope: str
    group: str
    entry_id: str
    category: str
    strength: str
    patterns: tuple[re.Pattern[str], ...]


class ContextLexicon:
    """Loads the supplied lexicons and converts matches into local numeric features.

    A lexicon match is never a hard filter. Its contribution is discounted by
    distance from the candidate span; this preserves ambiguous constructs such
    as "60 тыс в месяц" and price-per-unit expressions.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries: dict[str, list[CompiledEntry]] = {}
        all_entries: list[CompiledEntry] = []

        scopes: list[tuple[str, dict[str, Any]]] = [("shared", raw["shared"])]
        scopes.extend((v, payload) for v, payload in raw["verticals"].items())
        for scope, payload in scopes:
            for group, items in payload.get("groups", {}).items():
                for item in items:
                    compiled = tuple(re.compile(p, re.IGNORECASE | re.UNICODE) for p in item.get("patterns", []))
                    entry = CompiledEntry(
                        scope=scope,
                        group=group,
                        entry_id=item["id"],
                        category=item.get("category", "unknown"),
                        strength=item.get("strength", "weak_context"),
                        patterns=compiled,
                    )
                    all_entries.append(entry)
        self.entries["all"] = all_entries
        self.entries["shared"] = [e for e in all_entries if e.scope == "shared"]
        for vertical in raw["verticals"]:
            self.entries[vertical] = [e for e in all_entries if e.scope in ("shared", vertical)]

        self.feature_names = sorted({
            name
            for e in all_entries
            for name in (f"lex_{e.entry_id}_present", f"lex_{e.entry_id}_locality")
        } | {
            f"lex_strength_{strength}" for strength in STRENGTH_WEIGHTS
        } | {
            "lex_positive_total", "lex_negative_total", "lex_money_total",
            "lex_attribute_total", "lex_ancillary_total", "lex_matches_total",
        })

    def extract(self, text: str, start: int, end: int, vertical: str) -> dict[str, float]:
        text = str(text or "")
        window_start = max(0, start - 110)
        window_end = min(len(text), end + 110)
        window = text[window_start:window_end]
        local_start = start - window_start
        local_end = end - window_start

        feats = {name: 0.0 for name in self.feature_names}
        totals: dict[str, float] = {k: 0.0 for k in STRENGTH_WEIGHTS}
        for entry in self.entries.get(vertical, self.entries["shared"]):
            best_locality = 0.0
            n_matches = 0
            for pattern in entry.patterns:
                for match in pattern.finditer(window):
                    n_matches += 1
                    if match.end() < local_start:
                        distance = local_start - match.end()
                    elif match.start() > local_end:
                        distance = match.start() - local_end
                    else:
                        distance = 0
                    best_locality = max(best_locality, _locality(distance))
            if best_locality <= 0:
                continue

            weight = STRENGTH_WEIGHTS.get(entry.strength, 0.0)
            contribution = weight * best_locality
            feats[f"lex_{entry.entry_id}_present"] = 1.0
            feats[f"lex_{entry.entry_id}_locality"] = best_locality
            totals[entry.strength] = max(totals.get(entry.strength, 0.0), abs(contribution))
            feats["lex_matches_total"] += min(n_matches, 3)

            if entry.category in {"money_unit", "money_scale"}:
                feats["lex_money_total"] = max(feats["lex_money_total"], best_locality)
            if entry.category in {"non_price_attribute", "ambiguous_attribute"}:
                feats["lex_attribute_total"] = max(feats["lex_attribute_total"], best_locality * abs(weight))
            if entry.category == "other_money":
                feats["lex_ancillary_total"] = max(feats["lex_ancillary_total"], best_locality * abs(weight))
            if weight > 0:
                feats["lex_positive_total"] = max(feats["lex_positive_total"], contribution)
            elif weight < 0:
                feats["lex_negative_total"] = max(feats["lex_negative_total"], abs(contribution))

        for strength, value in totals.items():
            feats[f"lex_strength_{strength}"] = value
        return feats

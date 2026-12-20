from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from price_retrieval.extractor import Candidate, extract_dialogue, extract_from_message, normalize_surface

from .lexicon_features import ContextLexicon


CURRENCY_OR_SCALE_RE = re.compile(
    r"(?iu)(?:₽|\$|€|\bруб\w*\b|\bр\.?\b|\bтыс\w*\b|\bтыщ\w*\b|\bмлн\w*\b|\bмил\w*\b|\bмлрд\w*\b|\bкк\b|\bтенге\b|\bдоллар\w*\b|\bевро\b|\bтг\b)"
)
BARE_SCALE_RE = re.compile(r"(?iu)^\s*(?:тыс\w*|тыщ\w*|млн\w*|мил\w*|млрд\w*|кк|сот)\.?\s*$")
DATE_RE = re.compile(r"(?iu)\b(?:19|20)\d{2}\b|\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b")
PURE_TIME_RE = re.compile(r"(?iu)^\s*\d{1,2}[:.]\d{2}\s*$")
DIMENSION_PAIR_RE = re.compile(r"(?iu)\d{1,5}\s*[*xх×]\s*\d{1,5}")
MODEL_IDENTIFIER_RE = re.compile(r"(?iu)(?:\b(?:пежо|peugeot|мерседес|mercedes|bmw|бмв|ауди|audi|форд|ford|volkswagen|фольксваген|ниссан|nissan|тойота|toyota|хендай|hyundai|киа|kia|chery|чери|ваз|лада|lаdа)\s*[-]?\s*\d{2,7}\b|\b(?:w|xbox|ps[345])\s*[-]?\d{2,7}\b)")
SELLER_QUESTION_RE = re.compile(r"(?iu)\b(?:сколько.{0,35}(?:хотите|рассчитываете|готовы|нужно|сумм|цен|край)|на\s+какую\s+сумму|по\s+цене\s+что\s+у\s+вас|какую\s+цену|на\s+сколько\s+хотите|на\s+сколько\s+снизить|какой\s+у\s+вас\s+бюджет|какой\s+порядок\s+торга|куда\s+по\s+цене\s+ориентируетесь)\b")
SELLER_ATTRIBUTE_QUESTION_RE = re.compile(r"(?iu)\b(?:пробег\w*|километр\w*|год\s+(?:выпуск\w*|машин\w*)|этаж\w*|площад\w*|размер\w*|ширин\w*|высот\w*|длин\w*|вес\w*|мощност\w*|сколько\s+комнат|какой\s+метраж)\b")
SELLER_RECURRING_QUERY_RE = re.compile(r"(?iu)\b(?:квар[тп]плат\w*|коммунал\w*|ежемесяч\w*|по\s+квитанц\w*|отоплен\w*|свет.{0,10}вода|расход\w*.{0,15}в\s+месяц)\b")
UNIT_WORD_RE = re.compile(r"(?iu)\b(?:слайд\w*|штук\w*|шт\.?|час\w*|минут\w*|сутк\w*|день|метр\w*|м²|кв\.?\s*м|килограмм\w*|кг)\b")
SELLER_ROLE_RE = re.compile(r"(?iu)\b(?:продам|хочу\s+продать|продаю|моя\s+(?:машина|автомобиль|вещь)|мою\s+(?:машину|вещь)|в\s+объявлении)\b")
SELLER_YES_RE = re.compile(r"(?iu)^\s*(?:да|ага|верно|именно|согласен|согласна|хорошо|конечно)[.!\s]*$")

CUE_PATTERNS: dict[str, re.Pattern[str]] = {
    "buyer_offer": re.compile(r"(?iu)\b(?:готов\w*\s+(?:его\s+)?(?:купить|забрать|взять|заплатить|рассмотреть)|куплю|заберу|забрал\s+бы|возьму|беру|предлагаю|предложу|могу\s+предложить|могу\s+дать|смогу\s+дать|готов\w*\s+предложить|наличк\w*\s+дам|дам\s+наличн\w*|мне\s+.{0,20}предложили|отдадите|возьм[её]те)\b"),
    "buyer_budget": re.compile(r"(?iu)\b(?:бюджет\w*|максимум|макс\.?|не\s+более|не\s+больше|до\s+сумм|ограничен\w*|на\s+руках|имеется|потяну|могу\s+позволить|всего|лимит|ближе\s+к|в\s+районе|около|порядка|в\s+пределах|рассчитываю|рассчитываем|крайн\w*|потолок|уложиться|вписаться|набрать|выделить|заложить|планировали|хотели\s+бы|готовы\s+потратить)\b"),
    "buyer_counteroffer": re.compile(r"(?iu)(?:\bближе\s+к\b|\bкрайн\w*\b|\bпотолок\b|^\s*а\s*|\bмогу\s+дать\b|\bпредлагаю\b)"),
    "buyer_budget_expression": re.compile(r"(?iu)(?:\b(?:в|на)\s+.{0,24}\b(?:уложиться|вписаться)\b|\b(?:можем|смогу|могу)\s+(?:набрать|выделить|заложить)\b|\bхотели\s+бы\s+в\b)"),
    "price_comparison": re.compile(r"(?iu)(?:\bтакой\b.{0,40}\bнов\w*\b.{0,25}\bстоит\b|\bна\s+рынке\b|\bаналог\w*\b|\bпо\s+сравнени\w*\b|\bу\s+других\b)"),
    "recurring_expense": re.compile(r"(?iu)\b(?:коммунал\w*|квитанц\w*|отоплен\w*|счетчик\w*|свет\s+и\s+вода|ежемесячн\w*|ежемесячно|арендн\w*\s+плат\w*)\b"),
    "price_for": re.compile(r"(?iu)\bза\s*$"),
    "bargaining": re.compile(r"(?iu)\b(?:торг\w*|уступ\w*|скидк\w*|дороговато|дорог\w*|крайн\w*\s+цен\w*)\b"),
    "seller_quote": re.compile(r"(?iu)\b(?:отдам|отдадите|продам|продадите|цена|стоимость|стоит|обойд[её]тся)\b"),
    "rejection": re.compile(r"(?iu)\b(?:не\s+подходит|не\s+устраивает|не\s+смогу|не\s+интересно|неинтересно|дорого|отказ|не\s+готов\w*)\b"),
    "acceptance": re.compile(r"(?iu)\b(?:договорились|соглас\w*|подходит|устраивает|беру|забираю|оформляем|да,?\s*конечно)\b"),
    "ancillary": re.compile(r"(?iu)\b(?:залог\w*|депозит\w*|аванс\w*|предоплат\w*|доставк\w*|комисс\w*|коммунал\w*|ипотек\w*|первоначальн\w*\s+взнос\w*|рассрочк\w*|кредит\w*)\b"),
    "price_per_unit": re.compile(r"(?iu)(?:\bза\s+(?:шт\.?|штук\w*|час\w*|сутк\w*|день|метр\w*|кв\.?\s*м|м²|кг|слайд)\b|\b(?:руб\.?|р\.?|₽)\s*(?:за|/)|/\s*(?:час|сут|мес|кг|слайд)\b)"),
    "hypothetical_or_quote": re.compile(r"(?iu)\b(?:то\s+есть|значит|хотите\s+.{0,12}\s+ставьте|цена\s+у\s+него|он\s+стоил|изначально\s+цена|в\s+объявлении|такой\s+.{0,25}\s+нов\w*|на\s+рынке|рекомендованн\w*\s+цен\w*)\b"),
    "explicit_unrelated": re.compile(r"(?iu)\b(?:пробег|километр\w*|одометр|год\s+выпуск\w*|этаж\w*|комнат\w*|площад\w*|размер\w*|ширин\w*|высот\w*|длин\w*|вес\w*|мощност\w*|ватт\w*|вольт\w*)\b"),
    "seller_listing": SELLER_ROLE_RE,
}

FEATURE_VERSION = "1.2.0"

ROLE_SPECIFIC_FEATURES = {
    "cue_buyer_offer", "cue_buyer_budget", "cue_buyer_counteroffer",
    "cue_buyer_budget_expression", "cue_seller_quote", "cue_hypothetical_or_quote",
    "cue_price_comparison", "cue_recurring_expense", "cue_ancillary",
    "cue_price_per_unit", "cue_acceptance", "cue_rejection",
    "has_currency_or_scale_surface", "local_currency", "local_ruble",
    "prefix_za", "prefix_do", "prefix_not_more", "prefix_budget",
    "hypothetical_or_quote", "ambiguous_t_scale", "model_identifier_near",
    "dimension_pair_near", "buyer_echoes_seller_amount",
    "buyer_short_question_counteroffer", "buyer_unit_price_context",
    "buyer_comparison_context", "buyer_budget_expression_context",
    "unit_word_near", "seller_response_to_recurring_expense",
    "previous_seller_asks_price", "candidate_buyer_answer_to_price_question",
    "previous_seller_asks_nonprice_attribute", "candidate_buyer_answer_to_attribute_question",
    "next_seller_acceptance", "next_seller_rejection", "next_seller_short_confirmation",
    "lex_positive_total", "lex_negative_total", "lex_money_total",
    "lex_attribute_total", "lex_ancillary_total",
}



@dataclass
class Message:
    index: int
    side: bool  # False = buyer, True = seller, matching the supplied extractor.
    text: str


@dataclass
class CandidateOccurrence:
    chat_id: str
    vertical: str
    value: float
    message_index: int
    side: bool
    start: int
    end: int
    text: str
    kind: str
    fuzzy: bool
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class CandidateGroup:
    chat_id: str
    vertical: str
    value: float
    occurrences: list[CandidateOccurrence]
    features: dict[str, float]
    display_text: str


@dataclass
class DialogueCandidates:
    chat_id: str
    vertical: str
    messages: list[Message]
    groups: list[CandidateGroup]
    global_features: dict[str, float]
    raw_candidate_count: int


def parse_messages(payload: Any) -> list[Message]:
    try:
        raw = json.loads(payload) if isinstance(payload, str) else payload
    except (TypeError, json.JSONDecodeError):
        return []
    messages = []
    for i, msg in enumerate(raw or []):
        if not isinstance(msg, dict):
            continue
        messages.append(Message(i, bool(msg.get("side", False)), str(msg.get("text", ""))))
    return messages


def _surface_priority(candidate: Candidate) -> tuple[float, int, int]:
    text = candidate.text.strip()
    has_money_marker = bool(CURRENCY_OR_SCALE_RE.search(text))
    is_bare_scale = bool(BARE_SCALE_RE.fullmatch(text))
    # Prefer a complete amount with a currency/scale, otherwise prefer a short
    # clean span instead of unrelated suffixes such as "18 край".
    annotated = 1 if has_money_marker and not is_bare_scale else 0
    return (annotated, len(text) if annotated else -len(text), 1 if candidate.kind == "mixed" else 0)


def target_numeric_value(target: Any, vertical: str) -> float | None:
    raw = str(target or "").strip()
    if not raw or raw.upper() == "NONE":
        return None
    candidates = extract_from_message(raw, "__gold__", vertical, 0, False)
    valid = [c for c in candidates if c.normalized_value is not None]
    if not valid:
        return None
    # The longest full-span interpretation usually carries the complete scale
    # (e.g. "5.5 млн руб." rather than the nested core "5.5").
    best = max(valid, key=lambda c: (c.end - c.start, _surface_priority(c)))
    return float(best.normalized_value)


class CandidateFeatureBuilder:
    """Turns retrieved spans into deduplicated amount groups + contextual features."""

    def __init__(self, lexicon_path: str):
        self.lexicon = ContextLexicon(lexicon_path)
        self.feature_names: list[str] = []

    @staticmethod
    def _near(pattern: re.Pattern[str], text: str, start: int, end: int, max_chars: int = 70) -> float:
        left = max(0, start - max_chars)
        right = min(len(text), end + max_chars)
        best = 0.0
        for m in pattern.finditer(text[left:right]):
            a, b = m.start() + left, m.end() + left
            if b < start:
                d = start - b
            elif a > end:
                d = a - end
            else:
                d = 0
            locality = 1.0 if d <= 4 else 0.8 if d <= 12 else 0.55 if d <= 28 else 0.25 if d <= 55 else 0.1
            best = max(best, locality)
        return best

    def _occurrence_features(
        self,
        candidate: Candidate,
        messages: list[Message],
        message: Message,
        vertical: str,
    ) -> dict[str, float]:
        text = message.text
        value = float(candidate.normalized_value or 0.0)
        feats: dict[str, float] = {
            "role_buyer": float(not candidate.side),
            "role_seller": float(candidate.side),
            "log10_value": math.log10(max(abs(value), 1.0)),
            "value_is_zero": float(value == 0),
            "value_is_integer": float(abs(value - round(value)) < 1e-8),
            "value_is_small_number": float(0 < abs(value) < 100),
            "value_is_year_range": float(1900 <= value <= 2035),
            "value_is_very_large": float(value >= 100_000_000),
            "kind_numeric": float(candidate.kind == "numeric"),
            "kind_word": float(candidate.kind == "word"),
            "kind_mixed": float(candidate.kind == "mixed"),
            "fuzzy_number": float(candidate.fuzzy),
            "has_currency_or_scale_surface": float(bool(CURRENCY_OR_SCALE_RE.search(candidate.text))),
            "bare_scale_surface": float(bool(BARE_SCALE_RE.fullmatch(candidate.text.strip()))),
            "date_like_surface": float(bool(DATE_RE.search(candidate.text))),
            "time_like_surface": float(bool(PURE_TIME_RE.fullmatch(candidate.text.strip()))),
            "message_length_log": math.log1p(len(text)),
            "message_index": float(message.index),
            "message_position_ratio": float(message.index / max(len(messages) - 1, 1)),
            "message_has_question": float("?" in text),
            "message_has_exclamation": float("!" in text),
            "message_is_short": float(len(text) <= 55),
        }
        feats.update(self.lexicon.extract(text, candidate.start, candidate.end, vertical))

        for name, pattern in CUE_PATTERNS.items():
            feats[f"cue_{name}"] = self._near(pattern, text, candidate.start, candidate.end)

        before = text[max(0, candidate.start - 45):candidate.start]
        after = text[candidate.end:min(len(text), candidate.end + 45)]
        local = text[max(0, candidate.start - 75):min(len(text), candidate.end + 75)]
        nearby_pair = text[max(0, candidate.start - 20):min(len(text), candidate.end + 20)]
        previous_messages = [m for m in messages if m.index < message.index]
        previous_seller_messages = [m for m in previous_messages if m.side][-4:]
        previous_seller = previous_seller_messages[-1] if previous_seller_messages else None
        previous_seller_text = previous_seller.text if previous_seller else ""
        seller_asked_price_recent = any(SELLER_QUESTION_RE.search(m.text) for m in previous_seller_messages)
        seller_asked_attribute_recent = any(SELLER_ATTRIBUTE_QUESTION_RE.search(m.text) for m in previous_seller_messages)
        recent_prior_buyer_messages = [m for m in previous_messages if not m.side][-4:]
        buyer_asked_recurring_expense = any(SELLER_RECURRING_QUERY_RE.search(m.text) for m in recent_prior_buyer_messages)
        seller_quoted_price_recent = any(
            re.search(r"\d", m.text) and re.search(r"(?iu)\b(?:цена|отдам|отдадите|стоит|минимум|край|руб)\b|₽", m.text)
            for m in previous_seller_messages
        )
        same_side_messages = [m.text for m in messages if m.side == candidate.side and m.index <= message.index]
        speaker_listing_mode = any(SELLER_ROLE_RE.search(t) for t in same_side_messages)
        model_id_match = MODEL_IDENTIFIER_RE.search(local)
        model_identifier = bool(model_id_match and candidate.text and any(ch.isdigit() for ch in model_id_match.group()))
        ambiguous_t_scale = bool(re.search(r"(?iu)\d{5,}\s*т\.?$", candidate.text.strip()))
        feats.update({
            "prefix_za": float(bool(re.search(r"(?iu)\bза\s*$", before))),
            "prefix_do": float(bool(re.search(r"(?iu)\bдо\s*$", before))),
            "prefix_ot": float(bool(re.search(r"(?iu)\bот\s*$", before))),
            "prefix_maximum": float(bool(re.search(r"(?iu)\b(?:максимум|макс\.?|край)\s*$", before))),
            "prefix_budget": float(bool(re.search(r"(?iu)\bбюджет\w*\s*(?:до)?\s*$", before))),
            "prefix_not_more": float(bool(re.search(r"(?iu)\bне\s+(?:более|больше)\s*$", before))),
            "prefix_discount_delta": float(bool(re.search(r"(?iu)\b(?:скиньте|скинуть|уступите|снизить|сбросить|торг\s+на)\s*$", before))),
            "suffix_per_month": float(bool(re.match(r"(?iu)^\s*(?:в\s+)?месяц\w*", after))),
            "suffix_per_day": float(bool(re.match(r"(?iu)^\s*(?:в\s+)?сутк\w*|^\s*(?:в\s+)?день\b", after))),
            "suffix_per_hour": float(bool(re.match(r"(?iu)^\s*(?:в\s+)?час\w*", after))),
            "local_ruble": float(bool(re.search(r"(?iu)₽|\bруб\w*\b|\bр\.?\b", local))),
            "local_currency": float(bool(CURRENCY_OR_SCALE_RE.search(local))),
            "local_negation": float(bool(re.search(r"(?iu)\bне\b|\bбез\b|\bникак\b", local))),
            "local_date_context": float(bool(DATE_RE.search(local)) or bool(re.search(r"(?iu)\b(?:сегодня|завтра|числа|январ\w*|феврал\w*|март\w*|апрел\w*|май|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)\b", local))),
            "dimension_pair_near": float(bool(DIMENSION_PAIR_RE.search(nearby_pair))),
            "model_identifier_near": float(model_identifier),
            "attached_alpha_prefix": float(candidate.start > 0 and text[candidate.start - 1].isalpha()),
            "ambiguous_t_scale": float(ambiguous_t_scale),
            "attached_alpha_suffix": float(candidate.end < len(text) and text[candidate.end].isalpha()),
            "alphanumeric_identifier_context": float(
                (candidate.start > 0 and text[candidate.start - 1].isalnum())
                or (candidate.end < len(text) and text[candidate.end].isalnum())
            ),
            "buyer_short_question_counteroffer": float(
                (not candidate.side) and len(text.strip()) <= 45 and "?" in text
                and bool(re.match(r"(?iu)^\s*(?:а|ну|может|тогда)\b", text.strip()))
                and seller_quoted_price_recent
            ),
            "buyer_unit_price_context": float(
                (not candidate.side) and self._near(CUE_PATTERNS["price_per_unit"], text, candidate.start, candidate.end) > 0
            ),
            "buyer_comparison_context": float(
                (not candidate.side) and self._near(CUE_PATTERNS["price_comparison"], text, candidate.start, candidate.end) > 0
            ),
            "buyer_budget_expression_context": float(
                (not candidate.side) and self._near(CUE_PATTERNS["buyer_budget_expression"], text, candidate.start, candidate.end) > 0
            ),
            "unit_word_near": float(self._near(UNIT_WORD_RE, text, candidate.start, candidate.end, max_chars=35) > 0),
            "previous_seller_asks_nonprice_attribute": float(seller_asked_attribute_recent),
            "candidate_buyer_answer_to_attribute_question": float(seller_asked_attribute_recent and not candidate.side),
            "seller_response_to_recurring_expense": float(candidate.side and buyer_asked_recurring_expense),
            "recurring_expense_context": float(
                self._near(CUE_PATTERNS["recurring_expense"], text, candidate.start, candidate.end) > 0
            ),
            "previous_seller_asks_price": float(seller_asked_price_recent),
            "previous_seller_quoted_price": float(seller_quoted_price_recent),
            "previous_seller_quote_then_buyer_question": float(bool(not candidate.side and seller_quoted_price_recent and "?" in text)),
            "speaker_listing_mode": float(speaker_listing_mode),
            "hypothetical_or_quote": self._near(CUE_PATTERNS["hypothetical_or_quote"], text, candidate.start, candidate.end),
            "candidate_question_form": float("?" in after[:20] or bool(re.match(r"(?iu)^\s*\?", after))),
            "candidate_ask_take": float(bool(re.search(r"(?iu)^.{0,15}\b(?:отдадите|возьм[её]те|забер[её]те|уступите)\b", after))),
            "candidate_buyer_answer_to_price_question": float(bool(previous_seller and SELLER_QUESTION_RE.search(previous_seller_text) and not candidate.side)),
            "buyer_repeats_seller_quote": float(bool(not candidate.side and previous_seller and re.search(r"\d", previous_seller_text) and re.search(r"(?iu)\b(?:цена|стоимость|стоит|руб|р\.)\b", previous_seller_text))),
        })

        # Lightweight dialogue reaction: only nearby turns are considered.
        next_buyer = next((m for m in messages if m.index > message.index and not m.side), None)
        next_seller = next((m for m in messages if m.index > message.index and m.side), None)
        feats["next_buyer_acceptance"] = float(bool(next_buyer and CUE_PATTERNS["acceptance"].search(next_buyer.text)))
        feats["next_buyer_rejection"] = float(bool(next_buyer and CUE_PATTERNS["rejection"].search(next_buyer.text)))
        feats["next_seller_acceptance"] = float(bool(next_seller and CUE_PATTERNS["acceptance"].search(next_seller.text)))
        feats["next_seller_rejection"] = float(bool(next_seller and CUE_PATTERNS["rejection"].search(next_seller.text)))
        feats["next_seller_short_confirmation"] = float(bool(next_seller and len(next_seller.text.strip()) <= 24 and SELLER_YES_RE.fullmatch(next_seller.text)))
        return feats

    @staticmethod
    def _aggregate_group(
        chat_id: str,
        vertical: str,
        value: float,
        occurrences: list[CandidateOccurrence],
        n_values: int,
        global_features: dict[str, float],
    ) -> CandidateGroup:
        all_names = set().union(*(o.features.keys() for o in occurrences)) if occurrences else set()
        feats: dict[str, float] = {}
        for name in all_names:
            vals = [float(o.features.get(name, 0.0)) for o in occurrences]
            feats[f"occ_max_{name}"] = max(vals, default=0.0)
            feats[f"occ_mean_{name}"] = float(np.mean(vals)) if vals else 0.0
        buyer = [o for o in occurrences if not o.side]
        seller = [o for o in occurrences if o.side]
        # Keep buyer and seller evidence separate: a seller's market comparison
        # must not overwrite a buyer's budget/offer signal for the same amount.
        for role, role_occurrences in (("buyer", buyer), ("seller", seller)):
            for name in ROLE_SPECIFIC_FEATURES:
                values = [float(o.features.get(name, 0.0)) for o in role_occurrences]
                feats[f"{role}_max_{name}"] = max(values, default=0.0)
                feats[f"{role}_mean_{name}"] = float(np.mean(values)) if values else 0.0
        feats.update({
            "n_occurrences": float(len(occurrences)),
            "n_buyer_occurrences": float(len(buyer)),
            "n_seller_occurrences": float(len(seller)),
            "buyer_occurrence_ratio": len(buyer) / max(len(occurrences), 1),
            "n_distinct_messages": float(len({o.message_index for o in occurrences})),
            "first_position_ratio": min((o.message_index for o in occurrences), default=0) / max(global_features["dialogue_message_count"] - 1, 1),
            "last_position_ratio": max((o.message_index for o in occurrences), default=0) / max(global_features["dialogue_message_count"] - 1, 1),
            "n_unique_values_dialogue": n_values,
            "value_rank_desc": 1.0,
            "is_last_buyer_value": 0.0,
            "is_last_buyer_offer_value": 0.0,
            "is_last_all_value": 0.0,
            "is_max_buyer_value": 0.0,
            "is_min_buyer_value": 0.0,
            "is_max_all_value": 0.0,
            "value_relative_to_max_buyer": 0.0,
            "value_relative_to_max_all": 0.0,
        })
        best_occ = max(occurrences, key=lambda o: (not o.side, o.features.get("cue_buyer_offer", 0), o.features.get("cue_buyer_budget", 0), o.features.get("has_currency_or_scale_surface", 0), -o.message_index))
        display_text = best_occ.text
        return CandidateGroup(chat_id, vertical, value, occurrences, feats, display_text)

    def build(self, row: Any) -> DialogueCandidates:
        chat_id = str(row["chat_id"] if isinstance(row, dict) else row.chat_id)
        vertical = str(row["vertical"] if isinstance(row, dict) else row.vertical)
        payload = row["payload"] if isinstance(row, dict) else row.payload
        messages = parse_messages(payload)
        raw_candidates = extract_dialogue({"chat_id": chat_id, "vertical": vertical, "payload": payload})

        # Deduplicate nested spans into one occurrence per (message, start, value).
        by_occurrence: dict[tuple[int, int, float], list[Candidate]] = defaultdict(list)
        for candidate in raw_candidates:
            if candidate.normalized_value is None or not math.isfinite(float(candidate.normalized_value)):
                continue
            key = (candidate.message_index, candidate.start, round(float(candidate.normalized_value), 8))
            by_occurrence[key].append(candidate)

        occurrences: list[CandidateOccurrence] = []
        for (msg_idx, _start, value_key), items in by_occurrence.items():
            msg = next((m for m in messages if m.index == msg_idx), None)
            if msg is None:
                continue
            # Highest priority: amount with an explicit scale/currency; then a
            # clean minimal span. We keep all alternatives inside retriever logs.
            chosen = max(items, key=_surface_priority)
            feats = self._occurrence_features(chosen, messages, msg, vertical)
            occurrences.append(CandidateOccurrence(
                chat_id=chat_id,
                vertical=vertical,
                value=float(value_key),
                message_index=msg_idx,
                side=chosen.side,
                start=chosen.start,
                end=chosen.end,
                text=chosen.text,
                kind=chosen.kind,
                fuzzy=chosen.fuzzy,
                features=feats,
            ))

        # Mark buyer mentions that merely echo the immediately preceding seller
        # quote. An echo can be acceptance, but absent acceptance/offer language
        # it is weaker evidence than a buyer's own counteroffer.
        for occurrence in occurrences:
            if occurrence.side:
                continue
            prior_sellers = [x for x in messages if x.index < occurrence.message_index and x.side]
            prior_seller = prior_sellers[-1] if prior_sellers else None
            if prior_seller is None:
                continue
            prior_candidates = [c for c in raw_candidates if c.side and c.message_index == prior_seller.index and c.normalized_value is not None]
            repeats = any(math.isclose(float(c.normalized_value), occurrence.value, rel_tol=1e-8, abs_tol=1e-5) for c in prior_candidates)
            if repeats:
                has_intent = max(
                    occurrence.features.get("cue_buyer_offer", 0.0),
                    occurrence.features.get("cue_buyer_budget", 0.0),
                    occurrence.features.get("prefix_za", 0.0),
                    occurrence.features.get("candidate_ask_take", 0.0),
                ) > 0
                occurrence.features["buyer_echoes_seller_amount"] = float(not has_intent)
            else:
                occurrence.features["buyer_echoes_seller_amount"] = 0.0

        grouped: dict[float, list[CandidateOccurrence]] = defaultdict(list)
        for occurrence in occurrences:
            grouped[round(occurrence.value, 8)].append(occurrence)

        buyer_occurrences = [o for o in occurrences if not o.side]
        seller_occurrences = [o for o in occurrences if o.side]
        def max_occurrence_feature(name: str, items: list[CandidateOccurrence]) -> float:
            return max((float(o.features.get(name, 0.0)) for o in items), default=0.0)

        global_features = {
            "dialogue_message_count": float(len(messages)),
            "dialogue_candidate_occurrences": float(len(occurrences)),
            "dialogue_unique_values": float(len(grouped)),
            "dialogue_buyer_messages": float(sum(not m.side for m in messages)),
            "dialogue_seller_messages": float(sum(m.side for m in messages)),
            "dialogue_text_length_log": math.log1p(sum(len(m.text) for m in messages)),
            "dialogue_buyer_candidate_count": float(len(buyer_occurrences)),
            "dialogue_seller_candidate_count": float(len(seller_occurrences)),
            "dialogue_buyer_offer_signal": max_occurrence_feature("cue_buyer_offer", buyer_occurrences),
            "dialogue_buyer_budget_signal": max_occurrence_feature("cue_buyer_budget", buyer_occurrences),
            "dialogue_buyer_money_signal": max_occurrence_feature("local_currency", buyer_occurrences),
            "dialogue_buyer_price_construction": max(
                max_occurrence_feature("prefix_za", buyer_occurrences),
                max_occurrence_feature("prefix_do", buyer_occurrences),
                max_occurrence_feature("prefix_not_more", buyer_occurrences),
            ),
            "dialogue_buyer_attribute_signal": max_occurrence_feature("lex_negative_total", buyer_occurrences),
            "dialogue_buyer_ancillary_signal": max_occurrence_feature("lex_ancillary_total", buyer_occurrences),
            "dialogue_buyer_answer_price_question": max_occurrence_feature("candidate_buyer_answer_to_price_question", buyer_occurrences),
            "dialogue_buyer_short_confirmed_price": max_occurrence_feature("next_seller_short_confirmation", buyer_occurrences),
            "dialogue_seller_offer_signal": max_occurrence_feature("cue_seller_quote", seller_occurrences),
            "dialogue_has_buyer_amount": float(bool(buyer_occurrences)),
            "dialogue_has_seller_amount": float(bool(seller_occurrences)),
            "vertical_goods": float(vertical == "Goods"),
            "vertical_transport": float(vertical == "Transport"),
            "vertical_realty": float(vertical == "Realty"),
            "vertical_services": float(vertical == "Services"),
        }

        groups = [
            self._aggregate_group(chat_id, vertical, value, occs, len(grouped), global_features)
            for value, occs in grouped.items()
        ]
        buyer_values = [g.value for g in groups if g.features["n_buyer_occurrences"] > 0]
        all_values = [g.value for g in groups]
        max_buyer = max(buyer_values) if buyer_values else None
        max_all = max(all_values) if all_values else None
        buyer_occurrences_sorted = sorted((o for o in occurrences if not o.side), key=lambda o: (o.message_index, o.start))
        last_buyer_occurrence = buyer_occurrences_sorted[-1] if buyer_occurrences_sorted else None
        last_all_occurrence = max(occurrences, key=lambda o: (o.message_index, o.start), default=None)
        last_buyer_offer_occurrence = max(
            (o for o in buyer_occurrences_sorted if max(o.features.get("cue_buyer_offer", 0.0), o.features.get("cue_buyer_budget", 0.0), o.features.get("prefix_za", 0.0), o.features.get("candidate_ask_take", 0.0)) > 0),
            key=lambda o: (o.message_index, o.start), default=None,
        )
        for group in groups:
            f = group.features
            f.update(global_features)
            f["is_max_buyer_value"] = float(max_buyer is not None and math.isclose(group.value, max_buyer, rel_tol=1e-8, abs_tol=1e-6))
            f["is_min_buyer_value"] = float(bool(buyer_values) and math.isclose(group.value, min(buyer_values), rel_tol=1e-8, abs_tol=1e-6))
            f["is_max_all_value"] = float(max_all is not None and math.isclose(group.value, max_all, rel_tol=1e-8, abs_tol=1e-6))
            f["is_last_buyer_value"] = float(last_buyer_occurrence is not None and any(o is last_buyer_occurrence for o in group.occurrences))
            f["is_last_buyer_offer_value"] = float(last_buyer_offer_occurrence is not None and any(o is last_buyer_offer_occurrence for o in group.occurrences))
            f["is_last_all_value"] = float(last_all_occurrence is not None and any(o is last_all_occurrence for o in group.occurrences))
            f["value_relative_to_max_buyer"] = group.value / max(max_buyer or 1.0, 1.0)
            f["value_relative_to_max_all"] = group.value / max(max_all or 1.0, 1.0)
            f["log_value_vs_dialogue_max"] = math.log1p(group.value) - math.log1p(max_all or 0.0)

        # Stable feature schema across dialogues, including empty candidate sets.
        if groups:
            self.feature_names = sorted(set().union(*(g.features.keys() for g in groups)))
        else:
            self.feature_names = sorted(global_features.keys())
        return DialogueCandidates(chat_id, vertical, messages, groups, global_features, len(raw_candidates))

    def none_features(self, dialogue: DialogueCandidates) -> dict[str, float]:
        features = dict(dialogue.global_features)
        features.update({
            "is_none_candidate": 1.0,
            "n_occurrences": 0.0,
            "n_buyer_occurrences": 0.0,
            "n_seller_occurrences": 0.0,
            "buyer_occurrence_ratio": 0.0,
            "n_distinct_messages": 0.0,
            "first_position_ratio": 0.0,
            "last_position_ratio": 0.0,
            "n_unique_values_dialogue": float(len(dialogue.groups)),
            "value_rank_desc": 0.0,
            "is_max_buyer_value": 0.0,
            "is_min_buyer_value": 0.0,
            "is_max_all_value": 0.0,
            "is_last_buyer_value": 0.0,
            "is_last_buyer_offer_value": 0.0,
            "is_last_all_value": 0.0,
            "value_relative_to_max_buyer": 0.0,
            "value_relative_to_max_all": 0.0,
            "log_value_vs_dialogue_max": 0.0,
        })
        return features

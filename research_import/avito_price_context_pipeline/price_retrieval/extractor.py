from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from .lexicon import CURRENCY_WORDS, NUMERIC_SUFFIXES, NumberPart, lookup_word

# Numeric grouping accepts 500.000, 500,000 and 500 000; decimals such as 1,5
# are accepted too. The separator interpretation is deferred to normalization.
NUM_RE = re.compile(
    r"(?<!\d)(?P<num>(?:\d{1,3}(?:[ \u00a0\u202f.,:’']\d{3})+|\d+)(?:[.,'’]\d+)?)(?!\d)",
    flags=re.UNICODE,
)
WORD_RE = re.compile(r"[А-Яа-яЁёЀ-ӿ]+", flags=re.UNICODE)
CURRENCY_RE = re.compile(r"(?iu)(?:руб(?:лей|ля|лям|лями|ль)?\.?|р\.?|₽|доллар(?:а|ов)?|евро|usd|eur|тг|тенге)")


@dataclass
class Candidate:
    chat_id: str
    vertical: str
    message_index: int
    side: bool
    start: int
    end: int
    text: str
    kind: str                 # numeric | word | mixed
    normalized_value: float | None = None
    components: list[float] | None = None
    fuzzy: bool = False

    def to_dict(self):
        return asdict(self)


def normalize_surface(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("ё", "е")
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text


def parse_numeric_surface(raw: str) -> float | None:
    """Parse a digit surface without attaching currency/scale semantics."""
    s = normalize_surface(raw).strip().replace(" ", "")
    if not s:
        return None
    if "'" in s or "’" in s:
        sep = "'" if "'" in s else "’"
        pieces = s.split(sep)
        if len(pieces) == 2 and len(pieces[1]) in (1, 2):
            s = pieces[0] + "." + pieces[1]
        else:
            s = "".join(pieces)
    # Mixed locale formats: 1.234,56 / 1,234.56.
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s or "," in s or ":" in s:
        sep = "." if "." in s else ("," if "," in s else ":")
        pieces = s.split(sep)
        if len(pieces) > 2:
            s = "".join(pieces)
        elif len(pieces[-1]) == 3 and len(pieces[0]) >= 1:
            s = "".join(pieces)
        else:
            s = pieces[0] + "." + pieces[1]
    s = s.replace("'", "").replace("’", "")
    try:
        return float(s)
    except ValueError:
        return None


def _extend_suffix(text: str, end: int) -> int:
    """Extend a digit candidate over compact scale/currency markers."""
    pos = end
    # At most one scale and two currency fragments, e.g. '500 тыс. руб.'.
    for _ in range(3):
        m = re.match(
            r"(?iu)(?:\s*[,\.]?\s*)(?:₽|\$|€|(?:тыс(?:яч(?:а|и|у|ей|ам|ами|е)?)?\.?|тыщ\w*|тиш|млн\.?|мил\.?|млрд\.?|мл\.?|м\.?л\.?|м\.?|кк|к|k|тр\.?|т(?:\.\s*р\.?)?|ть|л\.?|кг\.?|г\.?|шт\.?|куб\.?|руб(?:лей|ля|лям|лями|ль)?\.?|р\.?|дирхам(?:а|ов)?|доллар(?:а|ов)?|евро|usd|eur|тг|тенге|ҳазор)(?![A-Za-zА-Яа-яЁёЀ-ӿ]))",
            text[pos:],
        )
        if not m:
            break
        pos += m.end()
    return pos


def _suffix_endpoints(text: str, end: int) -> list[int]:
    """Return every progressive end: '50 р шт' yields both '50 р' and '50 р шт'."""
    positions = []
    pos = end
    for _ in range(3):
        m = re.match(
            r"(?iu)(?:\s*[,\.]?\s*)(?:₽|\$|€|@|(?:тыс(?:яч(?:а|и|у|ей|ам|ами|е)?)?\.?|тыщ\w*|тиш|млн\.?|мил\.?|млрд\.?|мл\.?|м\.?л\.?|м\.?|кк|к|k|тр\.?|т(?:\.\s*р\.?)?|ть|л\.?|кг\.?|г\.?|шт\.?|куб\.?|руб(?:лей|ля|лям|лями|ль)?\.?|р\.?|дирхам(?:а|ов)?|доллар(?:а|ов)?|евро|usd|eur|тг|тенге|ҳазор)(?![A-Za-zА-Яа-яЁёЀ-ӿ]))",
            text[pos:],
        )
        if not m:
            break
        pos += m.end()
        positions.append(pos)
    return positions


def _unknown_short_suffix_endpoints(text: str, end: int) -> list[int]:
    """Return boundaries for known informal suffixes and attached abbreviations.

    Unlike a generic word-window, this deliberately refuses ordinary words after
    a number. This prevents spans like "3 кота. Сказать" from being treated as
    a price expression while retaining corpus forms such as "20 тисич", "400рт",
    and chained abbreviations like "м л.н.".
    """
    m = re.match(r"(?iu)(?:\s*\.?\s*-?\s*)([а-яёa-zЀ-ӿ]{1,7}\.?)(?![а-яёa-zЀ-ӿ])", text[end:])
    if not m:
        return []
    raw_token = m.group(1)
    token = raw_token.rstrip(".").lower()
    prefix = text[end:end + m.start(1)]
    glued = not prefix or not prefix.isspace()
    is_upper_abbreviation = raw_token.rstrip(".").isupper() and len(token) >= 2
    previous_dot = (end > 0 and text[end - 1] == ".") or (m.start(1) > 0 and "." in text[end:end + m.start(1)])
    if token == "о" and not glued and not raw_token.rstrip(".").isupper():
        return []
    if token == "н" and not previous_dot:
        return []
    allowed = {
        "л", "т", "м", "к", "о", "н", "сот", "тисич", "тысч", "рубле",
        "креди", "лур", "рт", "тоо", "ооо", "шт", "кв", "мес", "сут",
        "час", "р", "тр", "тыс", "тыщ", "млн", "мил", "млрд", "кк", "k",
        "тысич", "тысч", "тисяч", "тыч", "ты", "тсч", "тч", "тыр",
        "рубле", "креди", "лур", "рт", "нал", "рэ", "мр",
    }
    if not (glued or token in allowed or is_upper_abbreviation or (previous_dot and len(token) == 1)):
        return []
    endpoint = end + m.end(1)
    endpoints = [endpoint]
    # A dotted abbreviation gets both a dotless and dotted surface if needed.
    if raw_token.endswith(".") and endpoint > end + 1:
        endpoints.append(endpoint - 1)
    return sorted(set(endpoints))


def _parse_word_components(parts: list[NumberPart]) -> float | None:
    if not parts:
        return None
    # Reverse colloquial order: 'тысячи две' => 2 * 1000.
    if len(parts) >= 2 and parts[0].kind == "scale" and parts[0].value == 1_000 and parts[1].kind == "atom" and parts[1].value < 10:
        return parts[1].value * parts[0].value + _parse_word_components(parts[2:]) if len(parts) > 2 else parts[1].value * parts[0].value

    total = 0.0
    current = 0.0
    for part in parts:
        if part.kind == "scale":
            multiplier = part.value
            base = current if current else 1.0
            total += base * multiplier
            current = 0.0
        else:
            current += part.value
    result = total + current
    return result if result > 0 else (0.0 if any(p.value == 0 for p in parts) else None)


def _segment_concatenated_word(word: str) -> list[NumberPart] | None:
    """Segment a glued token ('двестиписят') using the lexicon trie.

    This is exact segmentation. Fuzzy correction is applied to an unsegmented
    token separately by lookup_word(), keeping false positives conservative.
    """
    from .lexicon import TRIE

    @__import__("functools").lru_cache(maxsize=None)
    def walk(i: int):
        if i == len(word):
            return ()
        options = TRIE.exact_prefixes(word, i)
        for end, part in sorted(options, key=lambda x: x[0], reverse=True):
            tail = walk(end)
            if tail is not None:
                return (part,) + tail
        return None

    return list(walk(0)) if walk(0) is not None else None


def _word_token_parts(word: str) -> tuple[list[NumberPart], bool] | None:
    # Block ordinary words before fuzzy lookup: otherwise a common word such as
    # "всеми" may be one edit away from "семи" and become a false number.
    if word in {"время", "есть", "срок", "ночь", "день", "всем", "всех", "всеми", "честь", "место", "дело", "делать", "семья", "семьи", "родной", "родного", "родная", "родные", "родным", "родных", "данный", "долго", "продать", "других", "сроке"}:
        return None
    exact = lookup_word(word)
    if exact:
        return list(exact), word not in __import__("price_retrieval.lexicon", fromlist=["FORMS"]).FORMS
    segmented = _segment_concatenated_word(word)
    if segmented:
        return segmented, False
    return None


def _mask_non_numeric_literals(text: str) -> str:
    """Mask anonymization placeholders and escaped unicode sequences, preserving offsets."""
    chars = list(text)
    for match in re.finditer(r"<[^>]*>|\\u[0-9a-fA-F]{4}", text):
        for i in range(match.start(), match.end()):
            chars[i] = " "
    return "".join(chars)


def _word_candidates(text: str, chat_id: str, vertical: str, message_index: int, side: bool,
                     scan_text: str | None = None) -> list[Candidate]:
    normalized = normalize_surface(scan_text if scan_text is not None else _mask_non_numeric_literals(text))
    tokens = list(WORD_RE.finditer(normalized))
    out: list[Candidate] = []
    n = len(tokens)
    for i in range(n):
        seq_parts: list[NumberPart] = []
        fuzzy = False
        last_j = i
        for j in range(i, min(n, i + 8)):
            token = tokens[j]
            # Only allow whitespace/punctuation between consecutive number words.
            if j > i:
                gap = normalized[tokens[j - 1].end():token.start()]
                if len(gap) > 5 or re.search(r"[A-Za-zА-Яа-яЁё]{2,}", gap):
                    break
            item = _word_token_parts(token.group())
            if item is None:
                # A currency word may be appended, but does not create a candidate alone.
                if seq_parts and token.group() in CURRENCY_WORDS:
                    end = token.end()
                    start = tokens[i].start()
                    val = _parse_word_components(seq_parts)
                    if val is not None:
                        out.append(Candidate(chat_id, vertical, message_index, side, start, end,
                                             text[start:end], "word", val, [p.value for p in seq_parts], fuzzy))
                break
            parts, token_fuzzy = item
            seq_parts.extend(parts)
            fuzzy = fuzzy or token_fuzzy
            last_j = j
            # emit every valid prefix (not just the longest): exact target spans often stop here.
            val = _parse_word_components(seq_parts)
            if val is not None:
                start, end = tokens[i].start(), token.end()
                out.append(Candidate(chat_id, vertical, message_index, side, start, end,
                                     text[start:end], "word", val, [p.value for p in seq_parts], fuzzy))
                # include a following currency marker in an additional candidate
                if j + 1 < n and tokens[j + 1].group() in CURRENCY_WORDS:
                    end2 = tokens[j + 1].end()
                    out.append(Candidate(chat_id, vertical, message_index, side, start, end2,
                                         text[start:end2], "word", val, [p.value for p in seq_parts], fuzzy))
                if j + 1 < n and tokens[j + 1].group() in {"цены", "чик"}:
                    end2 = tokens[j + 1].end()
                    out.append(Candidate(chat_id, vertical, message_index, side, start, end2,
                                         text[start:end2], "word", val, [p.value for p in seq_parts], fuzzy))
    return out


def _trim_sentence_punctuation(text: str, start: int, end: int) -> int:
    """Return a clean alternative span without final punctuation (raw is kept too)."""
    while end > start and text[end - 1] in ",;:!?)]}.":
        end -= 1
    return end


def _extend_rate_or_budget(text: str, end: int) -> int:
    """Keep common amount qualifiers that belong to the same numeric expression."""
    m = re.match(
        r"(?iu)(?:\s*(?:/\s*мес(?:яц(?:а|ев)?)?\.?|в\s+месяц(?:а|ев)?|за\s+месяц(?:а|ев)?|в\s+недел[юи]|в\s+день|/мес\.?))",
        text[end:],
    )
    if m:
        return end + m.end()
    m = re.match(r"(?iu)(?:\s*\+\s*(?:ку|коммуналк[ауи]?))", text[end:])
    if m:
        return end + m.end()
    return end


def _extend_semantic_qualifier(text: str, end: int) -> int:
    """Append common units and price qualifiers while keeping the original surface."""
    patterns = [
        r"\s*(?:в\s+месяц(?:а|ев)?|/\s*мес(?:яц(?:а|ев)?)?\.?|ежемесячн\w*|в\s+час|/час|в\s+сутки|за\s+сутки)",
        r"\s*(?:в\s+сутки|за\s+сутки|в\s+день|за\s+день)",
        r"\s*(?:за\s+человек\w*|на\s+человек\w*)",
        r"\s*(?:за\s+куб(?:ометр)?|за\s+квадрат(?:ный\s+метр)?|за\s+кв\.?\s*м\.?|за\s+\d+\s+кв\.?\s*м\.?)",
        r"\s*[,.]?\s*(?:с\s+ндс|без\s+ндс|с\s+ку)",
        r"\s*(?:максимум|макс\.?|потолок|край|максимальн\w*)",
        r"\s*\+\s*(?:ку|коммуналк\w*|счетчик\w*)",
        r"\s*(?:счетчик\w*)",
        r"\s*(?:камень|камня|шт\.?|штук\w*)",
        r"\s*\+\-?|\s*/\s*м[²2]",
        r"\s+(?:в\s+)?рубл\w*\s+в\s+рубл\w*",
        r"\s+(?:цены)",
    ]
    pos = end
    for _ in range(2):
        matched = False
        for pattern in patterns:
            m = re.match(r"(?iu)" + pattern, text[pos:])
            if m:
                pos += m.end()
                matched = True
                break
        if not matched:
            break
    return pos


def _merge_adjacent_candidates(text: str, candidates: list[Candidate], chat_id: str, vertical: str,
                               message_index: int, side: bool) -> list[Candidate]:
    """Create wider spans for mixed forms such as '2м 400' or '3 миллиона 200'."""
    out = []
    ordered = sorted(candidates, key=lambda c: (c.start, c.end))
    for i, first in enumerate(ordered):
        end = first.end
        for second in ordered[i + 1:i + 8]:
            if second.start < end:
                continue
            gap = text[end:second.start]
            plain_gap = bool(re.fullmatch(r"[\s,+/:\-–—.]*", gap) or re.fullmatch(r"(?iu)\s+(?:за|до|от)\s+", gap))
            scale_gap = False
            gap_words = re.findall(r"[а-яёa-z]+", normalize_surface(gap))
            if gap_words:
                parts = [lookup_word(token) for token in gap_words]
                scale_gap = all(p and all(part.kind == "scale" for part in p) for p in parts)
            if len(gap) > 16 or not (plain_gap or scale_gap):
                break
            if second.end - first.start > 45:
                break
            # Only glue if at least one piece is a digit/mixed expression, or one is a scale word.
            if first.kind not in {"numeric", "mixed"} and second.kind not in {"numeric", "mixed"}:
                continue
            merged_end = second.end
            fragment = text[first.start:merged_end]
            # Keep raw span even when the exact numeric composition is ambiguous; semantic stage parses it.
            out.append(Candidate(chat_id, vertical, message_index, side, first.start, merged_end,
                                 fragment, "mixed", None, None, first.fuzzy or second.fuzzy))
    return out


def extract_from_message(text: str, chat_id: str, vertical: str, message_index: int, side: bool) -> list[Candidate]:
    out: list[Candidate] = []
    # Digit candidates + scale/currency extensions. Regex scans a masked view so
    # digits inside <ADDRESS_HOUSE-#0> or literal \uXXXX escape sequences are ignored.
    scan_text = _mask_non_numeric_literals(text)
    for match in NUM_RE.finditer(scan_text):
        start, core_end = match.span("num")
        suffix_ends = _suffix_endpoints(text, core_end)
        # Also capture short chained abbreviations such as "м л.н." and then a
        # recognizable currency marker. Every boundary is kept as a candidate.
        base_ends = set(suffix_ends) | {core_end}
        # Walk a very small suffix chain (abbreviation fragments -> currency),
        # adding every intermediate boundary and stopping at ordinary words.
        queue = list(base_ends)
        seen_ends = set(base_ends)
        while queue:
            known_end = queue.pop()
            discovered = _unknown_short_suffix_endpoints(text, known_end)
            discovered.extend(_suffix_endpoints(text, known_end))
            for discovered_end in discovered:
                if discovered_end > known_end and discovered_end not in seen_ends:
                    seen_ends.add(discovered_end)
                    base_ends.add(discovered_end)
                    queue.append(discovered_end)
        full_ends = set(base_ends)
        for suffix_end in list(base_ends):
            rate_end = _extend_rate_or_budget(text, suffix_end)
            if rate_end > suffix_end:
                full_ends.add(rate_end)
            semantic_end = _extend_semantic_qualifier(text, rate_end)
            if semantic_end > rate_end:
                full_ends.add(semantic_end)
            elif semantic_end > suffix_end:
                full_ends.add(semantic_end)
        # Preserve a trailing dot in abbreviations/targets such as "5 т." and "1150т.р.".
        for raw_end in list(full_ends):
            if raw_end < len(text) and text[raw_end] == "." and (raw_end + 1 == len(text) or not text[raw_end + 1].isdigit()):
                full_ends.add(raw_end + 1)
        core = match.group("num")
        value = parse_numeric_surface(core)
        out.append(Candidate(chat_id, vertical, message_index, side, start, core_end,
                             text[start:core_end], "numeric", value, [value] if value is not None else None))
        if core_end < len(text) and text[core_end] == "." and (core_end + 1 == len(text) or not text[core_end + 1].isdigit()):
            out.append(Candidate(chat_id, vertical, message_index, side, start, core_end + 1,
                                 text[start:core_end + 1], "numeric", value, [value] if value is not None else None))
        # Every intermediate suffix boundary is a separate retrieval candidate.
        for raw_end in sorted(full_ends):
            if raw_end <= core_end:
                continue
            suffix = normalize_surface(text[core_end:raw_end]).strip()
            scale = None
            for token, mult in NUMERIC_SUFFIXES.items():
                if not re.search(rf"(?iu)(?<!\w){re.escape(token)}(?!\w)", suffix):
                    continue
                # A bare trailing "т" is a common shorthand for thousand, but
                # after an already large integer (e.g. "100000т") it is often
                # a typo/annotation rather than another x1000. Keep the token
                # span while avoiding a 100x--1000x scale explosion. Explicit
                # forms such as "т.р." remain unambiguous and are not changed.
                if token == "т" and value is not None and abs(value) >= 10_000:
                    continue
                scale = max(scale or 1, mult)
            ext_value = value * scale if value is not None and scale else value
            out.append(Candidate(chat_id, vertical, message_index, side, start, raw_end,
                                 text[start:raw_end], "mixed", ext_value, [value, scale] if value is not None and scale else [value] if value is not None else None))
            clean_end = _trim_sentence_punctuation(text, start, raw_end)
            if clean_end != raw_end:
                out.append(Candidate(chat_id, vertical, message_index, side, start, clean_end,
                                     text[start:clean_end], "mixed", ext_value, [value, scale] if value is not None and scale else [value] if value is not None else None))
    # Word-number expressions, including colloquialisms and misspellings.
    out.extend(_word_candidates(text, chat_id, vertical, message_index, side, scan_text=scan_text))
    out.extend(_merge_adjacent_candidates(text, out, chat_id, vertical, message_index, side))
    # Also preserve reversed currency/unit forms such as 'рубля 50'.
    for c in list(out):
        prefix = text[:c.start]
        m = re.search(r"(?iu)(руб(?:ля|лей|ль)?|р\.?|доллар(?:а|ов)?|евро)\s+$", prefix)
        if m:
            pstart = m.start()
            out.append(Candidate(chat_id, vertical, message_index, side, pstart, c.end,
                                 text[pstart:c.end], "mixed", c.normalized_value, c.components, c.fuzzy))
    # Deduplicate exact spans while preserving the most informative candidate.
    best: dict[tuple[int, int, str], Candidate] = {}
    priority = {"numeric": 0, "word": 1, "mixed": 2}
    for c in out:
        key = (c.start, c.end, normalize_surface(c.text))
        if key not in best or priority[c.kind] > priority[best[key].kind]:
            best[key] = c
    return sorted(best.values(), key=lambda c: (c.start, c.end))


def extract_dialogue(row: Any) -> list[Candidate]:
    payload = row["payload"] if isinstance(row, dict) else row.payload
    chat_id = str(row["chat_id"] if isinstance(row, dict) else row.chat_id)
    vertical = str(row["vertical"] if isinstance(row, dict) else row.vertical)
    try:
        messages = json.loads(payload) if isinstance(payload, str) else payload
    except (TypeError, json.JSONDecodeError):
        return []
    out = []
    for idx, message in enumerate(messages or []):
        text = str(message.get("text", ""))
        side = bool(message.get("side", False))
        out.extend(extract_from_message(text, chat_id, vertical, idx, side))
    return out


def extract_dataframe(df) -> list[dict]:
    rows = []
    for row in df.itertuples(index=False):
        for candidate in extract_dialogue(row):
            rows.append(candidate.to_dict())
    return rows

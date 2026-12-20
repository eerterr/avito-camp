"""Compact compositional lexicon for Russian number words.

We store word forms and number components, not every number from 0..N.
Concatenated forms are segmented by a trie; frequent phonetic spellings are
explicit aliases, while one-edit misspellings are handled by fuzzy trie lookup.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional


@dataclass(frozen=True)
class NumberPart:
    value: float
    kind: str = "atom"  # atom | scale


# A finite vocabulary of productive number components + common inflections.
# This is intentionally not an exhaustive map of all possible numbers.
FORMS: dict[str, NumberPart] = {}


def _add(forms, value: float, kind: str = "atom") -> None:
    for form in forms.split():
        FORMS[form.replace("ё", "е")] = NumberPart(value, kind)


# 0-19
_add("ноль нуль нуля нулю нулем нуле нулей", 0)
_add("один одна одно одну одного одной одному одним одних одни", 1)
_add("два две двое двух двум двумя", 2)
_add("три трех трёх трем трём тремя", 3)
_add("четыре четырех четырёх четырем четырём четырьмя", 4)
_add("пять пяти пятерка пятерку пятерки пятеркой пятерку", 5)
_add("шесть шести шестерка шестерку шестерки", 6)
_add("семь семи семерка семерку семерки", 7)
_add("восемь восьми восьмерка восьмерку", 8)
_add("девять девяти девятка девятку девятки", 9)
_add("десять десятка десятку десятки десяток десятков", 10)
_add("одиннадцать одиннадцати", 11)
_add("двенадцать двенадцати", 12)
_add("тринадцать тринадцати", 13)
_add("четырнадцать четырнадцати", 14)
_add("пятнадцать пятнадцати", 15)
_add("шестнадцать шестнадцати", 16)
_add("семнадцать семнадцати", 17)
_add("восемнадцать восемнадцати", 18)
_add("девятнадцать девятнадцати", 19)

# Tens
for forms, value in [
    ("двадцать двадцати", 20), ("тридцать тридцати", 30),
    ("сорок сорока", 40), ("пятьдесят пятидесяти", 50),
    ("шестьдесят шестидесяти", 60), ("семьдесят семидесяти", 70),
    ("восемьдесят восьмидесяти", 80), ("девяносто девяноста", 90),
]:
    _add(forms, value)

# Hundreds
for forms, value in [
    ("сто ста", 100), ("двести двухсот двухста", 200),
    ("триста трехсот трёхсот", 300), ("четыреста четырехсот четырёхсот", 400),
    ("пятьсот пятисот пятиста", 500), ("шестьсот шестисот", 600),
    ("семьсот семисот", 700), ("восемьсот восьмисот", 800),
    ("девятьсот девятисот", 900),
]:
    _add(forms, value)

# Scale words. The parser multiplies the preceding group by these values.
_add("тысяча тысячи тысячу тысяч тысячей тысяче тыс тыщ тыща тыщи тыщу тыщщ т тысяч тисяч тыч тисич тысч тсч тч тыр", 1_000, "scale")
_add("сот", 100, "scale")
_add("миллион миллиона миллионов миллиону миллионa млн мл мил миль мильон мильона милион милиона лимон лимона лям ляма лямов лямчик лямчикa лямон лямона лямонов лямончик", 1_000_000, "scale")
_add("миллиард миллиарда миллиардов млрд", 1_000_000_000, "scale")

# Colloquial monetary shorthand / round-number nouns.
_add("сотка сотку сотки соток сотня сотню сотни сотен", 100)
_add("полтинник полтинника полтиннику полтинником полтинники полтос полтоса полтосу полтосом", 50)
_add("косарь косаря косарей косарем штукарь штукаря штукарей", 1_000)
_add("штука штуку штуки штук", 1_000)
_add("полтора полторы", 1.5)
_add("полмиллиона полумиллиона", 500_000)
_add("полсотни", 50)
_add("пару пара", 2)
_add("пол", 0.5)
_add("единичка единичку единички", 1)

# Common phonetic / keyboard misspellings that are not reliably one edit away.
_add("пяцот пицот пиццот", 500)
_add("пятихатка пятихатку пятихатку пятихатки пятихаток пятихат", 500)
_add("писят пиисят", 50)
_add("тиш", 1_000, "scale")
_add("тыщ тыщщ", 1_000, "scale")
_add("милион мильон лимон", 1_000_000, "scale")

# Currency words are recognized as optional suffixes, not number values.
CURRENCY_WORDS = {
    "руб", "руб.", "рубль", "рубля", "рублей", "рублям", "рублями",
    "р", "р.", "рублей.", "рубля.", "₽", "доллар", "доллара", "долларов",
    "usd", "eur", "евро", "тг", "тенге", "рэ", "нал",
}

# Words that commonly indicate a compact scale after a numeric token.
NUMERIC_SUFFIXES = {
    "тыс": 1_000, "тысяча": 1_000, "тысячи": 1_000, "тысяч": 1_000,
    "тыщу": 1_000, "тыща": 1_000, "тыщ": 1_000, "тиш": 1_000, "ть": 1, "т": 1_000,
    "тр": 1_000, "тр.": 1_000, "т.р": 1_000, "т.р.": 1_000,
    "млн": 1_000_000, "мил": 1_000_000, "мл": 1_000_000, "ҳазор": 1_000, "млрд": 1_000_000_000, "ҳазор": 1_000,
    "к": 1_000, "k": 1_000, "кк": 1_000_000, "м": 1_000_000, "сот": 100,
    # Seen informal/misspelled suffixes from the training corpus.
    "тисич": 1_000, "тысч": 1_000, "тисяч": 1_000, "тыч": 1_000,
    "ты": 1_000, "тсч": 1_000, "тч": 1_000, "тыр": 1_000,
    "мр": 1_000_000, "нал": 1, "рэ": 1,
}


class TrieNode(dict):
    terminal: Optional[NumberPart] = None


class NumberTrie:
    def __init__(self, forms: dict[str, NumberPart]):
        self.root = TrieNode()
        for word, part in forms.items():
            node = self.root
            for char in word:
                node = node.setdefault(char, TrieNode())
            node.terminal = part
        self.words = forms

    def exact_prefixes(self, text: str, start: int):
        node = self.root
        out = []
        for end in range(start, len(text)):
            char = text[end]
            if char not in node:
                break
            node = node[char]
            if getattr(node, "terminal", None) is not None:
                out.append((end + 1, node.terminal))
        return out

    def fuzzy_word(self, word: str, max_edits: int = 1):
        """Find close lexicon entries by traversing the trie with Levenshtein DP."""
        # Very short Russian words collide with ordinary vocabulary too often.
        # Short colloquial forms are handled by explicit aliases instead.
        if len(word) < 6:
            return []
        initial = list(range(len(word) + 1))
        found = []

        def visit(node, prefix: str, previous_row: list[int]):
            for char, child in node.items():
                current = [previous_row[0] + 1]
                for j, target_char in enumerate(word, start=1):
                    current.append(min(
                        current[j - 1] + 1,
                        previous_row[j] + 1,
                        previous_row[j - 1] + (char != target_char),
                    ))
                if current[-1] <= max_edits and getattr(child, "terminal", None) is not None:
                    found.append((current[-1], prefix + char, child.terminal))
                if min(current) <= max_edits and len(prefix) < len(word) + max_edits:
                    visit(child, prefix + char, current)

        visit(self.root, "", initial)
        found.sort(key=lambda x: (x[0], abs(len(x[1]) - len(word)), x[1]))
        # Avoid ambiguous fuzzy corrections: keep only best-distance results.
        if not found:
            return []
        best = found[0][0]
        return [(w, p) for d, w, p in found if d == best]


TRIE = NumberTrie(FORMS)


@lru_cache(maxsize=50_000)
def lookup_word(word: str) -> tuple[NumberPart, ...]:
    word = word.lower().replace("ё", "е")
    exact = TRIE.words.get(word)
    if exact is not None:
        return (exact,)
    # One edit is intentionally conservative; known phonetic misspellings live in aliases.
    matches = TRIE.fuzzy_word(word, max_edits=1)
    if not matches:
        return ()
    unique = {(part.value, part.kind) for _, part in matches}
    if len(unique) != 1:
        return ()
    return (matches[0][1],)

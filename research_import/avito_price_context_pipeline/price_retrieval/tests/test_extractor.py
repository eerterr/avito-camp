import unittest

from price_retrieval.extractor import extract_from_message


class CandidateRetrievalTests(unittest.TestCase):
    def texts(self, text, side=False):
        return {c.text for c in extract_from_message(text, "test-chat", "Goods", 0, side)}

    def value(self, text, candidate_text, side=False):
        candidates = extract_from_message(text, "test-chat", "Goods", 0, side)
        return next(c.normalized_value for c in candidates if c.text == candidate_text)

    def test_digit_formats(self):
        for surface, value in [
            ("500.000", 500000), ("500,000", 500000), ("500 000", 500000),
            ("500:000", 500000), ("500", 500), ("1,5", 1.5), ("1'5", 1.5),
            ("1’850", 1850),
        ]:
            with self.subTest(surface=surface):
                self.assertIn(surface, self.texts(surface))
                self.assertEqual(self.value(surface, surface), value)

    def test_numeric_suffixes(self):
        for surface, candidate, value in [
            ("500т", "500т", 500000), ("500 тыс", "500 тыс", 500000),
            ("5 к", "5 к", 5000), ("33k", "33k", 33000),
            ("6т.р.", "6т.р.", 6000), ("7000₽/час", "7000₽/час", 7000),
        ]:
            with self.subTest(surface=surface):
                self.assertIn(candidate, self.texts(surface))
                self.assertEqual(self.value(surface, candidate), value)

    def test_large_integer_with_bare_t_suffix_is_not_multiplied_again(self):
        self.assertEqual(self.value("100000т", "100000т"), 100_000)
        self.assertEqual(self.value("100000т.", "100000т."), 100_000)
        # Short forms and explicit currency abbreviations retain their scale.
        self.assertEqual(self.value("500т", "500т"), 500_000)
        self.assertEqual(self.value("1150т.р.", "1150т.р."), 1_150_000)

    def test_word_numbers_and_typos(self):
        examples = {
            "пятьсот": ("пятьсот", 500),
            "пяцот": ("пяцот", 500),
            "двести пятьдесят": ("двести пятьдесят", 250),
            "двестиписят": ("двестиписят", 250),
            "пару т": ("пару т", 2000),
            "пол цены": ("пол цены", 0.5),
        }
        for surface, (candidate, value) in examples.items():
            with self.subTest(surface=surface):
                self.assertIn(candidate, self.texts(surface))
                self.assertEqual(self.value(surface, candidate), value)


    def test_abbreviations_preserve_original_punctuation_and_progressive_spans(self):
        for surface in ["5 т.", "40 т.", "1,5 т.", "300т.", "1150т.р."]:
            with self.subTest(surface=surface):
                self.assertIn(surface, self.texts(surface))
        self.assertIn("1000 в месяц", self.texts("1000 в месяц + бесплатная вода"))
        self.assertIn("50 р", self.texts("50 р шт"))

    def test_masking_placeholders_and_escaped_unicode(self):
        self.assertEqual(self.texts("За <ADDRESS_HOUSE-#1> если что договоримся?"), set())
        found = self.texts(r"Добрый день\uD83C\uDF38 200 заберу сегодня")
        self.assertIn("200", found)
        self.assertFalse(any(value in found for value in ["83", "38", "D83C", "DF38"]))

    def test_common_misspelled_scales_and_currency_suffixes(self):
        cases = [
            ("20 тисич", "20 тисич", 20_000),
            ("25 тысч", "25 тысч", 25_000),
            ("90 тисяч", "90 тисяч", 90_000),
            ("100 тч", "100 тч", 100_000),
            ("60 тыр", "60 тыр", 60_000),
            ("500 рэ", "500 рэ", 500),
            ("2 нал", "2 нал", 2),
            ("1 мр", "1 мр", 1_000_000),
        ]
        for surface, candidate, value in cases:
            with self.subTest(surface=surface):
                self.assertIn(candidate, self.texts(surface))
                self.assertEqual(self.value(surface, candidate), value)

    def test_informal_unknown_suffixes_keep_progressive_spans(self):
        self.assertIn("400рт", self.texts("400рт. Не более"))
        self.assertIn("2.300 лур", self.texts("2.300 лур юй"))
        self.assertIn("5 сот", self.texts("5 сот про дадите"))
        self.assertEqual(self.value("5 сот про дадите", "5 сот"), 500)

    def test_common_words_are_not_fuzzy_numbers(self):
        found = self.texts("дом кирпич с коммуникациями всеми, желаю всего доброго")
        self.assertNotIn("всеми", found)
        self.assertNotIn("дворе", self.texts("Во дворе только 2 кв."))
        self.assertNotIn("сутки", self.texts("2000 рублей в сутки"))
        self.assertNotIn("3 кота. Сказать", self.texts("3 кота. Сказать 1"))
        self.assertNotIn("ты", self.texts("ну ты мне скажи"))

    def test_fuzzy_word_number_typos(self):
        for surface, value in [("питьсот", 500), ("двисти", 200)]:
            with self.subTest(surface=surface):
                candidates = extract_from_message(surface, "test-chat", "Goods", 0, False)
                match = next(c for c in candidates if c.text == surface)
                self.assertEqual(match.normalized_value, value)
                self.assertTrue(match.fuzzy)

    def test_colloquial_word_numbers(self):
        for surface, value in [("полтос", 50), ("пятихатка", 500), ("штукарь", 1000)]:
            with self.subTest(surface=surface):
                candidates = extract_from_message(surface, "test-chat", "Goods", 0, False)
                self.assertTrue(any(c.normalized_value == value for c in candidates))

    def test_seller_messages_are_retrieved_too(self):
        candidate = extract_from_message("Могу за 14 тысяч отдать", "c", "Goods", 2, True)[0]
        self.assertTrue(candidate.side)
        self.assertEqual(candidate.message_index, 2)
        self.assertIn("14 тысяч", {c.text for c in extract_from_message("Могу за 14 тысяч отдать", "c", "Goods", 2, True)})


if __name__ == "__main__":
    unittest.main()

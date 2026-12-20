import json
import unittest
from pathlib import Path

from price_context_ranking.features import CandidateFeatureBuilder, target_numeric_value


ROOT = Path(__file__).resolve().parents[2]
LEXICONS = ROOT / "price_context_lexicons" / "lexicons" / "all_lexicons.json"


class CandidateFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = CandidateFeatureBuilder(str(LEXICONS))

    def test_buyer_offer_is_preserved_and_ranked_as_candidate(self):
        row = {
            "chat_id": "1",
            "vertical": "Goods",
            "payload": json.dumps([
                {"side": False, "text": "За 1500 отдадите?"},
                {"side": True, "text": "Здравствуйте, без торга."},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 1500)
        self.assertEqual(group.features["n_buyer_occurrences"], 1)
        self.assertGreater(group.features["occ_max_prefix_za"], 0)

    def test_scale_expression_aggregates_to_full_amount(self):
        row = {
            "chat_id": "2",
            "vertical": "Realty",
            "payload": json.dumps([
                {"side": False, "text": "Можем предложить 5.5 млн руб."},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        self.assertTrue(any(abs(g.value - 5_500_000) < 1e-6 for g in dialogue.groups))

    def test_same_amount_mentions_are_grouped_without_losing_occurrences(self):
        row = {
            "chat_id": "3",
            "vertical": "Goods",
            "payload": json.dumps([
                {"side": False, "text": "За 5000 заберу"},
                {"side": True, "text": "5000 не получится"},
                {"side": False, "text": "Тогда 5000"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 5000)
        self.assertEqual(len(group.occurrences), 3)
        self.assertEqual(group.features["n_buyer_occurrences"], 2)
        self.assertEqual(group.features["n_seller_occurrences"], 1)

    def test_bare_non_price_attributes_get_lexicon_features(self):
        row = {
            "chat_id": "4",
            "vertical": "Transport",
            "payload": json.dumps([
                {"side": False, "text": "Пробег 150 тыс км, год выпуска 2018"},
                {"side": True, "text": "Цена 900000"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        mileage = next(g for g in dialogue.groups if g.value == 150000)
        self.assertGreater(mileage.features["occ_max_lex_mileage_locality"], 0)

    def test_target_value_parser_respects_scale(self):
        self.assertEqual(target_numeric_value("5.5 млн. руб.", "Realty"), 5_500_000)
        self.assertEqual(target_numeric_value("2 000 000", "Realty"), 2_000_000)
        self.assertIsNone(target_numeric_value("NONE", "Goods"))

    def test_previous_seller_price_question_is_linked_to_buyer_answer(self):
        row = {
            "chat_id": "5",
            "vertical": "Services",
            "payload": json.dumps([
                {"side": True, "text": "Вам сколько край нужно? За реальную сумму готовы купить"},
                {"side": False, "text": "Ближе к 60"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 60)
        self.assertEqual(group.features["occ_max_candidate_buyer_answer_to_price_question"], 1.0)

    def test_dimension_pair_and_model_identifier_are_flagged(self):
        dimension_row = {
            "chat_id": "6",
            "vertical": "Services",
            "payload": json.dumps([{"side": False, "text": "Диван 160*200"}], ensure_ascii=False),
        }
        dimension_dialogue = self.builder.build(dimension_row)
        group_200 = next(g for g in dimension_dialogue.groups if g.value == 200)
        self.assertEqual(group_200.features["occ_max_dimension_pair_near"], 1.0)

        model_row = {
            "chat_id": "7",
            "vertical": "Transport",
            "payload": json.dumps([{"side": False, "text": "Обмен на мерседес w220?"}], ensure_ascii=False),
        }
        model_dialogue = self.builder.build(model_row)
        group_220 = next(g for g in model_dialogue.groups if g.value == 220)
        self.assertEqual(group_220.features["occ_max_model_identifier_near"], 1.0)

    def test_budget_phrases_and_buyer_seller_evidence_are_separated(self):
        row = {
            "chat_id": "9",
            "vertical": "Services",
            "payload": json.dumps([
                {"side": False, "text": "Думаю 500тыс можем набрать. Всё зависит от подхода."},
                {"side": True, "text": "Такой объём работ обычно стоит 700-750 тыс."},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 500_000)
        self.assertGreater(group.features["occ_max_cue_buyer_budget_expression"], 0)
        self.assertGreater(group.features["buyer_max_cue_buyer_budget_expression"], 0)
        self.assertEqual(group.features["seller_max_cue_buyer_budget_expression"], 0.0)

    def test_budget_ulozhitsya_and_comparison_cues(self):
        budget_row = {
            "chat_id": "10",
            "vertical": "Services",
            "payload": json.dumps([
                {"side": False, "text": "Хотели бы в 25000 уложиться"},
            ], ensure_ascii=False),
        }
        budget_dialogue = self.builder.build(budget_row)
        budget_group = next(g for g in budget_dialogue.groups if g.value == 25_000)
        self.assertGreater(budget_group.features["occ_max_cue_buyer_budget_expression"], 0)

        comparison_row = {
            "chat_id": "11",
            "vertical": "Transport",
            "payload": json.dumps([
                {"side": False, "text": "Дак такой комплект новый 414 тыс. стоит"},
            ], ensure_ascii=False),
        }
        comparison_dialogue = self.builder.build(comparison_row)
        comparison_group = next(g for g in comparison_dialogue.groups if g.value == 414_000)
        self.assertGreater(comparison_group.features["occ_max_cue_price_comparison"], 0)
        self.assertEqual(comparison_group.features["buyer_max_cue_price_comparison"], comparison_group.features["occ_max_cue_price_comparison"])

    def test_attached_alphanumeric_code_suffix_is_flagged(self):
        row = {
            "chat_id": "12",
            "vertical": "Services",
            "payload": json.dumps([{"side": False, "text": "Нужен контроллер 7736ftg"}], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        candidate = next(g for g in dialogue.groups if g.value == 7736)
        self.assertEqual(candidate.features["occ_max_attached_alpha_suffix"], 1.0)
        self.assertEqual(candidate.features["occ_max_alphanumeric_identifier_context"], 1.0)

    def test_seller_attribute_question_links_buyer_answer(self):
        row = {
            "chat_id": "13",
            "vertical": "Transport",
            "payload": json.dumps([
                {"side": True, "text": "Пробега сколько?"},
                {"side": False, "text": "180000"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 180000)
        self.assertEqual(group.features["occ_max_candidate_buyer_answer_to_attribute_question"], 1.0)

    def test_recurring_property_expense_is_linked_across_turns(self):
        row = {
            "chat_id": "14",
            "vertical": "Realty",
            "payload": json.dumps([
                {"side": False, "text": "Какая выходит квартплата по данному объекту?"},
                {"side": True, "text": "800 р"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 800)
        self.assertEqual(group.features["occ_max_seller_response_to_recurring_expense"], 1.0)

    def test_unit_price_can_be_proposed_without_currency_word(self):
        row = {
            "chat_id": "15",
            "vertical": "Services",
            "payload": json.dumps([
                {"side": False, "text": "Один слайд 50р, всего 100 карточек"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 50)
        self.assertEqual(group.features["occ_max_unit_word_near"], 1.0)
        self.assertEqual(group.features["buyer_max_unit_word_near"], 1.0)

    def test_short_seller_confirmation_is_a_context_feature(self):
        row = {
            "chat_id": "8",
            "vertical": "Goods",
            "payload": json.dumps([
                {"side": False, "text": "Край это 50 так же?"},
                {"side": True, "text": "Да"},
            ], ensure_ascii=False),
        }
        dialogue = self.builder.build(row)
        group = next(g for g in dialogue.groups if g.value == 50)
        self.assertEqual(group.features["occ_max_next_seller_short_confirmation"], 1.0)


if __name__ == "__main__":
    unittest.main()

from price_retrieval.extractor import extract_from_message

examples = [
    "За 500.000 отдадите?",
    "За 500 отдадите?",
    "За 500 000 рублей заберу",
    "Могу предложить 500т",
    "У меня максимум 500 тыс рублей",
    "За 5 к заберу",
    "Пятьсот тысяч готов отдать",
    "Пяцот заберу",
    "двести пятьдесят",
    "двестиписят",
    "два миллиона триста тысяч",
    "Миллион двести",
    "пятьдесят тысяч рублей",
]
for text in examples:
    print("\n", text)
    for c in extract_from_message(text, "1", "Goods", 0, False):
        print(repr(c.text), c.kind, c.normalized_value, "fuzzy=" + str(c.fuzzy))

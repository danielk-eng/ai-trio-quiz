"""Тесты генерации вопросов: офлайн-шаблоны и парсинг LLM-ответов."""

import json
import random
from pathlib import Path

import pytest

from apps.quiz import questions as Q

FIXTURES = Path(__file__).resolve().parent.parent \
    / "apps" / "quiz" / "fixtures"

TEXT = (
    "Байкал — глубочайшее озеро мира с максимальной глубиной 1642 метра. "
    "В нём сосредоточено около 20 процентов мировых запасов пресной воды. "
    "Возраст озера оценивается в 25–35 миллионов лет. "
    "В 1996 году озеро было включено в список Всемирного наследия ЮНЕСКО. "
    "Из Байкала вытекает река Ангара, а рядом работает Лимнологический "
    "институт. Летом туристы приезжают на остров Ольхон и посёлок Листвянка."
)


def _norm(s: str) -> str:
    return " ".join(s.strip().lower().split())


# ----------------------------------------------------------------------
# Офлайн-генерация
# ----------------------------------------------------------------------

def test_offline_generates_valid_questions():
    qs = Q.generate_offline("Байкал", TEXT, 5, 2.0, rng=random.Random(7))
    assert len(qs) == 5
    for q in qs:
        assert q.qtype in Q.QUESTION_TYPES
        assert 1 <= q.difficulty <= 3
        assert q.explanation
        if q.format == "bool":
            assert q.answer in Q.BOOL_ANSWERS
            continue
        assert "___" in q.question
        assert q.answer
        if q.format == "text":
            continue
        assert len(q.distractors) == 3
        assert q.answer not in q.distractors
        assert len({_norm(d) for d in q.distractors}) == 3


def test_offline_dedupes_and_caps_per_sentence():
    cands = Q.offline_candidates("Байкал", TEXT, random.Random(3))
    qs = Q.select_questions(cands, 5, 2.0)
    keys = [q.span_key for q in qs]
    assert all(keys.count(k) <= 2 for k in keys)


def test_offline_year_question():
    qs = Q.generate_offline("Байкал", TEXT, 5, 1.0, rng=random.Random(11))
    years = [q for q in qs if q.qtype == "дата"]
    assert years, "в тексте есть 1996 — ожидается вопрос по дате"
    y = years[0]
    assert y.answer == "1996"
    assert all(d.isdigit() and d != "1996" for d in y.distractors)


def test_offline_entity_question_uses_text_entities():
    qs = [q for q in Q.offline_candidates("Байкал", TEXT, random.Random(5))
          if q.qtype in {"термин", "персона"}]
    assert qs
    for q in qs:
        assert q.answer not in q.question, "ответ не должен остаться в вопросе"
        assert all(_norm(d) != _norm(q.answer) for d in q.distractors)


def test_offline_options_shuffle_deterministic():
    q = Q.Question(question="x?", answer="да",
                   distractors=["нет", "может", "вряд ли"])
    assert Q.options_for(q, 42) == Q.options_for(q, 42)
    assert set(Q.options_for(q, 42)) == {"да", "нет", "может", "вряд ли"}


# ----------------------------------------------------------------------
# Парсинг LLM-ответов
# ----------------------------------------------------------------------

VALID = '''[
  {"question": "Какова глубина Байкала?", "answer": "1642 метра",
   "distractors": ["1000 метров", "2500 метров", "642 метра"],
   "explanation": "Максимальная глубина 1642 метра.",
   "type": "число", "difficulty": 2},
  {"question": "Когда Байкал внесли в список ЮНЕСКО?", "answer": "1996",
   "distractors": ["1986", "2006", "1916"], "explanation": "В 1996 году.",
   "type": "дата", "difficulty": 1}
]'''


def test_parse_valid_json():
    qs = Q.parse_llm_questions(VALID)
    assert len(qs) == 2
    assert qs[0].answer == "1642 метра"
    assert qs[0].qtype == "число"
    assert len(qs[0].distractors) == 3


def test_parse_fenced_and_noisy():
    qs = Q.parse_llm_questions(
        "Вот вопросы:\n```json\n" + VALID + "\n```\nГотово!")
    assert len(qs) == 2


def test_parse_dict_wrapper():
    qs = Q.parse_llm_questions('{"questions": ' + VALID + "}")
    assert len(qs) == 2


def test_parse_drops_invalid_items():
    raw = '''[
      {"question": "Нормальный вопрос?", "answer": "да",
       "distractors": ["нет", "да", "может быть"]},
      {"question": "", "answer": "пусто", "distractors": ["a", "b", "c"]},
      {"question": "Без дистракторов?", "answer": "x", "distractors": []},
      "не объект"
    ]'''
    # выживает один валидный элемент; дистрактор «да» отброшен как дубль
    qs = Q.parse_llm_questions(raw)
    assert len(qs) == 1
    assert qs[0].distractors == ["нет", "может быть"]


def test_parse_broken_json_raises():
    for bad in ("", "[{", "просто текст", '{"a": 1}', "[]",
                '[{"question": "q?"}]'):
        with pytest.raises(Q.QuestionParseError):
            Q.parse_llm_questions(bad)


def test_parse_normalizes_type_and_difficulty():
    qs = Q.parse_llm_questions(
        '[{"question": "Тест вопрос?", "answer": "ответ", '
        '"distractors": ["а", "б", "в"], "type": "странный", '
        '"difficulty": 9}]')
    assert qs[0].qtype == "факт"
    assert qs[0].difficulty == 3


# ----------------------------------------------------------------------
# Качество на реальных статьях Wikipedia (фикстуры — скачанные выдержки)
# ----------------------------------------------------------------------

def _demo_articles() -> dict:
    return json.loads((FIXTURES / "demo_articles.json")
                      .read_text(encoding="utf-8"))


def test_real_article_questions_are_clean():
    """Вопросы по реальному тексту читаются: без мусора и обрывов."""
    articles = _demo_articles()
    art = articles["Байкал"]
    qs = Q.generate_offline(art["title"], art["text"], 6, 2.0,
                            rng=random.Random(9))
    assert len(qs) >= 4
    for q in qs:
        assert "===" not in q.question          # разметка разделов
        assert not q.question.count("(") != q.question.count(")") \
            or "___" not in q.question.split("(")[0]
        assert len(q.question) <= 260
        assert "(" not in q.answer and ")" not in q.answer
        assert len(q.answer.split()) <= 5
        assert q.answer[0:1] != " " and q.answer.strip(" ,.;:")
        # дистракторы того же «класса», что ответ
        if q.qtype == "дата":
            assert all(any(ch.isdigit() for ch in d)
                       for d in q.distractors)


def test_real_article_year_distractors_plausible():
    """Дистракторы для года — близкие или текстовые годы."""
    articles = _demo_articles()
    art = articles["Луна"]
    qs = [q for q in Q.offline_candidates(art["title"], art["text"],
                                          random.Random(2))
          if q.qtype == "дата" and q.answer.isdigit()
          and len(q.answer) == 4]
    assert qs
    q = qs[0]
    year = int(q.answer)
    for d in q.distractors:
        if len(d) == 4 and d.isdigit():
            assert abs(int(d) - year) <= 200


def test_definition_sentence_becomes_direct_question():
    """«X — это …» → прямой вопрос, а не cloze."""
    text = (
        "Фотосинтез — это процесс преобразования света в энергию. "
        "Митоз — это деление клетки с сохранением числа хромосом. "
        "Осмос — это движение молекул растворителя через мембрану. "
        "Диффузия — это взаимное проникновение веществ друг в друга. "
        "В 1996 году лаборатория подтвердила все четыре эффекта. "
        "Исследование велось под руководством Анны Смирновой."
    )
    cands = Q.offline_candidates("Биология", text, random.Random(1))
    direct = [q for q in cands
              if q.question.startswith(("Что ", "Кто ", "Как "))]
    assert direct, "ожидались прямые вопросы по определениям"
    assert all(q.answer in text for q in direct)


def test_no_junk_definitions_from_fragments():
    """«На рубеже I — II…», «Самый крупный из них — Ольхон» — не определения."""
    text = (
        "На рубеже I — II тысячелетий к берегам подошли племена. "
        "Самый крупный из них — Ольхон, остров в центре озера. "
        "До XII — XIII веков здесь жили другие народы. "
        "Озеро — это замкнутый водоём естественного происхождения. "
        "Река — это поток воды в природном русле. "
        "Остров — это участок суши, окружённый водой. "
        "Мыс — это выступ суши, вдающийся в водоём."
    )
    cands = Q.offline_candidates("Байкал", text, random.Random(1))
    for q in cands:
        assert "рубеже" not in q.question
        assert "До XII" not in q.question
        # «Самый крупный из них» не становится термином вопроса «Что такое» —
        # допустимо лишь как контекст cloze
        assert "«Самый крупный" not in q.question.split("—")[0] \
            or "___" in q.question


def test_headers_and_sections_dropped():
    """Заголовки разделов не склеиваются с предложениями."""
    text = ("Детство\nЛев Николаевич Толстой родился 28 августа "
            "1828 года в Ясной Поляне.\n== Биография ==\n"
            "В 1851 году он уехал на Кавказ.")
    from core.quizgen import split_sentences
    sents = split_sentences(text)
    assert all("Детство" not in s for s in sents)
    assert all("==" not in s for s in sents)


def test_function_words_not_entities():
    """«Нет», «Да» и прочие разговорные слова — не сущности-ответы."""
    text = (
        "На вопрос «Согласны ли вы?» Сталин ответил: «Нет.» "
        "Да, это было сказано прямо. "
        "В 1931 году он дал интервью Эмилю Людвигу в Москве. "
        "Интервью вышло в 1932 году в газете Правда. "
        "Позднее текст печатали в сборнике Беседы. "
        "Тираж сборника достиг 50000 экземпляров в 1934 году. "
        "Сталин тогда жил в Москве на Старой площади."
    )
    cands = Q.offline_candidates("Сталин", text, random.Random(4))
    junk = {"нет", "да", "это", "позднее"}
    for q in cands:
        assert q.answer.lower() not in junk
        assert all(d.lower() not in junk for d in q.distractors)


def test_entity_trailing_hyphen_stripped():
    """Разрыв фамилии переносом («Себаг- Монтефиоре») не даёт «Себаг-»."""
    text = (
        "По мнению английского историка Саймона Себаг- Монтефиоре, "
        "Сталин был одарённым учеником в 1894 году. "
        "В 1899 году его отчислили из семинарии в Тифлисе. "
        "Биограф Роберт Сервис описывал его годы в ссылке. "
        "В 1905 году Сталин познакомился с Лениным в Тампере."
    )
    cands = Q.offline_candidates("Сталин", text, random.Random(6))
    for q in cands:
        assert not q.answer.endswith("-"), q.answer
        assert all(not d.endswith("-") for d in q.distractors)

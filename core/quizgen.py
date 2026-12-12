"""Офлайн-генератор вопросов по тексту (cloze + определения).

Ядро «фабрики вопросов», не зависящее от FastAPI и приложений:
используется и офлайн-фолбэком apps/quiz, и офлайн-ответом
core/llm.py на промпты «сгенерируй вопросы JSON».

Типы вопросов:
- «дата»    — пропуск года или полной даты («9 мая 1945 года»);
- «число»   — числовые величины с контекстом;
- «персона» — имена людей (два-три слова с именем/фамилией/отчеством);
- «место»   — географические названия (реки, города, страны, объекты);
- «термин»  — прочие именованные сущности;
- «событие» — зарезервировано;
- определения «X — это …» превращаются в прямой вопрос
  «Что представляет собой X?» / «Кто такой X?» (тип «термин»/«персона»).

Кандидаты ранжируются по «информативности» предложения-источника
(число фактов, позиция в тексте, длина) — см. поле rank.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass

QUESTION_TYPES = (
    "факт", "дата", "число", "персона", "место", "событие", "термин",
    "верно/неверно", "текст",
)

# Форматы ответа выводятся из типа: «верно/неверно» — два варианта,
# «текст» — свободный ввод с проверкой по нормализации.
BOOL_ANSWERS = ("Верно", "Неверно")


@dataclass
class Question:
    question: str
    answer: str
    distractors: list[str]
    explanation: str = ""
    qtype: str = "факт"
    difficulty: int = 2
    accepted: list[str] | None = None   # альтернативные формы ответа (текст)
    flagged: bool = False              # помечен «плохим» в редакторе
    source: str = ""                   # статья-источник (для смешанных викторин)
    source_url: str = ""               # ссылка на статью-источник (провенанс)
    excerpt: str = ""                  # фрагмент-основание из статьи
    span_key: str = ""           # служебный: предложение-источник (для дедупликации)
    rank: float = 0.0            # информативность источника (для отбора)

    @property
    def format(self) -> str:
        if self.qtype == "верно/неверно":
            return "bool"
        if self.qtype == "текст":
            return "text"
        return "choice"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("span_key", None)
        d.pop("rank", None)
        d["accepted"] = list(self.accepted or [])
        d["format"] = self.format
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Question":
        return cls(
            question=str(d["question"]), answer=str(d["answer"]),
            distractors=[str(x) for x in d.get("distractors", [])],
            explanation=str(d.get("explanation", "")),
            qtype=str(d.get("qtype", "факт")),
            difficulty=int(d.get("difficulty", 2)),
            accepted=[str(x) for x in d.get("accepted", [])],
            flagged=bool(d.get("flagged", False)),
            source=str(d.get("source", "")),
            source_url=str(d.get("source_url", "")),
            excerpt=str(d.get("excerpt", "")))


# ======================================================================
# Токенизация предложений и сущностей
# ======================================================================

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARENS_RE = re.compile(r"\([^()]{0,120}\)")
_YEAR_RE = re.compile(r"(?<![\d.,])((?:1[0-9]{3}|20[0-9]{2}))(?![\d.,])")
_NUMBER_RE = re.compile(r"(?<![\d.,А-ЯЁа-яёA-Za-z-])"
                        r"(\d[\d\u00a0 ]*(?:[.,]\d+)?)(?![\d.,])")
_ENTITY_RE = re.compile(
    r"(?<![А-ЯЁа-яёA-Za-z0-9-])"
    r"((?:[А-ЯЁ][а-яё-]{2,}|[A-Z][a-z-]{2,}|[A-ZА-ЯЁ]{2,})"
    r"(?:[ \u00a0]+(?:[А-ЯЁ][а-яё-]{2,}|[A-Z][a-z-]{2,}|[A-ZА-ЯЁ]{2,})){0,3})")
_MONTHS_GEN = ("января", "февраля", "марта", "апреля", "мая", "июня",
               "июля", "августа", "сентября", "октября", "ноября",
               "декабря")
_DATE_RE = re.compile(
    r"(?<![\d.])((?:[12]?\d|3[01])\s+(?:" + "|".join(_MONTHS_GEN) +
    r")\s+(?:1[0-9]{3}|20[0-9]{2}))(?!\d)")

# «Термин — это определение» / «Термин — определение» в начале предложения.
_DEF_RE = re.compile(
    r"^«?(?P<term>[А-ЯЁA-Z][\w«» .'-]{1,50}?)\s*[—–]\s*"
    r"(?:это\s+)?(?P<def>[^.;!?—–]{10,120})",
    re.UNICODE)

# Слова-единицы после числа: «1642 метра» — не год, а величина.
_UNIT_AFTER = {
    "метра", "метров", "метр", "километров", "километра", "км", "м",
    "кв", "кг", "т", "г", "мл", "л", "лет", "месяцев", "дней", "часов",
    "минут", "секунд", "недель", "миллионов", "миллиона", "миллиардов",
    "миллиарда", "млн", "млрд", "тыс", "тыс.", "процентов", "процента",
    "раз", "раза", "человек", "жителей", "станций", "команд", "сборных",
    "кубитами", "кубит", "кубитов", "титулов", "томов", "планет",
    "астронавтов", "квадратных", "островов", "языков", "штук",
    "экземпляров", "страниц", "слов", "%",
}

# Имена — для определения «персоны» в паре «Имя Фамилия».
_PERSON_GIVEN = {
    "алан", "александр", "александра", "алексей", "анатолий", "андрей",
    "анна", "антон", "борис", "валентин", "валентина", "василий", "вера",
    "виктор", "виктория", "владимир", "владислав", "вячеслав", "гарри",
    "геннадий", "георгий", "григорий", "даниил", "денис", "дмитрий",
    "евгений", "евгения", "екатерина", "елена", "иван", "игорь", "илья",
    "ирина", "карл", "кирилл", "константин", "лев", "леонид", "ли",
    "мария", "максим", "маргарита", "михаил", "наталья", "нил",
    "никита", "николай", "олег", "ольга", "павел", "пётр", "петр",
    "питер", "ричард", "роман", "сергей", "степан", "татьяна", "фёдор",
    "федор", "юрий", "юлия", "яков", "charles", "john", "richard",
    "alan", "neil", "peter", "william", "james", "george",
}
# Фамильные/отчественные суффиксы для 2-3-словных сущностей.
_PERSON_SUFFIX = re.compile(
    r"(?:ов|ев|ёв|ин|ын|ский|ской|цкий|енко|ко|юк|ук|ич|вич|вна|"
    r"ович|евич|овна|евна|ична|инична)$", re.IGNORECASE)

# Признаки географического названия.
_GEO_PREPS = {
    "в", "во", "на", "из", "от", "до", "у", "около", "возле", "под",
    "над", "между", "через", "за",
}
_GEO_WORDS = {
    "река", "реки", "озеро", "озера", "море", "горы", "гора", "остров",
    "острова", "полуостров", "город", "города", "посёлок", "поселок",
    "село", "деревня", "страна", "страны", "область", "край",
    "республика", "пролив", "залив", "бухта", "вокзал", "станция",
    "мост", "парк", "площадь", "улица", "проспект", "музей", "столица",
    "вулкан", "пещера", "канал", "водопад", "долина", "пустыня",
}

_ENTITY_BAN = {
    "что", "это", "его", "она", "они", "как", "так", "год", "году",
    "лет", "при", "для", "над", "под", "про", "раз", "сам", "всё",
    "все", "она", "он", "их", "весь", "которая", "который", "которые",
    # Короткие служебные/разговорные слова, которые эвристика NER
    # принимает за сущности с заглавной («ответил: «Нет.»»).
    "нет", "да", "не", "ну", "вот", "уж", "ли", "бы", "же", "ага",
    "угу", "неа", "эх", "ох", "ах", "ух", "увы", "мол", "дескать",
    "якобы", "однако", "итак", "впрочем", "кстати", "иначе", "затем",
    "потом", "потому", "поэтому", "тогда", "наконец", "сначала",
    "ранее", "позднее", "теперь", "сейчас", "всегда", "иногда",
    "никогда", "нигде", "здесь", "там", "туда", "сюда", "оттуда",
    "вместо", "можно", "нельзя", "нужно", "надо", "есть", "был",
    "была", "было", "были", "будет", "стал", "стала", "стали",
    "очень", "почти", "даже", "лишь", "тоже", "также", "уже", "ещё",
    "время", "часть", "случай", "вопрос", "ответ", "пример", "вид",
    "этот", "эта", "эти", "этого", "этой", "тот", "та", "те", "тем",
    "того", "чем", "кем", "один", "одна", "одно", "два", "три",
    "первый", "первая", "первые", "второй", "новый", "новая", "новые",
    "старый", "большой", "маленький", "другой", "другая", "другие",
    "каждый", "каждая", "свой", "своя", "свои", "следующий",
    "последний", "целый", "ряд", "тип", "глава", "день", "ночь",
    "утро", "вечер", "назад", "пока", "после", "перед", "между",
    "против", "около", "возле", "вдоль", "внутри", "снаружи",
    "сегодня", "завтра", "вчера",
}
_SENT_START_BAN = _ENTITY_BAN | {
    "the", "в", "на", "с", "и", "о", "у", "по", "за", "от", "до", "не",
    "но", "а", "он", "она", "они",
}

# Знаки ударения из Wikipedia (combining accents) ломают сущности.
_ACCENT_RE = re.compile(r"[\u0300-\u036f]")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


# ======================================================================
# Проверка ответов: выбор / верно-неверно / свободный ввод
# ======================================================================

_BOOL_TRUE = {"верно", "да", "истина", "правда", "true", "yes", "1", "т",
              "в"}
_BOOL_FALSE = {"неверно", "нет", "ложь", "неправда", "false", "no", "0",
               "н"}

_ANS_PUNCT = re.compile(r"[«»\"'.,;:!?()\[\]{}—–\-/\\|]")


def normalize_answer(s: str) -> str:
    """Нормализация для свободного ввода: регистр, ё, пунктуация, пробелы."""
    s = _ACCENT_RE.sub("", s.strip().lower().replace("ё", "е"))
    s = _ANS_PUNCT.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _levenshtein(a: str, b: str, limit: int = 2) -> int:
    """Расстояние редактирования с ранним выходом за limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        row_min = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1,
                    prev[j - 1] + (ca != cb))
            cur.append(v)
            row_min = min(row_min, v)
        if row_min > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def _num_value(s: str) -> float | None:
    try:
        return float(s.replace(" ", "").replace(" ", "")
                    .replace(",", "."))
    except ValueError:
        return None


def text_match(answer: str, chosen: str,
               accepted: list[str] | None = None) -> bool:
    """Совпадение свободного ответа с эталоном с допуском.

    Считаются верными: точное совпадение после нормализации, любая из
    альтернативных форм, численное равенство («20 %» = «20»),
    опечатка в 1 символ для ответов длиннее 4 знаков, подмножество
    слов («Ангара» для «река Ангара»).
    """
    na = normalize_answer(answer)
    nc = normalize_answer(chosen)
    if not na or not nc:
        return False
    forms = [na] + [normalize_answer(a) for a in (accepted or [])]
    if nc in forms:
        return True
    va, vc = _num_value(na), _num_value(nc)
    if va is not None and vc is not None:
        return abs(va - vc) < 1e-9
    for f in forms:
        if len(f) >= 5 and _levenshtein(nc, f, 1) <= 1:
            return True
        fa, fc = set(f.split()), set(nc.split())

        def _significant(ws: set[str]) -> bool:
            return all(len(w) >= 4 or _num_value(w) is not None
                       for w in ws)

        if fc and len(fc) <= len(fa) and fc <= fa and _significant(fc):
            return True                 # часть ответа: «Ангара» → «река Ангара»
        if fa and fa <= fc and _significant(fa):
            return True
    return False


def answer_correct(q: Question, chosen: str | None) -> bool:
    """Проверка ответа с учётом формата вопроса."""
    if chosen is None:
        return False
    if q.format == "bool":
        n = normalize_answer(chosen)
        if n in _BOOL_TRUE:
            n = "верно"
        elif n in _BOOL_FALSE:
            n = "неверно"
        return n == normalize_answer(q.answer)
    if q.format == "text":
        return text_match(q.answer, chosen, q.accepted)
    return _norm(chosen) == _norm(q.answer)


def split_sentences(text: str) -> list[str]:
    """Предложения текста, пригодные для вопросов.

    Чистятся ударения и круглые скобки (в них Wikipedia прячет
    транскрипции и даты — они ломают и сущности, и читаемость cloze).
    Строки-заголовки разделов («Детство», «Произведения Льва Толстого»)
    выбрасываются — иначе они склеиваются с первым предложением абзаца.
    """
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"={2,}\s*[^=]*?={2,}", " ", s).strip()  # == раздел ==
        if not s:
            continue
        if len(s.split()) <= 6 and \
                not re.search(r"[.!?…][\"'»)]?\s*$", s):
            continue                     # строка без финального знака — заголовок
        lines.append(s)
    text = _ACCENT_RE.sub("", " ".join(lines))
    text = _PARENS_RE.sub(" ", text)
    text = text.replace("*", "")          # реконструированные формы *Москы
    text = re.sub(r"\s+", " ", text)
    out = []
    for s in _SENT_SPLIT.split(text):
        s = re.sub(r"\s+([,.;:?!»)])", r"\1", s.strip())
        if 40 <= len(s) <= 320 and re.search(r"[а-яёА-ЯЁ]", s):
            out.append(s)
    return out


def _cloze_parts(sentence: str, start: int, end: int) -> tuple[str, str]:
    before = sentence[:start].rstrip(" ,;:")
    after = sentence[end:].lstrip(" ,;:")
    if len(before) > 100:
        before = "…" + before[-100:].split(" ", 1)[-1]
    if len(after) > 100:
        after = re.sub(r"[\W_]+$", "",
                       after[:100].rsplit(" ", 1)[0]) + "…"
    return before, after


def _cloze(sentence: str, start: int, end: int) -> str:
    before, after = _cloze_parts(sentence, start, end)
    if before:
        return ("Восстановите пропуск в фразе из статьи: "
                f"«{before} ___ {after}»")
    return f"Восстановите пропуск в начале фразы из статьи: «___ {after}»"


def _cloze_text(sentence: str, start: int, end: int) -> str:
    """Вопрос со свободным вводом: пропуск нужно впечатать."""
    before, after = _cloze_parts(sentence, start, end)
    if before:
        return (f"Впишите пропущенное в фразе из статьи: "
                f"«{before} ___ {after}»")
    return f"Впишите пропущенное в начале фразы из статьи: «___ {after}»"


def _sentence_rank(sentence: str, index: int, n_facts: int) -> float:
    """Информативность предложения для вопроса (0..~1.3)."""
    rank = 0.2 * n_facts
    if 60 <= len(sentence) <= 220:
        rank += 0.2
    if index > 0:
        rank += 0.1                    # лид обычно общий
    low = sentence.lower()
    if re.search(r"\b(родился|основан|открыт|вошёл|стал|был|была|"
                 r"состоит|включает|называется|известен|произошёл|"
                 r"начал|закончил|получил|создал|разработал|выиграл|"
                 r"находится|расположен|достигает|составляет)\b", low):
        rank += 0.3                    # предложение-факт с глаголом
    if low.startswith(("он ", "она ", "они ", "это ", "также ")):
        rank -= 0.3                    # связанная ссылка без контекста
    return rank


# ======================================================================
# Классификация сущностей
# ======================================================================

def _prev_word(sentence: str, pos: int) -> str:
    m = re.search(r"([а-яёa-z]+)\s*$", sentence[:pos], re.IGNORECASE)
    return m.group(1).lower() if m else ""


def _entity_type(ent: str, sentence: str, pos: int) -> str:
    words = ent.split()
    first = re.sub(r"[^А-ЯЁа-яёA-Za-z]", "", words[0]).lower()
    low_ent = ent.lower()
    if any(w in low_ent.split() for w in _GEO_WORDS) or \
            _prev_word(sentence, pos) in _GEO_PREPS:
        # «река Ангара», «в Монголии» — но человека за гео не считаем
        if not (len(words) >= 2 and (first in _PERSON_GIVEN
                                     or _PERSON_SUFFIX.search(words[-1]))):
            return "место"
    if len(words) >= 2 and (first in _PERSON_GIVEN
                            or _PERSON_SUFFIX.search(words[-1])
                            or _PERSON_SUFFIX.search(words[-2].lower())):
        return "персона"
    return "термин"


def _term_is_person(term: str) -> bool:
    words = term.strip().split()
    first = re.sub(r"[^А-ЯЁа-яёA-Za-z]", "", words[0]).lower()
    return first in _PERSON_GIVEN or bool(
        len(words) >= 2 and _PERSON_SUFFIX.search(words[-1]))


# ======================================================================
# Дистракторы
# ======================================================================

def _fmt_like(template: str, value: float) -> str:
    """Форматирует число в стиле исходной строки (пробелы, запятая)."""
    if "." in template:
        return f"{value:.0f}" if value == int(value) else f"{value:.1f}"
    if "," in template:
        return (f"{value:.1f}".replace(".", ",")
                if value != int(value) else f"{int(value)}")
    if "\u00a0" in template:
        return f"{int(round(value)):,}".replace(",", "\u00a0")
    if " " in template:
        return f"{int(round(value)):,}".replace(",", " ")
    return str(int(round(value)))


def _year_distractors(year: int, pool: list[int],
                      rng: random.Random) -> list[str]:
    """Правдоподобные годы: близкие текстовые, затем ±1-10 и дальние."""
    near = [y for y in pool if y != year and abs(y - year) <= 200]
    far = [y for y in pool if y != year and abs(y - year) > 200]
    rng.shuffle(near)
    cands = near
    cands += [year + d for d in
              (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 7, -7, 10, -10, 1, -1,
               20, -20, 50, -50, 100, -100)]
    rng.shuffle(cands)
    cands += far
    out, seen = [], {str(year)}
    for y in cands:
        s = str(y)
        if 1000 <= y <= 2200 and s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) == 3:
            break
    return out


def _date_distractors(raw: str, pool: list[str],
                      rng: random.Random) -> list[str]:
    """Дистракторы для полной даты «9 мая 1945»."""
    cands = [p for p in pool if _norm(p) != _norm(raw)]
    m = re.match(r"(\d{1,2})\s+(\S+)\s+(\d{4})", raw)
    if m:
        day, month, year = m.group(1), m.group(2), int(m.group(3))
        for yy in (year - 1, year + 1, year - 4, year + 4, year - 10):
            cands.append(f"{day} {month} {yy}")
        for mm in _MONTHS_GEN:
            if mm != month:
                cands.append(f"{day} {mm} {year}")
                break
        cands.append(f"{int(day) - 1} {month} {year}")
        cands.append(f"{int(day) + 1} {month} {year}")
    rng.shuffle(cands)
    out, seen = [], {_norm(raw)}
    for c in cands:
        if _norm(c) not in seen:
            seen.add(_norm(c))
            out.append(c)
        if len(out) == 3:
            break
    return out


def _num_distractors(raw: str, pool: list[str],
                     rng: random.Random) -> list[str]:
    try:
        n = float(raw.replace("\u00a0", "").replace(" ", "")
                    .replace(",", "."))
    except ValueError:
        n = 0.0
    cands = [p for p in pool if p != raw]
    for f in (n * 2, n / 2, n + 1, n - 1, n * 1.1, n * 0.9, n + 10,
              n - 10, n * 10, n + 100):
        if f > 0 and abs(f - n) > 1e-9:
            cands.append(_fmt_like(raw, f))
    rng.shuffle(cands)
    out, seen = [], {_norm(raw)}
    for c in cands:
        if _norm(c) not in seen:
            seen.add(_norm(c))
            out.append(c)
        if len(out) == 3:
            break
    return out


# Русские падежные окончания — чтобы «Байкала» и «Байкале» считались
# одной сущностью при сравнении ответа с дистрактором.
_CASE_END = re.compile(
    r"(?:ами|ями|ов|ев|ей|ах|ях|ам|ям|ом|ем|ою|ею|ой|ую|юю|"
    r"[аеёиоуыюь])$")


def _stem_last(s: str) -> str:
    """Основа последнего слова без падежного окончания."""
    words = _norm(s).split()
    return _CASE_END.sub("", words[-1]) if words else ""


def _mutate_word(w: str) -> str:
    """Похожее выдуманное название: меняем первую согласную
    («Байкале» → «Вайкале») — правдоподобнее перевёртыша."""
    if not w:
        return ""
    for c in "БВГДЖЗКЛМНПРСТФХ":
        if c != w[0]:
            return c + w[1:]
    if w[0].isupper():
        return w[0].lower() + w[1:]
    return w[0].upper() + w[1:]


def _case_ending(word: str) -> str:
    m = _CASE_END.search(word.lower())
    return m.group(0) if m else ""


def _entity_distractors(ent: str, pool_by_type: dict[str, list[str]],
                        rng: random.Random,
                        want_type: str = "термин") -> list[str]:
    """Дистракторы той же категории (персоны→персоны, места→места)."""
    def related(a: str, b: str) -> bool:
        na, nb = _norm(a), _norm(b)
        if na == nb or na in nb or nb in na:
            return True
        sa, sb = _stem_last(a), _stem_last(b)
        return len(sa) >= 4 and sa == sb    # разные падежи одного имени

    same = [p for p in pool_by_type.get(want_type, [])
            if not related(p, ent)]
    other = [p for t, pool in pool_by_type.items() if t != want_type
             for p in pool if not related(p, ent)]
    rng.shuffle(same)
    rng.shuffle(other)
    # Короткие ответы: мутация с сохранением падежа правдоподобнее
    # чужеродной сущности («Нобелевскую» → «Вобелевскую», а не «СССР»).
    muts: list[str] = []
    words0 = ent.split()
    if len(words0) <= 2:
        for c in "БВГДКЛМНПРСТФ":
            fake = c + words0[-1][1:]
            if len(words0[-1]) >= 4 and not related(fake, ent):
                muts.append(fake)
        rng.shuffle(muts)
        muts = muts[:3]
    cands = same + muts + other
    out = list(dict.fromkeys(cands))[:3]
    words = ent.split()
    if len(out) < 3 and len(words) > 1:
        out.append(" ".join(reversed(words)))
    if len(out) < 3 and len(words) > 1:
        out.append(words[0])
    while len(out) < 3:
        fake = _mutate_word(words[-1])
        if fake and _norm(fake) not in {_norm(x) for x in out}:
            out.append(fake)
        else:
            break
    return out[:3]


# ======================================================================
# Извлечение кандидатов
# ======================================================================

def _tf_statement(s: str, start: int, end: int, kind: str, m,
                  ents_pool: dict[str, list[str]],
                  rng: random.Random) -> str | None:
    """Ложное утверждение для «верно/неверно»: факт заменяется
    правдоподобным дистрактором. None — исказить не удалось."""
    raw = (m.group(0) if kind == "date" else m.group(1)).strip()
    if kind == "year":
        repl = str(int(raw) + rng.choice(
            (-20, -10, -5, -3, -2, -1, 1, 2, 3, 5, 10, 20)))
    elif kind == "date":
        mm = re.match(r"(\d{1,2})\s+(\S+)\s+(\d{4})", raw)
        if not mm:
            return None
        day, month, year = mm.groups()
        repl = f"{day} {month} {int(year) + rng.choice((-10, -5, -1, 1, 5, 10))}"
    elif kind == "num":
        try:
            n = float(raw.replace(" ", "").replace(" ", "")
                        .replace(",", "."))
        except ValueError:
            return None
        f = rng.choice((n * 2, n / 2, n + 1, n - 1, n * 1.1, n + 10))
        if f <= 0 or abs(f - n) < 1e-9:
            return None
        repl = _fmt_like(raw, f)
    else:  # ent
        etype = _entity_type(raw, s, start)
        ds = _entity_distractors(raw, ents_pool, rng, want_type=etype)
        end_r = _case_ending(raw.split()[-1])
        same_case = [d for d in ds
                     if len(d.split()) == len(raw.split())
                     and _case_ending(d.split()[-1]) == end_r]
        if same_case:
            repl = same_case[0]
        else:
            # Сохраняем падеж: мутируем последнее слово ответа —
            # «Москвы» → «Восквы», «Ричардом Фейнманом» → «…Вейнманом».
            fake = _mutate_word(raw.split()[-1])
            if not fake:
                return None
            repl = " ".join(raw.split()[:-1] + [fake])
        if re.fullmatch(r"[IVXLCDM]+", repl):
            return None                 # римские числа — плохая подмена
    if _norm(repl) == _norm(raw):
        return None
    return s[:start] + repl + s[end:]


# Глагольные окончания — признак полноценной клаузы, а не именного
# обрезка («Член-корреспондент Академии наук» — не вопрос).
_VERB_END = re.compile(
    r"(?:ется|ится|ются|утся|ился|илась|илось|ились|ался|алась|"
    r"ет|ёт|ит|ут|ют|ат|ят|ил|ила|ило|или|л|ла|ло|ли|ся|ть)\b",
    re.IGNORECASE)


def _has_verb(stmt: str) -> bool:
    return any(len(w) >= 4 and _VERB_END.search(w)
               for w in stmt.split())


def _is_year_str(raw: str) -> bool:
    val = raw.replace("\u00a0", "").replace(" ", "")
    return val.isdigit() and 1500 <= int(val) <= 2099


# Связки, которые могут стоять внутри термина («Список рек России»),
# но не в начале («На рубеже I», «До XII» — это не термины).
_TERM_LINKERS = {
    "в", "во", "на", "по", "и", "из", "от", "до", "с", "со", "у",
    "за", "для", "о", "об", "над", "под", "при", "к", "of", "de",
    "the", "von", "van",
}


def _definition_parts(sentence: str) -> tuple[str, str] | None:
    """«Термин — это определение» → (термин, определение)."""
    m = _DEF_RE.match(sentence)
    if not m:
        return None
    term = m.group("term").strip(" «»,.")
    words = term.split()
    if not (2 <= len(term) <= 50) or _norm(term) in _SENT_START_BAN:
        return None
    first = _norm(words[0]).strip("«\"")
    if first in _TERM_LINKERS or first in _SENT_START_BAN:
        return None                     # «На рубеже I», «До XII»
    if len(words) > 3 or any(re.search(r"\d", w) for w in words):
        return None                     # длинная фраза/цифры — не термин
    if any(len(w) > 2 and w.lower() not in _TERM_LINKERS
           and not w[0].isupper() for w in words):
        return None                     # «Самый крупный из них»
    if term.lower().startswith(("он ", "она ", "они ", "это ", "его ",
                                "её ", "их ", "среди ", "после ",
                                "кроме ", "несмотря")):
        return None
    # Определение: первый осмысленный фрагмент до скобки/запятой/союза.
    d = re.split(r"\(|,\s|\s+(?:с|и|от|для|из|за|по|на|в|котор|"
                 r"являющ|состоящ)\s+|;\s",
                 m.group("def"), maxsplit=1)[0].strip(" ,;:()")
    if not (3 <= len(d) <= 80) or len(d.split()) > 8:
        return None
    return term, d


def _def_question(term: str, rng: random.Random) -> str:
    if _term_is_person(term):
        fem = term.split()[0].lower().endswith(("а", "я"))
        tpls = (f"Кто такая {term}?" if fem else f"Кто такой {term}?",)
    else:
        tpls = (f"Что представляет собой «{term}»?",
                f"Что такое «{term}»?",
                f"Как описывается в статье «{term}»?")
    return tpls[rng.randrange(len(tpls))]


def _def_distractors(answer: str, def_pool: list[str],
                     rng: random.Random) -> list[str]:
    cands = [d for d in def_pool if _norm(d) != _norm(answer)]
    rng.shuffle(cands)
    out, seen = [], {_norm(answer)}
    for c in cands:
        if _norm(c) not in seen:
            seen.add(_norm(c))
            out.append(c)
        if len(out) == 3:
            break
    return out


def offline_candidates(
    title: str,
    text: str,
    rng: random.Random | None = None,
) -> list[Question]:
    """Все кандидаты-вопросы из текста (без отбора по сложности/весам)."""
    rng = rng or random.Random()
    sentences = split_sentences(text)
    title_norm = _norm(title)

    # --- пулы для дистракторов ---
    years_pool = [int(y) for s in sentences
                  for y in _YEAR_RE.findall(s)]
    dates_pool = [m.group(0) for s in sentences
                  for m in _DATE_RE.finditer(s)]
    nums_pool = [m.group(1).strip() for s in sentences
                 for m in _NUMBER_RE.finditer(s)
                 if not _is_year_str(m.group(1).strip())]

    def _ent_pool() -> dict[str, list[str]]:
        pool: dict[str, list[str]] = {"персона": [], "место": [],
                                      "термин": []}
        for s in sentences:
            sent_start = len(s) - len(s.lstrip("«\"'( "))
            for m in _ENTITY_RE.finditer(s):
                e = m.group(1).strip().strip("-")
                if _norm(e) in _ENTITY_BAN or _norm(e) == title_norm or \
                        re.fullmatch(r"[IVXLCDM]+", e) or \
                        (m.start(1) <= sent_start and len(e.split()) == 1):
                    continue
                t = _entity_type(e, s, m.start(1))
                if _norm(e) not in {_norm(x) for x in pool[t]}:
                    pool[t].append(e)
        return pool

    ents_pool = _ent_pool()

    # Определения «X — это Y» по всему тексту (пул дистракторов).
    defs: dict[str, tuple[int, str, str]] = {}   # term → (sent_i, def, sent)
    def_pool: list[str] = []
    for si, s in enumerate(sentences):
        dp = _definition_parts(s)
        if dp:
            term, d = dp
            if _norm(term) not in defs:
                defs[_norm(term)] = (si, term, d)
                def_pool.append(d)

    out: list[Question] = []
    used_stems: set[str] = set()   # сущности-ответы (по основе, без падежа)
    facts_by_sent: list[tuple[int, str, float, list]] = []
    for si, s in enumerate(sentences):
        sent_start = len(s) - len(s.lstrip("«\"'( "))
        facts: list[tuple[int, int, str, object]] = []  # (start,end,kind,payload)

        for m in _DATE_RE.finditer(s):
            facts.append((m.start(0), m.end(0), "date", m))
        for m in _YEAR_RE.finditer(s):
            facts.append((m.start(1), m.end(1), "year", m))
        for m in _NUMBER_RE.finditer(s):
            raw = m.group(1).strip()
            if raw:
                facts.append((m.start(1), m.end(1), "num", m))
        for m in _ENTITY_RE.finditer(s):
            ent = m.group(1).strip().strip("-")
            if _norm(ent) not in _ENTITY_BAN and \
                    not re.fullmatch(r"[IVXLCDM]+", ent):
                facts.append((m.start(1), m.end(1), "ent", m))
        # Информативность предложения: факты + позиция + глагол.
        rank = _sentence_rank(s, si, len(facts))
        # Факты интереснее по порядку: дата > год > сущность > число.
        prio = {"date": 0, "year": 1, "ent": 2, "num": 3}
        facts.sort(key=lambda f: (f[0], prio[f[2]]))
        facts.sort(key=lambda f: prio[f[2]])

        used_spans: list[tuple[int, int]] = []
        made = 0
        made_facts: list[tuple[int, int, str, object]] = []

        def free(span: tuple[int, int]) -> bool:
            return all(span[1] <= u[0] or span[0] >= u[1]
                       for u in used_spans)

        def _next_word(pos: int) -> str:
            m2 = re.match(r"\s*([а-яёa-z]+)", s[pos:], re.IGNORECASE)
            return m2.group(1).lower() if m2 else ""

        # Определение в начале предложения — прямой вопрос.
        dp = _definition_parts(s)
        if dp and len(def_pool) >= 4:
            term, d = dp
            tspan = (s.find(term), s.find(term) + len(term))
            ds = _def_distractors(d, def_pool, rng)
            if len(ds) == 3:
                person = _term_is_person(term)
                out.append(Question(
                    question=_def_question(term, rng), answer=d,
                    distractors=ds, explanation=s,
                    qtype="персона" if person else "термин",
                    difficulty=2, span_key=s[:60],
                    rank=rank + 0.4))
                used_spans.append(tspan)
                made += 1

        for start, end, kind, m in facts:
            if made >= 2 or not free((start, end)):
                continue
            if kind in {"year", "num", "date"}:
                # Число/год в диапазоне («456—457», «XII — XIII») или
                # десятилетие («2020-х», «1980-м») — cloze даёт обрывы.
                tail = s[end:end + 6]
                if re.match(r"\s*[—–-]\s*[0-9IVXLCDM]", tail):
                    continue            # край диапазона
                if re.match(r"-?(?:х|е|м|й|ых|ого)\b", tail):
                    continue            # «2020-х», «1980-м»
            if kind in {"year", "num"} and \
                    re.search(r"[0-9IVXLCDM]+\s*[—–-]\s*$",
                              s[max(0, start - 14):start]):
                continue                # второй элемент диапазона «N—M»
            # Дистрактор, дословно встречающийся в тексте вопроса,
            # бесплатно разоблачает себя («Квавар» внутри перечня).
            cloze = _cloze(s, start, end)
            cn = _norm(cloze)
            if kind == "date":
                raw = m.group(0)
                ds = [d for d in _date_distractors(raw, dates_pool, rng)
                      if _norm(d) not in cn]
                if len(ds) < 3:
                    continue
                out.append(Question(
                    question=cloze, answer=raw,
                    distractors=ds, explanation=s, qtype="дата",
                    difficulty=1, span_key=s[:60], rank=rank + 0.3))
            elif kind == "year":
                if _next_word(end) in _UNIT_AFTER:
                    continue  # «1642 метра» — величина, а не год
                year = int(m.group(1))
                ds = [d for d in _year_distractors(year, years_pool, rng)
                      if _norm(d) not in cn]
                if len(ds) < 3:
                    continue
                out.append(Question(
                    question=cloze, answer=str(year),
                    distractors=ds, explanation=s, qtype="дата",
                    difficulty=1, span_key=s[:60], rank=rank + 0.2))
            elif kind == "num":
                raw = m.group(1).strip()
                val = raw.replace("\u00a0", "").replace(" ", "")
                year_like = val.isdigit() and 1500 <= int(val) <= 2099
                if year_like and _next_word(end) not in _UNIT_AFTER:
                    continue  # это год — обрабатывается выше
                if len(val) < 2 and "." not in raw and "," not in raw:
                    continue  # слишком тривиальное число
                ds = [d for d in _num_distractors(raw, nums_pool, rng)
                      if _norm(d) not in cn]
                if len(ds) < 3:
                    continue
                out.append(Question(
                    question=cloze, answer=raw,
                    distractors=ds, explanation=s, qtype="число",
                    difficulty=2, span_key=s[:60], rank=rank))
            else:  # ent
                ent = m.group(1).strip().strip("-")
                words = ent.split()
                if _norm(ent) == title_norm or len(words) > 5:
                    continue
                if start <= sent_start and len(words) == 1:
                    continue  # одно слово в начале — может быть обычным
                if start <= sent_start and \
                        _norm(words[0]) in _SENT_START_BAN:
                    continue
                stem = _stem_last(ent)
                if len(stem) >= 4 and stem in used_stems:
                    continue  # тот же объект в другом падеже
                etype = _entity_type(ent, s, start)
                ds = [d for d in
                      _entity_distractors(ent, ents_pool, rng,
                                          want_type=etype)
                      if _norm(d) not in cn]
                if len(ds) < 3:
                    continue
                bonus = {"персона": 0.2, "место": 0.2}.get(etype, 0.0)
                out.append(Question(
                    question=_cloze(s, start, end), answer=ent,
                    distractors=ds, explanation=s, qtype=etype,
                    difficulty=3, span_key=s[:60], rank=rank + bonus))
                if len(stem) >= 4:
                    used_stems.add(stem)
            used_spans.append((start, end))
            made += 1
            made_facts.append((start, end, kind, m))
        if facts:
            facts_by_sent.append((si, s, rank, facts))

    # --- второй проход: «верно/неверно» (половина утверждений искажена)
    # и ввод ответа текстом по тем же фактам ---
    for si, s, rank, facts in facts_by_sent:
        stmt = s.rstrip(".!").strip()
        # Тире — признак определения или диапазона («X — это …»,
        # «I — II века»): как утверждение «верно/неверно» мутно.
        # Без глагола — именной обрезок, а не утверждение.
        nodash = re.sub(r"\d\s*[—–]\s*\d", "", stmt)
        if not (30 <= len(stmt) <= 260) or "—" in nodash \
                or "–" in nodash or not _has_verb(stmt):
            continue

        def _usable(f) -> bool:
            st, en, k, mm = f
            if k not in {"year", "num", "date"}:
                return True
            tail = s[en:en + 6]
            if re.match(r"\s*[—–-]\s*[0-9IVXLCDM]", tail) or \
                    re.match(r"-?(?:х|е|м|й|ых|ого)\b", tail):
                return False
            return not re.search(r"[0-9IVXLCDM]+\s*[—–-]\s*$",
                                 s[max(0, st - 14):st])

        usable = [f for f in facts if _usable(f)]
        # Ложные утверждения чередуются с истинными — гарантирует
        # присутствие обоих ответов при любом seed.
        tf_made = sum(1 for q in out if q.qtype == "верно/неверно")
        distort = tf_made % 2 == 0 and bool(usable)
        if usable:
            start, end, kind, m = usable[0]
            raw = (m.group(0) if kind == "date"
                   else m.group(1)).strip()
            statement = _tf_statement(
                s, start, end, kind, m, ents_pool, rng) \
                if distort else stmt
            if statement is None:
                statement = stmt
                distort = False
        else:
            statement, distort = stmt, False
        statement = statement.rstrip(".!").strip()
        if len(statement) <= 280:
            out.append(Question(
                question=f"Верно ли утверждение из статьи: «{statement}»",
                answer="Неверно" if distort else "Верно",
                distractors=["Верно" if distort else "Неверно"],
                explanation=s, qtype="верно/неверно",
                difficulty=2 if distort else 1, span_key=s[:60],
                rank=rank * 0.6))
        if usable and kind in {"ent", "year", "num", "date"} and \
                len(raw.split()) <= 5 and _norm(raw) != title_norm:
            out.append(Question(
                question=_cloze_text(s, start, end), answer=raw,
                distractors=[], explanation=s, qtype="текст",
                difficulty={"year": 2, "date": 2, "num": 2}.get(kind, 3),
                span_key=s[:60], rank=rank * 0.8))
    return out


def select_questions(
    candidates: list[Question],
    count: int,
    target_difficulty: float,
    type_weights: dict[str, float] | None = None,
) -> list[Question]:
    """Отбор викторины из кандидатов: веса типов и целевая сложность.

    score = 2·вес_типа − 0.4·|сложность − цель| + 0.4·rank;
    веса типов — внимание к слабым местам из адаптации, rank —
    информативность предложения-источника. Ограничения: ≤1 вопрос на
    предложение и ≤50% вопросов одного типа.
    """
    weights = type_weights or {}
    type_cap = max(2, round(count * 0.5))
    ranked = sorted(
        candidates,
        key=lambda q: -(2.0 * weights.get(q.qtype, 1.0)
                        - 0.4 * abs(q.difficulty - target_difficulty)
                        + 0.4 * q.rank))
    picked: list[Question] = []
    per_type: dict[str, int] = {}
    per_span: dict[str, int] = {}
    seen_q: set[str] = set()
    for q in ranked:
        key = _norm(q.question)
        if (key in seen_q or per_type.get(q.qtype, 0) >= type_cap
                or (q.span_key
                    and per_span.get(q.span_key, 0) >= 1)):
            continue
        seen_q.add(key)
        per_type[q.qtype] = per_type.get(q.qtype, 0) + 1
        per_span[q.span_key] = per_span.get(q.span_key, 0) + 1
        picked.append(q)
        if len(picked) >= count:
            break
    # Первым идёт вопрос с выбором ответа — вступительный формат
    # привычен и не ломает представление викторины.
    if picked and picked[0].format != "choice":
        for i, q in enumerate(picked):
            if q.format == "choice":
                picked.insert(0, picked.pop(i))
                break
    return picked


def generate_offline(
    title: str,
    text: str,
    count: int,
    target_difficulty: float,
    type_weights: dict[str, float] | None = None,
    rng: random.Random | None = None,
) -> list[Question]:
    """Полный офлайн-конвейер: кандидаты → отбор."""
    rng = rng or random.Random()
    cands = offline_candidates(title, text, rng)
    return select_questions(cands, count, target_difficulty, type_weights)


def options_for(question: Question, seed: int) -> list[str]:
    """Перемешанные варианты ответа (детерминированно по seed)."""
    if question.format == "bool":
        return list(BOOL_ANSWERS)
    if question.format == "text":
        return []
    opts = [question.answer] + list(question.distractors)
    random.Random(seed).shuffle(opts)
    return opts


def questions_as_llm_json(
    title: str,
    text: str,
    count: int,
    rng: random.Random | None = None,
) -> str:
    """JSON-массив вопросов в контракте LLM-генератора.

    Используется офлайн-ответом core/llm.py на промпт
    «составь вопросы по статье»: возвращает ту же схему
    {question, answer, distractors, explanation, type, difficulty},
    что и настоящая модель.
    """
    rng = rng or random.Random()
    # span_key в JSON не передаётся — дедуплицируем по предложению здесь.
    cands: list[Question] = []
    seen_spans: set[str] = set()
    for q in offline_candidates(title, text, rng):
        if q.span_key in seen_spans:
            continue
        seen_spans.add(q.span_key)
        cands.append(q)
        if len(cands) >= max(count + 4, 6):
            break
    items = [{
        "question": q.question,
        "answer": q.answer,
        "distractors": q.distractors,
        "explanation": q.explanation,
        "type": q.qtype,
        "difficulty": q.difficulty,
    } for q in cands]
    return json.dumps(items, ensure_ascii=False)

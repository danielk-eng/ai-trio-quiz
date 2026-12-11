import asyncio
import time

import pytest

from core.memory import MemoryStream


@pytest.fixture
def stream(tmp_path):
    s = MemoryStream(tmp_path / "mem.db")
    yield s
    s.close()


def test_add_and_all(stream):
    rid = stream.add("первая запись", type="fact", importance=8)
    assert rid == 1
    recs = stream.all()
    assert len(recs) == 1
    assert recs[0].text == "первая запись"
    assert recs[0].importance == 8


def test_importance_clamped(stream):
    rid = stream.add("x", importance=99)
    assert stream.all()[0].importance == 10


def test_retrieve_prefers_relevant(stream):
    old = time.time() - 100 * 3600  # старая запись
    stream.add("Пользователь любит рыбалку и реки", type="fact",
               importance=9, ts=old)
    stream.add("Сегодня шёл дождь", type="life", importance=3)
    stream.add("Обсуждали планы на выходные", type="dialog", importance=5)

    res = stream.retrieve("расскажи про рыбалку", k=2)
    assert res[0].text.startswith("Пользователь любит рыбалку")


def test_retrieve_recency_matters(stream):
    now = time.time()
    stream.add("старая новость про кошек", ts=now - 200 * 3600, importance=5)
    stream.add("свежая запись про кошек", ts=now - 1 * 3600, importance=5)
    res = stream.retrieve("кошки", k=1)
    assert res[0].text == "свежая запись про кошек"


def test_reflect_offline(stream):
    stream.add("Пользователь любит кошек", type="fact", importance=9)
    stream.add("Пользователь: у меня дома две кошки", type="dialog", importance=5)
    rec = asyncio.run(stream.reflect())  # без llm — офлайн-эвристика
    assert rec is not None
    assert rec.type == "reflection"
    assert "кошек" in rec.text or "тем" in rec.text


def test_reflect_empty(stream):
    assert asyncio.run(stream.reflect()) is None


def test_since_last_reflection(stream):
    stream.add("до", ts=time.time() - 10)
    stream.add("вывод", type="reflection", ts=time.time() - 5)
    stream.add("после", ts=time.time())
    recs = stream.since_last_reflection()
    assert [r.text for r in recs] == ["после"]

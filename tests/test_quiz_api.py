"""API-тесты приложения quiz через TestClient в офлайн-режиме.

Сеть не используется: wiki.fetch_trending и wiki.fetch_any подменены
на «нет сети», поэтому темы и фактура берутся из демо-фикстур.
"""

import json
import pytest
from fastapi.testclient import TestClient

from apps.quiz import wiki
from apps.quiz.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    async def no_net(*a, **kw):
        raise RuntimeError("no network")
    monkeypatch.setattr(wiki, "fetch_trending", no_net)
    monkeypatch.setattr(wiki, "fetch_any", no_net)
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app) as c:
        yield c


def _create_quiz(client, topic="Луна"):
    r = client.post("/api/quizzes", json={"topic": topic})
    assert r.status_code == 200, r.text
    return r.json()


def _answers_for(client, quiz_id, results_wanted="all_right"):
    """Подбирает ответы через /check: все верные или все неверные."""
    view = client.get(f"/api/quizzes/{quiz_id}").json()
    answers = []
    for q in view["questions"]:
        probe = client.post(f"/api/quizzes/{quiz_id}/check",
                            json={"index": q["i"], "chosen": None}).json()
        right = probe["answer"]
        answers.append(
            right if results_wanted == "all_right"
            else next((o for o in q["options"] if o != right),
                      "заведомо неверный ответ"))
    return answers


def test_health_offline(client):
    j = client.get("/api/health").json()
    assert j["status"] == "ok"
    assert j["llm"]["offline"] is True


def test_topics_demo_fallback(client):
    j = client.get("/api/topics").json()
    assert j["demo"] is True
    assert len(j["topics"]) == 8
    t = j["topics"][0]
    assert {"article", "title", "views", "rank", "interest"} <= set(t)


def test_create_quiz_offline(client):
    q = _create_quiz(client)
    assert q["generator"] == "offline"
    assert 5 <= len(q["questions"]) <= 8
    item = q["questions"][0]
    assert {"question", "options", "qtype"} <= set(item)
    assert "answer" not in item, "ответ не должен утекать в view"
    assert len(item["options"]) == 4


def test_check_endpoint(client):
    q = _create_quiz(client)
    item = q["questions"][0]
    r = client.post(f"/api/quizzes/{q['id']}/check",
                    json={"index": 0, "chosen": None}).json()
    assert r["correct"] is False
    assert r["answer"] in item["options"]


def test_submit_and_adaptation(client):
    q = _create_quiz(client, "Байкал")
    good = _answers_for(client, q["id"], "all_right")
    res = client.post(f"/api/quizzes/{q['id']}/submit",
                      json={"answers": good}).json()
    assert res["score"] == res["total"]
    assert res["difficulty_level"] > 0.5, "100% верных → сложность растёт"
    ad = client.get("/api/adaptation").json()
    signals = [e["signal"] for e in ad["journal"]]
    assert any("Байкал" in s for s in signals)
    assert ad["topics"][0]["topic"] == "байкал"
    # вторая викторина — все ответы неверные → сложность падает,
    # веса типов с ошибками растут
    q2 = _create_quiz(client, "Москва")
    bad = _answers_for(client, q2["id"], "all_wrong")
    res2 = client.post(f"/api/quizzes/{q2['id']}/submit",
                       json={"answers": bad}).json()
    assert res2["score"] == 0
    assert res2["difficulty_level"] < res["difficulty_level"]
    types = {t["type"]: t["weight"] for t in
             client.get("/api/adaptation").json()["types"]}
    assert any(w > 1.0 for w in types.values())


def test_topic_interest_orders_topics(client):
    before = client.get("/api/topics").json()["topics"]
    _create_quiz(client, "Луна")
    after = client.get("/api/topics").json()["topics"]
    assert after[0]["article"] == "Луна"
    assert after[0]["interest"] > 0.5
    skipped = [t for t in after if t["article"] != "Луна"]
    assert all(t["interest"] < 0.5 for t in skipped)


def test_history_and_result(client):
    q = _create_quiz(client, "Искусственный интеллект")
    good = _answers_for(client, q["id"], "all_right")
    client.post(f"/api/quizzes/{q['id']}/submit", json={"answers": good})
    h = client.get("/api/history").json()["quizzes"]
    assert len(h) == 1 and h[0]["attempts"] == 1 and h[0]["best"] == 1.0
    r = client.get(f"/api/quizzes/{q['id']}/result").json()
    assert r["score"] == r["total"]
    assert all(x["correct"] for x in r["results"])
    assert r["results"][0]["explanation"]


def test_unknown_quiz_and_bad_topic(client):
    assert client.get("/api/quizzes/999").status_code == 404
    r = client.post("/api/quizzes", json={"topic": "Нет такой статьи нигде"})
    assert r.status_code == 503


def test_topic_key_normalizes_underscores():
    """«Толстой,_Лев» и «Толстой, Лев» — один параметр интереса."""
    from apps.quiz.engine import topic_key
    assert topic_key("Толстой,_Лев_Николаевич") == \
        topic_key("Толстой, Лев Николаевич")
    assert topic_key("  Байкал  ") == "topic:байкал"


def test_underscored_topic_not_penalized_as_skipped(client):
    """Выбор темы по URL-ключу (с подчёркиваниями) — та же тема, что
    в кэше трендов с пробелами; «пропущена» ей не пишется."""
    _create_quiz(client, "Толстой,_Лев_Николаевич")
    topics = {t["topic"]: t["interest"]
              for t in client.get("/api/adaptation").json()["topics"]}
    tolstoy = {k: v for k, v in topics.items() if "толстой" in k}
    assert len(tolstoy) == 1, tolstoy
    assert next(iter(tolstoy.values())) > 0.5


def test_adaptation_reset(client):
    q = _create_quiz(client, "Луна")
    good = _answers_for(client, q["id"], "all_right")
    client.post(f"/api/quizzes/{q['id']}/submit", json={"answers": good})
    assert client.get("/api/adaptation").json()["difficulty_level"] > 0.5
    client.post("/api/adaptation/reset")
    ad = client.get("/api/adaptation").json()
    assert ad["difficulty_level"] == 0.5
    assert all(t["weight"] == 1.0 for t in ad["types"])
    assert all(t["interest"] == 0.5 for t in ad["topics"])
    assert any("сброс" in e["signal"] for e in ad["journal"])


def test_export_import_roundtrip(client):
    q = _create_quiz(client, "Луна")
    exported = client.get("/api/export").json()
    assert exported["app"] == "quiz" and exported["version"] == 1
    blob = json.loads(json.dumps(exported))

    client.post("/api/adaptation/reset")
    r = client.post("/api/import", json=blob)
    assert r.status_code == 200
    assert r.json()["imported"]["quizzes"] >= 1
    hist = client.get("/api/history").json()["quizzes"]
    assert q["id"] in [h["id"] for h in hist]


def test_import_invalid(client):
    r = client.post("/api/import", json={"version": 9, "app": "quiz"})
    assert r.status_code == 400

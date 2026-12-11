"""Тесты новых механик quiz: SM-2, типы вопросов, очки, лайфлайны, daily."""

import random

import pytest
from fastapi.testclient import TestClient

from apps.quiz import questions as Q
from apps.quiz import wiki
from apps.quiz.app import create_app
from apps.quiz.engine import sm2_step, score_quiz


@pytest.fixture
def client(tmp_path, monkeypatch):
    async def no_net(*a, **kw):
        raise RuntimeError("no network")
    monkeypatch.setattr(wiki, "fetch_trending", no_net)
    monkeypatch.setattr(wiki, "fetch_any", no_net)
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app) as c:
        yield c


def _create(client, topic="Луна", mode="normal"):
    r = client.post("/api/quizzes", json={"topic": topic, "mode": mode})
    assert r.status_code == 200, r.text
    return r.json()


def _submit(client, quiz, wanted, **kw):
    view = client.get(f"/api/quizzes/{quiz['id']}").json()
    answers = []
    for q in view["questions"]:
        probe = client.post(f"/api/quizzes/{quiz['id']}/check",
                            json={"index": q["i"], "chosen": None}).json()
        right = probe["answer"]
        answers.append(
            right if wanted == "right"
            else next((o for o in q["options"] if o != right),
                      "заведомо неверный ответ"))
    return client.post(f"/api/quizzes/{quiz['id']}/submit",
                       json={"answers": answers, **kw}).json()


# ----------------------------------------------------------------------
# Новые типы вопросов
# ----------------------------------------------------------------------

def test_new_question_types_generated():
    art = wiki.load_demo_article("Байкал")
    cands = Q.offline_candidates(art.title, art.text, random.Random(3))
    tf = [q for q in cands if q.qtype == "верно/неверно"]
    txt = [q for q in cands if q.qtype == "текст"]
    assert tf and txt
    assert any(q.answer == "Неверно" for q in tf), "ждём искажённые"
    assert any(q.answer == "Верно" for q in tf)
    for q in tf:
        assert q.format == "bool"
        assert set(Q.options_for(q, 1)) == {"Верно", "Неверно"}
    for q in txt:
        assert q.format == "text"
        assert Q.options_for(q, 1) == []


def test_text_answer_normalization():
    assert Q.text_match("река Ангара", "  Река   Ангара ")
    assert Q.text_match("Ангара", "ангара")
    assert Q.text_match("Байкал", "Байкал!")
    assert Q.text_match("ЮНЕСКО", "юнеско")
    assert Q.text_match("1996", "1996 ")
    assert Q.text_match("20 процентов", "20")          # числа
    assert Q.text_match("река Ангара", "Ангара")        # подмножество слов
    assert Q.text_match("Константин", "Константи")      # опечатка
    assert not Q.text_match("Ангара", "Волга")
    assert not Q.text_match("1996", "1997")
    assert not Q.text_match("Ангара", "")
    q = Q.Question(question="x", answer="ЮНЕСКО",
                   distractors=[], qtype="текст")
    assert Q.answer_correct(q, "юнеско")
    assert not Q.answer_correct(q, None)


def test_bool_answer_synonyms():
    q = Q.Question(question="Верно ли…", answer="Верно",
                   distractors=["Неверно"], qtype="верно/неверно")
    assert Q.answer_correct(q, "верно")
    assert Q.answer_correct(q, "да")
    assert not Q.answer_correct(q, "неверно")
    assert not Q.answer_correct(q, "нет")


def test_bool_and_text_via_api(client):
    quiz = _create(client, "Байкал")
    fmts = {q["format"] for q in quiz["questions"]}
    assert quiz["questions"][0]["format"] == "choice"
    r = client.post(f"/api/quizzes/{quiz['id']}/check",
                    json={"index": 0, "chosen": None}).json()
    assert r["correct"] is False


# ----------------------------------------------------------------------
# Очки и комбо
# ----------------------------------------------------------------------

def _q(n=1):
    return [Q.Question(question=f"q{i}", answer="a",
                       distractors=["b", "c"]) for i in range(n)]


def test_combo_multiplies_points():
    res = score_quiz(_q(4), ["a"] * 4)
    assert [r["points"] for r in res["results"]] == [100, 200, 300, 400]
    assert res["points"] == 1000 and res["best_combo"] == 4


def test_wrong_resets_combo_skip_preserves():
    res = score_quiz(_q(5), ["a", "x", None, "a", "a"], skips={2})
    pts = [r["points"] for r in res["results"]]
    assert pts == [100, 0, 0, 100, 200]
    assert res["best_combo"] == 2 and res["score"] == 3


def test_combo_cap_x5():
    res = score_quiz(_q(7), ["a"] * 7)
    assert res["results"][-1]["points"] == 500


def test_blitz_bonus_and_timeout():
    res = score_quiz(_q(2), ["a", "a"], times=[5.0, 20.0], mode="blitz")
    assert res["results"][0]["points"] > 100
    assert res["results"][1]["correct"] is False  # время вышло
    assert res["results"][1]["points"] == 0


def test_submit_returns_points_and_combo(client):
    quiz = _create(client, "Москва")
    res = _submit(client, quiz, "right")
    assert res["points"] >= 100 * res["total"]
    assert res["best_combo"] == res["total"]
    assert res["mode"] == "normal"


def test_blitz_mode_stored(client):
    quiz = _create(client, "Москва", mode="blitz")
    assert quiz["mode"] == "blitz" and quiz["blitz_seconds"] == 15


# ----------------------------------------------------------------------
# Лайфлайны
# ----------------------------------------------------------------------

def test_fifty_fifty(client):
    quiz = _create(client, "Луна")
    item = next(q for q in quiz["questions"] if q["format"] == "choice")
    r = client.post(f"/api/quizzes/{quiz['id']}/lifeline/fifty",
                    json={"index": item["i"]}).json()
    assert len(r["options"]) == 2
    probe = client.post(f"/api/quizzes/{quiz['id']}/check",
                        json={"index": item["i"], "chosen": None}).json()
    assert probe["answer"] in r["options"]


def test_skip_lifeline_in_submit(client):
    quiz = _create(client, "Луна")
    res = _submit(client, quiz, "right", skips=[0])
    assert res["results"][0]["skipped"] is True
    assert res["best_combo"] == res["total"] - 1


# ----------------------------------------------------------------------
# Повторение ошибок (SM-2)
# ----------------------------------------------------------------------

def test_sm2_intervals():
    ef, reps, iv = sm2_step(2.5, 0, 0, 4)
    assert reps == 1 and iv == 1.0
    ef, reps, iv = sm2_step(ef, reps, iv, 4)
    assert reps == 2 and iv == 6.0
    ef, reps, iv = sm2_step(ef, reps, iv, 4)
    assert reps == 3 and iv == round(6.0 * ef)
    ef, reps, iv = sm2_step(ef, reps, iv, 1)  # лапс
    assert reps == 0 and iv < 1.0
    assert ef >= 1.3


def test_review_cards_flow(client):
    quiz = _create(client, "Байкал")
    _submit(client, quiz, "wrong")
    due = client.get("/api/review").json()
    assert due["due"] >= 1 and due["total"] == due["due"]
    card = due["cards"][0]
    r = client.post(f"/api/review/{card['id']}/answer",
                    json={"chosen": "неправильно"}).json()
    assert r["correct"] is False
    assert r["reps"] == 0
    # верный ответ → интервал 1 день, карточка уходит из due
    probe = client.get("/api/review").json()  # ещё due после лапса? нет —
    # лапс отодвинул на 10 минут; карточка не в due
    card_id = card["id"]
    assert all(c["id"] != card_id for c in probe["cards"])


def test_review_correct_answer_advances(client):
    quiz = _create(client, "Байкал")
    _submit(client, quiz, "wrong")
    due = client.get("/api/review").json()
    card = due["cards"][0]
    view = client.get(f"/api/quizzes/{quiz['id']}").json()
    right = client.post(f"/api/quizzes/{quiz['id']}/check",
                        json={"index": card.get("i", 0),
                              "chosen": None})
    # находим правильный ответ через сохранённый вопрос
    import json as _j
    eng = client.app.state.engine
    row = eng._conn.execute(
        "SELECT question FROM review_cards WHERE id=?",
        (card["id"],)).fetchone()
    q = Q.Question.from_dict(_j.loads(row["question"]))
    r = client.post(f"/api/review/{card['id']}/answer",
                    json={"chosen": q.answer}).json()
    assert r["correct"] is True and r["reps"] == 1
    assert r["interval_days"] == 1.0


# ----------------------------------------------------------------------
# Викторина дня
# ----------------------------------------------------------------------

def test_daily_quiz_dedup(client):
    d1 = client.post("/api/daily", json={}).json()
    d2 = client.post("/api/daily", json={}).json()
    assert d1["id"] == d2["id"]
    assert d1["kind"] == "daily" and d1["day_key"]
    assert len(d1["questions"]) >= 5
    h = client.get("/api/daily/history").json()
    assert h["days"] and h["days"][0]["day"] == d1["day_key"]


# ----------------------------------------------------------------------
# Редактор и оценки
# ----------------------------------------------------------------------

def test_editor_delete_add_flag(client):
    quiz = _create(client, "Луна")
    n = len(quiz["questions"])
    view = client.post(f"/api/quizzes/{quiz['id']}/questions/0/flag").json()
    assert view["questions"][0]["flagged"] is True
    view = client.delete(f"/api/quizzes/{quiz['id']}/questions/0").json()
    assert len(view["questions"]) == n - 1
    view = client.post(f"/api/quizzes/{quiz['id']}/questions", json={
        "question": "Сколько спутников у Луны?",
        "answer": "один", "distractors": ["два", "три", "четыре"],
        "qtype": "факт"}).json()
    assert len(view["questions"]) == n
    assert view["questions"][-1]["question"] == "Сколько спутников у Луны?"


def test_regenerate_question(client):
    quiz = _create(client, "Байкал")
    old_q = quiz["questions"][1]["question"]
    view = client.post(
        f"/api/quizzes/{quiz['id']}/questions/1/regenerate").json()
    assert view["questions"][1]["question"] != old_q


def test_rate_question_moves_weights(client):
    quiz = _create(client, "Москва")
    before = {t["type"]: t["weight"] for t in
              client.get("/api/adaptation").json()["types"]}
    qtype = quiz["questions"][0]["qtype"]
    client.post(f"/api/quizzes/{quiz['id']}/questions/0/rate",
                json={"rating": -1})
    after = {t["type"]: t["weight"] for t in
             client.get("/api/adaptation").json()["types"]}
    assert after[qtype] < before[qtype]
    signals = [e["signal"] for e in
               client.get("/api/adaptation").json()["journal"]]
    assert any("оценка" in s for s in signals)


# ----------------------------------------------------------------------
# Статистика
# ----------------------------------------------------------------------

def test_stats_dashboard(client):
    quiz = _create(client, "Луна")
    _submit(client, quiz, "right")
    st = client.get("/api/stats").json()
    assert st["attempts"] == 1 and st["quizzes"] == 1
    assert st["by_type"] and st["by_topic"]
    assert st["days"] and st["days"][0]["attempts"] == 1
    assert st["best"]["combo"] >= 1


def test_image_hint_field(client):
    quiz = _create(client, "Байкал")
    assert quiz["image"].startswith("data:image/svg+xml")

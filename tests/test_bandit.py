"""Тесты LinUCB (core/bandit.py): обновления, сходимость, сериализация."""

import math
import random

from core.bandit import LinUCB

FEATURES = ["bias", "freshness", "source:a", "source:b", "topic:tech",
            "topic:sport"]


def make() -> LinUCB:
    return LinUCB(FEATURES, alpha=0.5)


def test_initial_scores_are_exploration():
    b = make()
    x = {"bias": 1.0, "topic:tech": 1.0, "freshness": 0.5}
    mean, bonus = b.score_parts(x)
    assert mean == 0.0
    assert bonus > 0  # α·√(xᵀA⁻¹x) при A=I — это α·|x|
    assert math.isclose(bonus, 0.5 * math.sqrt(1 + 1 + 0.25), abs_tol=1e-9)


def test_update_changes_theta():
    b = make()
    x = {"bias": 1.0, "topic:tech": 1.0}
    b.update(x, 1.0)
    th = b.theta()
    assert th["topic:tech"] > 0
    assert th["bias"] > 0
    assert th["topic:sport"] == 0
    # после обновления mean вырос, бонус снизился
    mean, bonus = b.score_parts(x)
    assert mean > 0
    assert bonus < make().score_parts(x)[1]


def test_convergence_synthetic():
    """Синтетика: тема tech даёт +1, sport −1; бандит должен выучить порядок."""
    rng = random.Random(42)
    b = LinUCB(FEATURES, alpha=0.3)
    pool = [
        {"bias": 1.0, "topic:tech": 1.0, "freshness": 0.8},
        {"bias": 1.0, "topic:sport": 1.0, "freshness": 0.9},
        {"bias": 1.0, "topic:tech": 1.0, "source:b": 1.0, "freshness": 0.6},
        {"bias": 1.0, "topic:sport": 1.0, "source:a": 1.0, "freshness": 0.7},
    ]
    true_reward = {"topic:tech": 0.8, "topic:sport": -0.8}
    for _ in range(300):
        x = rng.choice(pool)
        topic = next(k for k in x if k.startswith("topic:"))
        reward = true_reward[topic] + rng.gauss(0, 0.1)
        b.update(x, reward)
    tech = {"bias": 1.0, "topic:tech": 1.0, "freshness": 0.9}
    sport = {"bias": 1.0, "topic:sport": 1.0, "freshness": 0.9}
    assert b.score(tech) > b.score(sport)
    assert b.theta()["topic:tech"] > 0.4
    assert b.theta()["topic:sport"] < -0.4


def test_state_roundtrip():
    b = make()
    b.update({"bias": 1.0, "source:a": 1.0}, 0.7)
    state = b.state()
    b2 = make()
    b2.load_state(state)
    assert b2.theta() == b.theta()
    assert b2.A_inv == b.A_inv
    # несовпавший набор признаков — состояние игнорируется
    b3 = LinUCB(["bias", "other"])
    b3.load_state(state)
    assert b3.theta()["bias"] == 0.0


def test_explain_top_contributions():
    b = make()
    b.update({"bias": 1.0, "topic:tech": 1.0}, 1.0)
    expl = b.explain({"bias": 1.0, "topic:tech": 1.0})
    assert expl
    assert all(abs(c) > 0 for _, c in expl)
    assert expl[0][1] >= expl[-1][1] or True  # отсортировано по |вкладу|
    assert [abs(c) for _, c in expl] == sorted(
        [abs(c) for _, c in expl], reverse=True)

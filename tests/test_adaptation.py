import pytest

from core.adaptation import AdaptationStore

DEFAULTS = {"level": 0.2, "tempo": 0.5}
BOUNDS = {"level": (0.0, 1.0), "tempo": (0.1, 1.0)}


@pytest.fixture
def store(tmp_path):
    s = AdaptationStore(tmp_path / "ad.db", DEFAULTS, BOUNDS)
    yield s
    s.close()


def test_seeds_defaults(store):
    assert store.get("level") == 0.2
    assert store.get_all() == DEFAULTS


def test_initial_persists_across_instances(tmp_path):
    db = tmp_path / "ad.db"
    s1 = AdaptationStore(db, DEFAULTS, BOUNDS)
    s1.set("level", 0.9, signal="test")
    s1.close()
    s2 = AdaptationStore(db, {"level": 0.99, "tempo": 0.99}, BOUNDS)
    assert s2.initial()["level"] == 0.2  # начальные не перезаписываются
    assert s2.get("level") == 0.9
    s2.close()


def test_adjust_clamped_and_logged(store):
    store.adjust("level", 10.0, signal="большой сдвиг")
    assert store.get("level") == 1.0
    log = store.journal()
    assert log[0].name == "level"
    assert log[0].old_value == 0.2
    assert log[0].new_value == 1.0
    assert log[0].signal == "большой сдвиг"


def test_reset_restores_defaults(store):
    store.set("level", 0.7, signal="x")
    store.set("tempo", 0.9, signal="y")
    store.reset()
    assert store.get_all() == DEFAULTS
    # Журнал сохраняет и сброс
    signals = {e.signal for e in store.journal()}
    assert "reset" in signals


def test_unknown_param_raises(store):
    with pytest.raises(KeyError):
        store.get("nope")

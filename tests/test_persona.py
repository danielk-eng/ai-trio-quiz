import time

from core.persona import EmotionalState, PersonaCard


def test_persona_defaults_and_clamp():
    p = PersonaCard()
    assert p.name == "Мира"
    p.traits["humor"] = 1.7
    p.clamp_traits()
    assert p.traits["humor"] == 1.0


def test_persona_roundtrip():
    p = PersonaCard(name="Тест", traits={"humor": 0.9})
    p2 = PersonaCard.from_dict(p.to_dict())
    assert p2.name == "Тест"
    assert p2.traits["humor"] == 0.9
    assert "openness" in p2.traits  # недостающие черты — из дефолтов


def test_style_instructions_change_with_traits():
    warm = PersonaCard(traits={"warmth": 0.9, "humor": 0.9, "extraversion": 0.8})
    cold = PersonaCard(traits={"warmth": 0.1, "humor": 0.1, "extraversion": 0.1})
    assert "поддерживающая" in warm.style_instructions()
    assert "сдержанная" in cold.style_instructions()
    assert warm.style_instructions() != cold.style_instructions()


def test_emotion_apply_and_bounds():
    e = EmotionalState()
    e.apply(0.9, 0.9, now=time.time())
    assert e.valence <= 1.0 and e.arousal <= 1.0
    e.apply(-5.0, 0, now=time.time())
    assert e.valence == -1.0


def test_emotion_decays_to_baseline():
    e = EmotionalState(baseline_valence=0.2, baseline_arousal=0.35,
                       half_life_minutes=10)
    e.apply(0.8, 0.0)
    before = e.valence
    e.decay(now=e.updated_at + 10 * 60)  # одна полураспада
    assert abs(e.valence - (0.2 + (before - 0.2) / 2)) < 0.01


def test_describe_labels():
    e = EmotionalState(valence=0.7, arousal=0.2)
    assert "радостн" in e.describe()
    e = EmotionalState(valence=-0.8, arousal=0.7)
    assert "расстроен" in e.describe()

"""Линейный контекстный бандит LinUCB (Li et al., arXiv:1003.0146).

Реализация с общей (shared) моделью: одна матрица A и вектор b для всех
действий, контекст — признаки конкретного объекта (новости, оффера).
Оценка действия: mean = θᵀx, bonus = α·√(xᵀA⁻¹x), score = mean + bonus.

A⁻¹ поддерживается инкрементально формулой Шермана–Моррисона,
поэтому обновление и скоринг — O(d²), без внешних зависимостей.
Состояние сериализуется в JSON-словарь для хранения в SQLite.
"""

from __future__ import annotations

import math
from typing import Any


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class LinUCB:
    """LinUCB с общей моделью и признаками фиксированного размера."""

    def __init__(self, feature_names: list[str], alpha: float = 0.4) -> None:
        self.names = list(feature_names)
        self.d = len(self.names)
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        """A = I, b = 0 — «холодный» бандит, всё разведка."""
        self.A_inv = [
            [1.0 if i == j else 0.0 for j in range(self.d)]
            for i in range(self.d)
        ]
        self.b = [0.0] * self.d

    # ------------------------------------------------------------------
    # Признаки
    # ------------------------------------------------------------------

    def vector(self, features: dict[str, float]) -> list[float]:
        """Разрежённый dict признаков → плотный вектор по self.names."""
        return [float(features.get(n, 0.0)) for n in self.names]

    def _matvec(self, v: list[float]) -> list[float]:
        return [_dot(row, v) for row in self.A_inv]

    def theta_vec(self) -> list[float]:
        """θ = A⁻¹b — текущая оценка весов модели."""
        return self._matvec(self.b)

    def theta(self) -> dict[str, float]:
        return dict(zip(self.names, self.theta_vec()))

    def theta_norm(self) -> float:
        return math.sqrt(_dot(self.theta_vec(), self.theta_vec()))

    # ------------------------------------------------------------------
    # Скоринг
    # ------------------------------------------------------------------

    def score_parts(self, features: dict[str, float]) -> tuple[float, float]:
        """(mean, ucb_bonus): mean = θᵀx, bonus = α·√(xᵀA⁻¹x)."""
        x = self.vector(features)
        ainv_x = self._matvec(x)
        mean = _dot(self.b, ainv_x)          # θᵀx = bᵀA⁻¹x (A⁻¹ симметрична)
        var = max(0.0, _dot(x, ainv_x))
        return mean, self.alpha * math.sqrt(var)

    def score(self, features: dict[str, float]) -> float:
        mean, bonus = self.score_parts(features)
        return mean + bonus

    def explain(self, features: dict[str, float]) -> list[tuple[str, float]]:
        """Вклады θᵢ·xᵢ по признакам, по убыванию абсолютной величины."""
        x = self.vector(features)
        th = self.theta_vec()
        contrib = [(self.names[i], th[i] * x[i])
                   for i in range(self.d) if abs(th[i] * x[i]) > 1e-9]
        contrib.sort(key=lambda kv: -abs(kv[1]))
        return contrib

    # ------------------------------------------------------------------
    # Обучение
    # ------------------------------------------------------------------

    def update(self, features: dict[str, float], reward: float) -> None:
        """A += xxᵀ (через A⁻¹ по Шерману–Моррисону), b += r·x."""
        x = self.vector(features)
        ainv_x = self._matvec(x)
        denom = 1.0 + _dot(x, ainv_x)
        for i in range(self.d):
            row = self.A_inv[i]
            ai = ainv_x[i]
            for j in range(self.d):
                row[j] -= ai * ainv_x[j] / denom
        for i in range(self.d):
            self.b[i] += reward * x[i]

    # ------------------------------------------------------------------
    # Сериализация
    # ------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        return {"names": self.names, "alpha": self.alpha,
                "A_inv": self.A_inv, "b": self.b}

    def load_state(self, state: dict[str, Any]) -> None:
        names = state.get("names") or []
        if list(names) != self.names or state.get("alpha") is None:
            return  # набор признаков изменился — начинаем заново
        self.alpha = float(state["alpha"])
        self.A_inv = [[float(v) for v in row] for row in state["A_inv"]]
        self.b = [float(v) for v in state["b"]]

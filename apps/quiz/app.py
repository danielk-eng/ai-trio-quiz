"""FastAPI-приложение «Фабрика опросников»."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.env import load_env_file

from .engine import QuizEngine

STATIC_DIR = Path(__file__).parent / "static"


class QuizIn(BaseModel):
    topic: str = Field(min_length=1, max_length=120)
    mode: str = "normal"


class QuizStatusIn(BaseModel):
    status: str = Field(min_length=1, max_length=20)


class UpdateQuestionIn(BaseModel):
    question: str | None = Field(default=None, max_length=400)
    answer: str | None = Field(default=None, max_length=120)
    distractors: list[str] | None = Field(default=None, max_length=5)
    qtype: str | None = None
    explanation: str | None = Field(default=None, max_length=400)
    difficulty: int | None = Field(default=None, ge=1, le=3)


class SubmitIn(BaseModel):
    answers: list[str | None] = Field(max_length=30)
    times: list[float | None] | None = Field(default=None, max_length=30)
    skips: list[int] | None = Field(default=None, max_length=30)
    ratings: dict[str, int] | None = None
    lifelines: dict | None = None


class CheckIn(BaseModel):
    index: int = Field(ge=0)
    chosen: str | None = None


class IndexIn(BaseModel):
    index: int = Field(ge=0)


class RateIn(BaseModel):
    rating: int


class ReviewIn(BaseModel):
    chosen: str | None = None


class DailyIn(BaseModel):
    mode: str = "normal"


class ProfileIn(BaseModel):
    interests: list[str] = Field(default_factory=list, max_length=8)
    age_min: int | None = Field(default=None, ge=3, le=110)
    age_max: int | None = Field(default=None, ge=3, le=110)


class AddQuestionIn(BaseModel):
    question: str = Field(min_length=5, max_length=400)
    answer: str = Field(min_length=1, max_length=120)
    distractors: list[str] = Field(default_factory=list, max_length=5)
    qtype: str = "факт"
    explanation: str = Field(default="", max_length=400)
    difficulty: int = Field(default=2, ge=1, le=3)


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    load_env_file()

    engine = QuizEngine(data_dir or os.environ.get("QUIZ_DATA_DIR"))

    app = FastAPI(title="Фабрика опросников")
    app.state.engine = engine

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/api/health")
    def health() -> dict:
        llm = engine.llm
        return {
            "status": "ok",
            "llm": {"offline": llm.offline,
                    "model": "offline-stub" if llm.offline
                             else llm.settings.model,
                    "base_url": llm.settings.base_url},
            "trends": {"demo": engine._meta_get("demo") == "1",
                       "day": engine._meta_get("trend_day") or ""},
        }

    # ---------------- Темы ----------------

    @app.get("/api/topics")
    async def topics() -> dict:
        return await engine.trending()

    @app.post("/api/topics/refresh")
    async def topics_refresh() -> dict:
        return await engine.trending(force=True)

    @app.get("/api/personal-topics")
    async def personal_topics() -> dict:
        return await engine.personal_topics()

    # ---------------- Анкета читателя ----------------

    @app.get("/api/profile")
    def profile_get() -> dict:
        return engine.profile_view()

    @app.post("/api/profile")
    def profile_save(req: ProfileIn) -> dict:
        try:
            return engine.save_profile(req.model_dump())
        except ValueError as e:
            raise HTTPException(422, str(e))

    # ---------------- Викторины ----------------

    @app.post("/api/quizzes")
    async def quiz_create(req: QuizIn) -> dict:
        try:
            return await engine.create_quiz(req.topic, req.mode)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception as e:
            raise HTTPException(
                503, f"Не удалось получить статью: {str(e)[:200]}")

    @app.post("/api/quizzes/batch")
    async def quiz_batch(req: QuizIn) -> dict:
        """Набор из 5 опросников на тему: поэтапный статус каждого."""
        try:
            return await engine.create_quiz_batch(req.topic, req.mode)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/quizzes/{quiz_id}")
    def quiz_get(quiz_id: int, editor: bool = False) -> dict:
        try:
            return engine.quiz_view(quiz_id, editor=editor)
        except KeyError:
            raise HTTPException(404, "Викторина не найдена")

    @app.post("/api/quizzes/{quiz_id}/check")
    def quiz_check(quiz_id: int, req: CheckIn) -> dict:
        try:
            return engine.check(quiz_id, req.index, req.chosen)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/quizzes/{quiz_id}/submit")
    def quiz_submit(quiz_id: int, req: SubmitIn) -> dict:
        try:
            return engine.submit(quiz_id, req.answers, times=req.times,
                                 skips=req.skips, ratings=req.ratings,
                                 lifelines=req.lifelines)
        except KeyError:
            raise HTTPException(404, "Викторина не найдена")

    @app.get("/api/quizzes/{quiz_id}/result")
    def quiz_result(quiz_id: int) -> dict:
        try:
            return engine.result(quiz_id)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/history")
    def history() -> dict:
        return engine.history()

    # ---------------- Лайфлайны ----------------

    @app.post("/api/quizzes/{quiz_id}/lifeline/fifty")
    def lifeline_fifty(quiz_id: int, req: IndexIn) -> dict:
        try:
            return engine.fifty_fifty(quiz_id, req.index)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    # ---------------- Редактор викторины ----------------

    @app.delete("/api/quizzes/{quiz_id}/questions/{index}")
    def question_delete(quiz_id: int, index: int) -> dict:
        try:
            return engine.delete_question(quiz_id, index)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/quizzes/{quiz_id}/questions/{index}/regenerate")
    async def question_regenerate(quiz_id: int, index: int) -> dict:
        try:
            return await engine.regenerate_question(quiz_id, index)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/quizzes/{quiz_id}/questions/{index}/flag")
    def question_flag(quiz_id: int, index: int) -> dict:
        try:
            return engine.flag_question(quiz_id, index)
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/quizzes/{quiz_id}/questions/{index}/rate")
    def question_rate(quiz_id: int, index: int, req: RateIn) -> dict:
        try:
            return engine.rate_question(quiz_id, index, req.rating)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/quizzes/{quiz_id}/questions/{index}")
    def question_update(quiz_id: int, index: int,
                        req: UpdateQuestionIn) -> dict:
        """Исправление текста/ответа вопроса редактором."""
        try:
            return engine.update_question(
                quiz_id, index, req.model_dump(exclude_unset=True))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.post("/api/quizzes/{quiz_id}/status")
    def quiz_status(quiz_id: int, req: QuizStatusIn) -> dict:
        """Готовность к публикации: draft → in_review → ready."""
        try:
            return engine.set_status(quiz_id, req.status)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/quizzes/{quiz_id}/materials")
    def quiz_materials(quiz_id: int) -> dict:
        """Исходные материалы: статья, фрагменты-основания, провенанс."""
        try:
            return engine.quiz_materials(quiz_id)
        except KeyError:
            raise HTTPException(404, "Викторина не найдена")

    @app.post("/api/quizzes/{quiz_id}/questions")
    def question_add(quiz_id: int, req: AddQuestionIn) -> dict:
        try:
            return engine.add_question(quiz_id, req.model_dump())
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))

    # ---------------- Повторение (SM-2) ----------------

    @app.get("/api/review")
    def review_due() -> dict:
        return engine.review_due()

    @app.post("/api/review/{card_id}/answer")
    def review_answer(card_id: int, req: ReviewIn) -> dict:
        try:
            return engine.review_answer(card_id, req.chosen)
        except KeyError as e:
            raise HTTPException(404, str(e))

    # ---------------- Викторина дня ----------------

    @app.post("/api/daily")
    async def daily(req: DailyIn) -> dict:
        try:
            return await engine.daily(req.mode)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.get("/api/daily/history")
    def daily_history() -> dict:
        return engine.daily_history()

    # ---------------- Статистика ----------------

    @app.get("/api/stats")
    def stats() -> dict:
        return engine.stats()

    # ---------------- Адаптация ----------------

    @app.get("/api/adaptation")
    def adaptation() -> dict:
        return engine.adaptation_snapshot()

    @app.post("/api/adaptation/reset")
    def adaptation_reset() -> dict:
        return engine.reset_adaptation()

    @app.get("/api/export")
    def export() -> dict:
        return engine.export_state()

    @app.post("/api/import")
    def import_state(data: dict) -> dict:
        try:
            counts = engine.import_state(data)
        except (ValueError, TypeError, KeyError) as e:
            raise HTTPException(
                400, f"Некорректный файл импорта: {e}") from e
        return {"ok": True, "imported": counts}

    @app.get("/api/memory")
    def memory(limit: int = 50) -> dict:
        recs = engine.memory.all(limit=limit)
        return {"memory": [{"id": r.id, "text": r.text, "type": r.type,
                            "ts": r.ts, "importance": r.importance}
                           for r in recs]}

    return app

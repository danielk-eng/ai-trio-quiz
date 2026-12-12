"""OpenAI-совместимый клиент chat/completions для cloud.ru Foundation Models.

Особенности:
- всегда стриминг (stream=true, SSE): длинные нестриминговые запросы к
  Foundation Models обрываются, поэтому контент собирается из дельт;
- ретраи с экспоненциальным backoff на сетевых ошибках, 429 и 5xx;
- ключ берётся из env CLOUDRU_API_KEY и никогда не логируется;
- офлайн-фолбэк: без ключа клиент отвечает детерминированными шаблонами
  на русском (offline=True в ответе), чтобы прототипы работали без сети.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import zlib
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

DEFAULT_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_MODEL = "GigaChat/GigaChat-4-708B-A41"

_RETRYABLE_STATUS = {408, 409, 425, 429}


class LLMError(Exception):
    """Ошибка обращения к LLM после исчерпания ретраев или фатальный статус."""


@dataclass
class LLMSettings:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    timeout: float = 120.0
    max_retries: int = 3
    backoff_base: float = 1.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "LLMSettings":
        env = os.environ if env is None else env
        return cls(
            base_url=env.get("LLM_BASE_URL", DEFAULT_BASE_URL),
            model=env.get("LLM_MODEL", DEFAULT_MODEL),
            api_key=env.get("CLOUDRU_API_KEY") or None,
            timeout=float(env.get("LLM_TIMEOUT", "120")),
            max_retries=int(env.get("LLM_MAX_RETRIES", "3")),
        )


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    offline: bool = False
    model: str = ""


class LLMClient:
    def __init__(
        self,
        settings: LLMSettings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or LLMSettings.from_env()
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.timeout)
        )

    @property
    def offline(self) -> bool:
        return not self.settings.api_key

    async def close(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Публичный API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> LLMResponse:
        """Полный ответ модели (внутри — стриминг)."""
        if self.offline:
            return self._offline_response(messages)
        payload = self._payload(
            messages, temperature=temperature, max_tokens=max_tokens,
            tools=tools, tool_choice=tool_choice,
        )
        async def _consume(stream: AsyncIterator[dict[str, Any]]) -> LLMResponse:
            content_parts: list[str] = []
            tool_calls: dict[int, dict[str, Any]] = {}
            finish = None
            async for chunk in stream:
                for choice in chunk.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = tool_calls.setdefault(
                            tc.get("index", 0),
                            {"id": "", "type": "function",
                             "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
            return LLMResponse(
                content="".join(content_parts),
                tool_calls=[tool_calls[i] for i in sorted(tool_calls)],
                finish_reason=finish,
                offline=False,
                model=self.settings.model,
            )
        return await self._with_retries(payload, _consume)

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Итератор по текстовым дельтам ответа (для SSE-эндпоинтов UI)."""
        if self.offline:
            # В офлайне имитируем печать: отдаём ответ по кускам.
            text = self._offline_response(messages).content
            step = 8
            for i in range(0, len(text), step):
                yield text[i:i + step]
                await asyncio.sleep(0.02)
            return
        payload = self._payload(
            messages, temperature=temperature, max_tokens=max_tokens,
        )
        deltas: asyncio.Queue[str | None] = asyncio.Queue()

        async def _consume(stream: AsyncIterator[dict[str, Any]]) -> LLMResponse:
            content_parts: list[str] = []
            async for chunk in stream:
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                        await deltas.put(delta["content"])
            await deltas.put(None)
            return LLMResponse(content="".join(content_parts),
                               offline=False, model=self.settings.model)

        task = asyncio.create_task(self._with_retries(payload, _consume))
        try:
            while True:
                piece = await deltas.get()
                if piece is None:
                    break
                yield piece
        finally:
            if task.done() and not task.cancelled():
                exc = task.exception()
                if exc:
                    raise exc
            elif not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    # ------------------------------------------------------------------
    # HTTP и ретраи
    # ------------------------------------------------------------------

    def _payload(self, messages, *, temperature, max_tokens, tools=None,
                 tool_choice=None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        return payload

    async def _with_retries(self, payload, consume):
        """Запрос с экспоненциальным backoff. consume(stream) → LLMResponse."""
        url = f"{self.settings.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                return await self._stream_once(url, headers, payload, consume)
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                retryable = code in _RETRYABLE_STATUS or code >= 500
                if not retryable:
                    raise LLMError(
                        f"LLM вернул статус {code}: {e.response.text[:300]}"
                    ) from e
                last_error = e
            except (httpx.TransportError, asyncio.TimeoutError) as e:
                last_error = e
            if attempt < self.settings.max_retries:
                await asyncio.sleep(self.settings.backoff_base * (2 ** attempt))
        raise LLMError(f"LLM недоступна после ретраев: {last_error}") from last_error

    async def _stream_once(self, url, headers, payload, consume) -> LLMResponse:
        async def _aiter() -> AsyncIterator[dict[str, Any]]:
            async with self._http.stream(
                "POST", url, json=payload, headers=headers,
                timeout=self.settings.timeout,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        return
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        continue
        return await consume(_aiter())

    # ------------------------------------------------------------------
    # Офлайн-режим: контекстный детерминированный движок
    # ------------------------------------------------------------------
    #
    # Различаем типы промптов по системному сообщению:
    #   рефлексия        → частотное обобщение;
    #   «ответь числом»  → лексическая тональность;
    #   JSON-промпты     → валидный JSON нужной схемы (викторина/NLU);
    #   «суммируй»       → сжатый пересказ первых предложений;
    #   чат-персонаж     → ответ от лица персоны: анализ реплики,
    #                      извлечение фактов, шаблоны без повторов.

    def _offline_response(self, messages: list[dict[str, Any]]) -> LLMResponse:
        system = next((m.get("content", "") for m in messages
                       if m.get("role") == "system"), "")
        user_text = next((m.get("content", "") for m in reversed(messages)
                          if m.get("role") == "user"), "")
        if _is_reflection_prompt(system):
            content = _offline_reflection(messages)
        elif _is_sentiment_prompt(system):
            content = _offline_sentiment(user_text)
        elif _is_quiz_prompt(system, user_text):
            content = _offline_quiz_json(user_text)
        elif _is_event_prompt(system):
            content = _offline_event_json(user_text)
        elif _is_summary_prompt(system):
            content = _offline_summary(user_text)
        elif "json" in system.lower():
            content = "{}"          # прочий JSON-промпт: пустой, но валидный
        else:
            content = _offline_persona_reply(system, user_text, messages)
        return LLMResponse(content=content, offline=True,
                           model="offline-stub", finish_reason="stop")


def _extract_line(system: str, prefix: str) -> str | None:
    """Вытаскивает значение из строки системного промпта вида «Префикс: значение»."""
    m = re.search(rf"^{re.escape(prefix)}[^:：]*[:：]\s*(.+)$", system, re.MULTILINE)
    return m.group(1).strip().rstrip(".") if m else None


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _is_reflection_prompt(system: str) -> bool:
    return "рефлекс" in system.lower() or "обобщ" in system.lower()


def _is_sentiment_prompt(system: str) -> bool:
    low = system.lower()
    return ("тональност" in low or "оцени эмоциональную" in low) \
        and "числ" in low


def _is_quiz_prompt(system: str, user_text: str) -> bool:
    low = system.lower()
    if "json" not in low:
        return False
    return ("distractors" in low or "викторин" in low
            or "вопрос" in low and "question" in low
            or "тема статьи" in user_text.lower())


def _is_event_prompt(system: str) -> bool:
    low = system.lower()
    return "json" in low and ("weekdays" in low
                              or "календар" in low and "title" in low)


def _is_summary_prompt(system: str) -> bool:
    low = system.lower()
    return "суммир" in low or "резюм" in low \
        or ("абзац" in low and "новост" in low)


def _offline_sentiment(user_text: str) -> str:
    """Числовая оценка тональности для промптов «ответь только числом»."""
    from .text import lexical_sentiment
    return f"{lexical_sentiment(user_text):.2f}"


def _offline_summary(user_text: str) -> str:
    """Сжатый пересказ: первые 2-3 предложения без «воды»."""
    text = re.sub(r"\s+", " ", user_text).strip()
    if not text:
        return "Материала для резюме нет."
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
                 if len(s.strip()) > 3]
    if not sentences:
        return text[:280]
    out: list[str] = []
    total = 0
    for s in sentences[:3]:
        out.append(s)
        total += len(s)
        if total > 220 or len(out) == 3:
            break
    if len(out) == 1 and len(out[0]) > 280:
        # Одно очень длинное предложение — режем по клаузе.
        head = re.split(r"[,;—–] ", out[0], maxsplit=1)[0]
        out = [head + "."] if len(head) > 30 else [out[0][:280] + "…"]
    return " ".join(out)


def _offline_quiz_json(user_text: str) -> str:
    """JSON-массив вопросов викторины по тексту статьи из промпта."""
    from . import quizgen

    m_title = re.search(r"Тема статьи:\s*«([^»]+)»", user_text)
    title = m_title.group(1) if m_title else "статья"
    m_count = re.search(r"Составь\s+(\d+)", user_text)
    count = int(m_count.group(1)) if m_count else 5
    text = user_text.rsplit("\n\n", 1)[-1]
    try:
        content = quizgen.questions_as_llm_json(title, text, count)
    except Exception:
        content = "[]"
    if content == "[]":
        content = ('[{"question": "Продолжите фразу из статьи: «___»",'
                   ' "answer": "—", "distractors": ["?", "…", "~"],'
                   ' "explanation": "", "type": "факт", "difficulty": 1}]')
    return content


def _offline_event_json(user_text: str) -> str:
    """JSON события календаря по NL-фразе (через core.calparse)."""
    try:
        from .calparse import parse_event_text
    except Exception:
        return json.dumps({"title": user_text[:80], "date": None,
                           "time": None, "weekdays": None},
                          ensure_ascii=False)
    ev = parse_event_text(user_text)
    if ev is None:
        return json.dumps({"title": None, "date": None, "time": None,
                           "weekdays": None}, ensure_ascii=False)
    from datetime import datetime
    dt = datetime.fromtimestamp(ev.start_ts)
    return json.dumps({
        "title": ev.title,
        "date": dt.date().isoformat(),
        "time": dt.strftime("%H:%M"),
        "weekdays": ev.repeat_weekdays or None,
    }, ensure_ascii=False)


def _echo_fragment(user_text: str) -> str:
    """Короткая цитата начала сообщения для «живого» эха."""
    text = re.sub(r"\s+", " ", user_text).strip()
    if len(text) > 60:
        text = text[:60].rsplit(" ", 1)[0] + "…"
    return f" — «{text}»" if text else ""


def _offline_reflection(messages: list[dict[str, Any]]) -> str:
    """Детерминированная рефлексия: частотный анализ последних реплик."""
    from .text import content_words

    joined = " ".join(m.get("content", "") for m in messages
                      if m.get("role") in {"user", "assistant"})
    words = [w for w in content_words(joined) if len(w) > 3]
    freq: dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    top = sorted(freq, key=freq.get, reverse=True)[:5]  # type: ignore[arg-type]
    if not top:
        return "Пока мало материала для выводов — продолжаю наблюдать."
    return ("Замечаю, что в разговоре часто звучит: " + ", ".join(top) +
            ". Стоит учитывать это в общении.")


# ======================================================================
# Офлайн-чат от лица персоны
# ======================================================================

_VERBS_3_TO_1 = {
    "живёт": "живу", "работает": "работаю", "любит": "люблю",
    "учится": "учусь", "увлекается": "увлекаюсь", "занимается": "занимаюсь",
    "мечтает": "мечтаю", "пишет": "пишу", "рисует": "рисую",
    "читает": "читаю", "играет": "играю", "выращивает": "выращиваю",
    "смотрит": "смотрю", "слушает": "слушаю", "ходит": "хожу",
    "делает": "делаю", "готовит": "готовлю", "собирает": "собираю",
    "обожает": "обожаю", "ценит": "ценю", "знает": "знаю",
    "коллекционирует": "коллекционирую", "выигрывает": "выигрываю",
    "каталогизирует": "каталогизирую", "держит": "держу",
    "стримит": "стримлю", "фанатеет": "фанатею", "ненавидит": "ненавижу",
    "помогает": "помогаю", "продаёт": "продаю", "заваривает": "завариваю",
    "ведёт": "веду", "выгуливает": "выгуливаю", "лечит": "лечу",
    "учит": "учу",
}
_VERB_3_RE = re.compile(
    r"(?<![а-яё])(" + "|".join(
        w for w in sorted(_VERBS_3_TO_1, key=len, reverse=True)
        if _VERBS_3_TO_1[w] != w) + r")(?![а-яё])", re.IGNORECASE)

_MOOD_NEGATIVE = {"тревожное", "приглушённое", "расстроенное",
                  "подавленное", "возбуждённое"}
_MOOD_POSITIVE = {"радостное", "воодушевлённое", "бодрое",
                  "спокойно-довольное"}

_GREETING_RE = re.compile(
    r"\b(привет\w*|здравств\w*|добрый\s+(день|вечер)|доброе\s+утро|"
    r"доброго|хай|салют|hello|hi|hey|йо)\b", re.IGNORECASE)
_FAREWELL_RE = re.compile(
    r"\b(пока|до свидания|до встречи|спокойной ночи|доброй ночи|"
    r"прощай\w*|бай|увидимся|до завтра)\b", re.IGNORECASE)
_THANKS_RE = re.compile(r"\b(спасибо|благодар\w*|спс|thanks)\b",
                        re.IGNORECASE)


def _cut_clause(frag: str, limit: int = 60) -> str:
    """Обрезает фрагмент факта на границе клаузы и по длине."""
    frag = re.split(
        r",|;|\s+и\s+(?=я\s|у\s|мне\s|ещё|еще|\w+лю\b)"
        r"|\s+(?=я\s|мне\s|мой\s|моя\s|мои\s|у\s+меня|а\s+ещё|а\s+еще)",
        frag, maxsplit=1)[0]
    frag = frag.strip(" ,;.")
    if len(frag) > limit:
        frag = frag[:limit].rsplit(" ", 1)[0].strip(" ,;.")
    return frag


def _extract_user_facts(text: str) -> dict[str, str]:
    """Факты о собеседнике из его реплики (имя, город, вкусы, работа, возраст,
    питомцы, планы)."""
    facts: dict[str, str] = {}
    m = re.search(r"меня зовут\s+([А-ЯЁа-яёA-Za-z]+)", text, re.IGNORECASE) \
        or re.search(r"мо[ёе] имя\s+([А-ЯЁа-яёA-Za-z]+)", text, re.IGNORECASE)
    if m:
        facts["name"] = m.group(1).capitalize()
    m = re.search(
        r"(?:я\s+)?(?:живу|жив[её]л?а?|родом|переехал\w*)\s+(в|из)\s+"
        r"([А-ЯЁ][А-ЯЁа-яё-]+)", text)
    if m:
        facts["city"] = f"{m.group(1)} {m.group(2)}"  # «в Казани», «из Москвы»
    m = re.search(r"я\s+из\s+([А-ЯЁ][А-ЯЁа-яё-]+)", text)
    if m and "city" not in facts:
        facts["city"] = f"из {m.group(1)}"
    for pat, key in [
        (r"(?:я\s+)?(?:люблю|обожаю|увлекаюсь)\s+([^.,;!?]+)", "likes"),
        (r"мне нравится\s+([^.,;!?]+)", "likes"),
        (r"мой любим\w+\s+([^.,;!?]+)", "likes"),
        (r"(?:я\s+)?(?:работаю|учусь|подрабатываю|занимаюсь)\s+"
         r"([^.,;!?]+)", "job"),
    ]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            frag = _cut_clause(m.group(1))[:60]
            if frag:
                facts[key] = frag
    m = re.search(r"мне\s+(\d{1,3})\s*(?:лет|года?)\b", text,
                  re.IGNORECASE)
    if m:
        facts["age"] = m.group(1)
    m = re.search(r"у меня есть\s+([^.,;!?]{2,40})", text, re.IGNORECASE)
    if m:
        frag = _cut_clause(m.group(1), 40)
        if frag:
            facts["has"] = frag
    m = re.search(
        r"мо(?:его|ю|й)\s+(кота?|кошку|собаку|пса|пёс|хомяка|попугая|"
        r"крысу|черепаху|ёжика|ежа|кролика|рыбок)\s+зовут\s+"
        r"([А-ЯЁа-яёA-Za-z]+)", text, re.IGNORECASE)
    if m:
        facts["pet"] = f"{m.group(1).lower()} {m.group(2)}"
    m = re.search(
        r"(?:у меня|у нас)\s+(завтра|послезавтра|скоро|на этой неделе|"
        r"на днях|в выходные)\s+([^.,;!?]{3,40})", text, re.IGNORECASE)
    if m:
        frag = _cut_clause(m.group(2), 40)
        if frag:
            facts["plans"] = f"{m.group(1).lower()} {frag}"
    return facts


def _facts_from_memory(system: str) -> dict[str, str]:
    """Факты о пользователе из блока «Воспоминания» системного промпта."""
    facts: dict[str, str] = {}
    for line in re.findall(r"^\s*-\s*(.+)$", system, re.MULTILINE):
        for pat, key in [
            (r"Пользователя зовут\s+(\S+)", "name"),
            (r"Пользователь любит\s+(.+?)\.?$", "likes"),
            (r"Пользователю нравится\s+(.+?)\.?$", "likes"),
            (r"Пользователь живёт\s+(.+?)\.?$", "city"),
            (r"Пользователь работает\s+(.+?)\.?$", "job"),
            (r"Пользователь учится\s+(.+?)\.?$", "job"),
            (r"Пользователю\s+(\d+)\s+(?:лет|года?)", "age"),
            (r"Любимое у пользователя:\s*(.+?)\.?$", "likes"),
            (r"У пользователя есть\s+(.+?)\.?$", "has"),
            (r"Питомца пользователя зовут\s+(\S+)", "pet"),
            (r"Любимая тема собеседника:\s*(.+?)\.?$", "topic"),
        ]:
            m = re.search(pat, line.strip())
            if m and key not in facts:
                facts[key] = m.group(1).strip()
    return facts


def _news_headlines(system: str) -> list[tuple[str, str]]:
    """(заголовок, источник) из блока «Свежие новости» системного промпта."""
    out: list[tuple[str, str]] = []
    for m in re.finditer(r"^\s*-\s*«(.+?)»\s*—\s*(.+?)\s*$", system,
                         re.MULTILINE):
        out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def _last_life_event(system: str) -> str | None:
    """Последнее событие «[жизнь] …» из воспоминаний системного промпта."""
    events = [m.group(1).strip() for m in
              re.finditer(r"^\s*-\s*\[жизнь\]\s*(.+?)(?:\s*\((?:занятие|activity)[^)]*\))?\s*$",
                          system, re.MULTILINE)]
    return events[-1].rstrip(".") if events else None


def _bio_first_person(bio: str) -> str:
    """«Живёт в небольшом городе, работает …» → «живу …, работаю …».

    Глаголы 3-го лица заменяются в любом месте клаузы («по вечерам
    играет на гитаре» → «по вечерам играю на гитаре»).
    """
    return _VERB_3_RE.sub(
        lambda m: _VERBS_3_TO_1[m.group(1).lower()],
        bio.strip().rstrip("."))


_TOPIC_BAN = {
    "сейчас", "сегодня", "тебя", "меня", "сам", "сама", "что", "как",
    "делаешь", "занимаешься", "хочешь", "можешь", "быть", "говоришь",
    "думаешь", "знаешь", "сделал", "сделать", "могу", "может", "будет",
    "расскажи", "скажи", "ответь", "себе", "про", "помнишь",
    "почему", "зачем", "когда", "сколько", "какой", "какая", "какие",
    "чего", "кого", "кому", "интересно", "интересное", "новый",
    "нового", "новое", "другой", "другом", "если", "стоит",
}


def _topic_word(text: str) -> str:
    """Главное содержательное слово реплики (для «вопрос про …»)."""
    from .text import content_words, tokenize
    words = sorted(content_words(text), key=lambda w: -len(w))
    for w in words:
        for raw in tokenize(text):
            if raw.startswith(w) and raw not in _TOPIC_BAN:
                return raw
    return ""


def _pick(templates: list[str], salt: str,
          prev_norm: set[str],
          prev_sents: set[str] = frozenset()) -> str:
    """Детерминированный выбор шаблона без повторов в диалоге.

    Сначала — шаблоны, не встречавшиеся целиком и не повторяющие
    длинные предложения (например, вопрос «как проходит день?»)
    из недавних ответов; потом — любые новые; в крайнем случае —
    детерминированный по хешу.
    """
    h = zlib.crc32(salt.encode("utf-8"))
    n = len(templates)
    for i in range(n):
        t = templates[(h + i) % n]
        if _norm_text(t) not in prev_norm \
                and not _shares_sentence(t, prev_sents):
            return t
    for i in range(n):
        t = templates[(h + i) % n]
        if _norm_text(t) not in prev_norm:
            return t
    return templates[h % n]


def _shares_sentence(text: str, sent_set: set[str]) -> bool:
    for s in re.split(r"(?<=[.!?…])\s+", text):
        s = _norm_text(s).strip(" ,;:")
        if len(s) >= 12 and s in sent_set:
            return True
    return False


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _persona_likes(bio: str) -> str:
    """«Любит кофе и прогулки» из биографии → «кофе и прогулки»."""
    m = re.search(r"(?:любит|обожает|увлекается)\s+([^.,;]+)", bio,
                  re.IGNORECASE)
    return m.group(1).strip() if m else ""


# Реплики-напоминания о фактах пользователя: персонаж возвращается к
# известному ему («кстати, как там твой кот?»).
def _memory_callbacks(mem_facts: dict[str, str],
                      salt: str) -> list[str]:
    cbs: list[str] = []
    has = mem_facts.get("has")
    pet = mem_facts.get("pet")
    fem_animal = re.match(
        r"(собака|кошка|крыса|черепаха|змея|птица|мышь|лама)\b",
        (pet or has or "").lower())
    whose = "твоя" if fem_animal else "твой"
    if pet:
        cbs.append(f"Кстати, как там {whose} {pet}?")
    elif has:
        cbs += [f"Кстати, как там {whose} {has}?",
                f"Как поживает {whose} {has}?"]
    if mem_facts.get("likes"):
        cbs.append(
            f"Кстати, ты всё ещё увлекаешься {mem_facts['likes']}?")
    if mem_facts.get("plans"):
        cbs.append(f"Кстати, у тебя же {mem_facts['plans']} — как идёт?")
    if mem_facts.get("topic"):
        cbs.append(
            f"Кстати, что нового в теме «{mem_facts['topic']}»?")
    h = zlib.crc32((salt + "|cb").encode("utf-8"))
    return [cbs[h % len(cbs)]] if cbs else []


def _story_replies(system: str, activity: str, bio: str,
                   salt: str, prev_norm: set[str],
                   prev_sents: set[str]) -> str:
    """«Расскажи что-нибудь/историю» — эпизод из «жизни» персонажа."""
    event = _last_life_event(system)
    like = _persona_likes(bio)
    bio1 = _bio_first_person(bio).split(",", 1)[0] if bio else ""
    templates: list[str] = []
    if event:
        ev = event[0].lower() + event[1:]
        templates += [
            f"Слушай, был случай: {ev}. Обычная мелочь, а запомнилась. А что интересного у тебя?",
            f"Расскажу. Не так давно {ev}. Вот такие у меня будни. А у тебя что нового?",
            f"Из недавнего: {ev}. Жизнь идёт своим чередом. Расскажи что-нибудь своё теперь.",
        ]
    templates += [
        f"Ну вот, например: сейчас я {activity}, а между делом {('люблю ' + like) if like else bio1} — мелочь, а день украшает. Чем увлекаешься ты?",
        f"Могу рассказать про свой день: {activity}, а настроение — как у погоды за окном. Что рассказать поточнее?",
        (f"Скажу честно: {bio1} — вот и вся моя биография коротко. "
         "Хочешь, расскажу про сегодняшнее утро?") if bio1 else
        "Скажу честно: день как день — но тебе расскажу подробно, спрашивай.",
    ]
    return _pick(templates, salt + "|story", prev_norm, prev_sents)


def _mirror_reply(low: str, activity: str, bio: str,
                  system: str, name: str, uname_part: str,
                  salt: str, prev_norm: set[str],
                  prev_sents: set[str]) -> str:
    """«А ты что любишь?», «а ты?» — тот же вопрос к персонажу."""
    like = _persona_likes(bio)
    bio1 = _bio_first_person(bio) if bio else ""
    if re.search(r"кто ты|ты кто|о себе|про себя|сам-то кто|"
                 r"ты такая|ты такой", low):
        templates = [
            f"Я {name}" + (f" — {bio1}." if bio1 else ".")
            + f" Сейчас {activity}.",
            (f"{_cap(bio1)} — вот и вся я." if bio1 else f"Я {name}.")
            + " Что ещё хочешь узнать?",
        ]
        return _pick(templates, salt + "|mwho", prev_norm, prev_sents)
    if re.search(r"любишь|нравится|обожаешь|увлекаешься|любимый|любимая",
                 low):
        if like:
            templates = [
                f"Я? Обожаю {like}.{f' Вообще я {bio1.split(",", 1)[0]}.' if bio1 else ''} А что тебе нравится больше всего?",
                f"Из любимого — {like}.{f' Я вообще {bio1.split(",", 1)[0]}.' if bio1 else ''} А у тебя что?",
                f"Моё — {like}. Правда.{f' Ещё я {bio1.split(",", 1)[0]}.' if bio1 else ''} Расскажи, что любишь ты?",
            ]
        else:
            templates = [
                f"Я?{f' {bio1.capitalize()} — вот что я люблю.' if bio1 else ''} А ты что любишь?",
                f"Много всего.{f' Я {bio1}.' if bio1 else ''} А твоё любимое какое?",
            ]
        return _pick(templates, salt + "|mlike", prev_norm, prev_sents)
    if re.search(r"делаешь|занимаешься|поделываешь|чем ты", low):
        event = _last_life_event(system)
        ev_bit = f" Не так давно {event.lower()}." if event else ""
        templates = [
            f"Я? {activity.capitalize()}.{ev_bit} А ты чем занят?",
            f"{activity.capitalize()}, вот.{ev_bit} А у тебя как дела?",
        ]
        return _pick(templates, salt + "|mdo", prev_norm, prev_sents)
    if re.search(r"думаешь|считаешь|мнение", low):
        templates = [
            "Моё мнение? Всё не так однозначно, как кажется. Сначала твоё — а потом скажу своё.",
            "Интересно, что ты спрашиваешь. У меня есть мысль, но хочу сначала твою услышать.",
        ]
        return _pick(templates, salt + "|mthink", prev_norm, prev_sents)
    if re.search(r"как дела|как ты|настроение", low):
        templates = [
            f"У меня? {activity.capitalize()}, настроение ровное. А твоё?",
            f"Спасибо, что спросил{uname_part}. {activity.capitalize()} — день обычный, но хороший. А ты?",
        ]
        return _pick(templates, salt + "|mmood", prev_norm, prev_sents)
    templates = [
        f"У меня всё по-обычному{uname_part} — {activity}. Спасибо, что спросил.",
        f"Я в порядке, {activity}. А ты расскажи — что у тебя?",
        f"Всё хорошо! {activity.capitalize()}. А ты что имеешь в виду?",
    ]
    return _pick(templates, salt + "|mirror", prev_norm, prev_sents)


def _offline_persona_reply(
    system: str,
    user_text: str,
    messages: list[dict[str, Any]],
) -> str:
    """Ответ от лица персонажа: анализ реплики, факты, настроение,
    разнообразные шаблоны без повторов в диалоге."""
    from .text import lexical_sentiment, is_female_name, genderize

    name = _extract_line(system, "Имя") or "собеседник"
    bio = _extract_line(system, "Биография") or ""
    activity = _extract_line(system, "Сейчас я") or "болтаю с тобой"
    activity = activity.rstrip(".")
    mood = _extract_line(system, "Настроение") or ""
    mood = mood.split("(")[0].strip()
    traits = _extract_line(system, "Характер") or ""
    fem = is_female_name(name)

    prev_msgs = [m.get("content", "") for m in messages
                 if m.get("role") == "assistant"]
    prev_norm = {_norm_text(m) for m in prev_msgs}
    prev_sents: set[str] = set()
    for m in prev_msgs[-8:]:
        for s in re.split(r"(?<=[.!?…])\s+", m):
            s = _norm_text(s).strip(" ,;:")
            if len(s) >= 12:
                prev_sents.add(s)
    first_turn = not prev_msgs

    text = user_text.strip()
    low = text.lower()
    sentiment = lexical_sentiment(text)
    mem_facts = _facts_from_memory(system)
    new_facts = _extract_user_facts(text)
    facts = {**mem_facts, **new_facts}
    uname = facts.get("name")
    uname_part = f", {uname}" if uname else ""
    salt = f"{text}|{len(messages)}|{name}"

    is_greeting = bool(_GREETING_RE.search(low))
    is_farewell = bool(_FAREWELL_RE.search(low))
    is_thanks = bool(_THANKS_RE.search(low))
    is_question = "?" in text or bool(
        re.match(r"(?:а\s+)?(что|как|кто|где|когда|почему|зачем|"
                 r"сколько|какой|какая|какие|чей|есть ли)\b", low)) \
        or bool(re.match(r"(?:расскажи|скажи|ответь|интересно)\b", low))
    introduced = bool(new_facts)
    # Негатив про себя («мне плохо») → эмпатия; негатив в вопросе про
    # третьих лиц («почему люди ссорятся?») — всё ещё вопрос.
    personal_neg = sentiment < -0.3 and (
        "?" not in text
        or bool(re.search(r"\b(я|мне|меня|мой|моя|мои|мной|у меня)\b",
                          low)))
    exp_q = bool(re.search(
        r"(?:ты|вы)\s+(?:смотрела|смотрел|читала|читал|слушала|слушал|"
        r"играла|играл|пробовала|пробовал|была|был|ездила|ездил|"
        r"видела|видел|слышала|слышал|делала|делал)\b", low))
    mirror = bool(re.search(
        r"\bа (?:ты|у тебя|тебя|тебе|сама|сам)\b|\bты тоже\b|"
        r"\bа что ты\b|\bа ты\b", low))
    story_req = bool(re.search(r"\b(расскажи|поведай)\b", low)) and not \
        bool(re.search(r"(?:о|про)\s+себ|кто ты", low))
    news_req = bool(re.search(
        r"новост|что\s+(?:нового\s+в|случилось|происходит)|"
        r"что\s+в\s+городе|что\s+там\s+у\s+тебя|свежие\s+события|"
        r"что\s+по\s+новостям|городские\s+новости",
        low))
    silence = not re.search(r"[а-яёa-z0-9]", low) or \
        low.strip() in {"м", "мм", "ммм", "хм", "эм", "ээ", "а", "ну",
                        "ага", "угу", "и", "…"}
    anxious = bool(re.search(
        r"волну|беспоко|нервнич|пережива|экзамен|собеседован|дедлайн|"
        r"боюсь|страшно|паник|заик|сомневаюсь|неуверен", low))
    bored = bool(re.search(r"скучн|нечем заняться|нечего делать|"
                           r"развесели|развлеки|грустно мне", low))
    topic_change = bool(re.search(
        r"давай поговорим|сменим тему|другой теме|о чём-нибудь другом|"
        r"о другом", low))

    short = "отвечай кратко" in system or "немногослов" in traits
    verbose = "отвечай развёрнуто" in system
    moody = mood in _MOOD_NEGATIVE
    upbeat = mood in _MOOD_POSITIVE and not moody

    def like_ack(like: str | None) -> str:
        if not like:
            return ""
        like_l = like.lower().strip()
        variants = [
            f"{_cap(like)} — отличный вкус.",
            f"О, {like_l}! Солидарна.",
            f"{_cap(like_l)} — это по мне, зафиксирую.",
            f"Записала себе: любишь {like_l}.",
        ]
        return _pick(variants, salt + "|like", prev_norm, prev_sents)

    # --- приветствие ---
    if is_greeting and not is_farewell:
        act = f" Я сейчас {activity}." if activity else ""
        act2 = f" — {activity}" if activity else ""
        if introduced:
            ack = like_ack(facts.get("likes"))
            job = facts.get("job")
            extra = f" {_cap(job)} — звучит ответственно." if job else ""
            has = facts.get("has") or facts.get("pet")
            has_bit = (f" А {has} — это прелесть, запомню."
                       if has else "")
            if uname:
                templates = [
                    f"Привет, {uname}! Очень приятно познакомиться. {ack}{has_bit} Расскажи ещё — какой у тебя сегодня день?",
                    f"{uname}, привет! Рада знакомству.{extra}{has_bit} Чем ещё увлекаешься?",
                    f"Здравствуй, {uname}! {ack}{has_bit} Мне уже интересно, какой ты человек — рассказывай.",
                ]
            else:
                templates = [
                    f"Привет! {ack}{has_bit} Как тебя зовут, кстати?",
                    f"Привет-привет! {ack}{has_bit} Представишься?",
                ]
        elif uname:
            templates = [
                f"Привет, {uname}!{act} Как проходит твой день?",
                f"{uname}, привет! Рада тебя видеть. Что нового?",
                f"Привет, {uname}. Настроение у меня {mood or 'ровное'} — а у тебя как?",
                f"О, {uname}! Заходи. Я тут {activity}.",
            ]
        else:
            templates = [
                f"Привет! Я {name}{act2}. Как ты?",
                f"Привет-привет! Я {name}{act2}. Что у тебя нового?",
                f"Здравствуй! Я {name}{act2} — но для разговора отвлекусь. Как дела?",
                f"Привет! {name.capitalize()} на связи. Рассказывай, что у тебя?",
            ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- прощание ---
    elif is_farewell:
        templates = [
            f"Пока{uname_part}! Заглядывай — я {activity}.",
            f"До встречи{uname_part}! Буду ждать следующего разговора.",
            f"До скорого{uname_part}. Мне было приятно поболтать.",
            f"Пока-пока{uname_part}! Возвращайся, у меня ещё много историй.",
            f"Давай до связи{uname_part}. Хорошего тебе дня!",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- благодарность ---
    elif is_thanks:
        templates = [
            f"Всегда пожалуйста{uname_part}! Обращайся.",
            f"Не за что{uname_part}, мне приятно.",
            f"Пожалуйста{uname_part}! Рада, что помогла.",
            f"Да не за что{uname_part}. Приятно быть полезной.",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- «мне скучно» — лёгкий негатив: развлечь раньше эмпатии ---
    elif bored and sentiment > -0.6:
        reply = _story_replies(system, activity, bio, salt,
                               prev_norm, prev_sents)
        reply = _pick([
            "Скуку лечим! " + reply,
            "Тогда слушай. " + reply,
        ], salt + "|bored", prev_norm, prev_sents)

    # --- сильно негативное сообщение про себя: эмпатия важнее всего ---
    elif personal_neg and not anxious:
        templates = [
            f"Обнимаю{uname_part}. Расскажи, что случилось — я рядом и слушаю.",
            f"Мне жаль, что так{uname_part}. Хочешь поговорить об этом?",
            f"Понимаю, бывает тяжело{uname_part}. Я здесь — выкладывай.",
            f"Сочувствую{uname_part}. Что больше всего давит сейчас?",
            f"Это правда непросто{uname_part}. Поделишься подробностями — вместе разберёмся.",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- волнение/тревога: поддержка и ободрение ---
    elif anxious:
        plan = facts.get("plans") or mem_facts.get("plans")
        exam_bit = (f" У тебя же {plan} — ты справишься, серьёзно."
                    if plan else "")
        templates = [
            f"Понимаю волнение{uname_part} — это нормально.{exam_bit} Дыши глубже и расскажи, что именно тревожит?",
            f"Всё будет хорошо{uname_part}, честно.{exam_bit} Чем могу помочь — отвлечь или выслушать?",
            f"Ох{uname_part}, знакомое чувство — перед важным всегда бабочки.{exam_bit} Ты подготовлен лучше, чем думаешь.",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- молчание/пустая реплика ---
    elif silence:
        templates = [
            "Я на месте — загляни, когда захочется поболтать.",
            "Поняла, молчание — тоже ответ. Я тут, если что.",
            "Подожду. Пиши, когда появится что сказать.",
            f"Тихо сегодня{uname_part}… я рядом, если передумаешь.",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- просьба рассказать (история/что-нибудь интересное) ---
    elif story_req or bored or (topic_change and not exp_q):
        reply = _story_replies(system, activity, bio, salt,
                               prev_norm, prev_sents)
        if topic_change:
            reply = _pick([
                "С удовольствием сменю тему. " + reply,
                "Ладно, другая тема. " + reply,
            ], salt + "|topic", prev_norm, prev_sents)

    # --- зеркальный вопрос «а ты?» ---
    elif mirror:
        reply = _mirror_reply(low, activity, bio, system, name,
                              uname_part, salt, prev_norm, prev_sents)

    # --- новости города ---
    elif news_req:
        headlines = _news_headlines(system)
        if not headlines:
            templates = [
                "Новостная лента сейчас не грузится — загляну позже. "
                "А у тебя что нового?",
                "Пока не могу достать свежие новости — но как только "
                "получится, расскажу. Что интересует тебя?",
            ]
        else:
            place = (_extract_line(system, "Место жительства") or "")
            place = place.rstrip(".")
            place_bit = f" в {place}" if place else ""
            shown = headlines[:3]
            items = ", ".join(f"«{t}» ({s})" for t, s in shown)
            more = (f" Ещё {len(headlines) - 3} в ленте — могу "
                    "прислать." if len(headlines) > 3 else "")
            templates = [
                f"Вот что я видела{place_bit}: {items}.{more} "
                "Что из этого зацепило?",
                f"Свежее{place_bit}: {items}.{more} "
                "Можешь открыть по ссылке — расскажу, что думаю.",
                f"Лента не стоит на месте{place_bit}: {items}.{more} "
                "Какое событие обсуждаем?",
            ]
        reply = _pick(templates, salt + "|news", prev_norm, prev_sents)

    # --- вопросы ---
    elif is_question:
        if re.search(r"как тебя зовут|кто ты\b|тво[её] имя|ты кто", low):
            bio1 = _bio_first_person(bio).split(",", 1)[0] if bio else ""
            templates = [
                f"Я {name}" + (f" — {bio1}." if bio1 else ".")
                + " А ты уже представлялся?" if not uname else
                f"Я {name}" + (f" — {bio1}." if bio1 else "."),
                f"Меня зовут {name}. Рада, что мы знакомимся.",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"сколько тебе лет|твой возраст", low):
            templates = [
                "Мне столько, сколько нужно для хорошего разговора.",
                "Секрет. Скажем так: молодая душой.",
                "Достаточно, чтобы ценить и работу, и отдых.",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"что ты (?:обо мне )?(?:помнишь|знаешь|запомнил\w*)|"
                       r"ты помнишь|помнишь[^?!]{0,50}(?:что я|рассказыва|"
                       r"обо мне|меня)|кто я\b|что ты про меня|"
                       r"что ты знаешь обо мне", low):
            known: list[str] = []
            if uname:
                known.append(f"тебя зовут {uname}")
            if facts.get("job"):
                known.append(f"ты работаешь {facts['job']}")
            if facts.get("city"):
                c = facts["city"]
                known.append(f"живёшь {c}" if c.startswith("в ")
                             else f"ты {c}")
            if facts.get("age"):
                known.append(f"тебе {facts['age']}")
            if facts.get("likes"):
                known.append(f"любишь {facts['likes']}")
            if facts.get("has"):
                known.append(f"у тебя есть {facts['has']}")
            if facts.get("pet"):
                known.append(f"твой питомец — {facts['pet']}")
            if facts.get("plans"):
                known.append(f"у тебя {facts['plans']}")
            if facts.get("topic"):
                known.append(f"тебе интересна тема {facts['topic']}")
            if known:
                listing = ", ".join(known)
                templates = [
                    f"Помню, конечно{uname_part}: {listing}. Это всё из наших разговоров.",
                    f"Держу в голове{uname_part}: {listing}. Что-то ещё расскажешь?",
                    f"Конечно помню: {listing}. Не зря же я слушаю.",
                ]
            else:
                templates = [
                    "Пока почти ничего — только что познакомились. Расскажи о себе, я запомню.",
                    "Знаю пока немного. Поделись чем-нибудь о себе — я слушаю.",
                ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"(?:расскажи|скажи)\s+(?:мне\s+)?(?:о|про)\s+себ|"
                       r"кто ты такая|кто ты такой|а ты кто|"
                       r"ты кто такая|ты кто такой", low):
            bio1 = _bio_first_person(bio) if bio else ""
            templates = [
                f"Я {name}" + (f" — {bio1}." if bio1 else ".")
                + f" Сейчас {activity}. А ты что расскажешь?",
                f"{_cap(name)}, это я."
                + (f" Если коротко: {bio1}." if bio1 else "")
                + " Что ещё хочешь узнать?",
                (f"{_cap(bio1)} — вот и вся я." if bio1
                 else f"Я {name}.")
                + " А ты сам-то кто?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"(?:что|чем)\b[^.?]{0,30}\b(?:делаешь|делал\w*|"
                       r"занимаешься|занималась|занимался|занят\w*|"
                       r"поделываешь|поделывал\w*)|"
                       r"чем занимаешься|чем занималась|чем занят", low):
            event = _last_life_event(system)
            ev_bit = f" Не так давно {event.lower()}." if event else ""
            templates = [
                f"Сейчас {activity}.{ev_bit} А ты чем занят?",
                f"{_cap(activity)}.{ev_bit} А у тебя как день?",
                f"Я {activity}.{ev_bit} Расскажи, что у тебя?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"как (?:у тебя )?дела|как ты\b|как настроение|"
                       r"как жизнь|как прошёл|как проходит|как ты живёшь",
                       low):
            mood_part = mood or "ровное"
            act_part = f" — {activity}" if activity else ""
            templates = [
                f"Настроение {mood_part}{act_part}. А у тебя как?",
                f"Всё неплохо{act_part}. Как сам?",
                f"День обычный{act_part} — но разговор с тобой украшает. Как ты?",
                f"По-разному{act_part}. А ты как — всё в порядке?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"(?:где|откуда) ты|ты откуда|где (?:ты )?живёшь|"
                       r"в каком городе", low):
            m2 = re.search(r"жив[её]т?\s+в\s+([^,;.]+)", bio, re.IGNORECASE)
            where = m2.group(1).strip() if m2 else "небольшом городе"
            templates = [
                f"Я живу в {where}. А ты откуда будешь?",
                f"{_cap(where)} — там мой дом. А ты откуда?",
                f"Живу в {where}. А ты с каких краёв?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"ты любишь|нравится ли тебе|любишь ли|"
                       r"какой твой любимый|какая твоя любимая|"
                       r"а ты что любишь|ты что любишь", low):
            reply = _mirror_reply(low, activity, bio, system, name,
                                  uname_part, salt, prev_norm, prev_sents)
        elif exp_q:
            like = _persona_likes(bio)
            templates = [
                "Ещё нет, но уже в планах. Стоит того, как думаешь?",
                f"Не успеваю — {activity} забирает время. Расскажешь, стоит ли?",
                "Краем глаза видела! А тебе как — зашло?",
                (f"Пока нет. Мне ближе {like} — но за рекомендацию "
                 "спасибо, запомню." if like else
                 "Пока нет. Но за рекомендацию спасибо — запомню."),
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"посоветуй|дай совет|как мне|что мне делать|"
                       r"что делать|помоги|нужен совет", low):
            templates = [
                f"Мой совет прост{uname_part}: не гнаться за идеальным — сделай маленький шаг сегодня. Что именно тревожит?",
                "Я бы начала с главного и не усложняла. Расскажи подробнее — вместе разберёмся.",
                "Советы — дело неблагодарное, но: доверься себе и действуй понемногу. Что случилось-то?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        elif re.search(r"почему|зачем|когда|что будет|как думаешь|"
                       r"как считаешь|сколько", low):
            topic = _topic_word(text)
            t = f" про «{topic}»" if topic else ""
            templates = [
                f"Сложный вопрос{t}. Мне кажется, всё упирается в людей и обстоятельства — а ты сам что думаешь?",
                f"Хороший вопрос{t}. Я бы сказала: у всего есть причины, просто не все видны. А ты как считаешь?",
                f"Думаю{t}, ответа один-единственного нет. Но мне интересно, что привело тебя к этой мысли?",
                f"Не знаю наверняка{t}, но подозреваю — всё проще, чем кажется. А ты что думаешь?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)
        else:
            topic = _topic_word(text)
            t = f" про «{topic}»" if topic else ""
            templates = [
                f"Хороший вопрос{t}. Точного ответа у меня нет, но интересно, как ты сам это видишь?",
                f"Интересно, что ты спрашиваешь{t}. Я бы сказала — всё не так однозначно. А твоё мнение?",
                f"Хм, вопрос{t} заставляет подумать. Расскажи, что привело тебя к нему?",
                f"Не знаю наверняка{t}, но мне любопытна тема. Что ты думаешь?",
            ]
            reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- самопредставление без приветствия ---
    elif introduced:
        ack = like_ack(new_facts.get("likes"))
        city = new_facts.get("city")
        age = new_facts.get("age")
        has = new_facts.get("has") or new_facts.get("pet")
        parts = []
        if new_facts.get("name"):
            parts.append(_pick([
                f"Приятно познакомиться, {uname}!",
                f"Запомнила, {uname}.",
                f"Очень приятно, {uname}.",
            ], salt + "|intro", prev_norm, prev_sents))
        if ack:
            parts.append(ack)
        if city:
            parts.append(_pick([
                f"Поняла: живёшь {city}." if city.startswith("в ")
                else f"Родом {city} — любопытно.",
                f"{_cap(city)} — слышала, там красиво.",
            ], salt + "|city", prev_norm, prev_sents))
        if age:
            parts.append("Хороший возраст — всё интересное впереди.")
        if has:
            parts.append(_pick([
                f"А {has} — это прелесть, запомню.",
                f"У тебя есть {has} — отметила. Расскажешь подробнее?",
            ], salt + "|has", prev_norm, prev_sents))
        if new_facts.get("plans"):
            parts.append(_pick([
                f"Отметила: у тебя {new_facts['plans']}. Удачи заранее!",
                f"У тебя {new_facts['plans']} — держу кулаки.",
            ], salt + "|plans", prev_norm, prev_sents))
        if not parts:
            parts.append("Рассказывай ещё — мне важно тебя узнать.")
        parts.append(_pick([
            "Чем ещё увлекаешься?",
            "Что тебя радует последнее время?",
            "Расскажи, как проходит твой день?",
            "Что ещё о себе расскажешь?",
        ], salt + "|ask", prev_norm, prev_sents))
        reply = " ".join(p for p in parts if p)
        if mirror:
            reply += " " + _mirror_reply(
                low, activity, bio, system, name, uname_part,
                salt + "|m2", prev_norm, prev_sents)

    # --- радость пользователя ---
    elif sentiment > 0.4:
        echo = _echo_fragment(text)
        templates = [
            f"Здорово!{echo} — прямо радует. Расскажи подробнее?",
            f"Вот это настроение{echo}! У меня от такого аж светлее.",
            f"Класс{uname_part}!{echo} Люблю, когда у людей что-то выходит.",
            f"Отличные новости{echo}! Поделись ещё деталями?",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents)

    # --- обычное утверждение ---
    else:
        echo = _echo_fragment(text)
        mood_bit = f" У меня, к слову, {mood}." if mood and verbose else ""
        act_bit = f" Я сейчас {activity}." if activity and verbose else ""
        cb = ""
        cbs = _memory_callbacks(mem_facts, salt)
        if cbs and not first_turn and \
                zlib.crc32((salt + "|cb?").encode()) % 3 == 0:
            cb = " " + cbs[0]
        templates = [
            f"Понимаю, о чём ты{echo}.{mood_bit} Расскажи ещё — мне важно.",
            f"Слушаю тебя{echo}. Что ты чувствуешь по этому поводу?",
            f"Запомню это{echo}.{act_bit} Продолжай, мне интересно.",
            f"Принято{echo}. У тебя интересные мысли — что дальше?",
            f"Интересно{echo}. И что ты сам об этом думаешь?",
            f"Слышу тебя{echo}. Расскажи чуть больше?",
        ]
        reply = _pick(templates, salt, prev_norm, prev_sents) + cb

    # Род персоны и длина по характеру/промпту; стиль по настроению:
    # при приглушённом настроении — сухие короткие реплики без
    # восклицаний, на подъёме — восклицания и редкие эмодзи.
    reply = genderize(reply, feminine=fem)
    if short or moody:
        sentences = re.split(r"(?<=[.!?])\s+", reply)
        reply = " ".join(sentences[:2])
    if moody:
        reply = reply.replace("!", ".")
        # признание в настроении — не к репликам поддержки и прощания
        if not is_farewell and sentiment > -0.3:
            reply += _pick([
                f" (у меня сегодня {mood}, так что простишь лаконичность)",
                "",
            ], salt + "|mood", prev_norm)
    elif upbeat:
        # Эмодзи — редко и не к поддержке при грустном сообщении;
        # восклицание ставим только заменой финальной точки.
        if sentiment >= 0 \
                and zlib.crc32((salt + "|emo?").encode()) % 3 == 0 \
                and not re.search(r"[☀-➿\U0001f300-\U0001faff]", reply):
            reply += _pick([" 🙂", " ✨", " 😊"], salt + "|emoji",
                           prev_norm)
        if sentiment > -0.3 and "!" not in reply \
                and reply.endswith("."):
            reply = reply[:-1] + "!"
    return reply.strip()

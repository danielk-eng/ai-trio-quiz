"""Источник тем и фактуры: Wikipedia REST API.

- Тренды: pageviews top ru.wikipedia.org (mostviewed) за вчера/позавчера;
- фактура: /page/summary/<title> + полный текст через action API extracts;
- при недоступной сети — демо-набор из fixtures/ (демо-темы и тексты).
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx

from .config import (ARTICLE_TEXT_MAX, TOPICS_SHOW, TREND_DAYS_BACK,
                     WIKI_API_URL, WIKI_SUMMARY_URL, WIKI_TIMEOUT_SEC,
                     WIKI_TOP_URL, WIKI_USER_AGENT)

FIXTURES = Path(__file__).parent / "fixtures"
DEMO_TOPICS_FILE = FIXTURES / "demo_topics.json"
DEMO_ARTICLES_FILE = FIXTURES / "demo_articles.json"

# Нестатьевые префиксы пространств имён и служебные страницы.
_SKIP_PREFIXES = (
    "Заглавная_страница", "Special:", "Служебная:", "Википедия:", "Проект:",
    "Обсуждение", "Участник:", "Файл:", "Категория:", "Шаблон:", "Модуль:",
    "Портал:", "Portal:", "Main_Page", "MediaWiki:", "Справка:",
    "404", "Список_эпизодов",
)


@dataclass
class WikiArticle:
    article: str      # каноническое имя страницы (URL-ключ)
    title: str        # отображаемое название
    summary: str
    text: str         # полный экстракт (или summary, если полный недоступен)
    url: str
    demo: bool = False
    thumbnail: str = ""   # иллюстрация-подсказка (page summary thumbnail)


def _ok_article(name: str) -> bool:
    return not any(name.startswith(p) for p in _SKIP_PREFIXES)


async def fetch_trending(
    days_back: tuple[int, ...] = TREND_DAYS_BACK,
    timeout: float = WIKI_TIMEOUT_SEC,
) -> tuple[list[dict], str]:
    """Топ страниц ru.wikipedia за первый доступный день.

    Возвращает (темы, дата ISO). Бросает исключение при недоступности API.
    """
    errors: list[str] = []
    async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout), follow_redirects=True,
            headers={"User-Agent": WIKI_USER_AGENT}) as http:
        for back in days_back:
            d = date.today() - timedelta(days=back)
            url = WIKI_TOP_URL.format(year=d.year, month=d.month, day=d.day)
            try:
                resp = await http.get(url)
                resp.raise_for_status()
                items = resp.json().get("items") or []
                articles = items[0].get("articles", []) if items else []
                topics = [
                    {"article": a["article"],
                     "title": a["article"].replace("_", " "),
                     "views": int(a.get("views", 0)),
                     "rank": int(a.get("rank", 0))}
                    for a in articles if _ok_article(a.get("article", ""))
                ]
                if topics:
                    return topics[:TOPICS_SHOW], d.isoformat()
                errors.append(f"{d.isoformat()}: пустой список")
            except Exception as e:
                errors.append(f"{d.isoformat()}: {str(e)[:120]}")
    raise RuntimeError("Wikipedia mostviewed недоступен: " + "; ".join(errors))


async def fetch_article(article: str,
                        timeout: float = WIKI_TIMEOUT_SEC) -> WikiArticle:
    """Текст статьи: REST summary + полный экстракт через action API."""
    key = article.strip().replace(" ", "_")
    async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout), follow_redirects=True,
            headers={"User-Agent": WIKI_USER_AGENT}) as http:
        resp = await http.get(WIKI_SUMMARY_URL.format(
            title=urllib.parse.quote(key, safe="()'%,")))
        resp.raise_for_status()
        j = resp.json()
        title = j.get("title") or key
        summary = (j.get("extract") or "").strip()
        thumbnail = ((j.get("thumbnail") or {}).get("source") or "")
        url = ((j.get("content_urls") or {}).get("desktop") or {}).get("page") \
            or f"https://ru.wikipedia.org/wiki/{urllib.parse.quote(key)}"
        text = summary
        try:
            r2 = await http.get(WIKI_API_URL, params={
                "action": "query", "prop": "extracts", "explaintext": "1",
                "format": "json", "formatversion": "2", "redirects": "1",
                "titles": title, "exsectionformat": "plain"})
            r2.raise_for_status()
            pages = r2.json().get("query", {}).get("pages", [])
            if pages:
                extract = (pages[0].get("extract") or "").strip()
                if len(extract) > len(summary):
                    text = extract
                title = pages[0].get("title") or title
        except Exception:
            pass  # summary уже есть — этого достаточно
        if not text:
            raise RuntimeError(f"Статья «{article}» пуста или не найдена")
        return WikiArticle(article=article, title=title, summary=summary,
                           text=text[:ARTICLE_TEXT_MAX], url=url,
                           thumbnail=thumbnail)


async def fetch_any(article: str) -> WikiArticle:
    """Прямой вызов fetch_article (точка для мокапа в тестах)."""
    return await fetch_article(article)


async def search_titles(query: str, limit: int = 5,
                        timeout: float = WIKI_TIMEOUT_SEC) -> list[dict]:
    """Поиск статей Wikipedia по запросу (opensearch API, без ключа).

    Возвращает [{article, title, description}]; при недоступности сети
    бросает исключение — вызывающий код решает, есть ли фолбэк.
    """
    query = query.strip()
    if not query:
        return []
    async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout), follow_redirects=True,
            headers={"User-Agent": WIKI_USER_AGENT}) as http:
        resp = await http.get(WIKI_API_URL, params={
            "action": "opensearch", "search": query, "limit": limit,
            "namespace": "0", "format": "json", "formatversion": "2"})
        resp.raise_for_status()
        j = resp.json()
    if not isinstance(j, list) or len(j) < 3:
        return []
    titles = j[1] if isinstance(j[1], list) else []
    descs = j[2] if isinstance(j[2], list) else []
    out = []
    for i, t in enumerate(titles[:limit]):
        if not isinstance(t, str) or not _ok_article(t.replace(" ", "_")):
            continue
        out.append({
            "article": t.replace(" ", "_"),
            "title": t.replace("_", " "),
            "description": str(descs[i]) if i < len(descs) else "",
        })
    return out


# ----------------------------------------------------------------------
# Демо-фолбэк
# ----------------------------------------------------------------------

def load_demo_topics() -> tuple[list[dict], str]:
    data = json.loads(DEMO_TOPICS_FILE.read_text(encoding="utf-8"))
    return list(data["topics"]), str(data.get("day") or "")


def _demo_thumbnail(title: str) -> str:
    """Локальная «иллюстрация» для демо-статей — SVG с первой буквой."""
    letter = (title.strip() or "?")[0].upper()
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='200'>"
        "<rect width='320' height='200' fill='#e8dcc0'/>"
        "<rect x='6' y='6' width='308' height='188' fill='none' "
        "stroke='#8a7a55' stroke-width='2'/>"
        f"<text x='160' y='140' font-family='Georgia,serif' "
        f"font-size='120' fill='#5d4f33' text-anchor='middle'>{letter}"
        "</text></svg>")
    return ("data:image/svg+xml;base64,"
            + __import__("base64").b64encode(svg.encode()).decode())


def load_demo_article(article: str) -> WikiArticle | None:
    data = json.loads(DEMO_ARTICLES_FILE.read_text(encoding="utf-8"))
    want = article.strip().replace("_", " ").lower()
    for key, rec in data.items():
        if want in {key.lower(), rec["title"].lower()}:
            return WikiArticle(
                article=key, title=rec["title"], summary=rec["summary"],
                text=rec["text"], url=f"https://ru.wikipedia.org/wiki/"
                f"{urllib.parse.quote(key)}", demo=True,
                thumbnail=rec.get("thumbnail") or _demo_thumbnail(
                    rec["title"]))
    return None


async def gather_article(article: str) -> WikiArticle:
    """Статья из Wikipedia, иначе — из демо-фикстур."""
    try:
        return await asyncio.wait_for(fetch_any(article),
                                      timeout=WIKI_TIMEOUT_SEC + 5)
    except Exception:
        demo = load_demo_article(article)
        if demo is None:
            raise
        return demo

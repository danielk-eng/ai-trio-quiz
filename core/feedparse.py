"""Чистый парсинг RSS/Atom-лент (без сети и БД) — общий для приложений."""

from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime

_ATOM = "{http://www.w3.org/2005/Atom}"
_DC = "{http://purl.org/dc/elements/1.1/}"
_CONTENT = "{http://purl.org/rss/1.0/modules/content/}"
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass
class Article:
    guid: str
    source: str
    title: str
    link: str
    summary: str
    published: float
    categories: list[str] = field(default_factory=list)


def strip_html(text: str) -> str:
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", html.unescape(text or ""))).strip()


SUMMARY_MAX = 600


_READMORE_RE = re.compile(
    r"[\s.…]*(читать далее|read more|continue reading|подробнее)\s*$",
    re.IGNORECASE)


def truncate_text(text: str, max_len: int = SUMMARY_MAX) -> str:
    """Обрезает текст до max_len, никогда не разрывая слово:
    сначала ищет границу предложения, затем — последний пробел."""
    text = _WS_RE.sub(" ", text or "").strip()
    no_more = _READMORE_RE.sub("", text)
    if no_more != text:
        text = no_more.rstrip(" .…")
    if len(text) <= max_len:
        return text
    window = text[:max_len]
    for m in reversed(list(re.finditer(r"[.!?…](?=\s|$)", window))):
        if m.end() >= max_len * 0.6:
            return window[:m.end()].rstrip()
    sp = window.rfind(" ")
    if sp > 0:
        return window[:sp].rstrip(" ,;:—–-") + "…"
    return window.rstrip() + "…"


def parse_date(raw: str | None) -> float | None:
    """pubDate (RFC 822), ISO 8601 или dc:date → unix ts."""
    if not raw:
        return None
    raw = raw.strip()
    try:
        return parsedate_to_datetime(raw).timestamp()
    except (TypeError, ValueError):
        pass
    try:
        from datetime import datetime
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _text(elem: ET.Element | None) -> str:
    return (elem.text or "").strip() if elem is not None else ""


def _item_categories(item: ET.Element) -> list[str]:
    cats = []
    for c in item.findall("category"):
        t = _text(c) or c.get("term", "")
        if t:
            cats.append(t.strip())
    for c in item.findall(f"{_ATOM}category"):
        t = c.get("term") or c.get("label") or _text(c)
        if t:
            cats.append(t.strip())
    return cats


def _rss_items(root: ET.Element, source: str) -> list[Article]:
    arts = []
    for item in root.iter("item"):
        src_elem = item.find("source")
        src = _text(src_elem) or source
        link = _text(item.find("link")) or _text(item.find("guid"))
        guid = _text(item.find("guid")) or link
        summary = _text(item.find(_CONTENT + "encoded")) \
            or _text(item.find("description"))
        published = parse_date(_text(item.find("pubDate"))
                               or _text(item.find(_DC + "date")))
        title = strip_html(_text(item.find("title")))
        if not title or not guid:
            continue
        arts.append(Article(
            guid=f"{src}|{guid}", source=src, title=title, link=link,
            summary=truncate_text(strip_html(summary)),
            published=published or time.time(),
            categories=_item_categories(item)))
    return arts


def _atom_entries(root: ET.Element, source: str) -> list[Article]:
    arts = []
    for entry in root.iter(f"{_ATOM}entry"):
        link = ""
        for l in entry.findall(f"{_ATOM}link"):
            if l.get("rel", "alternate") == "alternate" and l.get("href"):
                link = l.get("href")
                break
        guid = _text(entry.find(f"{_ATOM}id")) or link
        summary = _text(entry.find(f"{_ATOM}summary")) \
            or _text(entry.find(f"{_ATOM}content"))
        published = parse_date(_text(entry.find(f"{_ATOM}published"))
                               or _text(entry.find(f"{_ATOM}updated")))
        title = strip_html(_text(entry.find(f"{_ATOM}title")))
        if not title or not guid:
            continue
        arts.append(Article(
            guid=f"{source}|{guid}", source=source, title=title, link=link,
            summary=truncate_text(strip_html(summary)),
            published=published or time.time(),
            categories=_item_categories(entry)))
    return arts


def parse_feed(data: bytes | str, source: str = "") -> list[Article]:
    """Разбор RSS 2.0 или Atom в список Article."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    root = ET.fromstring(data)
    if root.tag == f"{_ATOM}feed":
        return _atom_entries(root, source)
    return _rss_items(root, source)


def feed_title(data: bytes | str) -> str:
    """Заголовок самой ленты (<channel><title> / <feed><title>)."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""
    if root.tag == f"{_ATOM}feed":
        return strip_html(_text(root.find(f"{_ATOM}title")))
    return strip_html(_text(root.find("./channel/title")))


def normalize_title(title: str) -> str:
    """Нормализованный заголовок для дедупликации: нижний регистр,
    без пунктуации/мусора и типичных суффиксов источника после | / — //."""
    t = html.unescape(title or "").lower()
    t = re.split(r"\s[|/»—–-]\s|::", t)[0]  # хвосты «| Lenta.ru» и т.п.
    t = re.sub(r"[^0-9a-zа-яё]+", " ", t)
    return _WS_RE.sub(" ", t).strip()


def title_signature(title: str) -> frozenset[str]:
    """Множество значимых слов заголовка — сигнатура для fuzzy-дедупа."""
    from core.text import content_words
    return frozenset(content_words(title))


def titles_similar(a: str, b: str) -> bool:
    """Похожи ли заголовки: Jaccard по значимым словам ≥ 0.6
    (дубликаты из разных источников обычно различаются 1-2 словами)."""
    wa, wb = title_signature(a), title_signature(b)
    if not wa or not wb:
        return normalize_title(a) == normalize_title(b)
    return len(wa & wb) / len(wa | wb) >= 0.6



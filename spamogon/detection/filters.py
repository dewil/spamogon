"""Дешевые фильтры (п.4 лесенки): собирают сигналы, не выносят вердикт.

Чистые функции над нормализованным сообщением - тестируются без сети.
Результат передается в LLM как дополнительный контекст (FR-002).
"""

from __future__ import annotations

import re

from ..models import IncomingMessage, Signals

_LINK_RE = re.compile(r"(https?://|www\.|t\.me/)\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@[a-zA-Z0-9_]{3,}")
# Основные эмодзи-диапазоны Unicode (символы, пиктограммы, эмотиконы, доп. символы).
_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"  # symbols & pictographs, supplemental, extended-A
    "\U00002600-\U000027bf"  # misc symbols & dingbats
    "\U0001f1e6-\U0001f1ff"  # regional indicators (флаги)
    "]"
)


def extract_signals(msg: IncomingMessage, stopwords: list[str]) -> Signals:
    text = msg.text or ""
    lowered = text.lower()
    hits = [w for w in stopwords if w.lower() in lowered]
    return Signals(
        stopword_hits=hits,
        num_links=len(_LINK_RE.findall(text)),
        num_mentions=len(_MENTION_RE.findall(text)),
        num_emoji=len(_EMOJI_RE.findall(text)),
        media_only=msg.has_media and not text.strip(),
        forwarded_from_channel=msg.is_forward_from_channel,
        topic_name=msg.topic_name,
        author_name=msg.author_name or None,
        is_reply=msg.is_reply,
        reply_to_text=msg.reply_to_text or None,
        has_media=msg.has_media,
    )

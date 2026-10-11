"""Хранилище состояния: SQLite + WAL, один файл (FR-012).

Слой доступа к данным; вся бизнес-логика читает/пишет через него, а не через
голый SQL. Синхронный (sqlite3) - обращения локальны и быстры.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

from .models import BanIntent, Chat, PendingCaptcha, PendingQuarantine, User, UserStatus

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    chat_id    INTEGER PRIMARY KEY,
    topic_id   INTEGER NOT NULL,
    title      TEXT NOT NULL,
    watch      INTEGER NOT NULL DEFAULT 0,
    llm_prompt TEXT,
    action     TEXT NOT NULL DEFAULT 'ban'
);
CREATE TABLE IF NOT EXISTS users (
    chat_id   INTEGER NOT NULL,
    user_id   INTEGER NOT NULL,
    status    TEXT NOT NULL DEFAULT 'newcomer',
    msg_count INTEGER NOT NULL DEFAULT 0,
    muted     INTEGER NOT NULL DEFAULT 0,
    username  TEXT,
    PRIMARY KEY (chat_id, user_id)
);
CREATE TABLE IF NOT EXISTS stopwords (
    chat_id INTEGER NOT NULL,
    phrase  TEXT NOT NULL,
    PRIMARY KEY (chat_id, phrase)
);
CREATE TABLE IF NOT EXISTS pending_chats (
    chat_id INTEGER PRIMARY KEY,
    title   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ban_intents (
    chat_id    INTEGER NOT NULL,
    user_id    INTEGER NOT NULL,
    layer      TEXT,
    reason     TEXT NOT NULL DEFAULT '',
    message_id INTEGER NOT NULL DEFAULT 0,
    ts         REAL NOT NULL,
    PRIMARY KEY (chat_id, user_id)
);
CREATE TABLE IF NOT EXISTS pending_quarantines (
    chat_id        INTEGER NOT NULL,
    message_id     INTEGER NOT NULL,
    user_id        INTEGER NOT NULL,
    bot_message_id INTEGER NOT NULL,
    reason         TEXT    NOT NULL DEFAULT '',
    deadline_ts    REAL    NOT NULL,
    PRIMARY KEY (chat_id, message_id)
);

CREATE TABLE IF NOT EXISTS pending_captchas (
    chat_id     INTEGER NOT NULL,
    user_id     INTEGER NOT NULL,
    message_id  INTEGER NOT NULL,
    deadline_ts REAL    NOT NULL,
    PRIMARY KEY (chat_id, user_id)
);

CREATE TABLE IF NOT EXISTS topic_names (
    chat_id  INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    name     TEXT NOT NULL,
    PRIMARY KEY (chat_id, topic_id)
);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    user_id INTEGER,
    kind    TEXT NOT NULL,
    layer   TEXT,
    ts      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_chat_ts ON events (chat_id, ts);
"""


@dataclass
class _ApprovalGroup:
    threshold: int
    pending: int = 0
    blocked: bool = False
    allow_auto_approve: bool = True
    clean_credit: bool = False


class Storage:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        # FR-032: общий для всех Pipeline/vouch учет в рамках этого Storage.
        self._approval_groups: dict[tuple[int, int], _ApprovalGroup] = {}
        self._approval_tickets: dict[object, tuple[int, int]] = {}

    @classmethod
    def connect(cls, path: str) -> "Storage":
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        # Миграция существующей БД: колонка muted появилась после первого релиза;
        # CREATE TABLE IF NOT EXISTS её в старую таблицу не добавит.
        for ddl in (
            "ALTER TABLE users ADD COLUMN muted INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE users ADD COLUMN username TEXT",
            "ALTER TABLE chats ADD COLUMN action TEXT NOT NULL DEFAULT 'ban'",
            "ALTER TABLE chats ADD COLUMN captcha INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE chats ADD COLUMN cleanup INTEGER NOT NULL DEFAULT 0",
        ):
            try:
                conn.execute(ddl)
            except sqlite3.OperationalError as exc:
                # Сверка раунда 2: только повторная миграция безопасна.
                # Сбой БД не должен давать старт с неполной схемой.
                if "duplicate column name" not in str(exc).lower():
                    conn.close()
                    raise
        conn.commit()
        return cls(conn)

    def close(self) -> None:
        self._approval_tickets.clear()
        self._approval_groups.clear()
        self._conn.close()

    # --- chats -------------------------------------------------------------

    def add_chat(
        self, chat_id: int, topic_id: int, title: str, *, watch_default: bool = False
    ) -> None:
        # watch для нового чата берётся из watch_default; при повторном добавлении
        # COALESCE сохраняет уже выставленный оператором режим, а не сбрасывает его.
        self._conn.execute(
            "INSERT OR REPLACE INTO chats (chat_id, topic_id, title, watch, llm_prompt, action, cleanup) "
            "VALUES (?, ?, ?, "
            "COALESCE((SELECT watch FROM chats WHERE chat_id=?), ?), "
            "(SELECT llm_prompt FROM chats WHERE chat_id=?), "
            "COALESCE((SELECT action FROM chats WHERE chat_id=?), 'ban'), "
            "COALESCE((SELECT cleanup FROM chats WHERE chat_id=?), 0))",
            (chat_id, topic_id, title, chat_id, 1 if watch_default else 0, chat_id, chat_id, chat_id),
        )
        self._conn.commit()

    def get_chat(self, chat_id: int) -> Chat | None:
        row = self._conn.execute(
            "SELECT * FROM chats WHERE chat_id=?", (chat_id,)
        ).fetchone()
        return _chat(row)

    def get_chat_by_topic(self, topic_id: int) -> Chat | None:
        row = self._conn.execute(
            "SELECT * FROM chats WHERE topic_id=?", (topic_id,)
        ).fetchone()
        return _chat(row)

    def list_chats(self) -> list[Chat]:
        rows = self._conn.execute("SELECT * FROM chats ORDER BY chat_id").fetchall()
        return [_chat(r) for r in rows]

    def delete_chat(self, chat_id: int) -> None:
        self._conn.execute("DELETE FROM chats WHERE chat_id=?", (chat_id,))
        self._conn.execute("DELETE FROM topic_names WHERE chat_id=?", (chat_id,))
        self._conn.commit()

    def add_pending_quarantine(self, chat_id: int, message_id: int, user_id: int,
                               bot_message_id: int, reason: str, deadline_ts: float) -> None:
        """Записать окно апелляции (FR-024). Durable: рестарт не должен оставить
        подозрительное сообщение в чате навсегда - просроченные добивает проход."""
        self._conn.execute(
            "INSERT OR REPLACE INTO pending_quarantines "
            "(chat_id, message_id, user_id, bot_message_id, reason, deadline_ts) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, message_id, user_id, bot_message_id, reason, deadline_ts),
        )
        self._conn.commit()

    def get_pending_quarantine(self, chat_id: int, message_id: int) -> PendingQuarantine | None:
        row = self._conn.execute(
            "SELECT chat_id, message_id, user_id, bot_message_id, reason, deadline_ts "
            "FROM pending_quarantines WHERE chat_id=? AND message_id=?",
            (chat_id, message_id),
        ).fetchone()
        return _quarantine(row)

    def has_pending_quarantine(self, chat_id: int, message_id: int) -> bool:
        return self.get_pending_quarantine(chat_id, message_id) is not None

    def clear_pending_quarantine(self, chat_id: int, message_id: int) -> None:
        self._conn.execute(
            "DELETE FROM pending_quarantines WHERE chat_id=? AND message_id=?",
            (chat_id, message_id),
        )
        self._conn.commit()

    def list_expired_quarantines(self, now: float) -> list[PendingQuarantine]:
        rows = self._conn.execute(
            "SELECT chat_id, message_id, user_id, bot_message_id, reason, deadline_ts "
            "FROM pending_quarantines WHERE deadline_ts <= ?", (now,)
        ).fetchall()
        return [_quarantine(r) for r in rows]

    def set_cleanup(self, chat_id: int, on: bool) -> None:
        self._conn.execute(
            "UPDATE chats SET cleanup=? WHERE chat_id=?", (1 if on else 0, chat_id)
        )
        self._conn.commit()

    def set_captcha(self, chat_id: int, on: bool) -> None:
        self._conn.execute(
            "UPDATE chats SET captcha=? WHERE chat_id=?", (1 if on else 0, chat_id)
        )
        self._conn.commit()

    def add_pending_captcha(self, chat_id: int, user_id: int, message_id: int,
                            deadline_ts: float) -> None:
        """Записать ожидание капчи. Durable: рестарт не должен оставлять
        новичка в муте навсегда - недожатые капчи добивает reconcile."""
        self._conn.execute(
            "INSERT OR REPLACE INTO pending_captchas (chat_id, user_id, message_id, deadline_ts) "
            "VALUES (?, ?, ?, ?)",
            (chat_id, user_id, message_id, deadline_ts),
        )
        self._conn.commit()

    def has_pending_captcha(self, chat_id: int, user_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM pending_captchas WHERE chat_id=? AND user_id=?", (chat_id, user_id)
        ).fetchone()
        return row is not None

    def clear_pending_captcha(self, chat_id: int, user_id: int) -> None:
        self._conn.execute(
            "DELETE FROM pending_captchas WHERE chat_id=? AND user_id=?", (chat_id, user_id)
        )
        self._conn.commit()

    def list_expired_captchas(self, now: float) -> list[PendingCaptcha]:
        rows = self._conn.execute(
            "SELECT chat_id, user_id, message_id, deadline_ts FROM pending_captchas "
            "WHERE deadline_ts <= ?", (now,)
        ).fetchall()
        return [PendingCaptcha(r["chat_id"], r["user_id"], r["message_id"], r["deadline_ts"])
                for r in rows]

    def set_watch(self, chat_id: int, on: bool) -> None:
        self._conn.execute(
            "UPDATE chats SET watch=? WHERE chat_id=?", (1 if on else 0, chat_id)
        )
        self._conn.commit()

    def set_action(self, chat_id: int, action: str) -> None:
        """Действие на спам новичка: "ban" | "mute" (auto-mute)."""
        self._conn.execute(
            "UPDATE chats SET action=? WHERE chat_id=?", (action, chat_id)
        )
        self._conn.commit()

    def set_prompt(self, chat_id: int, text: str) -> None:
        self._conn.execute(
            "UPDATE chats SET llm_prompt=? WHERE chat_id=?", (text, chat_id)
        )
        self._conn.commit()

    # --- pending chats (бот добавлен в чат, но не привязан /addchat) --------

    def add_pending_chat(self, chat_id: int, title: str) -> None:
        """Запомнить чат, куда бота добавили, до вызова /addchat (US-001)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO pending_chats (chat_id, title) VALUES (?, ?)",
            (chat_id, title),
        )
        self._conn.commit()

    def list_pending_chats(self) -> list[tuple[int, str]]:
        rows = self._conn.execute(
            "SELECT chat_id, title FROM pending_chats ORDER BY chat_id"
        ).fetchall()
        return [(r["chat_id"], r["title"]) for r in rows]

    def remove_pending_chat(self, chat_id: int) -> None:
        self._conn.execute("DELETE FROM pending_chats WHERE chat_id=?", (chat_id,))
        self._conn.commit()

    def claim_pending_chat(self, chat_id: int) -> bool:
        """Атомарно забрать pending-чат: True - забрал именно этот вызов.

        Используется, чтобы два конкурентных /addchat не создали два топика
        (C-004): создаёт топик только тот вызов, кому DELETE удалил строку.
        """
        cur = self._conn.execute("DELETE FROM pending_chats WHERE chat_id=?", (chat_id,))
        self._conn.commit()
        return cur.rowcount == 1

    # --- users -------------------------------------------------------------

    def get_or_create_user(self, chat_id: int, user_id: int) -> User:
        row = self._conn.execute(
            "SELECT * FROM users WHERE chat_id=? AND user_id=?", (chat_id, user_id)
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO users (chat_id, user_id) VALUES (?, ?)", (chat_id, user_id)
            )
            self._conn.commit()
            return User(chat_id, user_id, UserStatus.NEWCOMER, 0)
        return _user(row)

    def begin_approval_check(
        self, chat_id: int, user_id: int, threshold: int, *, allow_auto_approve: bool = True
    ) -> object | None:
        """Отложить auto-approve до выхода всей группы уже начатых проверок."""
        if self.get_chat(chat_id) is None:
            return None
        if self.get_or_create_user(chat_id, user_id).status != UserStatus.NEWCOMER:
            return None
        key = (chat_id, user_id)
        group = self._approval_groups.get(key)
        if group is None:
            group = self._approval_groups[key] = _ApprovalGroup(threshold)
        group.threshold = max(group.threshold, threshold)
        group.allow_auto_approve = group.allow_auto_approve and allow_auto_approve
        group.pending += 1
        ticket = object()
        self._approval_tickets[ticket] = key
        return ticket

    def finish_approval_check(self, ticket: object | None, *, blocked: bool = False) -> bool:
        """Закрыть свой ticket один раз; True только при новой авто-промоции."""
        key = self._approval_tickets.pop(ticket, None)
        if key is None:
            return False
        group = self._approval_groups[key]
        group.blocked = group.blocked or blocked
        group.pending -= 1
        if group.pending:
            return False
        del self._approval_groups[key]
        if group.blocked or not group.allow_auto_approve or not group.clean_credit:
            return False
        # Только NEWCOMER: ручные решения и mute всегда имеют приоритет.
        with self._conn:
            cur = self._conn.execute(
                "UPDATE users SET status='approved' WHERE chat_id=? AND user_id=? "
                "AND status='newcomer' AND muted=0 AND msg_count>=?",
                (*key, group.threshold),
            )
        return cur.rowcount == 1

    def count_clean_message(self, chat_id: int, user_id: int, threshold: int) -> tuple[int, bool]:
        """Учесть чистое сообщение новичка. Возвращает (новый счетчик, approved?).

        Во время проверок FR-032 повышение откладывается; явный mute не снимается.
        """
        group = self._approval_groups.get((chat_id, user_id))
        try:
            self.get_or_create_user(chat_id, user_id)  # гарантируем строку
            # CASE не понижает APPROVED/BANNED; при ошибке записи credit нет.
            with self._conn:
                self._conn.execute(
                    "UPDATE users SET msg_count = msg_count + 1, "
                    "status = CASE WHEN status='newcomer' AND muted=0 "
                    "AND msg_count + 1 >= ? AND ? THEN 'approved' ELSE status END "
                    "WHERE chat_id=? AND user_id=?",
                    (threshold, group is None, chat_id, user_id),
                )
                row = self._conn.execute(
                    "SELECT msg_count, status FROM users WHERE chat_id=? AND user_id=?",
                    (chat_id, user_id),
                ).fetchone()
                result = row["msg_count"], row["status"] == UserStatus.APPROVED.value
        except Exception:
            if group is not None:
                group.blocked = True
            raise
        if group is not None:
            group.clean_credit = True
            group.threshold = max(group.threshold, threshold)
        return result

    def _set_status(self, chat_id: int, user_id: int, status: UserStatus) -> None:
        self.get_or_create_user(chat_id, user_id)
        self._conn.execute(
            "UPDATE users SET status=? WHERE chat_id=? AND user_id=?",
            (status.value, chat_id, user_id),
        )
        self._conn.commit()

    def set_topic_name(self, chat_id: int, topic_id: int, name: str) -> None:
        """Кэш имен топиков защищаемых форум-чатов (для LLM-контекста).

        Bot API не умеет "узнать имя топика по id" - имена собираются из
        служебных сообщений forum_topic_created/edited и reply на корень треда.
        Переименование топика - обычный upsert (forum_topic_edited).
        """
        self._conn.execute(
            "INSERT OR REPLACE INTO topic_names (chat_id, topic_id, name) VALUES (?, ?, ?)",
            (chat_id, topic_id, name),
        )
        self._conn.commit()

    def get_topic_name(self, chat_id: int, topic_id: int) -> str | None:
        row = self._conn.execute(
            "SELECT name FROM topic_names WHERE chat_id=? AND topic_id=?",
            (chat_id, topic_id),
        ).fetchone()
        return row["name"] if row is not None else None

    def remember_username(self, chat_id: int, user_id: int, username: str) -> None:
        """Запомнить username юзера для резолва @name в командах (R6).

        Username мог освободиться и достаться другому - отбираем его у прежнего
        владельца в этом чате, резолв всегда идет на последнего носителя.
        """
        self._conn.execute(
            "UPDATE users SET username=NULL "
            "WHERE chat_id=? AND username=? COLLATE NOCASE AND user_id!=?",
            (chat_id, username, user_id),
        )
        self._conn.execute(
            "UPDATE users SET username=? WHERE chat_id=? AND user_id=?",
            (username, chat_id, user_id),
        )
        self._conn.commit()

    def clear_username(self, chat_id: int, user_id: int) -> None:
        """Юзер снёс username - резолв @name не должен бить по нему (R6-fix)."""
        self._conn.execute(
            "UPDATE users SET username=NULL WHERE chat_id=? AND user_id=?",
            (chat_id, user_id),
        )
        self._conn.commit()

    def lookup_username(self, chat_id: int, username: str) -> int | None:
        row = self._conn.execute(
            "SELECT user_id FROM users WHERE chat_id=? AND username=? COLLATE NOCASE",
            (chat_id, username),
        ).fetchone()
        return row["user_id"] if row is not None else None

    def set_muted(self, chat_id: int, user_id: int, muted: bool) -> None:
        self._conn.execute(
            "UPDATE users SET muted=? WHERE chat_id=? AND user_id=?",
            (1 if muted else 0, chat_id, user_id),
        )
        self._conn.commit()

    def is_muted(self, chat_id: int, user_id: int) -> bool:
        row = self._conn.execute(
            "SELECT muted FROM users WHERE chat_id=? AND user_id=?", (chat_id, user_id)
        ).fetchone()
        return bool(row["muted"]) if row is not None else False

    def approve_user(self, chat_id: int, user_id: int) -> None:
        self._set_status(chat_id, user_id, UserStatus.APPROVED)

    def ban_user(self, chat_id: int, user_id: int) -> None:
        self._set_status(chat_id, user_id, UserStatus.BANNED)
        # Бан главнее мута: флаг чистим, иначе после разбана ложное "уже в муте".
        self._conn.execute(
            "UPDATE users SET muted=0 WHERE chat_id=? AND user_id=?", (chat_id, user_id)
        )
        self._conn.commit()

    def mark_banned(self, chat_id: int, user_id: int) -> bool:
        """Условно выставить BANNED: только если статус ещё не approved (B-002).

        Возвращает True, если запись прошла. Если админ approve-нул пользователя
        во время сетевого enforcement (delete/ban ушли в await), approved НЕ
        затирается - уважаем более позднее решение админа, а не старую ban-ветку.
        """
        self.get_or_create_user(chat_id, user_id)
        # Бан главнее мута (muted=0 тем же UPDATE) - см. ban_user.
        cur = self._conn.execute(
            "UPDATE users SET status=?, muted=0 WHERE chat_id=? AND user_id=? AND status!=?",
            (UserStatus.BANNED.value, chat_id, user_id, UserStatus.APPROVED.value),
        )
        self._conn.commit()
        return cur.rowcount == 1

    # --- durable ban intents (B-006) --------------------------------------

    def claim_ban_intent(
        self, chat_id: int, user_id: int, layer: str | None, reason: str, message_id: int,
        ts: float | None = None,
    ) -> bool:
        """Атомарно застолбить намерение забанить ДО обращения к Telegram.

        Возвращает True, если намерение застолбил именно этот вызов. Служит
        одновременно durable-намерением (B-006, переживает рестарт) и атомарным
        замком идемпотентности (B-003): при конкурентных spam-апдейтах одного
        новичка INSERT проходит лишь у одной корутины, остальные получают False
        и не банят повторно - даже когда Telegram-вызов между перечиткой статуса
        и записью BANNED уходит в сеть и уступает управление.
        """
        if ts is None:
            ts = time.time()
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO ban_intents "
            "(chat_id, user_id, layer, reason, message_id, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, user_id, layer, reason, message_id, ts),
        )
        self._conn.commit()
        return cur.rowcount == 1

    def record_ban_intent(
        self, chat_id: int, user_id: int, layer: str | None, reason: str, message_id: int,
        ts: float | None = None,
    ) -> None:
        """Безусловно записать намерение (для тестов/восстановления сценариев)."""
        if ts is None:
            ts = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO ban_intents "
            "(chat_id, user_id, layer, reason, message_id, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, user_id, layer, reason, message_id, ts),
        )
        self._conn.commit()

    def clear_ban_intent(self, chat_id: int, user_id: int) -> None:
        self._conn.execute(
            "DELETE FROM ban_intents WHERE chat_id=? AND user_id=?", (chat_id, user_id)
        )
        self._conn.commit()

    def list_ban_intents(self, older_than_ts: float | None = None) -> list[BanIntent]:
        """Намерения бана; older_than_ts - только созданные ДО этой метки (R2:
        grace-окно, чтобы runtime-reconcile не воевал с in-flight enforce)."""
        if older_than_ts is None:
            rows = self._conn.execute(
                "SELECT chat_id, user_id, layer, reason, message_id, ts FROM ban_intents ORDER BY ts"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT chat_id, user_id, layer, reason, message_id, ts FROM ban_intents "
                "WHERE ts <= ? ORDER BY ts",
                (older_than_ts,),
            ).fetchall()
        return [
            BanIntent(
                chat_id=r["chat_id"],
                user_id=r["user_id"],
                layer=r["layer"],
                reason=r["reason"],
                message_id=r["message_id"],
                ts=r["ts"],
            )
            for r in rows
        ]

    # --- stopwords ---------------------------------------------------------

    def add_stopword(self, chat_id: int, phrase: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO stopwords (chat_id, phrase) VALUES (?, ?)",
            (chat_id, phrase),
        )
        self._conn.commit()

    def del_stopword(self, chat_id: int, phrase: str) -> None:
        self._conn.execute(
            "DELETE FROM stopwords WHERE chat_id=? AND phrase=?", (chat_id, phrase)
        )
        self._conn.commit()

    def list_stopwords(self, chat_id: int) -> list[str]:
        rows = self._conn.execute(
            "SELECT phrase FROM stopwords WHERE chat_id=? ORDER BY rowid", (chat_id,)
        ).fetchall()
        return [r["phrase"] for r in rows]

    # --- events / stats ----------------------------------------------------

    def log_event(
        self,
        chat_id: int,
        user_id: int | None,
        kind: str,
        layer: str | None = None,
        ts: float | None = None,
    ) -> None:
        if ts is None:
            ts = time.time()
        self._conn.execute(
            "INSERT INTO events (chat_id, user_id, kind, layer, ts) VALUES (?, ?, ?, ?, ?)",
            (chat_id, user_id, kind, layer, ts),
        )
        self._conn.commit()

    def _stats_since(self, chat_id: int, since: float) -> dict:
        rows = self._conn.execute(
            "SELECT kind, layer, COUNT(*) AS n FROM events "
            "WHERE chat_id=? AND ts>=? GROUP BY kind, layer",
            (chat_id, since),
        ).fetchall()
        agg = {
            "checked": 0,
            "bans": 0,
            "bans_cas": 0,
            "bans_lols": 0,
            "bans_llm": 0,
            "unbans": 0,
            "watch_detects": 0,
            "hard_alerts": 0,
            "mutes": 0,
        }
        for r in rows:
            kind, layer, n = r["kind"], r["layer"], r["n"]
            if kind == "check":
                agg["checked"] += n
            elif kind == "ban":
                agg["bans"] += n
                if layer == "cas":
                    agg["bans_cas"] += n
                elif layer == "lols":
                    agg["bans_lols"] += n
                elif layer == "llm":
                    agg["bans_llm"] += n
            elif kind == "unban":
                agg["unbans"] += n
            elif kind == "watch_detect":
                agg["watch_detects"] += n
            elif kind == "hard_alert":
                agg["hard_alerts"] += n
            elif kind == "mute":
                agg["mutes"] += n
        return agg

    def stats(self, chat_id: int, now: float | None = None, window_days: int = 7) -> dict:
        if now is None:
            now = time.time()
        since = now - window_days * 24 * 3600
        return {
            "all": self._stats_since(chat_id, 0),
            "window": self._stats_since(chat_id, since),
        }


def _chat(row: sqlite3.Row | None) -> Chat | None:
    if row is None:
        return None
    return Chat(
        chat_id=row["chat_id"],
        topic_id=row["topic_id"],
        title=row["title"],
        watch=bool(row["watch"]),
        llm_prompt=row["llm_prompt"],
        action=row["action"] if "action" in row.keys() else "ban",
        captcha=bool(row["captcha"]) if "captcha" in row.keys() else False,
        cleanup=bool(row["cleanup"]) if "cleanup" in row.keys() else False,
    )


def _quarantine(row: sqlite3.Row | None) -> PendingQuarantine | None:
    if row is None:
        return None
    return PendingQuarantine(
        chat_id=row["chat_id"],
        message_id=row["message_id"],
        user_id=row["user_id"],
        bot_message_id=row["bot_message_id"],
        reason=row["reason"],
        deadline_ts=row["deadline_ts"],
    )


def _user(row: sqlite3.Row) -> User:
    return User(
        chat_id=row["chat_id"],
        user_id=row["user_id"],
        status=UserStatus(row["status"]),
        msg_count=row["msg_count"],
        username=row["username"] if "username" in row.keys() else None,
    )

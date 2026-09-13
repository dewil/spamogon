"""Тестовые дубли: gateway и инъектируемые проверки детекции."""

from __future__ import annotations

from spamogon.detection.ladder import BanlistHit
from spamogon.detection.llm import LlmVerdict
from spamogon.gateway import BanOutcome


class FakeGateway:
    def __init__(self, ban_ok=True, delete_ok=True, unban_ok=True, forward_ok=True,
                 ban_outcome=None, topic_ok=True):
        self.ban_ok = ban_ok
        self.delete_ok = delete_ok
        self.unban_ok = unban_ok
        self.forward_ok = forward_ok
        self.topic_ok = topic_ok
        # ban_outcome, если задан, важнее ban_ok - им тесты выражают flood (429).
        self.ban_outcome = ban_outcome
        self.mute_ok = True
        self.unmute_ok = True
        # R3: native-статус участника (chat_id, user_id) -> str; дефолт "member".
        self.member_status: dict[tuple[int, int], str] = {}
        self.deleted: list[tuple[int, int]] = []
        self.banned: list[tuple[int, int]] = []
        self.unbanned: list[tuple[int, int]] = []
        self.muted: list[tuple[int, int]] = []
        self.unmuted: list[tuple[int, int]] = []
        self.reports: list[dict] = []
        self.notices: list[dict] = []
        self.topic_messages: list[dict] = []
        # FR-023: сообщения в сам защищаемый чат (капча), с их message_id.
        self.chat_messages: list[dict] = []
        self._next_message_id = 1000
        self.created_topics: list[str] = []
        # US-001: чего не хватает боту в чате. По умолчанию прав достаточно;
        # None - проверить не удалось (ошибка Telegram).
        self.bot_rights_missing: dict[int, list[str] | None] = {}
        self.forwards: list[dict] = []
        self._next_topic_id = 1000

    async def delete_message(self, chat_id, message_id):
        self.deleted.append((chat_id, message_id))
        return self.delete_ok

    async def ban_member(self, chat_id, user_id):
        self.banned.append((chat_id, user_id))
        if self.ban_outcome is not None:
            return self.ban_outcome
        return BanOutcome.OK if self.ban_ok else BanOutcome.FORBIDDEN

    async def unban_member(self, chat_id, user_id):
        self.unbanned.append((chat_id, user_id))
        return self.unban_ok

    async def mute_member(self, chat_id, user_id):
        self.muted.append((chat_id, user_id))
        return self.mute_ok

    async def unmute_member(self, chat_id, user_id):
        self.unmuted.append((chat_id, user_id))
        return self.unmute_ok

    async def get_member_status(self, chat_id, user_id):
        return self.member_status.get((chat_id, user_id), "member")

    async def send_report(self, topic_id, text, unban_target=None):
        self.reports.append({"topic_id": topic_id, "text": text, "unban_target": unban_target})
        return self.topic_ok

    async def send_notice(self, topic_id, text):
        self.notices.append({"topic_id": topic_id, "text": text})

    async def forward_to_topic(self, topic_id, from_chat_id, message_id):
        self.forwards.append(
            {"topic_id": topic_id, "from_chat_id": from_chat_id, "message_id": message_id}
        )
        return self.forward_ok

    async def missing_bot_rights(self, chat_id):
        return self.bot_rights_missing.get(chat_id, [])

    async def create_topic(self, title):
        self.created_topics.append(title)
        self._next_topic_id += 1
        return self._next_topic_id

    async def send_chat_message(self, chat_id, text, buttons=None):
        self._next_message_id += 1
        self.chat_messages.append({"chat_id": chat_id, "text": text, "buttons": buttons,
                                   "message_id": self._next_message_id})
        return self._next_message_id

    async def send_topic_message(self, topic_id, text, buttons=None):
        self.topic_messages.append({"topic_id": topic_id, "text": text, "buttons": buttons})
        return self.topic_ok


def cas_result(value):
    # FR-026: прежний CAS-дубль теперь возвращает результат общего шага.
    async def f(uid):
        return BanlistHit(source="cas") if value else None

    return f


def llm_result(verdict):
    async def f(text, signals, system_prompt):
        return verdict

    return f


def spam(reason="реклама"):
    return llm_result(LlmVerdict(True, reason))


def ham():
    return llm_result(LlmVerdict(False, "ok"))


def llm_down():
    return llm_result(None)

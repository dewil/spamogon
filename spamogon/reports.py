"""Построение текстов отчетов и callback_data кнопок (чистые функции).

Тексты - для топика чата (US-004). Callback_data кодирует действие+цель кнопки;
парсинг/сборка тестируются без aiogram, сами кнопки собираются в handlers.
"""

from __future__ import annotations

from .models import BanIntent, IncomingMessage

_LAYER_LABEL = {"cas": "CAS", "lols": "lols", "llm": "LLM", "flood": "ФЛУД"}

# A-003: правка сообщения новичка перепроверяется, поэтому на одно сообщение
# приходит несколько похожих отчётов. Маркер отличает их от нового сообщения.
_EDIT_NOTE = "✏️ после правки сообщения"

# C-003: цитата обрезается, чтобы отчёт с заголовками влезал в лимит sendMessage
# (4096). Оставляем запас под заголовки/кнопки.
MAX_QUOTE_LEN = 3000
# Сколько цитируемого (чужого) сообщения показываем в отчете: нужен лишь
# ориентир, о чем шла речь.
MAX_REPLY_CTX_LEN = 150
# Причину пишет LLM, длина у нее ничем не ограничена, а в отчете она стоит ВЫШЕ
# контекста ответа и цитаты - при обрезке по лимиту Telegram (с конца) длинная
# причина вытесняла их целиком. Одна фраза в 300 знаков укладывается.
MAX_REASON_LEN = 300

# C-003: жёсткий предел Telegram на текст sendMessage. Даже после обрезки цитаты
# заголовки + разметка цитаты («> » на строку) могут перевалить лимит, поэтому
# итоговый текст отчёта дополнительно клампится по полной длине.
TELEGRAM_MAX_MESSAGE = 4096
_CLAMP_MARK = "\n[…отчёт обрезан]"


def _clamp(text: str, reserve: int = 0) -> str:
    """Гарантировать, что итоговый текст влезает в лимит Telegram (C-003).

    reserve - длина хвоста (напр. media-суффикс C-007), который будет дописан
    ПОСЛЕ обрезки; учитываем его в лимите, иначе text + суффикс перевалит 4096
    и Telegram отвергнет sendMessage (C-003×C-007).
    """
    limit = TELEGRAM_MAX_MESSAGE - reserve
    if len(text) <= limit:
        return text
    keep = max(0, limit - len(_CLAMP_MARK))
    return text[:keep] + _CLAMP_MARK


def message_link(chat_id: int, message_id: int) -> str | None:
    """Ссылка на сообщение в защищаемом чате, чтобы из отчета можно было перейти.

    Работает для супергрупп (id вида -100…): t.me/c/<id без -100>/<message_id>;
    ссылка открывается у участников чата. Для обычных групп и лички такой формы
    у Telegram нет - возвращаем None и молчим, а не выдаем нерабочий URL.
    """
    if not message_id:
        return None
    s = str(chat_id)
    if not s.startswith("-100") or len(s) <= 4:
        return None
    return f"https://t.me/c/{s[4:]}/{message_id}"


def _link_line(msg: IncomingMessage, link_message_id: int | None = None) -> str | None:
    """Строка со ссылкой. link_message_id перекрывает id сообщения - нужен
    флуду: вердикт про серию, а вести он должен на ПЕРВОЕ ее сообщение."""
    link = message_link(msg.chat_id, link_message_id or msg.message_id)
    return f"Ссылка: {link}" if link else None


def _identity(msg: IncomingMessage) -> str:
    if msg.author_username:
        return f"{msg.author_name} (@{msg.author_username}, id={msg.user_id})"
    return f"{msg.author_name} (id={msg.user_id})"


def _quote(text: str) -> str:
    body = text.strip() or "<без текста>"
    if len(body) > MAX_QUOTE_LEN:
        body = body[:MAX_QUOTE_LEN] + " […обрезано]"
    return "\n".join("> " + line for line in body.splitlines())


def _reason(reason: str) -> str:
    """Причина вердикта, укороченная до нормы (см. MAX_REASON_LEN)."""
    text = (reason or "").strip()
    if len(text) > MAX_REASON_LEN:
        return text[:MAX_REASON_LEN] + " […]"
    return text


def _reply_line(msg: IncomingMessage) -> str | None:
    """Строка контекста ответа (FR-025): без нее короткая реплика в отчете
    выглядит бессмысленной, и разбор ложняка упирается в поход в чат."""
    if not msg.is_reply:
        return None
    quoted = (msg.reply_to_text or "").strip()
    if not quoted:
        return "В ответ на: <сообщение без текста>"
    if len(quoted) > MAX_REPLY_CTX_LEN:
        quoted = quoted[:MAX_REPLY_CTX_LEN] + " […]"
    return "В ответ на: " + " ".join(quoted.splitlines())


def ban_report(msg: IncomingMessage, layer: str, reason: str, watch: bool,
               link_message_id: int | None = None) -> str:
    label = _LAYER_LABEL.get(layer, layer.upper())
    head = "👀 Обнаружен спам" if watch else "🚫 Бан"
    lines = [
        f"{head} [{label}]",
        f"Пользователь: {_identity(msg)}",
        f"Причина: {_reason(reason)}",
        _link_line(msg, link_message_id),
        _EDIT_NOTE if msg.is_edit else None,
        _reply_line(msg),
        "Сообщение:",
        _quote(msg.text),
    ]
    if watch:
        lines.append("watch: действий не было")
    return _clamp("\n".join(x for x in lines if x))


def reconcile_ban_report(intent: BanIntent) -> str:
    """Отчёт о добитом после рестарта бане (B-006b): с кнопкой разбана в handlers.

    Полного сообщения-нарушителя после рестарта нет (в намерении хранятся только
    слой/причина), поэтому отчёт компактный, но полноценный - с той же кнопкой
    разбана, что и обычный путь бана.
    """
    layer = intent.layer or ""
    label = _LAYER_LABEL.get(layer, layer.upper() if layer else "-")
    lines = [
        "🚫 Бан завершён после рестарта",
        f"Пользователь: id={intent.user_id}",
        f"Причина: {_reason(intent.reason) or '-'} [{label}]",
    ]
    return _clamp("\n".join(lines))


def report_forward(
    msg: IncomingMessage, reporter_name: str, *, approved: bool = False, suffix: str = ""
) -> str:
    """Текст жалобы /report в топик (US-009).

    PROD-1: при жалобе на approved-пользователя заголовок помечает это явно -
    жалоба не теряется, но админ видит, что цель ранее была одобрена.

    suffix - хвост (C-007: пометка о недостающем медиа-доказательстве), который
    дописывается ПОСЛЕ обрезки, но учитывается в лимите: обрезаем тело с запасом
    под суффикс, чтобы итог с суффиксом влезал в 4096 (C-003×C-007) и жалоба с
    кнопками не терялась.
    """
    head = (
        f"⚠️ Жалоба на approved-пользователя (от {reporter_name})"
        if approved
        else f"⚠️ Жалоба от {reporter_name}"
    )
    body = _clamp(
        "\n".join(
            [
                head,
                f"На пользователя: {_identity(msg)}",
                "Сообщение:",
                _quote(msg.text),
            ]
        ),
        reserve=len(suffix),
    )
    return body + suffix


def mute_action_report(msg: IncomingMessage, layer: str, reason: str,
                       link_message_id: int | None = None) -> str:
    """Отчёт auto-mute (действие чата "mute"): мут вместо бана, с эскалацией."""
    label = _LAYER_LABEL.get(layer, layer.upper() if layer else "-")
    lines = [
        f"🔇 Мут [{label}]",
        f"Пользователь: {_identity(msg)}",
        f"Причина: {_reason(reason)}",
        _link_line(msg, link_message_id),
        _EDIT_NOTE if msg.is_edit else None,
        _reply_line(msg),
        "Сообщение:",
        _quote(msg.text),
    ]
    return _clamp("\n".join(x for x in lines if x))


def veteran_alert(msg: IncomingMessage, phrase: str) -> str:
    """Алерт hard-фильтра на approved-пользователя (этап-2, фича 1).

    Не действие, а сигнал админу: старожил написал сообщение с hard-фразой.
    Кнопки бан/игнор собираются в pipeline (rban/rign, как у /report).
    """
    lines = [
        "⚠️ Hard-фильтр: подозрительное сообщение от approved-пользователя",
        f"Пользователь: {_identity(msg)}",
        f"Сработало: «{phrase}»",
        _link_line(msg),
        "Сообщение:",
        _quote(msg.text),
    ]
    return _clamp("\n".join(x for x in lines if x))


def flood_alert(msg: IncomingMessage, reason: str,
                link_message_id: int | None = None) -> str:
    """Алерт о флуде approved-пользователя (FR-018).

    Для старожила флуд - не приговор, а сигнал: бывает угнанный аккаунт или
    рейд, решает человек. Кнопки бан/мут/игнор собираются в pipeline.
    """
    lines = [
        "⚠️ Флуд от approved-пользователя",
        f"Пользователь: {_identity(msg)}",
        f"Сработало: {reason}",
        _link_line(msg, link_message_id),
        "Сообщение:",
        _quote(msg.text),
    ]
    return _clamp("\n".join(x for x in lines if x))


def cross_chat_notice(origin_title: str, user_id: int, *, manual: bool, watch: bool) -> str:
    """Уведомление в топик соседнего чата о кросс-чатовой реакции (FR-022).

    Ограничение не должно появляться молча: через месяц никто не вспомнит,
    откуда взялся мут. Поэтому в тексте - откуда прилетело и что сделано.
    """
    what = "забанен" if manual else "признан спамером"
    if watch:
        action = "watch: действий не было, чат в обучении"
    else:
        action = "здесь забанен" if manual else "здесь превентивно замучен"
    lines = [
        "🔗 Кросс-чат: реакция из другого чата",
        f"Пользователь: id={user_id}",
        f"Причина: {what} в чате «{origin_title}»",
        action,
    ]
    return _clamp("\n".join(lines))


def cross_chat_summary(acted, notified, failed) -> str | None:
    """Сводка в топик исходного чата: что случилось в остальных чатах."""
    if not (acted or notified or failed):
        return None
    lines = ["🔗 Кросс-чат:"]
    if acted:
        lines.append("ограничен в: " + ", ".join(acted))
    if notified:
        lines.append("сообщено (обучение): " + ", ".join(notified))
    if failed:
        lines.append("не удалось (нет прав): " + ", ".join(failed))
    return _clamp("\n".join(lines))


def quarantine_prompt(reason: str, window_s: float) -> str:
    """Реплика бота в самом чате: окно апелляции (FR-024)."""
    return _clamp(
        f"🤔 Похоже на спам ({reason}). Если это не так - нажмите кнопку, "
        f"иначе сообщение будет удалено через {int(window_s)} секунд.\n"
        f"Автор за себя нажать не может."
    )


def quarantine_vouched_notice(user_id: int, voucher_id: int) -> str:
    return _clamp(f"✅ Карантин снят: за сообщение id={user_id} вступился "
                  f"участник id={voucher_id}, сообщение оставлено.")


def quarantine_expired_notice(user_id: int, reason: str) -> str:
    return _clamp(f"🗑 Карантин истек: за сообщение id={user_id} никто не вступился, "
                  f"удалено. Причина подозрения: {_reason(reason)}.")


def quarantine_failed_notice(user_id: int, message_id: int) -> str:
    return _clamp(f"⚠️ Карантин не поставлен (не удалось отправить кнопку в чат): "
                  f"сообщение {message_id} от id={user_id} осталось без проверки.")


def vouch_cb(chat_id: int, message_id: int) -> str:
    return f"vch:{chat_id}:{message_id}"


def captcha_prompt(name: str, user_id: int, timeout_s: float) -> str:
    """Сообщение с кнопкой в самом чате (FR-023). Пишется для человека, а не
    для админа: он видит его среди обычных сообщений чата."""
    minutes = int(timeout_s // 60)
    return _clamp(
        f"👋 {name}, добро пожаловать!\n"
        f"Нажмите кнопку ниже, иначе через {minutes} мин бот удалит вас из чата "
        f"(зайти заново можно по той же ссылке)."
    )


def captcha_kick_notice(user_id: int) -> str:
    """Уведомление в топик чата: кого и почему выкинули."""
    return _clamp(f"🚪 Капча не пройдена: id={user_id} удален из чата "
                  f"(может вернуться по ссылке и пройти заново).")


def captcha_cb(chat_id: int, user_id: int) -> str:
    return f"cap:{chat_id}:{user_id}"


def unban_note(admin_name: str) -> str:
    return f"✅ Разбанил: {admin_name}"


def bot_added_alert(
    adder_name: str,
    adder_id: int,
    bot_name: str,
    bot_username: str | None,
    bot_id: int,
    *,
    adder_is_admin: bool = False,
) -> str:
    """Алерт на любого вошедшего в чат бота (FR-016).

    Не действие, а сигнал: бот не входит в чат сам - его приводит аккаунт
    (инцидент 2026-07-24: приведенный бот вывалил спам-burst). Бот видит
    переписку чата, поэтому уведомляем и о добавленном админом - роль
    добавившего лишь помечается в тексте. Кнопки бан/игнор собираются в
    pipeline (rban/rign, как у /report).
    """
    handle = f"@{bot_username}" if bot_username else bot_name
    role = "админ чата" if adder_is_admin else "не админ чата"
    lines = [
        "🤖 В чат добавлен бот",
        f"Бот: {handle} (id={bot_id})",
        f"Добавил: {adder_name} (id={adder_id}) - {role}",
        "Бот получает доступ к переписке чата. Легитимный - Игнор "
        "(и /approve, чтобы не проверялся); иначе - Забанить бота.",
    ]
    return _clamp("\n".join(lines))


# --- callback_data ---------------------------------------------------------


def unban_cb(chat_id: int, user_id: int) -> str:
    return f"unban:{chat_id}:{user_id}"


def report_ban_cb(chat_id: int, user_id: int) -> str:
    return f"rban:{chat_id}:{user_id}"


def report_ignore_cb(chat_id: int, user_id: int) -> str:
    return f"rign:{chat_id}:{user_id}"


def veteran_ban_cb(chat_id: int, user_id: int, message_id: int) -> str:
    """Кнопка «Забанить» hard-алерта: несёт message_id, чтобы бан УДАЛИЛ и само
    рекламное сообщение (codex-находка: rban банил, но реклама оставалась в чате).
    """
    return f"hban:{chat_id}:{user_id}:{message_id}"


def veteran_mute_cb(chat_id: int, user_id: int, message_id: int) -> str:
    """Кнопка «Мут» hard-алерта: удалить сообщение + замутить (мягче бана)."""
    return f"hmut:{chat_id}:{user_id}:{message_id}"


def unmute_cb(chat_id: int, user_id: int) -> str:
    return f"unmute:{chat_id}:{user_id}"


def mute_note(admin_name: str, user_id: int, *, deleted: bool = True) -> str:
    # codex: не врать про удаление - при упавшем delete честно просим убрать руками.
    tail = "(сообщение удалено)" if deleted else "(сообщение удалить не удалось - удалите вручную)"
    return f"🔇 {admin_name} замутил id={user_id} {tail}."


def unmute_note(admin_name: str) -> str:
    return f"🔊 Размутил: {admin_name}"


_KNOWN = {"unban", "rban", "rign", "unmute", "cap", "vch"}
_KNOWN_WITH_MSG = {"hban", "hmut"}  # 4-частные: несут message_id


def parse_cb(data: str) -> tuple | None:
    parts = data.split(":")
    if parts[0] in _KNOWN_WITH_MSG and len(parts) == 4:
        try:
            return parts[0], int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            return None
    if len(parts) != 3 or parts[0] not in _KNOWN:
        return None
    try:
        return parts[0], int(parts[1]), int(parts[2])
    except ValueError:
        return None

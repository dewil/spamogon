from spamogon import reports
from spamogon.models import IncomingMessage


def m(**kw):
    base = dict(chat_id=-100, user_id=555, author_name="Вася", author_username="vasya", text="купи казино")
    base.update(kw)
    return IncomingMessage(**base)


def test_ban_report_has_identity_layer_reason_and_quote():
    text = reports.ban_report(m(), layer="llm", reason="реклама казино", watch=False)
    assert "Вася" in text
    assert "@vasya" in text
    assert "555" in text
    assert "LLM" in text
    assert "реклама казино" in text
    assert "купи казино" in text  # цитата сообщения


def test_ban_report_cas_layer_label():
    text = reports.ban_report(m(), layer="cas", reason="в базе CAS", watch=False)
    assert "CAS" in text


def test_watch_report_marked_no_action():
    text = reports.ban_report(m(), layer="llm", reason="x", watch=True)
    assert "watch" in text.lower()
    assert "действий не было" in text


def test_ban_report_fits_telegram_limit_for_long_text():
    # C3: очень длинный текст сообщения не должен раздувать отчёт за лимит
    # sendMessage (4096) - цитата обрезается, добавляется маркер.
    text = reports.ban_report(m(text="спам " * 3000), layer="llm", reason="x", watch=False)
    assert len(text) <= 4096
    assert "…" in text or "обрезано" in text.lower()


def test_report_forward_fits_limit_for_long_text():
    text = reports.report_forward(m(text="a" * 9000), reporter_name="Аноним")
    assert len(text) <= 4096


def test_ban_report_fits_limit_for_many_line_text():
    # C3: обрезка цитаты по длине тела не спасает, если строк много - разметка
    # цитаты добавляет «> » на КАЖДУЮ строку. Итоговый текст всё равно должен
    # влезть в 4096 (полная длина, а не только тело цитаты).
    many_lines = "\n".join("x" for _ in range(4000))
    text = reports.ban_report(m(text=many_lines), layer="llm", reason="x", watch=False)
    assert len(text) <= 4096


def test_reconcile_report_fits_limit_and_has_reason():
    from spamogon.models import BanIntent

    intent = BanIntent(chat_id=-100, user_id=555, layer="llm", reason="к" * 9000, message_id=9)
    text = reports.reconcile_ban_report(intent)
    assert len(text) <= 4096
    assert "555" in text


def test_report_without_username_uses_id_only():
    text = reports.ban_report(m(author_username=None), layer="llm", reason="x", watch=False)
    assert "@" not in text
    assert "555" in text


def test_unban_callback_roundtrip():
    data = reports.unban_cb(-100, 555)
    assert reports.parse_cb(data) == ("unban", -100, 555)


def test_report_ban_ignore_callbacks_roundtrip():
    assert reports.parse_cb(reports.report_ban_cb(-100, 555)) == ("rban", -100, 555)
    assert reports.parse_cb(reports.report_ignore_cb(-100, 555)) == ("rign", -100, 555)


def test_parse_cb_rejects_foreign_data():
    assert reports.parse_cb("something:else") is None


def test_unban_note_mentions_admin():
    note = reports.unban_note("Петя")
    assert "Петя" in note
    assert "азбан" in note  # "Разбанил"/"разбан"


def test_veteran_ban_cb_roundtrip():
    data = reports.veteran_ban_cb(-100, 555, 9)
    assert reports.parse_cb(data) == ("hban", -100, 555, 9)


def test_parse_cb_rejects_malformed_hban():
    assert reports.parse_cb("hban:-100:555") is None  # без message_id
    assert reports.parse_cb("hban:a:b:c") is None


def test_mute_cb_roundtrip():
    data = reports.veteran_mute_cb(-100, 555, 9)
    assert reports.parse_cb(data) == ("hmut", -100, 555, 9)


def test_unmute_cb_roundtrip():
    assert reports.parse_cb(reports.unmute_cb(-100, 555)) == ("unmute", -100, 555)


# --- маркер "после правки" (edit перепроверяется, A-003) ---------------------


def test_ban_report_marks_edited_message():
    # UX: перепроверка отредактированного сообщения дает второй почти
    # одинаковый отчет - без маркера его не отличить от нового сообщения.
    text = reports.ban_report(m(is_edit=True), layer="llm", reason="реклама", watch=True)
    assert "после правки" in text.lower()


def test_ban_report_without_edit_has_no_marker():
    text = reports.ban_report(m(), layer="llm", reason="реклама", watch=True)
    assert "после правки" not in text.lower()


def test_mute_report_marks_edited_message():
    text = reports.mute_action_report(m(is_edit=True), layer="llm", reason="реклама")
    assert "после правки" in text.lower()


# --- ссылка на сообщение в чате ---------------------------------------------


def test_message_link_for_supergroup():
    # Приватная супергруппа: ссылка вида t.me/c/<id без -100>/<message_id>.
    assert reports.message_link(-1001451438097, 4242) == "https://t.me/c/1451438097/4242"


def test_message_link_absent_for_non_supergroup():
    # Обычная группа/лички: такой ссылки не существует - молчим, а не врем.
    assert reports.message_link(-4242, 7) is None
    assert reports.message_link(555, 7) is None
    assert reports.message_link(-1001451438097, 0) is None


def test_ban_report_carries_link_to_message():
    text = reports.ban_report(m(chat_id=-1001451438097, message_id=99),
                              layer="llm", reason="реклама", watch=True)
    assert "https://t.me/c/1451438097/99" in text


def test_flood_report_links_first_message_of_streak():
    # Вердикт про 3 сообщения - вести должен на ПЕРВОЕ из них, а не на
    # последнее, иначе непонятно, с чего началась серия (запрос dwl 04.08).
    text = reports.ban_report(m(chat_id=-1001451438097, message_id=99),
                              layer="flood", reason="3 одинаковых сообщения за 120 с",
                              watch=True, link_message_id=90)
    assert "https://t.me/c/1451438097/90" in text
    assert "/99" not in text


def test_veteran_and_flood_alerts_carry_link():
    msg = m(chat_id=-1001451438097, message_id=77)
    assert "https://t.me/c/1451438097/77" in reports.veteran_alert(msg, "казино")
    assert "https://t.me/c/1451438097/70" in reports.flood_alert(msg, "3 копии", link_message_id=70)


def test_ban_report_shows_reply_context():
    # FR-025: в отчете видно, на что отвечал автор - иначе короткая реплика
    # выглядит бессмысленной и у разбора ложняка нет опоры.
    text = reports.ban_report(
        m(text="Беру)", is_reply=True, reply_to_text="Продам ssd 1tb"),
        "llm",
        "флуд",
        watch=True,
    )
    assert "Продам ssd 1tb" in text


def test_ban_report_keeps_reply_context_when_reason_is_huge():
    # codex-compliance: _clamp режет отчет С КОНЦА, а причина стоит выше
    # контекста ответа и цитаты - неограниченная причина от LLM вытесняла бы их
    # из отчета целиком.
    text = reports.ban_report(
        m(text="Беру)", is_reply=True, reply_to_text="Продам ssd 1tb"),
        "llm",
        "очень длинная причина " * 300,
        watch=True,
    )
    assert "В ответ на: Продам ssd 1tb" in text
    assert "купи казино" not in text  # цитата та, что передали
    assert "Беру)" in text
    assert len(text) <= reports.TELEGRAM_MAX_MESSAGE


def test_reply_context_in_report_is_truncated():
    text = reports.ban_report(
        m(text="+", is_reply=True, reply_to_text="я" * 400), "llm", "флуд", watch=True
    )
    assert "я" * reports.MAX_REPLY_CTX_LEN + " […]" in text
    assert "я" * (reports.MAX_REPLY_CTX_LEN + 1) not in text

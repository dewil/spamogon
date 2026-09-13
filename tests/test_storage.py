import pytest

from spamogon.models import UserStatus


def test_add_and_get_chat(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="Мой чат")
    chat = storage.get_chat(-100)
    assert chat is not None
    assert chat.topic_id == 7
    assert chat.title == "Мой чат"
    assert chat.watch is False
    assert chat.llm_prompt is None


def test_add_chat_watch_default_new_chat(storage):
    # Новый чат с watch_default=True регистрируется в обучении.
    storage.add_chat(chat_id=-100, topic_id=7, title="A", watch_default=True)
    assert storage.get_chat(-100).watch is True


def test_add_chat_watch_default_preserves_existing_mode(storage):
    # Повторное добавление сохраняет прежний режим, а не сбрасывает в дефолт.
    storage.add_chat(chat_id=-100, topic_id=7, title="A", watch_default=True)
    storage.set_watch(-100, False)  # оператор перевёл в боевой
    storage.add_chat(chat_id=-100, topic_id=7, title="A", watch_default=True)
    assert storage.get_chat(-100).watch is False


def test_get_chat_missing_returns_none(storage):
    assert storage.get_chat(-999) is None


def test_get_chat_by_topic(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="A")
    storage.add_chat(chat_id=-200, topic_id=9, title="B")
    assert storage.get_chat_by_topic(9).chat_id == -200
    assert storage.get_chat_by_topic(123) is None


def test_list_and_delete_chat(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="A")
    storage.add_chat(chat_id=-200, topic_id=9, title="B")
    assert {c.chat_id for c in storage.list_chats()} == {-100, -200}
    storage.delete_chat(-100)
    assert {c.chat_id for c in storage.list_chats()} == {-200}


def test_set_watch_and_prompt(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="A")
    storage.set_watch(-100, True)
    assert storage.get_chat(-100).watch is True
    storage.set_watch(-100, False)
    assert storage.get_chat(-100).watch is False
    storage.set_prompt(-100, "обменники - спам")
    assert storage.get_chat(-100).llm_prompt == "обменники - спам"


def test_new_user_defaults_to_newcomer(storage):
    u = storage.get_or_create_user(-100, 5)
    assert u.status == UserStatus.NEWCOMER
    assert u.msg_count == 0


def test_count_clean_message_approves_after_threshold(storage):
    # threshold 3: after 3rd clean message -> approved
    for expected in (1, 2, 3):
        count, approved = storage.count_clean_message(-100, 5, threshold=3)
        assert count == expected
    assert approved is True
    assert storage.get_or_create_user(-100, 5).status == UserStatus.APPROVED


def test_count_clean_below_threshold_not_approved(storage):
    count, approved = storage.count_clean_message(-100, 5, threshold=3)
    assert count == 1
    assert approved is False


def test_count_clean_does_not_resurrect_banned_user(storage):
    # B1: поздняя ham-ветка (достигает порога) не должна перезаписывать
    # banned -> approved, если конкурентная spam-ветка уже забанила.
    storage.count_clean_message(-100, 5, threshold=3)  # 1
    storage.count_clean_message(-100, 5, threshold=3)  # 2
    storage.ban_user(-100, 5)  # конкурентный spam забанил во время LLM
    count, approved = storage.count_clean_message(-100, 5, threshold=3)  # была бы approve
    assert storage.get_or_create_user(-100, 5).status == UserStatus.BANNED
    assert approved is False


def test_approve_and_ban_user(storage):
    storage.approve_user(-100, 5)
    assert storage.get_or_create_user(-100, 5).status == UserStatus.APPROVED
    storage.ban_user(-100, 5)
    assert storage.get_or_create_user(-100, 5).status == UserStatus.BANNED


def test_stopwords_add_del_list_scoped_per_chat(storage):
    storage.add_stopword(-100, "казино")
    storage.add_stopword(-100, "ставки")
    storage.add_stopword(-200, "обменник")
    assert storage.list_stopwords(-100) == ["казино", "ставки"]
    assert storage.list_stopwords(-200) == ["обменник"]
    storage.del_stopword(-100, "казино")
    assert storage.list_stopwords(-100) == ["ставки"]


def test_add_stopword_idempotent(storage):
    storage.add_stopword(-100, "казино")
    storage.add_stopword(-100, "казино")
    assert storage.list_stopwords(-100) == ["казино"]


def test_stats_counts_by_kind_and_layer_and_window(storage):
    storage.log_event(-100, user_id=1, kind="check", layer="llm", ts=1000)
    storage.log_event(-100, user_id=1, kind="ban", layer="llm", ts=1000)
    storage.log_event(-100, user_id=2, kind="check", layer="cas", ts=1000)
    storage.log_event(-100, user_id=2, kind="ban", layer="cas", ts=1000)
    storage.log_event(-100, user_id=3, kind="unban", layer=None, ts=1000)
    storage.log_event(-100, user_id=4, kind="watch_detect", layer="llm", ts=1000)
    # old event outside 7-day window
    storage.log_event(-100, user_id=9, kind="ban", layer="llm", ts=1)
    # event in another chat must not leak
    storage.log_event(-200, user_id=1, kind="ban", layer="llm", ts=1000)

    now = 1000 + 7 * 24 * 3600 - 1  # still inside window for ts=1000
    s = storage.stats(-100, now=now, window_days=7)
    assert s["all"]["checked"] == 2
    assert s["all"]["bans"] == 3
    assert s["all"]["bans_cas"] == 1
    assert s["all"]["bans_llm"] == 2
    assert s["all"]["unbans"] == 1
    assert s["all"]["watch_detects"] == 1
    # window excludes the ts=1 event
    assert s["window"]["bans"] == 2
    assert s["window"]["bans_llm"] == 1


def test_persistence_survives_reopen(tmp_path):
    from spamogon.storage import Storage

    path = str(tmp_path / "s.db")
    st = Storage.connect(path)
    st.add_chat(chat_id=-100, topic_id=7, title="A")
    st.close()
    st2 = Storage.connect(path)
    assert st2.get_chat(-100).title == "A"
    st2.close()


def test_muted_flag_roundtrip(storage):
    storage.get_or_create_user(-100, 555)
    assert storage.is_muted(-100, 555) is False
    storage.set_muted(-100, 555, True)
    assert storage.is_muted(-100, 555) is True
    storage.set_muted(-100, 555, False)
    assert storage.is_muted(-100, 555) is False


def test_topic_names_upsert_and_rename(storage):
    assert storage.get_topic_name(-100, 5) is None
    storage.set_topic_name(-100, 5, "Барахолка")
    assert storage.get_topic_name(-100, 5) == "Барахолка"
    storage.set_topic_name(-100, 5, "Продажи")  # переименование - перезапись
    assert storage.get_topic_name(-100, 5) == "Продажи"


def test_delete_chat_clears_topic_names(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="A")
    storage.set_topic_name(-100, 55, "Барахолка")
    storage.delete_chat(-100)
    assert storage.get_topic_name(-100, 55) is None


def test_username_remember_and_lookup(storage):
    storage.get_or_create_user(-100, 555)
    storage.remember_username(-100, 555, "vasya")
    assert storage.lookup_username(-100, "vasya") == 555
    assert storage.lookup_username(-100, "VASYA") == 555  # регистронезависимо
    assert storage.lookup_username(-100, "nope") is None


def test_username_reassignment_moves_to_new_owner(storage):
    # username освободили и занял другой юзер - резолв идет на нового владельца
    storage.get_or_create_user(-100, 1)
    storage.get_or_create_user(-100, 2)
    storage.remember_username(-100, 1, "nick")
    storage.remember_username(-100, 2, "nick")
    assert storage.lookup_username(-100, "nick") == 2


def test_user_model_carries_username(storage):
    storage.get_or_create_user(-100, 555)
    storage.remember_username(-100, 555, "vasya")
    assert storage.get_or_create_user(-100, 555).username == "vasya"
    storage.clear_username(-100, 555)
    assert storage.get_or_create_user(-100, 555).username is None


def test_chat_action_default_ban_and_set(storage):
    storage.add_chat(chat_id=-100, topic_id=7, title="A")
    assert storage.get_chat(-100).action == "ban"
    storage.set_action(-100, "mute")
    assert storage.get_chat(-100).action == "mute"


def test_ban_clears_muted_flag(storage):
    # codex-MEDIUM: бан главнее мута - флаг muted чистится (иначе после разбана
    # ложное "уже в муте").
    storage.get_or_create_user(-100, 555)
    storage.set_muted(-100, 555, True)
    storage.ban_user(-100, 555)
    assert storage.is_muted(-100, 555) is False
    storage.get_or_create_user(-100, 556)
    storage.set_muted(-100, 556, True)
    assert storage.mark_banned(-100, 556) is True
    assert storage.is_muted(-100, 556) is False


# --- капча на входе (FR-023) ------------------------------------------------


def test_captcha_flag_defaults_off_and_toggles(storage):
    storage.add_chat(-100, topic_id=1, title="Чат")
    assert storage.get_chat(-100).captcha is False
    storage.set_captcha(-100, True)
    assert storage.get_chat(-100).captcha is True
    storage.set_captcha(-100, False)
    assert storage.get_chat(-100).captcha is False


def test_pending_captcha_roundtrip(storage):
    storage.add_chat(-100, topic_id=1, title="Чат")
    storage.add_pending_captcha(-100, 555, message_id=42, deadline_ts=1000.0)
    rows = storage.list_expired_captchas(now=1001.0)
    assert [(r.chat_id, r.user_id, r.message_id) for r in rows] == [(-100, 555, 42)]
    # до дедлайна - не выдаем
    assert storage.list_expired_captchas(now=999.0) == []


def test_pending_captcha_cleared(storage):
    storage.add_chat(-100, topic_id=1, title="Чат")
    storage.add_pending_captcha(-100, 555, message_id=42, deadline_ts=1000.0)
    assert storage.has_pending_captcha(-100, 555) is True
    storage.clear_pending_captcha(-100, 555)
    assert storage.has_pending_captcha(-100, 555) is False
    assert storage.list_expired_captchas(now=2000.0) == []


def test_pending_captcha_survives_restart(storage_path):
    # Капча переживает рестарт: иначе новичок остается в муте навсегда.
    from spamogon.storage import Storage

    s1 = Storage.connect(storage_path)
    s1.add_chat(-100, topic_id=1, title="Чат")
    s1.add_pending_captcha(-100, 555, message_id=42, deadline_ts=1000.0)
    s2 = Storage.connect(storage_path)
    assert s2.has_pending_captcha(-100, 555) is True


@pytest.mark.parametrize("column", ["muted", "username", "action", "captcha", "cleanup"])
@pytest.mark.parametrize("reason", ["database is locked", "malformed database schema"])
def test_column_migration_does_not_hide_database_errors(monkeypatch, column, reason):
    import sqlite3
    from spamogon.storage import Storage

    real_connect = sqlite3.connect
    connections = []

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.startswith("ALTER TABLE") and f"ADD COLUMN {column} " in sql:
                raise sqlite3.OperationalError(reason)
            return super().execute(sql, *args, **kwargs)

    def connect(path):
        conn = real_connect(path, factory=Connection)
        connections.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)
    try:
        with pytest.raises(sqlite3.OperationalError, match=reason):
            Storage.connect(":memory:")
    finally:
        for conn in connections:
            conn.close()


def test_duplicate_columns_allow_restart_without_losing_settings(storage_path):
    from spamogon.storage import Storage

    st = Storage.connect(storage_path)
    st.add_chat(-100, 7, "Чат")
    st.set_captcha(-100, True)
    st.set_cleanup(-100, True)
    st.close()
    # На втором старте все пять ALTER получают duplicate column name.
    st = Storage.connect(storage_path)
    try:
        assert st.get_chat(-100).captcha is True
        assert st.get_chat(-100).cleanup is True
    finally:
        st.close()

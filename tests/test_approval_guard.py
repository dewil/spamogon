"""Blind FR-032 / US-029 Storage guard lifecycle contract."""
import pytest

from spamogon.models import UserStatus
from spamogon.storage import Storage


def seed(storage, chat=-100, user=555, count=2):
    storage.add_chat(chat, 7, "Synthetic")
    storage.get_or_create_user(chat, user)
    for _ in range(count):
        storage.count_clean_message(chat, user, threshold=100)


def status(storage, chat=-100, user=555):
    return storage.get_or_create_user(chat, user).status


def test_last_original_ticket_promotes_once_with_new_credit(storage):
    seed(storage)
    first = storage.begin_approval_check(-100, 555, 3)
    second = storage.begin_approval_check(-100, 555, 3)
    assert first is not None and second is not None and first != second
    assert storage.count_clean_message(-100, 555, 3) == (3, False)
    assert status(storage) == UserStatus.NEWCOMER
    assert storage.finish_approval_check(first) is False
    assert status(storage) == UserStatus.NEWCOMER
    assert storage.finish_approval_check(second) is True
    assert status(storage) == UserStatus.APPROVED
    assert storage.finish_approval_check(second) is False


@pytest.mark.parametrize("reason", ["blocked", "no-auto", "no-credit", "muted", "banned", "manual"])
def test_group_conservative_completion_preserves_counts_status_and_mute(storage, reason):
    seed(storage, count=3)
    ticket = storage.begin_approval_check(-100, 555, 3, allow_auto_approve=reason != "no-auto")
    if reason != "no-credit":
        storage.count_clean_message(-100, 555, 3)
    if reason == "muted":
        storage.set_muted(-100, 555, True)
    if reason == "banned":
        storage.ban_user(-100, 555)
    if reason == "manual":
        storage.approve_user(-100, 555)
    assert storage.finish_approval_check(ticket, blocked=reason == "blocked") is False
    expected = UserStatus.BANNED if reason == "banned" else UserStatus.APPROVED if reason == "manual" else UserStatus.NEWCOMER
    assert status(storage) == expected
    assert storage.get_or_create_user(-100, 555).msg_count == (3 if reason == "no-credit" else 4)
    if reason == "muted":
        assert storage.is_muted(-100, 555)


def test_blocked_group_needs_new_credit_in_new_group(storage):
    seed(storage)
    first = storage.begin_approval_check(-100, 555, 3)
    storage.count_clean_message(-100, 555, 3)
    assert storage.finish_approval_check(first, blocked=True) is False
    empty = storage.begin_approval_check(-100, 555, 3)
    assert storage.finish_approval_check(empty) is False
    assert status(storage) == UserStatus.NEWCOMER
    new = storage.begin_approval_check(-100, 555, 3)
    storage.count_clean_message(-100, 555, 3)
    assert storage.finish_approval_check(new) is True


def test_maximum_registered_threshold_is_retained_until_group_drains(storage):
    seed(storage)
    low = storage.begin_approval_check(-100, 555, 3)
    high = storage.begin_approval_check(-100, 555, 5)
    storage.count_clean_message(-100, 555, 3)
    assert storage.finish_approval_check(high) is False
    assert storage.finish_approval_check(low) is False
    assert status(storage) == UserStatus.NEWCOMER
    assert storage.get_or_create_user(-100, 555).msg_count == 3


def test_unknown_none_foreign_double_stale_tickets_cannot_release_active_checks(storage):
    seed(storage)
    other = Storage.connect(":memory:")
    try:
        seed(other)
        original = storage.begin_approval_check(-100, 555, 3)
        foreign = other.begin_approval_check(-100, 555, 3)
        storage.count_clean_message(-100, 555, 3)
        for bad in (None, object(), foreign):
            assert storage.finish_approval_check(bad) is False
            assert status(storage) == UserStatus.NEWCOMER
        assert storage.finish_approval_check(original, blocked=True) is False
        new = storage.begin_approval_check(-100, 555, 3)
        storage.count_clean_message(-100, 555, 3)
        assert storage.finish_approval_check(original) is False
        assert status(storage) == UserStatus.NEWCOMER
        assert storage.finish_approval_check(new) is True
        assert other.finish_approval_check(foreign) is False
    finally:
        other.close()


@pytest.mark.parametrize("state", ["no-chat", "approved", "banned"])
def test_registration_gates_return_none_without_creating_group(storage, state):
    if state != "no-chat":
        seed(storage)
        if state == "approved":
            storage.approve_user(-100, 555)
        else:
            storage.ban_user(-100, 555)
    assert storage.begin_approval_check(-100, 555, 3) is None


def test_chat_and_user_keys_are_independent(storage):
    seed(storage)
    seed(storage, chat=-200)
    seed(storage, user=556)
    pending = storage.begin_approval_check(-100, 555, 3)
    for chat, user in ((-200, 555), (-100, 556)):
        ticket = storage.begin_approval_check(chat, user, 3)
        storage.count_clean_message(chat, user, 3)
        assert storage.finish_approval_check(ticket) is True
    assert status(storage) == UserStatus.NEWCOMER
    assert storage.finish_approval_check(pending) is False


@pytest.mark.parametrize("was_approved", [False, True])
def test_muted_never_gets_automatic_promotion_even_outside_group(storage, was_approved):
    seed(storage)
    if was_approved:
        storage.approve_user(-100, 555)
    storage.set_muted(-100, 555, True)
    storage.count_clean_message(-100, 555, 3)
    assert storage.is_muted(-100, 555)
    assert status(storage) == (UserStatus.APPROVED if was_approved else UserStatus.NEWCOMER)


def test_close_invalidates_tickets_and_reopen_preserves_deferred_status(tmp_path):
    path = str(tmp_path / "synthetic.sqlite")
    first = Storage.connect(path)
    seed(first)
    ticket = first.begin_approval_check(-100, 555, 3)
    first.count_clean_message(-100, 555, 3)
    first.close()
    assert first.finish_approval_check(ticket) is False
    second = Storage.connect(path)
    try:
        assert status(second) == UserStatus.NEWCOMER
        assert second.get_or_create_user(-100, 555).msg_count == 3
        assert second.finish_approval_check(ticket) is False
        fresh = second.begin_approval_check(-100, 555, 3)
        assert second.finish_approval_check(fresh) is False
        second.count_clean_message(-100, 555, 3)
        assert status(second) == UserStatus.APPROVED
    finally:
        second.close()


@pytest.mark.parametrize("manual", ["approved", "banned"])
def test_reopen_preserves_explicit_status(tmp_path, manual):
    path = str(tmp_path / "synthetic.sqlite")
    storage = Storage.connect(path)
    seed(storage)
    if manual == "approved":
        storage.approve_user(-100, 555)
    else:
        storage.ban_user(-100, 555)
    storage.close()
    reopened = Storage.connect(path)
    try:
        assert status(reopened) == (UserStatus.APPROVED if manual == "approved" else UserStatus.BANNED)
    finally:
        reopened.close()


@pytest.mark.parametrize("credit_threshold", [3, 99])
def test_clean_credit_source_threshold_cannot_be_weakened_by_registered_ticket(storage, credit_threshold):
    seed(storage, count=1)
    ticket = storage.begin_approval_check(-100, 555, 2)
    assert storage.count_clean_message(-100, 555, credit_threshold) == (2, False)
    assert storage.finish_approval_check(ticket) is False
    assert status(storage) == UserStatus.NEWCOMER


def test_manual_approved_tuple_semantics_and_status_survive_group_finalization(storage):
    seed(storage)
    ticket = storage.begin_approval_check(-100, 555, 3)
    storage.approve_user(-100, 555)
    count, currently_approved = storage.count_clean_message(-100, 555, 3)
    assert count == 3 and currently_approved is True
    assert storage.finish_approval_check(ticket, blocked=True) is False
    assert status(storage) == UserStatus.APPROVED

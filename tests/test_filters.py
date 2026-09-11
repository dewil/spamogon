from spamogon.detection.filters import extract_signals
from spamogon.models import IncomingMessage


def msg(**kw):
    base = dict(chat_id=-100, user_id=1)
    base.update(kw)
    return IncomingMessage(**base)


def test_stopword_hits_case_insensitive_substring():
    s = extract_signals(msg(text="Лучшее КАЗИНО онлайн, ставки тут"), ["казино", "ставки", "форекс"])
    assert s.stopword_hits == ["казино", "ставки"]


def test_no_stopwords_no_hits():
    s = extract_signals(msg(text="привет всем"), ["казино"])
    assert s.stopword_hits == []


def test_counts_links():
    s = extract_signals(msg(text="жми http://a.com и https://b.io и www.c.net и t.me/x"), [])
    assert s.num_links == 4


def test_counts_mentions():
    s = extract_signals(msg(text="пиши @admin или @support_bot"), [])
    assert s.num_mentions == 2


def test_counts_emoji():
    s = extract_signals(msg(text="класс 🔥🔥💰 деньги"), [])
    assert s.num_emoji == 3


def test_media_only_flag():
    s = extract_signals(msg(text="", has_media=True), [])
    assert s.media_only is True
    s2 = extract_signals(msg(text="подпись", has_media=True), [])
    assert s2.media_only is False
    s3 = extract_signals(msg(text="", has_media=False), [])
    assert s3.media_only is False


def test_forward_flag_passthrough():
    s = extract_signals(msg(text="реклама", is_forward_from_channel=True), [])
    assert s.forwarded_from_channel is True


def test_author_name_goes_into_signals():
    # FR-019: спам-питч бывает прямо в имени профиля (инцидент 2026-07-24:
    # display name бота = рекламный текст), поэтому имя едет в сигналы LLM.
    s = extract_signals(msg(text="привет", author_name="小额洗米有收款码就可以做"), [])
    assert s.author_name == "小额洗米有收款码就可以做"


def test_reply_context_passed_into_signals():
    # FR-025: факт ответа и текст цитируемого сообщения - контекст для LLM.
    s = extract_signals(msg(text="Беру)", is_reply=True, reply_to_text="Продам ssd 1tb"), [])
    assert s.is_reply is True
    assert s.reply_to_text == "Продам ssd 1tb"


def test_no_reply_leaves_context_empty():
    s = extract_signals(msg(text="привет"), [])
    assert s.is_reply is False
    assert s.reply_to_text is None

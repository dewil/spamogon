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

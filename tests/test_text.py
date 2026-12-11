from core.text import content_words, lexical_overlap, lexical_sentiment, tokenize


def test_tokenize_lowercase_russian():
    assert tokenize("Привет, Мир! 123") == ["привет", "мир", "123"]


def test_content_words_filters_stopwords():
    words = content_words("Я очень люблю гулять в парке")
    assert "очень" not in words and "люблю" in words or "любл" in words


def test_lexical_overlap():
    q = content_words("люблю гулять в парке")
    assert lexical_overlap(q, "вчера гулял по парку и любовался") > 0.5
    assert lexical_overlap(q, "совершенно другая тема") == 0.0


def test_sentiment_positive_negative():
    assert lexical_sentiment("Я так счастлива, всё отлично!") > 0.3
    assert lexical_sentiment("Ужасный день, всё плохо и я устала") < -0.3


def test_sentiment_negation_and_neutral():
    assert lexical_sentiment("это не плохо") >= 0
    assert lexical_sentiment("сегодня вторник") == 0.0

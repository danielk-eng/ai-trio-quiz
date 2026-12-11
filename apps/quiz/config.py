"""Конфигурация приложения quiz: эндпоинты Wikipedia и параметры викторин."""

from __future__ import annotations

# Бесплатные API Wikipedia без ключей.
WIKI_TOP_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
    "ru.wikipedia.org/all-access/{year}/{month:02d}/{day:02d}"
)
WIKI_SUMMARY_URL = "https://ru.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKI_API_URL = "https://ru.wikipedia.org/w/api.php"
WIKI_TIMEOUT_SEC = 10.0
WIKI_USER_AGENT = "ai-trio-quiz/1.0 (educational prototype)"

TREND_DAYS_BACK = (1, 2, 3)   # сколько дней назад пробовать mostviewed
TOPICS_SHOW = 12              # сколько тем предлагать в списке
TREND_TTL_SEC = 6 * 3600      # кэш трендов
ARTICLE_TTL_SEC = 7 * 86400   # кэш текстов статей

QUIZ_Q_MIN = 5   # вопросов в викторине при минимальной сложности
QUIZ_Q_MAX = 8   # при максимальной
ARTICLE_TEXT_MAX = 8000  # сколько символов статьи идёт в генерацию
LLM_MAX_TOKENS = 2200

# Игровые режимы и лайфлайны
BLITZ_SECONDS = 15          # лимит на вопрос в блиц-режиме
BLITZ_GRACE_SEC = 1.0       # допуск на задержку ответа
FIFTY_FIFTY_LIMIT = 1       # «50/50» — раз за викторину
SKIP_LIMIT = 2              # «пропуск» — раз за викторину
DAILY_TOPICS = 5            # тем в «викторине дня»
DAILY_PER_TOPIC = 2         # вопросов на тему
SM2_FIRST_DAYS = 1.0        # SM-2: первый интервал повторения (дни)
SM2_SECOND_DAYS = 6.0       # второй интервал
SM2_LAPSE_SEC = 600.0       # пауза после неверного ответа на повторении

# Профиль читателя: подбор тем по интересам
PERSONAL_TOPICS_SHOW = 8    # сколько «подобранных» тем показывать
WIKI_SEARCH_PER_INTEREST = 4  # статей opensearch на одну рубрику
WIKI_SEARCH_MAX_INTERESTS = 4  # рубрик, по которым ходим в сеть

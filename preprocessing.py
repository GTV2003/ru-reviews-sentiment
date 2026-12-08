"""Общая предобработка русскоязычных отзывов.

Все участники импортируют функции отсюда, чтобы данные обрабатывались одинаково:

    from preprocessing import preprocess_classic, preprocess_lstm

- preprocess_classic(text) -> строка лемм без стоп-слов (для TF-IDF + SVM / LogReg)
- preprocess_lstm(text)    -> список токенов без лемматизации (для LSTM)
"""

import re
from functools import lru_cache

import pymorphy3

LABELS = {0: "негатив", 1: "нейтрально", 2: "позитив"}

_morph = pymorphy3.MorphAnalyzer()

# Стоп-слова. Отрицания и противопоставления ("не", "ни", "нет", "но", "без", "очень")
# сознательно НЕ входят в список: они несут тональность.
STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "к", "ко", "по", "за", "из", "у", "о", "об", "от",
    "до", "для", "при", "про", "под", "над", "а", "же", "ли", "бы", "то", "что", "как",
    "так", "это", "этот", "тот", "он", "она", "оно", "они", "я", "мы", "вы", "ты", "мой",
    "мне", "меня", "его", "её", "ее", "их", "им", "ей", "свой", "весь", "который",
    "быть", "был", "была", "были", "есть", "уже", "ещё", "еще", "вот", "там", "тут",
    "где", "когда", "если", "или", "чтобы", "раз", "ну", "да", "вс", "все", "всё",
}

# Эмотиконы заменяем словами-маркерами до удаления пунктуации, иначе они пропадут.
_EMOTICONS = [
    (re.compile(r"[:;=]-?\)+|\){2,}"), " смайлпозитив "),
    (re.compile(r"[:;=]-?\(+|\({2,}"), " смайлнегатив "),
]
_URL = re.compile(r"https?://\S+|www\.\S+")
_TOKEN = re.compile(r"[а-яa-z0-9]+")


def clean_text(text: str) -> str:
    """Нижний регистр, ё -> е, ссылки и эмотиконы заменены, лишняя пунктуация убрана."""
    text = str(text).lower().replace("ё", "е")
    text = _URL.sub(" ", text)
    for pattern, token in _EMOTICONS:
        text = pattern.sub(token, text)
    return " ".join(_TOKEN.findall(text))


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


@lru_cache(maxsize=200_000)
def lemmatize_word(word: str) -> str:
    return _morph.parse(word)[0].normal_form.replace("ё", "е")


def preprocess_classic(text: str) -> str:
    """Для TF-IDF: леммы без стоп-слов, через пробел."""
    lemmas = (lemmatize_word(w) for w in tokenize(text))
    return " ".join(w for w in lemmas if w not in STOPWORDS)


def preprocess_lstm(text: str) -> list[str]:
    """Для LSTM: токены как есть, без лемматизации и без удаления стоп-слов."""
    return tokenize(text)


if __name__ == "__main__":
    sample = "Платье НЕ понравилось((( Ткань тонкая, но цвет красивый :) www.shop.ru"
    print(clean_text(sample))
    print(preprocess_classic(sample))
    print(preprocess_lstm(sample))

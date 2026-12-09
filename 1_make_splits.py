"""Скачивает датасет, чистит его и сохраняет одинаковое для всех разбиение.

Запуск:  python 1_make_splits.py
Результат: data/train.parquet, data/val.parquet, data/test.parquet

Колонки: text (исходный текст), label (0/1/2), text_clean, text_lemma.
- test  = готовый validation из датасета (5000 отзывов), трогаем только в самом конце
- train / val = исходный train, разбитый 90/10 со стратификацией по классам
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import LABELS, clean_text, preprocess_classic

SEED = 42
VAL_SIZE = 0.1
OUT = Path("data")
HF_PARQUET = "https://huggingface.co/api/datasets/ImpulseLeap/ru-comments-classification/parquet/default/{split}/0.parquet"


def load_split(split: str) -> pd.DataFrame:
    try:
        from datasets import load_dataset
        return load_dataset("ImpulseLeap/ru-comments-classification", split=split).to_pandas()
    except ImportError:  # без библиотеки datasets читаем parquet напрямую
        return pd.read_parquet(HF_PARQUET.format(split=split))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text_clean"] = df["text"].map(clean_text)
    df["text_lemma"] = df["text"].map(preprocess_classic)
    return df


def main() -> None:
    train_full = add_features(load_split("train"))
    test = add_features(load_split("validation"))
    print(f"Загружено: train {len(train_full)}, test {len(test)}")

    # 1. Убираем пустые тексты (после очистки не осталось ни одного слова)
    before = len(train_full)
    train_full = train_full[train_full["text_clean"].str.len() > 0]
    print(f"Пустые тексты удалены: {before - len(train_full)}")

    # 2. Убираем дубликаты внутри train
    before = len(train_full)
    train_full = train_full.drop_duplicates(subset="text_clean")
    print(f"Дубликаты в train удалены: {before - len(train_full)}")

    # 3. Убираем из train тексты, которые есть в test (утечка данных)
    before = len(train_full)
    train_full = train_full[~train_full["text_clean"].isin(set(test["text_clean"]))]
    print(f"Пересечения с test удалены: {before - len(train_full)}")

    train, val = train_test_split(
        train_full, test_size=VAL_SIZE, stratify=train_full["label"], random_state=SEED
    )

    OUT.mkdir(exist_ok=True)
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df = df.reset_index(drop=True)
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        dist = df["label"].map(LABELS).value_counts().to_dict()
        print(f"{name:5s}: {len(df):6d} строк  {dist}")


if __name__ == "__main__":
    main()

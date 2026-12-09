# EDA по датасету отзывов, картинки сохраняются в figures/
# запускать после 1_make_splits.py

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocessing import LABELS

Path("figures").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
colors = {"негатив": "#d9534f", "нейтрально": "#9e9e9e", "позитив": "#5cb85c"}
order = ["негатив", "нейтрально", "позитив"]

train = pd.read_parquet("data/train.parquet")
val = pd.read_parquet("data/val.parquet")
test = pd.read_parquet("data/test.parquet")

df = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
df["класс"] = df["label"].map(LABELS)
df["длина"] = df["text"].str.len()
df["слов"] = df["text_clean"].str.split().str.len()

print(df.groupby("split")["класс"].value_counts().unstack())
print()
print(df.groupby("класс")["слов"].describe().round(1))

# распределение классов
fig, ax = plt.subplots(figsize=(7, 4))
sns.countplot(data=df, x="split", hue="класс", hue_order=order, palette=colors, ax=ax)
ax.set_title("Количество отзывов по классам")
ax.set_xlabel("")
ax.set_ylabel("отзывов")
fig.tight_layout()
fig.savefig("figures/classes.png", dpi=120)

# длина отзывов
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=df[df["слов"] <= 120], x="слов", hue="класс", hue_order=order,
             palette=colors, bins=60, element="step", stat="density", common_norm=False, ax=ax)
ax.set_title("Длина отзыва в словах (обрезано на 120)")
fig.tight_layout()
fig.savefig("figures/lengths.png", dpi=120)

fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df, x="класс", y="слов", order=order, hue="класс", palette=colors, legend=False,
            showfliers=False, ax=ax)
ax.set_title("Длина отзыва по классам (без выбросов)")
fig.tight_layout()
fig.savefig("figures/lengths_box.png", dpi=120)

# частые слова по классам (по леммам, стоп-слова уже убраны)
fig, axes = plt.subplots(1, 3, figsize=(14, 6))
for ax, cls in zip(axes, order):
    words = Counter()
    for t in train.loc[train["label"].map(LABELS) == cls, "text_lemma"]:
        words.update(t.split())
    top = pd.DataFrame(words.most_common(20), columns=["слово", "n"])
    sns.barplot(data=top, y="слово", x="n", color=colors[cls], ax=ax)
    ax.set_title(cls)
    ax.set_ylabel("")
fig.suptitle("Топ-20 лемм по классам (train)")
fig.tight_layout()
fig.savefig("figures/top_words.png", dpi=120)

# смайлики - есть ли смысл их оставлять
for tok in ["смайлпозитив", "смайлнегатив"]:
    share = train.groupby(train["label"].map(LABELS))["text_clean"].apply(lambda s: s.str.contains(tok).mean())
    print(tok, (share * 100).round(1).to_dict(), "% отзывов")

print("\nготово, картинки в figures/")

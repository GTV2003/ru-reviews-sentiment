# Выгружает всё, что нужно сайту на PHP, в php_site/data.json.
# Запускать из корня проекта после обучения моделей:  python php_site/export_data.py
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from preprocessing import LABELS  # noqa: E402
from predict import predict_all  # noqa: E402

ORDER = ["негатив", "нейтрально", "позитив"]
# pymorphy иногда даёт странные леммы - на графиках показываем нормальные слова
NICE = {"деньга": "деньги", "деньга вернуть": "деньги вернуть", "три звезда": "три звезды", "синтетик": "синтетика"}

data = {s: pd.read_parquet(ROOT / f"data/{s}.parquet") for s in ["train", "val", "test"]}
out = {"sizes": {s: len(d) for s, d in data.items()}}
out["counts"] = {s: [int((d["label"].map(LABELS) == c).sum()) for c in ORDER] for s, d in data.items()}

df = pd.concat(data.values())
df["класс"] = df["label"].map(LABELS)
df["слов"] = df["text_clean"].str.split().str.len()
out["medians"] = {c: float(df.loc[df["класс"] == c, "слов"].median()) for c in ORDER}
# доля отзывов каждой длины внутри класса, корзины по 4 слова, до 60 слов
out["length_bins"] = list(range(0, 61, 4))
out["lengths"] = {}
for c in ORDER:
    part = df[df["класс"] == c]
    b = (part.loc[part["слов"] <= 63, "слов"] // 4 * 4).value_counts() / len(part)
    out["lengths"][c] = [round(float(b.get(x, 0)), 4) for x in out["length_bins"]]

train = data["train"]
out["top_words"] = {}
for c in ORDER:
    words = Counter()
    for t in train.loc[train["label"].map(LABELS) == c, "text_lemma"]:
        words.update(t.split())
    out["top_words"][c] = [[NICE.get(w, w), n] for w, n in words.most_common(12)]

out["metrics"] = [json.loads((ROOT / f"results/{m}_metrics.json").read_text(encoding="utf-8")) for m in ["svm", "logreg", "lstm"]]
out["confusion"] = {}
for m in ["svm", "logreg", "lstm"]:
    p = pd.read_csv(ROOT / f"results/{m}_test_pred.csv")
    cm = pd.crosstab(p["label"], p["pred"]).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
    out["confusion"][m] = {"share": cm.div(cm.sum(axis=1), axis=0).round(3).values.tolist(), "count": cm.values.tolist()}

out["lstm_history"] = pd.read_csv(ROOT / "results/lstm_history.csv").round(4).to_dict("list")
lw = pd.read_csv(ROOT / "results/logreg_top_words.csv")
lw["слово"] = lw["слово"].replace(NICE)
out["logreg_words"] = {c: lw[lw["класс"] == c].head(10)[["слово", "вес"]].values.tolist() for c in ORDER}

# спорные отзывы для слайда "Разбор ошибок": метка из датасета + ответы моделей
disputed = [
    ("покупкой недовольна.продавец посоветовал размер L.размер огромный, не соответствует размерной "
     "сетке.продавец обманул,обещал выслать компенсации. Али поддержку дал продавцу. я заплатила за "
     "переделку 400 руб.Безобразие.",
     "явная ошибка разметки: по тексту это негатив, все три модели так и отвечают"),
    ("Платье не похоже на то, которое изображено на фотографии",
     "пограничный случай: по смыслу скорее негатив, но оценочных слов нет — видимо, покупатель поставил 3 звезды"),
    ("Качество соответствует цене, синтетика, внутри флис, тонкий. На мои параметры 85-67-91, рост 163 см, "
     "размер S подошёл, брюки действительно сделаны немного странно, много места для попы)) но длина "
     "коротковата. Фото прилагаю.",
     "«в целом доволен, но есть мелочи» — за такое обычно ставят 4 звезды, отсюда позитив"),
]
out["disputed"] = []
for text, comment in disputed:
    label = train.loc[train["text"] == text, "label"]
    out["disputed"].append({"text": text, "comment": comment,
                            "label": int(label.iloc[0]) if len(label) else None,
                            "pred": predict_all(text)})

# сколько раз в текстах упоминаются площадки - источник в карточке датасета не указан
low = df["text"].str.lower()
out["mentions"] = {
    "AliExpress («Али», «Алиэкспресс»)": int(low.str.contains(r"\bали\b|алиэкспресс|али ?экспресс|aliexpress", regex=True).sum()),
    "«спор» с продавцом": int(low.str.contains(r"\bспор\b|открыл[аи]? спор", regex=True).sum()),
    "трек-номер": int(low.str.contains(r"трек", regex=True).sum()),
    "Wildberries": int(low.str.contains(r"wildberries|вайлдберриз|\bвб\b", regex=True).sum()),
    "Ozon": int(low.str.contains(r"\bozon\b|\bозон", regex=True).sum()),
}

path = ROOT / "php_site/data.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("сохранено", path)

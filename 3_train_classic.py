# TF-IDF + LinearSVC и TF-IDF + логистическая регрессия
# C подбираем по val, потом дообучаем на train+val и меряем на test

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from evaluate import save_results
from preprocessing import LABELS

train = pd.read_parquet("data/train.parquet")
val = pd.read_parquet("data/val.parquet")
test = pd.read_parquet("data/test.parquet")

Path("models").mkdir(exist_ok=True)


def make_pipe(clf):
    # униграммы + биграммы, чтобы ловить "не понравиться", "не соответствовать" и т.п.
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


models = {
    "svm": lambda C: LinearSVC(C=C),
    "logreg": lambda C: LogisticRegression(C=C, max_iter=2000),
}
grid = {
    "svm": [0.01, 0.03, 0.1, 0.3, 1],
    "logreg": [0.3, 1, 3, 10, 30],
}

all_metrics = []
for name, make_clf in models.items():
    print(f"\n----- {name}: подбор C по val -----")
    scores = {}
    for C in grid[name]:
        pipe = make_pipe(make_clf(C))
        pipe.fit(train["text_lemma"], train["label"])
        scores[C] = f1_score(val["label"], pipe.predict(val["text_lemma"]), average="macro")
        print(f"C={C:<5} val macro-F1 = {scores[C]:.4f}")
    best_C = max(scores, key=scores.get)
    print("лучший C:", best_C)

    full = pd.concat([train, val])
    pipe = make_pipe(make_clf(best_C))
    t0 = time.time()
    pipe.fit(full["text_lemma"], full["label"])
    train_time = time.time() - t0

    pred = pipe.predict(test["text_lemma"])
    m = save_results(name, test, pred, train_time)
    m["best_C"] = best_C
    all_metrics.append(m)
    joblib.dump(pipe, f"models/{name}.joblib")

# самые "весомые" слова для каждого класса из логрегрессии
logreg = joblib.load("models/logreg.joblib")
vocab = logreg.named_steps["tfidf"].get_feature_names_out()
coef = logreg.named_steps["clf"].coef_
rows = []
for cls in range(3):
    top = coef[cls].argsort()[::-1][:25]
    for i in top:
        rows.append({"класс": LABELS[cls], "слово": vocab[i], "вес": round(coef[cls][i], 3)})
pd.DataFrame(rows).to_csv("results/logreg_top_words.csv", index=False)

print("\nитого:")
print(pd.DataFrame(all_metrics)[["model", "best_C", "accuracy", "macro_f1", "train_time_sec"]])

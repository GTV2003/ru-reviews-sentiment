# Предсказания всех трёх моделей для одного отзыва.
# Используется сайтом на PHP: текст приходит на stdin, ответ - JSON в stdout.
#   echo "платье отличное" | python predict.py
import json
import sys
from pathlib import Path

import joblib

from preprocessing import LABELS, preprocess_classic

ROOT = Path(__file__).resolve().parent
_models = {}


def _load():
    if not _models:
        # joblib-файлы мы сохранили сами в 3_train_classic.py
        for n in ["svm", "logreg"]:
            _models[n] = joblib.load(ROOT / f"models/{n}.joblib")
        if (ROOT / "models/lstm.pt").exists():
            from lstm_model import load_trained
            _models["lstm"] = load_trained()
    return _models


def predict_all(text):
    models = _load()
    lemma = preprocess_classic(text)
    res = {"svm": {"label": int(models["svm"].predict([lemma])[0]), "proba": None}}
    p = models["logreg"].predict_proba([lemma])[0]
    res["logreg"] = {"label": int(p.argmax()), "proba": [round(float(x), 4) for x in p]}
    if "lstm" in models:
        from lstm_model import predict_proba
        model, vocab = models["lstm"]
        p = predict_proba(model, vocab, [text])[0]
        res["lstm"] = {"label": int(p.argmax()), "proba": [round(float(x), 4) for x in p]}
    return res


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    text = sys.stdin.read().strip()
    out = predict_all(text) if text else {}
    out["labels"] = [LABELS[i] for i in range(3)]
    print(json.dumps(out, ensure_ascii=False))

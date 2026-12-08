# общие функции оценки - чтобы у всех моделей метрики считались одинаково

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from preprocessing import LABELS

names = [LABELS[i] for i in range(3)]


def save_results(model_name, test_df, y_pred, train_time=None):
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    y_true = test_df["label"].values

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== {model_name} ===")
    print(f"accuracy {acc:.4f}  macro-F1 {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=names, digits=3))

    report = classification_report(y_true, y_pred, target_names=names, output_dict=True)
    metrics = {
        "model": model_name,
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "f1_per_class": {n: round(report[n]["f1-score"], 4) for n in names},
        "train_time_sec": None if train_time is None else round(train_time, 1),
    }
    with open(f"results/{model_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # предсказания на тесте - потом разбираем ошибки в приложении
    out = pd.DataFrame({"text": test_df["text"].values, "label": y_true, "pred": y_pred})
    out.to_csv(f"results/{model_name}_test_pred.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("предсказано")
    ax.set_ylabel("на самом деле")
    ax.set_title(f"{model_name}, macro-F1 = {f1:.3f}")
    fig.tight_layout()
    fig.savefig(f"figures/cm_{model_name}.png", dpi=120)
    plt.close(fig)

    return metrics

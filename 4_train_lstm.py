# обучение BiLSTM. эмбеддинги учатся с нуля (без лемматизации, на text_clean)
# ранняя остановка по macro-F1 на val

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from evaluate import save_results
from lstm_model import LSTMClassifier, Vocab, collate, load_trained, predict_proba

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(8)

EPOCHS = 10
PATIENCE = 2
BATCH = 128
LR = 2e-3

train = pd.read_parquet("data/train.parquet")
val = pd.read_parquet("data/val.parquet")
test = pd.read_parquet("data/test.parquet")

vocab = Vocab.build(train["text_clean"])
print("размер словаря:", len(vocab))
vocab.save("models/lstm_vocab.json")

train_ds = [(vocab.encode(t), y) for t, y in zip(train["text"], train["label"])]
val_ds = [(vocab.encode(t), y) for t, y in zip(val["text"], val["label"])]
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, collate_fn=collate)
val_dl = DataLoader(val_ds, batch_size=512, collate_fn=collate)

model = LSTMClassifier(len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()
print("параметров:", sum(p.numel() for p in model.parameters()))


def evaluate_val():
    model.eval()
    preds, total_loss = [], 0
    with torch.no_grad():
        for X, lengths, y in val_dl:
            logits = model(X, lengths)
            total_loss += loss_fn(logits, y).item() * len(y)
            preds.append(logits.argmax(1))
    preds = torch.cat(preds).numpy()
    return total_loss / len(val_ds), f1_score(val["label"], preds, average="macro")


history = []
best_f1, bad_epochs = 0, 0
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0
    for X, lengths, y in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(X, lengths), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(y)
    train_loss = total / len(train_ds)
    val_loss, val_f1 = evaluate_val()
    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1": val_f1})
    print(f"epoch {epoch}: train loss {train_loss:.4f} | val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f}"
          f"  ({time.time() - t0:.0f} c)")

    if val_f1 > best_f1:
        best_f1, bad_epochs = val_f1, 0
        torch.save(model.state_dict(), "models/lstm.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("val не растёт, останавливаемся")
            break
train_time = time.time() - t0

pd.DataFrame(history).to_csv("results/lstm_history.csv", index=False)

# кривые обучения
h = pd.DataFrame(history)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(h["epoch"], h["train_loss"], "o-", label="train")
ax1.plot(h["epoch"], h["val_loss"], "o-", label="val")
ax1.set_title("loss")
ax1.set_xlabel("эпоха")
ax1.legend()
ax2.plot(h["epoch"], h["val_f1"], "o-", color="green")
ax2.set_title("macro-F1 на val")
ax2.set_xlabel("эпоха")
fig.tight_layout()
fig.savefig("figures/lstm_history.png", dpi=120)

# тест на лучшей эпохе
model, vocab = load_trained()
pred = predict_proba(model, vocab, test["text"].tolist()).argmax(1)
m = save_results("lstm", test, pred, train_time)
m["best_epoch"] = int(h["val_f1"].idxmax() + 1)
with open("results/lstm_metrics.json", "w", encoding="utf-8") as f:
    json.dump(m, f, ensure_ascii=False, indent=2)

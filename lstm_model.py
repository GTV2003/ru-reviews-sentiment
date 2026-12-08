# модель BiLSTM + словарь, вынесено отдельно, чтобы импортировать и в обучении, и в стримлите

import json
from collections import Counter

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from preprocessing import preprocess_lstm

PAD, UNK = 0, 1
MAX_LEN = 80  # 75% отзывов короче 30 слов, 80 с запасом


class Vocab:
    def __init__(self, itos):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, texts, min_freq=2, max_size=30000):
        cnt = Counter()
        for t in texts:
            cnt.update(t.split())
        words = [w for w, c in cnt.most_common(max_size) if c >= min_freq]
        return cls(["<pad>", "<unk>"] + words)

    def encode(self, text):
        ids = [self.stoi.get(w, UNK) for w in preprocess_lstm(text)[:MAX_LEN]]
        return ids or [UNK]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def __len__(self):
        return len(self.itos)


def collate(batch):
    # batch: список (ids, label)
    lengths = torch.tensor([len(x) for x, _ in batch])
    X = torch.full((len(batch), lengths.max()), PAD, dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        X[i, :len(ids)] = torch.tensor(ids)
    y = torch.tensor([lbl for _, lbl in batch])
    return X, lengths, y


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=128, n_classes=3, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        # max pooling + mean pooling по выходам lstm -> 2 * 2 * hidden
        self.fc = nn.Linear(4 * hidden, n_classes)

    def forward(self, x, lengths):
        emb = self.drop(self.emb(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)  # (B, T, 2H)

        mask = (torch.arange(out.size(1))[None, :] < lengths[:, None]).unsqueeze(-1).to(out.device)
        mean = (out * mask).sum(1) / lengths[:, None].to(out.device)
        mx = out.masked_fill(~mask, -1e9).max(1).values
        return self.fc(self.drop(torch.cat([mean, mx], dim=1)))


def load_trained(model_dir="models"):
    vocab = Vocab.load(f"{model_dir}/lstm_vocab.json")
    model = LSTMClassifier(len(vocab))
    model.load_state_dict(torch.load(f"{model_dir}/lstm.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, vocab


@torch.no_grad()
def predict_proba(model, vocab, texts, batch_size=256):
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = [(vocab.encode(t), 0) for t in texts[i:i + batch_size]]
        X, lengths, _ = collate(batch)
        probs.append(torch.softmax(model(X, lengths), dim=1))
    return torch.cat(probs).numpy()

# Классификация русскоязычных отзывов на три класса тональности

Датасет: [ImpulseLeap/ru-comments-classification](https://huggingface.co/datasets/ImpulseLeap/ru-comments-classification)
(0 — негатив, 1 — нейтрально, 2 — позитив)

## Как запустить

```
pip install -r requirements.txt
python make_splits.py      # скачать данные и разбить на train/val/test -> data/
python eda.py              # графики -> figures/
python train_classic.py    # TF-IDF + SVM и LogReg -> models/, results/
python train_lstm.py       # BiLSTM (на CPU ~6-7 минут)
streamlit run app.py       # презентация
```

## Файлы

| файл | что делает |
|---|---|
| `preprocessing.py` | очистка, токенизация, лемматизация — общая для всех |
| `make_splits.py` | загрузка, удаление дублей и утечек, разбиение 90/10 (seed 42) |
| `eda.py` | разведочный анализ |
| `evaluate.py` | метрики, матрица ошибок, сохранение предсказаний — одинаково для всех моделей |
| `train_classic.py` | SVM и логистическая регрессия, подбор C по val |
| `lstm_model.py`, `train_lstm.py` | BiLSTM на PyTorch |
| `app.py` | презентация в Streamlit |
| `conclusions.md` | выводы (показываются на последнем слайде) |

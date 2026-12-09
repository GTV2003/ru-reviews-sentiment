# Классификация русскоязычных отзывов на три класса тональности

Датасет: [ImpulseLeap/ru-comments-classification](https://huggingface.co/datasets/ImpulseLeap/ru-comments-classification)
(отзывы на одежду с маркетплейса; 0 — негатив, 1 — нейтрально, 2 — позитив).
В карточке датасета источник не указан, но по текстам это почти наверняка **AliExpress**:
«Али» / «Алиэкспресс» упоминается в ~1 270 отзывах, «спор» с продавцом — в ~3 460, а Wildberries и Ozon — ни разу.

Презентация: **https://ru-reviews-sentiment.streamlit.app** (та же презентация на PHP — в папке `php_site/`, см. ниже)

## Результаты на test (5 000 отзывов)

| модель | accuracy | macro-F1 | обучение |
|---|---|---|---|
| TF-IDF + SVM | 0.754 | **0.753** | 2 с |
| TF-IDF + логистическая регрессия | 0.752 | 0.752 | 9 с |
| BiLSTM | 0.749 | 0.748 | ~6 мин на CPU |

## Для проверки

**Весь ход работы с выводами ячеек — в [`project.ipynb`](project.ipynb)**: загрузка и предобработка данных,
EDA, подбор гиперпараметров и обучение SVM / логистической регрессии, обучение LSTM по эпохам,
метрики, матрицы ошибок, разбор ошибок и выводы.

Тот же код разложен по скриптам:

| этап | файл |
|---|---|
| 1. Предобработка: очистка, токенизация, лемматизация | `preprocessing.py` |
| 1. Загрузка данных, удаление дублей и утечек, разбиение train / val / test | `1_make_splits.py` |
| Разведочный анализ | `2_eda.py` |
| 2. Простой NLP: TF-IDF + SVM и логистическая регрессия, подбор C | `3_train_classic.py` |
| 3. Продвинутый NLP: модель BiLSTM | `lstm_model.py` |
| 3. Обучение LSTM с ранней остановкой | `4_train_lstm.py` |
| Метрики и матрицы ошибок (одинаково для всех моделей) | `evaluate.py` |
| 4. Презентация в Streamlit (интерактивные графики на Altair) | `app.py`, `conclusions.md` |

Результаты обучения: `models/` — обученные модели, `results/` — метрики, предсказания на test, история обучения LSTM,
`figures/` — графики.

## Как запустить

```
pip install -r requirements.txt
python 1_make_splits.py  # скачать данные и разбить на train/val/test -> data/
python 2_eda.py  # графики -> figures/
python 3_train_classic.py  # TF-IDF + SVM и LogReg -> models/, results/
python 4_train_lstm.py  # BiLSTM (на CPU ~6-7 минут)
streamlit run app.py       # презентация
```

### Версия презентации на PHP

Те же 7 слайдов: графики рисуются в SVG прямо на PHP (без внешних библиотек), демо вызывает `predict.py`,
потому что модели обучены на Python. Нужен PHP 8+ и Python с библиотеками из `requirements.txt`.

```
python php_site/export_data.py      # данные для графиков -> php_site/data.json (уже лежит в репозитории)
php -S localhost:8080 -t php_site   # открыть http://localhost:8080, листать стрелками ← →
```

Если Python запускается не командой `python`, путь к нему задаётся переменной окружения `PYTHON`.

Или открыть `project.ipynb` и выполнить все ячейки по порядку (нужен ещё `pip install jupyter`).

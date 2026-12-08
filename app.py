# презентация проекта: streamlit run app.py

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import LABELS, clean_text, preprocess_classic

st.set_page_config(page_title="Тональность отзывов", page_icon="💬", layout="wide")

MODEL_NAMES = {"svm": "TF-IDF + SVM", "logreg": "TF-IDF + LogReg", "lstm": "BiLSTM"}
EMOJI = {"негатив": "🔴", "нейтрально": "⚪", "позитив": "🟢"}


@st.cache_data
def load_data():
    return {s: pd.read_parquet(f"data/{s}.parquet") for s in ["train", "val", "test"]}


@st.cache_data
def load_metrics():
    rows = []
    for name in MODEL_NAMES:
        p = Path(f"results/{name}_metrics.json")
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


@st.cache_resource
def load_models():
    # joblib-файлы мы сохранили сами в train_classic.py, поэтому грузим без опаски
    models = {n: joblib.load(f"models/{n}.joblib") for n in ["svm", "logreg"]}
    try:
        from lstm_model import load_trained
        models["lstm"] = load_trained()
    except Exception as e:  # если torch не стоит - приложение всё равно работает
        st.sidebar.warning(f"LSTM не загрузилась: {e}")
    return models


def predict_all(text):
    models = load_models()
    res = {}
    lemma = preprocess_classic(text)
    for n in ["svm", "logreg"]:
        res[n] = int(models[n].predict([lemma])[0])
    res["logreg_proba"] = models["logreg"].predict_proba([lemma])[0]
    if "lstm" in models:
        from lstm_model import predict_proba
        model, vocab = models["lstm"]
        p = predict_proba(model, vocab, [text])[0]
        res["lstm"] = int(p.argmax())
        res["lstm_proba"] = p
    return res


data = load_data()
metrics = load_metrics()

st.sidebar.title("💬 Тональность отзывов")
page = st.sidebar.radio("Раздел", [
    "1. Задача и данные",
    "2. Разведочный анализ",
    "3. Предобработка",
    "4. Модели",
    "5. Результаты",
    "6. Разбор ошибок",
    "7. Попробовать самому",
    "8. Выводы",
])

# ---------------------------------------------------------------
if page.startswith("1"):
    st.title("Классификация русскоязычных отзывов на три класса тональности")
    st.markdown("""
**Задача:** по тексту отзыва на товар определить его тональность — негатив, нейтрально или позитив.

**Зачем:** автоматический мониторинг отзывов на маркетплейсе, поиск проблемных товаров и продавцов,
приоритизация обращений в поддержку.

**Датасет:** [ImpulseLeap/ru-comments-classification](https://huggingface.co/datasets/ImpulseLeap/ru-comments-classification)
— отзывы покупателей на одежду с маркетплейса (по структуре совпадает с RuReviews).
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("train", f"{len(data['train']):,}".replace(",", " "))
    c2.metric("val", f"{len(data['val']):,}".replace(",", " "))
    c3.metric("test", f"{len(data['test']):,}".replace(",", " "))
    st.caption("Исходно: 44 988 отзывов в train и 5 000 в validation. Validation используем как test, "
               "а из train отрезали 10% под val. Удалили 21 пустой текст, 856 дубликатов "
               "и 123 отзыва, которые повторялись в test.")

    st.subheader("Как выглядят отзывы")
    train = data["train"]
    for lbl in range(3):
        st.markdown(f"**{EMOJI[LABELS[lbl]]} {LABELS[lbl]} (label = {lbl})**")
        for t in train[train["label"] == lbl]["text"].sample(3, random_state=1):
            st.markdown(f"> {t[:300]}")

# ---------------------------------------------------------------
elif page.startswith("2"):
    st.title("Разведочный анализ")
    st.image("figures/classes.png")
    st.markdown("Классы **сбалансированы** — примерно по трети в каждой выборке. "
                "Поэтому accuracy и macro-F1 почти совпадают, но основной метрикой берём macro-F1.")

    c1, c2 = st.columns(2)
    c1.image("figures/lengths.png")
    c2.image("figures/lengths_box.png")
    st.markdown("Отзывы короткие: медиана около 15 слов. **Негативные отзывы длиннее** — "
                "людям есть что рассказать, когда что-то пошло не так.")

    st.image("figures/top_words.png")
    st.markdown("""
- **«не»** — самое частое слово во всех классах, но в негативе его в 3 раза больше, чем в позитиве.
  Хорошо, что не выкинули его со стоп-словами.
- В негативе: *продавец, деньги, прийти, вернуть, спор, месяц* — товар не пришёл, открывали спор, возвращали деньги.
- В позитиве: *хороший, качество, спасибо, доставка, отличный, рекомендовать, довольный*.
- В нейтральном: *размер, но, маленький, короткий* — товар в целом ок, но есть претензии к посадке.
  Частое **«но»** говорит о смешанных отзывах.
""")
    st.info("Смайлы `)))` встречаются в 6.2% позитивных отзывов и только в 0.9% негативных, "
            "`(((` — наоборот. Поэтому мы не выкидываем их при очистке, а заменяем на токены.")

# ---------------------------------------------------------------
elif page.startswith("3"):
    st.title("Предобработка")
    st.markdown("""
1. нижний регистр, `ё → е`, удаление ссылок
2. смайлы `:)`, `)))` → `смайлпозитив`, `:(`, `(((` → `смайлнегатив`
3. токенизация — оставляем только буквы и цифры
4. **для SVM и LogReg:** лемматизация (pymorphy3) и удаление стоп-слов.
   Слова **«не», «но», «без», «очень» не удаляем** — они меняют тональность
5. **для LSTM:** без лемматизации и стоп-слов — нейросеть сама разберётся с формами слов
""")
    st.subheader("Как это работает")
    text = st.text_area("Отзыв", "Платье НЕ понравилось((( Ткань тонкая, но цвет красивый :)")
    st.markdown("**После очистки (вход LSTM):**")
    st.code(clean_text(text), language=None)
    st.markdown("**После лемматизации (вход TF-IDF):**")
    st.code(preprocess_classic(text), language=None)

# ---------------------------------------------------------------
elif page.startswith("4"):
    st.title("Модели")
    st.markdown("""
### Простой NLP: TF-IDF + линейные модели
- **TF-IDF** по униграммам и биграммам (min_df=2, sublinear_tf) — биграммы ловят «не подойти», «не соответствовать»
- **SVM** (LinearSVC) и **логистическая регрессия**
- параметр регуляризации **C** подбирали по val, затем дообучали на train + val
""")
    if metrics:
        tbl = pd.DataFrame(metrics).set_index("model")
        cols = [c for c in ["best_C"] if c in tbl]
        if cols:
            st.dataframe(tbl.loc[["svm", "logreg"], cols].rename(index=MODEL_NAMES))
    st.markdown("""
### Продвинутый NLP: BiLSTM
- словарь — все слова, которые встретились в train хотя бы 2 раза (16.7 тыс.), остальные → `<unk>`
- эмбеддинги 128, учатся с нуля вместе с моделью
- двунаправленный LSTM, 128 нейронов в каждую сторону
- поверх выходов LSTM — **mean + max pooling**, dropout 0.3, линейный слой на 3 класса
- Adam, lr = 0.002, batch 128, **ранняя остановка** по macro-F1 на val
""")
    if Path("figures/lstm_history.png").exists():
        st.image("figures/lstm_history.png")
        st.caption("После 3-й эпохи loss на val начинает расти — модель переобучается, "
                   "поэтому берём веса с лучшей эпохи.")

# ---------------------------------------------------------------
elif page.startswith("5"):
    st.title("Результаты на test (5 000 отзывов)")
    if not metrics:
        st.error("Нет результатов — сначала запустите train_classic.py и train_lstm.py")
        st.stop()

    tbl = pd.DataFrame(metrics)
    per_class = pd.DataFrame(tbl["f1_per_class"].tolist())
    tbl = pd.concat([tbl[["model", "accuracy", "macro_f1", "train_time_sec"]], per_class], axis=1)
    tbl["model"] = tbl["model"].map(MODEL_NAMES)
    tbl = tbl.rename(columns={"model": "модель", "macro_f1": "macro-F1",
                              "train_time_sec": "обучение, с", "негатив": "F1 негатив",
                              "нейтрально": "F1 нейтрально", "позитив": "F1 позитив"})
    score_cols = ["accuracy", "macro-F1", "F1 негатив", "F1 нейтрально", "F1 позитив"]
    styled = (tbl.set_index("модель").style
              .format("{:.3f}", subset=score_cols).format("{:.0f}", subset=["обучение, с"])
              .highlight_max(subset=score_cols, props="font-weight: bold; color: #2e7d32"))
    st.dataframe(styled, use_container_width=True)

    st.bar_chart(tbl.set_index("модель")[["F1 негатив", "F1 нейтрально", "F1 позитив"]], stack=False,
                 color=["#d9534f", "#9e9e9e", "#5cb85c"])

    st.subheader("Матрицы ошибок")
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        col.image(f"figures/cm_{m['model']}.png")
    st.markdown("Позитив модели узнают хорошо (F1 ≈ 0.87). Почти все ошибки — **на границе с нейтральным "
                "классом**: нейтральное путают и с негативом, и с позитивом. "
                "Негатив с позитивом путаются редко.")

    st.subheader("Самые важные слова (логистическая регрессия)")
    top = pd.read_csv("results/logreg_top_words.csv")
    cols = st.columns(3)
    for col, cls in zip(cols, ["негатив", "нейтрально", "позитив"]):
        col.markdown(f"**{EMOJI[cls]} {cls}**")
        col.dataframe(top[top["класс"] == cls][["слово", "вес"]].head(15), hide_index=True)
    st.markdown("""
- биграммы сработали: *не вернуть, не соответствовать, не рекомендовать* — сильные признаки негатива
- в нейтральном классе есть **«три звезды»** и **«троечка»** — похоже, нейтральные отзывы это оценки на 3 звезды.
  Отсюда и смешанный характер: *не очень, ожидать хороший, огорчить*
- смайлы попали в топ: `смайлпозитив` у позитива, `смайлнегатив` у нейтрального
""")

# ---------------------------------------------------------------
elif page.startswith("6"):
    st.title("Разбор ошибок")
    available = [m["model"] for m in metrics]
    name = st.selectbox("Модель", available, format_func=MODEL_NAMES.get, index=len(available) - 1)
    pred = pd.read_csv(f"results/{name}_test_pred.csv")
    pred["правильно"] = pred["label"].map(LABELS)
    pred["модель"] = pred["pred"].map(LABELS)

    errors = pred[pred["label"] != pred["pred"]]
    st.markdown(f"Ошибок: **{len(errors)}** из {len(pred)} ({len(errors) / len(pred):.1%})")
    st.dataframe(pd.crosstab(errors["правильно"], errors["модель"]))

    c1, c2 = st.columns(2)
    true_cls = c1.selectbox("На самом деле", ["негатив", "нейтрально", "позитив"])
    pred_cls = c2.selectbox("Модель сказала", ["позитив", "нейтрально", "негатив"])
    sub = errors[(errors["правильно"] == true_cls) & (errors["модель"] == pred_cls)]
    n = min(10, len(sub))
    if n == 0:
        st.write("Таких ошибок нет")
    else:
        for t in sub["text"].sample(n, random_state=0):
            st.markdown(f"> {t[:400]}")

    st.markdown("""
**Что видно по ошибкам:**
- **смешанные отзывы** — «Повязка пришла вовремя, но вся драная. Очень жаль» (негатив → модель: нейтрально),
  «Шорты пришли с браком.. в остальном все отлично» (нейтрально → позитив). Граница нейтрального класса размыта
- **шум в разметке** — «фигня. выкинутые деньги» размечено как нейтральное, «товар не пришел, вернули деньги» —
  как позитив, «мне не очень понравилась, материал грубоватый…» — тоже позитив. Тут модель права, а разметка нет:
  видимо, метка взята из звёзд, которые человек поставил, а не из текста
- **отзывы про размер** — «Узковаты и коротковаты рукава»: без явных оценочных слов непонятно, плохо это или нормально
- **иронию и сравнения** модель не понимает: «на картинке начёс большой и толстый, а на деле как колготки»
- попадаются отзывы **на английском** («Skirt came ripped»), их модель не знает
""")

# ---------------------------------------------------------------
elif page.startswith("7"):
    st.title("Попробовать самому")
    text = st.text_area("Напишите отзыв", "Шли долго, но платье отличное, размер подошёл")
    if st.button("Определить тональность", type="primary") and text.strip():
        res = predict_all(text)
        cols = st.columns(3)
        for col, n in zip(cols, ["svm", "logreg", "lstm"]):
            if n not in res:
                continue
            lbl = LABELS[res[n]]
            col.markdown(f"**{MODEL_NAMES[n]}**")
            col.markdown(f"### {EMOJI[lbl]} {lbl}")
            proba = res.get(f"{n}_proba")
            if proba is not None:
                for i, p in enumerate(proba):
                    col.progress(float(p), text=f"{LABELS[i]}: {p:.0%}")
        st.caption("У LinearSVC нет вероятностей, поэтому показываем только класс.")

    st.markdown("Примеры для проверки:")
    for ex in ["Отличное качество, спасибо продавцу!", "Пришло через два месяца, размер не тот, деньги вернули",
               "Нормально, за свои деньги пойдёт", "Ну просто супер, рукав порвался на второй день"]:
        st.code(ex, language=None)

# ---------------------------------------------------------------
elif page.startswith("8"):
    st.title("Выводы")
    if metrics:
        best = max(metrics, key=lambda m: m["macro_f1"])
        st.success(f"Лучшая модель: **{MODEL_NAMES[best['model']]}**, macro-F1 = {best['macro_f1']:.3f}")
    conclusions = Path("conclusions.md")
    if conclusions.exists():
        st.markdown(conclusions.read_text(encoding="utf-8"))

# презентация проекта: streamlit run app.py

import json
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from preprocessing import LABELS, preprocess_classic

st.set_page_config(page_title="Тональность отзывов", page_icon="💬", layout="wide")

MODEL_NAMES = {"svm": "TF-IDF + SVM", "logreg": "TF-IDF + LogReg", "lstm": "BiLSTM"}
EMOJI = {"негатив": "🔴", "нейтрально": "⚪", "позитив": "🟢"}
ORDER = ["негатив", "нейтрально", "позитив"]
CLASS_COLOR = alt.Scale(domain=ORDER, range=["#d9534f", "#9e9e9e", "#5cb85c"])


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


# --- данные для графиков считаем один раз и кэшируем ---

@st.cache_data
def eda_tables():
    d = load_data()
    df = pd.concat([x.assign(выборка=s) for s, x in d.items()])
    df["класс"] = df["label"].map(LABELS)
    df["слов"] = df["text_clean"].str.split().str.len()

    counts = df.groupby(["выборка", "класс"]).size().reset_index(name="отзывов")

    # доля отзывов каждой длины внутри класса (до 80 слов, шаг 2)
    short = df[df["слов"] <= 80].copy()
    short["длина"] = short["слов"] // 2 * 2
    lengths = short.groupby(["класс", "длина"]).size().reset_index(name="n")
    lengths["доля"] = lengths["n"] / lengths["класс"].map(df["класс"].value_counts())
    medians = df.groupby("класс")["слов"].median()

    top = []
    train = d["train"]
    for cls in ORDER:
        words = Counter()
        for t in train.loc[train["label"].map(LABELS) == cls, "text_lemma"]:
            words.update(t.split())
        for w, n in words.most_common(15):
            top.append({"класс": cls, "слово": w, "встречается": n})
    return counts, lengths, medians, pd.DataFrame(top)


@st.cache_data
def confusion(name):
    pred = pd.read_csv(f"results/{name}_test_pred.csv")
    cm = pd.crosstab(pred["label"].map(LABELS), pred["pred"].map(LABELS))
    cm = cm.reindex(index=ORDER, columns=ORDER, fill_value=0)
    long = cm.stack().reset_index()
    long.columns = ["на самом деле", "предсказано", "отзывов"]
    long["доля"] = long["отзывов"] / long["на самом деле"].map(cm.sum(axis=1))
    return long


def cm_chart(name, f1):
    cm = confusion(name)
    title = alt.Title(MODEL_NAMES[name], subtitle=f"macro-F1 = {f1:.3f}", subtitleColor="#9e9e9e")
    base = alt.Chart(cm, title=title).encode(
        x=alt.X("предсказано:N", sort=ORDER, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("на самом деле:N", sort=ORDER),
    )
    tooltip = ["на самом деле", "предсказано", "отзывов", alt.Tooltip("доля:Q", format=".1%")]
    heat = base.mark_rect().encode(color=alt.Color("доля:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]),
                                                   legend=None), tooltip=tooltip)
    text = base.mark_text(fontSize=15).encode(
        text=alt.Text("доля:Q", format=".0%"),
        color=alt.condition(alt.datum["доля"] > 0.5, alt.value("white"), alt.value("black")),
        tooltip=tooltip,
    )
    return (heat + text).properties(width=250, height=200)


data = load_data()
metrics = load_metrics()

PAGES = ["Задача и данные", "Разведочный анализ", "Модели", "Результаты",
         "Разбор ошибок", "Попробовать самому", "Выводы"]
st.sidebar.title("💬 Тональность отзывов")
page = st.sidebar.radio("Раздел", PAGES, format_func=lambda p: f"{PAGES.index(p) + 1}. {p}")

# ---------------------------------------------------------------
if page == "Задача и данные":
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
    # типичные примеры из train - выбирали те, где метка однозначная
    # (случайные примеры часто попадали на спорную разметку, она разобрана в "Разборе ошибок")
    examples = {
        0: ["Очень плохо, посылка не пришла, вернули не всю сумму денег, не советую!",
            "блузка пришла вообще другого размера,не того которого заказывала. в итоге очень велика. "
            "зря потратила деньги!",
            "Продавец обманул! Товар не выслан! Спор решала администрация сайта! Им спасибо! "
            "Продавец аферист! Не рекомендую!"],
        1: ["качество не очень. на картинке красиво. так не очень",
            "цвет отличается намного бледнее чем на картинке, материал очень тонкий синтетика",
            "качество материала не очень, немного маломерят, на российский 46 взяла xl, чуть тянет в груди "
            "и короткие и узковатые рукава"],
        2: ["платье очень хорошее.качественное.Спасибо продавцу.",
            "Очень рада за доставку на дом, платье качественное и красивое,  очень рада))",
            "очень красивый тёплый и приятный свитер. доставка быстрая )))"],
    }
    for lbl, texts in examples.items():
        st.markdown(f"**{EMOJI[LABELS[lbl]]} {LABELS[lbl]} (label = {lbl})**")
        for t in texts:
            st.markdown(f"> {t}")
    st.caption("Нейтральный класс — это не «без эмоций», а скорее «3 звезды»: товар так себе, "
               "но без катастрофы.")

# ---------------------------------------------------------------
elif page == "Разведочный анализ":
    st.title("Разведочный анализ")
    counts, lengths, medians, top = eda_tables()

    chart = alt.Chart(counts, title="Количество отзывов по классам").mark_bar().encode(
        x=alt.X("выборка:N", sort=["train", "val", "test"], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("класс:N", sort=ORDER),
        y="отзывов:Q",
        color=alt.Color("класс:N", scale=CLASS_COLOR),
        tooltip=["выборка", "класс", "отзывов"],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")
    st.markdown("Классы **сбалансированы** — примерно по трети в каждой выборке. "
                "Поэтому accuracy и macro-F1 почти совпадают, но основной метрикой берём macro-F1.")

    chart = alt.Chart(lengths, title="Длина отзыва в словах (до 80 слов)").mark_line(point=True).encode(
        x=alt.X("длина:Q", title="слов в отзыве"),
        y=alt.Y("доля:Q", title="доля отзывов класса", axis=alt.Axis(format="%")),
        color=alt.Color("класс:N", scale=CLASS_COLOR),
        tooltip=["класс", "длина", alt.Tooltip("доля:Q", format=".1%")],
    ).properties(height=300).interactive()
    st.altair_chart(chart, width="stretch")
    st.markdown(f"Отзывы короткие: медиана {medians['позитив']:.0f} слов у позитивных, "
                f"{medians['нейтрально']:.0f} у нейтральных и {medians['негатив']:.0f} у негативных. "
                "**Негативные отзывы длиннее** — людям есть что рассказать, когда что-то пошло не так.")

    st.subheader("Самые частые слова (леммы, без стоп-слов)")
    cols = st.columns(3)
    for col, cls in zip(cols, ORDER):
        chart = alt.Chart(top[top["класс"] == cls], title=f"{EMOJI[cls]} {cls}").mark_bar(
            color=CLASS_COLOR.range[ORDER.index(cls)]).encode(
            x=alt.X("встречается:Q", title=None),
            y=alt.Y("слово:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["слово", "встречается"],
        ).properties(height=380)
        col.altair_chart(chart, width="stretch")
    st.markdown("""
- **«не»** — самое частое слово во всех классах, но в негативе его в 3 раза больше, чем в позитиве.
  Хорошо, что не выкинули его со стоп-словами.
- В негативе: *продавец, деньги, прийти, вернуть, спор* — товар не пришёл, открывали спор, возвращали деньги.
- В позитиве: *хороший, качество, спасибо, доставка, отличный*.
- В нейтральном: *размер, но, маленький* — товар в целом ок, но есть претензии к посадке.
  Частое **«но»** говорит о смешанных отзывах.
""")
    st.info("Смайлы `)))` встречаются в 6.2% позитивных отзывов и только в 0.9% негативных, "
            "`(((` — наоборот. Поэтому при очистке мы не выкидываем их, а заменяем на токены.")

# ---------------------------------------------------------------
elif page == "Модели":
    st.title("Модели")
    st.markdown("""
### Простой NLP: TF-IDF + линейные модели
- текст лемматизируем (pymorphy3) и убираем стоп-слова, но **«не», «но», «без», «очень» оставляем** — они меняют тональность
- **TF-IDF** по униграммам и биграммам (min_df=2, sublinear_tf) — биграммы ловят «не подойти», «не соответствовать»
- **SVM** (LinearSVC) и **логистическая регрессия**
- параметр регуляризации **C** подбирали по val, затем дообучали на train + val
""")
    if metrics:
        tbl = pd.DataFrame(metrics).set_index("model")
        if "best_C" in tbl:
            st.dataframe(tbl.loc[["svm", "logreg"], ["best_C"]].rename(index=MODEL_NAMES))
    st.markdown("""
### Продвинутый NLP: BiLSTM
- на вход — токены без лемматизации: нейросеть сама разберётся с формами слов
- словарь — все слова, которые встретились в train хотя бы 2 раза (16.7 тыс.), остальные → `<unk>`
- эмбеддинги 128, учатся с нуля вместе с моделью
- двунаправленный LSTM, 128 нейронов в каждую сторону
- поверх выходов LSTM — **mean + max pooling**, dropout 0.3, линейный слой на 3 класса
- Adam, lr = 0.002, batch 128, **ранняя остановка** по macro-F1 на val
""")
    hist_path = Path("results/lstm_history.csv")
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        loss = h.melt("epoch", ["train_loss", "val_loss"], var_name="выборка", value_name="loss")
        loss["выборка"] = loss["выборка"].str.replace("_loss", "")
        c1, c2 = st.columns(2)
        c1.altair_chart(alt.Chart(loss, title="loss").mark_line(point=True).encode(
            x=alt.X("epoch:O", title="эпоха"), y=alt.Y("loss:Q", scale=alt.Scale(zero=False)),
            color="выборка:N", tooltip=["epoch", "выборка", alt.Tooltip("loss:Q", format=".4f")],
        ).properties(height=280), width="stretch")
        c2.altair_chart(alt.Chart(h, title="macro-F1 на val").mark_line(point=True, color="#5cb85c").encode(
            x=alt.X("epoch:O", title="эпоха"), y=alt.Y("val_f1:Q", title="macro-F1", scale=alt.Scale(zero=False)),
            tooltip=["epoch", alt.Tooltip("val_f1:Q", format=".4f")],
        ).properties(height=280), width="stretch")
        st.caption("После 3-й эпохи loss на val начинает расти — модель переобучается, "
                   "поэтому берём веса с лучшей эпохи.")

# ---------------------------------------------------------------
elif page == "Результаты":
    st.title("Результаты на test (5 000 отзывов)")
    if not metrics:
        st.error("Нет результатов — сначала запустите train_classic.py и train_lstm.py")
        st.stop()

    tbl = pd.DataFrame(metrics)
    per_class = pd.DataFrame(tbl["f1_per_class"].tolist())
    tbl = pd.concat([tbl[["model", "accuracy", "macro_f1", "train_time_sec"]], per_class], axis=1)
    tbl["model"] = tbl["model"].map(MODEL_NAMES)
    long = tbl.melt("model", ORDER, var_name="класс", value_name="F1")
    tbl = tbl.rename(columns={"model": "модель", "macro_f1": "macro-F1",
                              "train_time_sec": "обучение, с", "негатив": "F1 негатив",
                              "нейтрально": "F1 нейтрально", "позитив": "F1 позитив"})
    score_cols = ["accuracy", "macro-F1", "F1 негатив", "F1 нейтрально", "F1 позитив"]
    styled = (tbl.set_index("модель").style
              .format("{:.3f}", subset=score_cols).format("{:.0f}", subset=["обучение, с"])
              .highlight_max(subset=score_cols, props="font-weight: bold; color: #2e7d32"))
    st.dataframe(styled, width="stretch")

    chart = alt.Chart(long, title="F1 по классам").mark_bar().encode(
        x=alt.X("model:N", title=None, sort=list(MODEL_NAMES.values()), axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("класс:N", sort=ORDER),
        y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("класс:N", scale=CLASS_COLOR),
        tooltip=["model", "класс", alt.Tooltip("F1:Q", format=".3f")],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")

    st.subheader("Матрицы ошибок")
    st.caption("Доля от отзывов каждого класса; наведите на клетку, чтобы увидеть число отзывов.")
    charts = [cm_chart(m["model"], m["macro_f1"]) for m in metrics]
    st.altair_chart(alt.hconcat(*charts, spacing=40), width="content")
    st.markdown("Позитив модели узнают хорошо (F1 ≈ 0.87). Почти все ошибки — **на границе с нейтральным "
                "классом**: нейтральное путают и с негативом, и с позитивом. "
                "Негатив с позитивом путаются редко.")

    st.subheader("Самые важные слова (логистическая регрессия)")
    top = pd.read_csv("results/logreg_top_words.csv")
    cols = st.columns(3)
    for col, cls in zip(cols, ORDER):
        chart = alt.Chart(top[top["класс"] == cls].head(15), title=f"{EMOJI[cls]} {cls}").mark_bar(
            color=CLASS_COLOR.range[ORDER.index(cls)]).encode(
            x=alt.X("вес:Q", title="вес в модели"),
            y=alt.Y("слово:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["слово", "вес"],
        ).properties(height=380)
        col.altair_chart(chart, width="stretch")
    st.markdown("""
- биграммы сработали: *не вернуть, не соответствовать, не рекомендовать* — сильные признаки негатива
- в нейтральном классе есть **«три звезды»** и **«троечка»** — похоже, нейтральные отзывы это оценки на 3 звезды.
  Отсюда и смешанный характер: *не очень, ожидать хороший, огорчить*
- смайлы попали в топ: `смайлпозитив` у позитива, `смайлнегатив` у нейтрального
""")

# ---------------------------------------------------------------
elif page == "Разбор ошибок":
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
    true_cls = c1.selectbox("На самом деле", ORDER)
    pred_cls = c2.selectbox("Модель сказала", ORDER[::-1])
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

    st.subheader("Спорная разметка: где ошибается не модель, а датасет")
    st.markdown("Метки, судя по всему, проставлены по звёздам, которые выставил покупатель "
                "(1–2 — негатив, 3 — нейтрально, 4–5 — позитив), а не по тексту. "
                "Поэтому текст и метка иногда расходятся. Три примера из train:")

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
    train = data["train"]
    for text, comment in disputed:
        label = train.loc[train["text"] == text, "label"]
        res = predict_all(text)
        with st.container(border=True):
            st.markdown(f"> {text}")
            lbl = LABELS[int(label.iloc[0])] if len(label) else "?"
            preds = " · ".join(f"{MODEL_NAMES[n]}: {EMOJI[LABELS[res[n]]]} {LABELS[res[n]]}"
                               for n in ["svm", "logreg", "lstm"] if n in res)
            st.markdown(f"**Метка в датасете:** {EMOJI.get(lbl, '')} {lbl}  \n**Модели:** {preds}")
            st.caption(comment)
    st.markdown("Из-за таких отзывов качество упирается примерно в 0.75: часть «ошибок» на test — "
                "на самом деле ошибки разметки.")

# ---------------------------------------------------------------
elif page == "Попробовать самому":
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
elif page == "Выводы":
    st.title("Выводы")
    if metrics:
        best = max(metrics, key=lambda m: m["macro_f1"])
        st.success(f"Лучшая модель: **{MODEL_NAMES[best['model']]}**, macro-F1 = {best['macro_f1']:.3f}")
    conclusions = Path("conclusions.md")
    if conclusions.exists():
        st.markdown(conclusions.read_text(encoding="utf-8"))

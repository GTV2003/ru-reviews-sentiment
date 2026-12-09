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
# pymorphy приводит "деньги" к "деньга" - на графиках показываем по-человечески
NICE_WORD = {"деньга": "деньги", "деньга вернуть": "деньги вернуть"}


def big(chart):
    # крупные подписи на графиках - для проектора
    return (chart.configure_axis(labelFontSize=18, titleFontSize=18)
            .configure_title(fontSize=22, subtitleFontSize=18)
            .configure_legend(labelFontSize=18, titleFontSize=18))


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
    # joblib-файлы мы сохранили сами в 3_train_classic.py, поэтому грузим без опаски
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
            top.append({"класс": cls, "слово": NICE_WORD.get(w, w), "встречается": n})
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
    text = base.mark_text(fontSize=21).encode(
        text=alt.Text("доля:Q", format=".0%"),
        color=alt.condition(alt.datum["доля"] > 0.5, alt.value("white"), alt.value("black")),
        tooltip=tooltip,
    )
    return (heat + text).properties(width=290, height=230)


data = load_data()
metrics = load_metrics()

PAGES = ["Задача и данные", "Разведочный анализ", "Модели", "Результаты",
         "Разбор ошибок", "Попробовать самому", "Выводы"]


def go_to(p):
    st.session_state.page = p


st.sidebar.title("💬 Тональность отзывов")
page = st.sidebar.radio("Раздел", PAGES, key="page", format_func=lambda p: f"{PAGES.index(p) + 1}. {p}")

# ---------------------------------------------------------------
if page == "Задача и данные":
    st.title("Классификация русскоязычных отзывов на три класса тональности")
    st.markdown("**Габараев Владимир, Глухарев Тихон, Головачев Егор, Кобелев Иван, Овсяник Геннадий**")
    st.divider()
    st.markdown("""
**Задача:** по тексту отзыва определить тональность — негатив, нейтрально или позитив.
Пригодится для мониторинга отзывов на маркетплейсе и поиска проблемных товаров и продавцов.

**Датасет:** [ImpulseLeap/ru-comments-classification](https://huggingface.co/datasets/ImpulseLeap/ru-comments-classification)
— отзывы покупателей на одежду. **Маркетплейс — судя по текстам, AliExpress:** в карточке датасета источник
не указан, но «Али» / «Алиэкспресс» упоминается в ~1 270 отзывах, «спор» с продавцом — в ~3 460,
а Wildberries и Ozon — ни разу.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("train — обучаем", f"{len(data['train']):,}".replace(",", " "))
    c2.metric("val — подбираем параметры", f"{len(data['val']):,}".replace(",", " "))
    c3.metric("test — итоговая оценка", f"{len(data['test']):,}".replace(",", " "))
    st.markdown("Убрали пустые тексты, 856 дубликатов и 123 отзыва, которые повторялись в test.")

    st.subheader("Как выглядят отзывы")
    # типичные примеры из train - выбирали те, где метка однозначная
    # (случайные примеры часто попадали на спорную разметку, она разобрана в "Разборе ошибок")
    examples = {
        0: ["Очень плохо, посылка не пришла, вернули не всю сумму денег, не советую!",
            "блузка пришла вообще другого размера,не того которого заказывала. в итоге очень велика. "
            "зря потратила деньги!"],
        1: ["качество не очень. на картинке красиво. так не очень",
            "цвет отличается намного бледнее чем на картинке, материал очень тонкий синтетика"],
        2: ["платье очень хорошее.качественное.Спасибо продавцу.",
            "очень красивый тёплый и приятный свитер. доставка быстрая )))"],
    }
    for col, (lbl, texts) in zip(st.columns(3), examples.items()):
        col.markdown(f"**{EMOJI[LABELS[lbl]]} {LABELS[lbl]}**")
        for t in texts:
            col.markdown(f"> {t}")
    st.markdown("Нейтральный — это не «без эмоций», а скорее «3 звезды»: товар так себе, но без катастрофы.")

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
    ).properties(height=280)
    c1, c2 = st.columns(2)
    c1.altair_chart(big(chart), width="stretch")
    c1.markdown("Классы **сбалансированы**, основная метрика — macro-F1.")

    chart = alt.Chart(lengths, title="Длина отзыва в словах").mark_line(point=True).encode(
        x=alt.X("длина:Q", title="слов в отзыве"),
        y=alt.Y("доля:Q", title="доля отзывов класса", axis=alt.Axis(format="%")),
        color=alt.Color("класс:N", scale=CLASS_COLOR, legend=None),
        tooltip=["класс", "длина", alt.Tooltip("доля:Q", format=".1%")],
    ).properties(height=280).interactive()
    c2.altair_chart(big(chart), width="stretch")
    c2.markdown(f"Отзывы короткие (медиана {medians['позитив']:.0f}–{medians['негатив']:.0f} слов), "
                "**негативные длиннее**.")

    st.subheader("Самые частые слова (леммы, без стоп-слов)")
    cols = st.columns(3)
    for col, cls in zip(cols, ORDER):
        chart = alt.Chart(top[top["класс"] == cls], title=f"{EMOJI[cls]} {cls}").mark_bar(
            color=CLASS_COLOR.range[ORDER.index(cls)]).encode(
            x=alt.X("встречается:Q", title=None),
            y=alt.Y("слово:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
            tooltip=["слово", "встречается"],
        ).properties(height=540)
        col.altair_chart(big(chart), width="stretch")
    st.markdown("""
- **«не»** в негативе встречается в 3 раза чаще, чем в позитиве, поэтому мы не удаляем его вместе со стоп-словами
- негатив — про недоставку и возврат денег (*продавец, деньги, вернуть, спор*), нейтральное — про размер (*размер, но, маленький*)
- смайлы `)))` и `(((` тоже несут тональность — заменяем их на токены, а не выкидываем
""")

# ---------------------------------------------------------------
elif page == "Модели":
    st.title("Модели")
    c1, c2 = st.columns(2)
    c1.markdown("""
### Простой NLP: TF-IDF + SVM / LogReg
- лемматизация (pymorphy3), стоп-слова убираем, но **«не», «но», «без» оставляем**
- **TF-IDF** по словам и парам слов — пары ловят «не подойти», «не соответствовать»
- параметр **C** подобрали по val: 0.1 для SVM, 1 для LogReg
""")
    c2.markdown("""
### Продвинутый NLP: BiLSTM
- на вход — слова как есть, эмбеддинги 128 учатся с нуля
- двунаправленный LSTM (2 × 128) → mean + max pooling → 3 класса
- **ранняя остановка** по macro-F1 на val
""")
    hist_path = Path("results/lstm_history.csv")
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        loss = h.melt("epoch", ["train_loss", "val_loss"], var_name="выборка", value_name="loss")
        loss["выборка"] = loss["выборка"].str.replace("_loss", "")
        c1, c2 = st.columns(2)
        c1.altair_chart(big(alt.Chart(loss, title="loss").mark_line(point=True).encode(
            x=alt.X("epoch:O", title="эпоха"), y=alt.Y("loss:Q", scale=alt.Scale(zero=False)),
            color="выборка:N", tooltip=["epoch", "выборка", alt.Tooltip("loss:Q", format=".4f")],
        ).properties(height=280)), width="stretch")
        c2.altair_chart(big(alt.Chart(h, title="macro-F1 на val").mark_line(point=True, color="#5cb85c").encode(
            x=alt.X("epoch:O", title="эпоха"), y=alt.Y("val_f1:Q", title="macro-F1", scale=alt.Scale(zero=False)),
            tooltip=["epoch", alt.Tooltip("val_f1:Q", format=".4f")],
        ).properties(height=280)), width="stretch")
        st.markdown("Уже после 2-й эпохи качество на val падает — модель переобучается, берём веса 2-й эпохи.")

# ---------------------------------------------------------------
elif page == "Результаты":
    st.title("Результаты на test (5 000 отзывов)")
    if not metrics:
        st.error("Нет результатов — сначала запустите 3_train_classic.py и 4_train_lstm.py")
        st.stop()

    tbl = pd.DataFrame(metrics)
    per_class = pd.DataFrame(tbl["f1_per_class"].tolist())
    tbl = pd.concat([tbl[["model", "accuracy", "macro_f1", "train_time_sec"]], per_class], axis=1)
    tbl["model"] = tbl["model"].map(MODEL_NAMES)
    tbl = tbl.rename(columns={"model": "модель", "macro_f1": "macro-F1",
                              "train_time_sec": "обучение, с", "негатив": "F1 негатив",
                              "нейтрально": "F1 нейтрально", "позитив": "F1 позитив"})
    score_cols = ["accuracy", "macro-F1", "F1 негатив", "F1 нейтрально", "F1 позитив"]
    # таблица markdown-ом: она масштабируется вместе с основным шрифтом, лучшее значение - жирным
    cols = ["модель"] + score_cols + ["обучение, с"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in tbl.iterrows():
        cells = [r["модель"]]
        for c in score_cols:
            v = f"{r[c]:.3f}"
            cells.append(f"**{v}**" if r[c] == tbl[c].max() else v)
        cells.append(f"{r['обучение, с']:.0f}")
        lines.append("| " + " | ".join(cells) + " |")
    st.markdown("\n".join(lines))
    st.markdown("**Все три модели ≈ 0.75 macro-F1**, разница меньше 0.01. "
                "LSTM учится в сотни раз дольше, но не выигрывает.")

    st.subheader("Матрицы ошибок")
    st.markdown("Доля от отзывов каждого класса; наведите на клетку, чтобы увидеть число отзывов.")
    charts = [cm_chart(m["model"], m["macro_f1"]) for m in metrics]
    st.altair_chart(big(alt.hconcat(*charts, spacing=50)), width="content")
    st.markdown("Позитив узнают хорошо (F1 ≈ 0.87). Ошибки — **на границе с нейтральным классом**, "
                "негатив с позитивом путаются редко.")

    st.subheader("Самые важные слова (логистическая регрессия)")
    top = pd.read_csv("results/logreg_top_words.csv")
    top["слово"] = top["слово"].replace(NICE_WORD)
    cols = st.columns(3)
    for col, cls in zip(cols, ORDER):
        chart = alt.Chart(top[top["класс"] == cls].head(15), title=f"{EMOJI[cls]} {cls}").mark_bar(
            color=CLASS_COLOR.range[ORDER.index(cls)]).encode(
            x=alt.X("вес:Q", title="вес в модели"),
            y=alt.Y("слово:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
            tooltip=["слово", "вес"],
        ).properties(height=540)
        col.altair_chart(big(chart), width="stretch")
    st.markdown("""
- пары слов сработали: *не вернуть, не соответствовать, не рекомендовать* — сильные признаки негатива
- у нейтрального класса есть **«три звезды»** и **«троечка»** — нейтральные отзывы, похоже, это оценки на 3 звезды
""")

# ---------------------------------------------------------------
elif page == "Разбор ошибок":
    st.title("Разбор ошибок")
    st.markdown("""
Модели ошибаются примерно на каждом четвёртом отзыве. Типичные причины:
- **смешанные отзывы** — «Шорты пришли с браком.. в остальном все отлично»: граница нейтрального класса размыта
- **ирония и сравнения** — «на картинке начёс большой и толстый, а на деле как колготки»
- **ошибки разметки** — метки, судя по всему, ставили по звёздам покупателя (1–2 — негатив, 3 — нейтрально,
  4–5 — позитив), а не по тексту. Три примера:
""")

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
    for col, (text, comment) in zip(st.columns(3), disputed):
        label = train.loc[train["text"] == text, "label"]
        res = predict_all(text)
        with col.container(border=True):
            st.markdown(f"> {text}")
            lbl = LABELS[int(label.iloc[0])] if len(label) else "?"
            preds = "  \n".join(f"{MODEL_NAMES[n]}: {EMOJI[LABELS[res[n]]]} {LABELS[res[n]]}"
                                for n in ["svm", "logreg", "lstm"] if n in res)
            st.markdown(f"**В датасете:** {EMOJI.get(lbl, '')} {lbl}")
            st.markdown(preds)
            st.markdown(f"*{comment}*")
    st.markdown("Часть «ошибок» на test — на самом деле ошибки разметки. "
                "Поэтому качество и упирается примерно в 0.75.")

    # на защите не показываем, но пригодится, если спросят про конкретные ошибки
    with st.expander("Посмотреть ошибки моделей на test"):
        available = [m["model"] for m in metrics]
        name = st.selectbox("Модель", available, format_func=MODEL_NAMES.get, index=len(available) - 1)
        pred = pd.read_csv(f"results/{name}_test_pred.csv")
        errors = pred[pred["label"] != pred["pred"]]
        st.markdown(f"Ошибок: **{len(errors)}** из {len(pred)} ({len(errors) / len(pred):.1%})")
        c1, c2 = st.columns(2)
        true_cls = c1.selectbox("На самом деле", ORDER)
        pred_cls = c2.selectbox("Модель сказала", ORDER[::-1])
        sub = errors[(errors["label"].map(LABELS) == true_cls) & (errors["pred"].map(LABELS) == pred_cls)]
        if sub.empty:
            st.write("Таких ошибок нет")
        for t in sub["text"].sample(min(10, len(sub)), random_state=0):
            st.markdown(f"> {t[:400]}")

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
        st.markdown("У LinearSVC нет вероятностей, поэтому показываем только класс.")

    st.markdown("Примеры для проверки:")
    for ex in ["Пришло через два месяца, размер не тот, деньги вернули",
               "Ну просто супер, рукав порвался на второй день"]:
        st.code(ex, language=None)
    st.markdown("Второй пример — ирония: все три модели считают его позитивным.")

# ---------------------------------------------------------------
elif page == "Выводы":
    st.title("Выводы")
    if metrics:
        best = max(metrics, key=lambda m: m["macro_f1"])
        st.success(f"Лучшая модель: **{MODEL_NAMES[best['model']]}**, macro-F1 = {best['macro_f1']:.3f}")
    conclusions = Path("conclusions.md")
    if conclusions.exists():
        st.markdown(conclusions.read_text(encoding="utf-8"))

# --- кнопки "назад / далее" внизу каждого слайда ---
i = PAGES.index(page)
st.divider()
c1, c2, c3 = st.columns([1, 4, 1])
if i > 0:
    c1.button("← Назад", on_click=go_to, args=(PAGES[i - 1],), width="stretch")
c2.markdown(f"<p style='text-align:center;color:gray'>{i + 1} / {len(PAGES)}</p>", unsafe_allow_html=True)
if i < len(PAGES) - 1:
    c3.button("Далее →", on_click=go_to, args=(PAGES[i + 1],), type="primary", width="stretch")

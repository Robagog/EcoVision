"""Локальная панель анализа фотоловушек."""
from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st
from core import analyze, annotated, evaluate, export, infer, prepare, sample

st.set_page_config(page_title="EcoVision", layout="wide")
st.title("EcoVision · Фотоловушки")
with st.sidebar:
    demo = st.radio("Источник", ["Caltech Camera Traps", "Мои снимки"]) == "Caltech Camera Traps"
    if demo:
        size = st.slider("Кадров на категорию", 1, 10, 3)
        st.write(f"{size*4} кадров · койот, енот, опоссум и пустой кадр")
    else:
        files = st.file_uploader("Фотографии", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    run = st.button("Начать анализ", type="primary", disabled=not demo and not files)
    st.caption("Для первой загрузки весов нужен интернет.")
    st.divider()
    threshold = st.slider("Порог детектора", 0.1, 0.95, 0.5, 0.05)
    watch = st.text_input("Отслеживать метки через запятую", "coyote, raccoon")

if run:
    st.session_state.pop("batch", None)
    tmp = TemporaryDirectory()
    root = Path(tmp.name)
    folder = root / "photos"
    folder.mkdir()
    try:
        with st.spinner("Подготовка кадров…"):
            if demo:
                manifest = sample(folder, size)
            else:
                manifest = {}
                for i, f in enumerate(files):
                    key = f"frame_{i:04}.jpg"
                    hour = prepare(f.getvalue(), folder / key)
                    manifest[key] = dict(source=f.name, truth="", hour=hour)
        with st.spinner("Распознавание животных…"):
            preds = infer(folder, root / "predictions.json", "USA" if demo else "")
        st.session_state.batch = (tmp, manifest, preds, demo)
    except Exception as exc:
        tmp.cleanup()
        st.error(f"Обработка прервана. Проверьте сеть и журнал терминала. {exc}")

if "batch" not in st.session_state:
    st.write("Выберите источник в боковой панели и нажмите «Начать анализ».")
    st.markdown("[Данные и лицензия Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps)")
    st.stop()

tmp, manifest, preds, is_demo = st.session_state.batch
root = Path(tmp.name)
df, boxes = analyze(preds, manifest, threshold, watch)
st.subheader("Caltech Camera Traps" if is_demo else "Свои фотографии")
animals = df[df.status == "Животное"]
errors = df[df.status == "Ошибка"]
for tile, label, value in zip(st.columns(4), ["Кадры", "С животными", "Объекты", "Ошибки"],
                              [len(df), len(animals), int(animals.shape[0] and animals["count"].sum()), len(errors)]):
    tile.metric(label, value)
if df.alert.any():
    st.warning("Метки из списка наблюдения: " + ", ".join(df.loc[df.alert, "file"]))
if len(errors):
    st.error("Ошибки исключены из статистики. Подробности в таблице.")
if is_demo:
    st.write("Проверка наличия животных по разметке CCT")
    st.write(" · ".join(f"{k} = {v}" for k, v in evaluate(df).items()))
    st.caption("TP — обнаружено верно, FP — ложная тревога, FN — пропуск, TN — верно определённый пустой кадр.")

gallery, stats, table = st.tabs(["Кадры", "Активность", "Выгрузка"])
with gallery:
    selected = st.selectbox("Показать", ["Все", "Совпадения", "Животное", "Нет детекции", "Ошибка"])
    view = df
    if selected == "Совпадения":
        view = df[df.alert]
    elif selected != "Все":
        view = df[df.status == selected]
    if view.empty:
        st.info("Нет подходящих кадров.")
    else:
        name = st.selectbox("Файл", list(view.file))
        row = view[view.file == name].iloc[0]
        left, right = st.columns([2, 1])
        left.image(annotated(root / "photos" / name, boxes[name]), use_container_width=True)
        right.subheader(row.status)
        right.text(row.taxa or "Нет метки")
        if is_demo:
            right.text("Разметка CCT: " + row.truth)
        right.text(row.source)
        right.text(row.error)
with stats:
    if len(animals):
        st.write("Число кадров по меткам модели")
        st.bar_chart(animals.taxa.str.split(", ").explode().value_counts())
        times = animals.loc[animals.hour != "", "hour"]
        if len(times):
            st.write("Кадры с животными по часам камеры")
            st.bar_chart(times.value_counts().sort_index())
        st.caption(f"Без времени: {len(animals)-len(times)}. Несколько кадров могут показывать одну особь.")
    else:
        st.info("Нет детекций животных.")
with table:
    st.dataframe(df, hide_index=True)
    st.download_button("Скачать CSV", export(df), "ecovision.csv", "text/csv")
    st.download_button("Скачать JSON", (root / "predictions.json").read_bytes(),
                       "predictions.json", "application/json")
if st.button("Очистить результаты"):
    st.session_state.pop("batch")[0].cleanup()
    st.rerun()

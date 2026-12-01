"""EnergoLab Streamlit console."""

from datetime import date, datetime
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import ValidationError
import streamlit as st

from energy import (
    LEARNED_MODELS, MODEL_LABELS, PREDICTION_FIELDS, ROOT, Dataset, Scenario, TrainingConfig,
    forecast_scenarios,
)
from registry import DATA_FILE, ModelRegistry, ModelUnavailableError

PAGES = ("Огляд", "Датасет", "Навчання", "Прогнозування", "Аналітика", "Реєстр моделей")
INPUTS = {
    "current_wh": ("Останній показ приладів, Вт·год", 0.0, 5000.0, 10.0),
    "previous_wh": ("Прилади 10 хв тому, Вт·год", 0.0, 5000.0, 10.0),
    "earlier_wh": ("Прилади 20 хв тому, Вт·год", 0.0, 5000.0, 10.0),
    "lights_wh": ("Освітлення, Вт·год", 0.0, 2000.0, 5.0),
    "kitchen_temp": ("Температура на кухні, °C", 0.0, 50.0, 0.5),
    "outdoor_temp": ("Температура надворі, °C", -50.0, 60.0, 0.5),
    "kitchen_humidity": ("Вологість на кухні, %", 0.0, 100.0, 1.0),
    "outdoor_humidity": ("Вологість надворі, %", 0.0, 100.0, 1.0),
}
COLORS = {"actual": "#263e64", "ridge": "#139586", "forest": "#5585d4",
          "boosting": "#a275ce", "ensemble": "#d27638", "baseline": "#788697"}


@st.cache_resource
def resources(directory: str) -> tuple[Dataset, ModelRegistry]:
    registry = ModelRegistry(Path(directory))
    registry.import_previous()
    return Dataset(DATA_FILE), registry


def integer(value):
    return f"{value:,}".replace(",", " ")


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def timestamp(value):
    return pd.Timestamp(value).strftime("%d.%m.%Y · %H:%M")


def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def metric_card(column, label, value):
    with column.container(border=True):
        st.metric(label, value)


def plot(figure, height=360):
    figure.update_layout(
        template="plotly_white", height=height, margin={"l": 8, "r": 8, "t": 18, "b": 12},
        legend={"orientation": "h", "y": 1.02},
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def download(frame, label, filename):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename,
                       mime="text/csv", on_click="ignore")


def comparison(run):
    frame = pd.DataFrame(run["metrics"]).set_index("label")[["mae", "rmse", "r2"]]
    st.dataframe(
        frame.rename_axis("Модель"),
        column_config={
            "mae": st.column_config.NumberColumn("MAE, Вт·год", format="%.2f"),
            "rmse": st.column_config.NumberColumn("RMSE, Вт·год", format="%.2f"),
            "r2": st.column_config.NumberColumn("R²", format="%.3f"),
        },
        width="stretch",
    )


def overview(dataset, active):
    header("Прогноз енергоспоживання", "Оцінка споживання побутових приладів на наступні 10 хвилин.")
    metadata = dataset.metadata()
    columns = st.columns(4)
    metric_card(columns[0], "Вимірювань", integer(metadata["rows"]))
    metric_card(columns[1], "Вхідних ознак", integer(metadata["features"]))
    metric_card(columns[2], "Тестових прогнозів", integer(metadata["test_rows"]))
    metric_card(columns[3], "Горизонт", "10 хв")
    st.subheader("Споживання в часі")
    daily = dataset.raw.set_index("date").Appliances.resample("D").sum() / 1000
    figure = px.area(daily.rename("Енергія").reset_index(), x="date", y="Енергія",
                     labels={"date": "Дата", "Енергія": "кВт·год за добу"},
                     color_discrete_sequence=["#139586"])
    plot(figure, height=310)
    if active:
        st.subheader("Якість активного запуску")
        comparison(active)
    else:
        st.info("Перейди в розділ «Навчання» та натисни «Навчити моделі».")


def data_page(dataset):
    header("Датасет", "Погодинні умови та покази лічильників за кожні 10 хвилин.")
    metadata = dataset.metadata()
    columns = st.columns(3)
    metric_card(columns[0], "Спостережень", integer(metadata["rows"]))
    metric_card(columns[1], "Навчальних прикладів", integer(metadata["train_rows"]))
    metric_card(columns[2], "Тестових прикладів", integer(metadata["test_rows"]))
    st.markdown("Реальні вимірювання в будинку в Бельгії, зібрані у 2016 році. "
                "[UCI Appliances Energy Prediction](" + metadata["source"] + ") · Luis Candanedo · CC BY 4.0.")
    st.caption(f"Період даних {timestamp(metadata['start'])} — {timestamp(metadata['end'])}. "
               f"Тест починається {timestamp(metadata['test_start'])}.")
    st.subheader("Приклад сирих даних")
    st.dataframe(dataset.raw.head(25), hide_index=True, width="stretch")
    st.caption("Appliances — енергія приладів, lights — освітлення, T1 та RH_1 — мікроклімат на кухні, "
               "T_out та RH_out — температура й вологість надворі.")
    download(dataset.raw, "Завантажити датасет CSV", "appliances.csv")


def training(dataset, registry, active):
    header("Навчання моделей", "Перші 80% прикладів за часом використовуються для навчання, решта — для тесту.")
    with st.form("training"):
        selected = st.multiselect("Моделі", LEARNED_MODELS, default=LEARNED_MODELS,
                                  format_func=MODEL_LABELS.get)
        left, middle, right = st.columns(3)
        alpha = left.number_input("Ridge · коефіцієнт L2", min_value=0.1, max_value=1000.0,
                                  value=10.0, step=0.5)
        trees = middle.slider("Random Forest · дерева", 20, 240, 120, 10)
        iterations = right.slider("Gradient Boosting · ітерації", 20, 300, 200, 10)
        st.caption("Для двох і більше моделей додається ансамбль із рівними вагами. "
                   "Останній вимір слугує базовим прогнозом.")
        submitted = st.form_submit_button("Навчити моделі", type="primary")
    if submitted and not selected:
        st.warning("Вибери хоча б одну модель.")
    elif submitted:
        config = TrainingConfig(models=tuple(selected), ridge_alpha=alpha, forest_trees=trees,
                                boosting_iterations=iterations)
        try:
            with st.spinner("Навчаю моделі та перевіряю їх на тестовій вибірці…"):
                registry.train(dataset, config)
        except RuntimeError as error:
            st.error(str(error))
        except OSError:
            st.error("Не вдалося записати моделі. Перевір доступ до папки збереження.")
        else:
            st.session_state["saved_notice"] = "Моделі збережено. Новий запуск активний."
            st.rerun()
    if active:
        st.subheader("Порівняння на тестовій вибірці")
        comparison(active)
        st.caption("MAE — середнє абсолютне відхилення. RMSE сильніше враховує великі помилки. "
                   "Для обох показників менше значення краще. Для R² краще більше.")


def scenario_form(dataset, bundle, run):
    example = dataset.scenario()
    initial = datetime.fromisoformat(example["observed_at"])
    result_key = "forecast_" + run["id"]
    with st.form("scenario"):
        left, right = st.columns(2)
        day = left.date_input("Дата останнього виміру", initial.date(), min_value=date(2000, 1, 1),
                              max_value=date(2100, 12, 31))
        clock = right.time_input("Час останнього виміру", initial.time(), step=600)
        values = {}
        columns = st.columns(2)
        for index, (key, (label, low, high, step)) in enumerate(INPUTS.items()):
            values[key] = columns[index % 2].number_input(
                label, low, high, float(example[key]), step=step, format="%.3f"
            )
        submitted = st.form_submit_button("Розрахувати прогноз", type="primary")
    if submitted:
        st.session_state.pop(result_key, None)
        try:
            scenario = Scenario(observed_at=datetime.combine(day, clock), **values)
            st.session_state[result_key] = forecast_scenarios(bundle, [scenario]).iloc[0].to_dict()
        except ValidationError as error:
            st.error(error.errors()[0]["msg"])
    result = st.session_state.get(result_key)
    if result:
        st.subheader("Прогноз на " + timestamp(result["timestamp"]))
        labels = [key for key in MODEL_LABELS if key in result]
        for column, key in zip(st.columns(len(labels)), labels):
            metric_card(column, MODEL_LABELS[key], number(result[key], 1) + " Вт·год")


def batch_form(dataset, bundle):
    st.caption("Шаблон містить один історичний приклад. Додай до 1 000 рядків із тими самими колонками.")
    download(pd.DataFrame([dataset.scenario()], columns=PREDICTION_FIELDS),
             "Завантажити шаблон CSV", "scenario-template.csv")
    upload = st.file_uploader("CSV зі сценаріями", type="csv", max_upload_size=2)
    if upload is None:
        return
    try:
        frame = pd.read_csv(BytesIO(upload.getvalue()), nrows=1001)
        if not 1 <= len(frame) <= 1000 or set(frame) != set(PREDICTION_FIELDS):
            raise ValueError("Потрібно від 1 до 1 000 рядків і всі колонки з шаблону.")
        scenarios = []
        for index, row in enumerate(frame.to_dict("records"), 2):
            try:
                scenarios.append(Scenario.model_validate(row))
            except ValidationError as error:
                issue = error.errors()[0]
                field = ".".join(map(str, issue["loc"]))
                raise ValueError(f"Рядок {index}, {field or 'дата й час'}: {issue['msg']}") from error
        result = forecast_scenarios(bundle, scenarios)
    except ValueError as error:
        st.error(str(error))
        return
    st.dataframe(result.rename(columns=MODEL_LABELS), hide_index=True, width="stretch")
    download(result, "Завантажити результати CSV", "energy-forecasts.csv")


def prediction(dataset, active, bundle):
    header("Прогнозування", "Оціни споживання приладів на наступні 10 хвилин за останніми вимірами.")
    if active is None:
        st.info("Спочатку навчи модель у розділі «Навчання».")
        return
    mode = st.radio("Формат прогнозу", ["Один сценарій", "Пакетний CSV"], horizontal=True)
    if mode == "Один сценарій":
        scenario_form(dataset, bundle, active)
    else:
        batch_form(dataset, bundle)


def analytics(dataset, active, bundle):
    header("Аналітика", "Перевір прогнози за часом, розподіл помилок і чутливість до вхідної ознаки.")
    if active is None:
        st.info("Аналітика з’явиться після першого навчання.")
        return
    test = bundle["validation"]
    choices = [item["id"] for item in active["metrics"]]
    left, right = st.columns(2)
    model = left.selectbox("Модель", choices, index=choices.index(active["best"]),
                           format_func=MODEL_LABELS.get, key="analysis_" + active["id"])
    hours = right.selectbox("Період графіка", [12, 24, 48, 168], index=1, format_func=lambda h: f"Останні {h} год")
    st.subheader("Факт і прогноз")
    recent = test.tail(hours * 6)
    figure = go.Figure()
    for key, label in (("actual", "Факт"), (model, MODEL_LABELS[model])):
        figure.add_scatter(x=recent.timestamp, y=recent[key], mode="lines", name=label,
                           line={"color": COLORS[key]})
    figure.update_layout(yaxis_title="Вт·год", hovermode="x unified")
    plot(figure)

    left, right = st.columns(2)
    errors = test.actual - test[model]
    with left:
        st.subheader("Розподіл помилок")
        plot(px.histogram(x=errors, nbins=45, labels={"x": "Факт мінус прогноз, Вт·год"},
                          color_discrete_sequence=[COLORS[model]]), height=290)
    with right:
        st.subheader("Споживання за годиною доби")
        hourly = test.assign(Година=test.timestamp.dt.hour).groupby("Година")[["actual", model]].mean()
        plot(px.line(hourly.rename(columns={"actual": "Факт", model: MODEL_LABELS[model]}),
                     labels={"value": "Середнє, Вт·год", "variable": "Ряд"},
                     color_discrete_sequence=[COLORS["actual"], COLORS[model]]), height=290)

    st.subheader("Чутливість прогнозу")
    field = st.selectbox("Змінювана ознака", list(INPUTS), format_func=lambda key: INPUTS[key][0])
    base = dataset.scenario()
    low, high = dataset.x[field].quantile([0.05, 0.95])
    if low == high:
        low, high = dataset.x[field].min(), dataset.x[field].max()
    values = np.linspace(low, high, 40)
    scenarios = [Scenario.model_validate({**base, field: value}) for value in values]
    sensitivity = forecast_scenarios(bundle, scenarios)
    plot(px.line(x=values, y=sensitivity[model], labels={"x": INPUTS[field][0], "y": "Прогноз, Вт·год"},
                 color_discrete_sequence=[COLORS[model]]), height=290)
    st.caption("Решта вхідних значень зафіксована на одному історичному прикладі. "
               "Графік показує поведінку моделі в цьому сценарії.")
    download(test, "Завантажити тестові прогнози", "energolab-test.csv")


def registry_page(registry, runs, active):
    header("Реєстр моделей", "Збережені запуски, параметри навчання та вибір активного набору моделей.")
    if not runs:
        st.info("Після першого навчання тут з’явиться збережений запуск.")
        return
    entries = {run["id"]: run for run in runs}
    selected = st.selectbox(
        "Збережений запуск", list(entries), index=list(entries).index(active["id"]) if active else 0,
        format_func=lambda identifier: f"{timestamp(entries[identifier]['trained_at'])} UTC · {identifier[:8]}",
    )
    run = entries[selected]
    active_id = active["id"] if active else None
    if active_id:
        st.caption("Активний запуск " + active_id[:8])
    if selected != active_id:
        try:
            registry.load(run)
        except ModelUnavailableError:
            st.warning("Цей запуск недоступний. Вибери інший або навчи моделі заново.")
            return
    if st.button("Зробити активним", disabled=selected == active_id, type="primary"):
        try:
            registry.activate(selected)
        except OSError:
            st.error("Не вдалося зберегти вибір активного запуску.")
        else:
            st.rerun()
    comparison(run)
    with st.expander("Параметри навчання"):
        config = run["config"]
        st.write("Моделі — " + ", ".join(MODEL_LABELS[key] for key in config["models"]))
        st.write(f"Ridge L2 — {config['ridge_alpha']}, Random Forest — {config['forest_trees']} дерев, "
                 f"Gradient Boosting — {config['boosting_iterations']} ітерацій.")


def main():
    st.set_page_config(page_title="EnergoLab", page_icon="⚡", layout="wide")
    with st.sidebar:
        st.markdown("### ⚡ EnergoLab")
        st.caption("Лабораторія енергоспоживання")
        page = st.radio("Навігація", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("Реальні вимірювання · UCI")
    dataset, registry = resources(os.environ.get("MODEL_DIR", str(ROOT / "models")))
    runs = registry.runs()
    active, bundle, skipped = registry.restore(runs)
    if active:
        st.sidebar.success("Моделі готові · " + active["id"][:8])
    if skipped:
        if active:
            st.warning("Вибраний запуск недоступний. Завантажено інший збережений запуск.")
        else:
            st.warning("Збережені моделі не вдалося завантажити. Запусти нове навчання.")
    if message := st.session_state.pop("saved_notice", None):
        st.success(message)
    if page == "Огляд":
        overview(dataset, active)
    elif page == "Датасет":
        data_page(dataset)
    elif page == "Навчання":
        training(dataset, registry, active)
    elif page == "Прогнозування":
        prediction(dataset, active, bundle)
    elif page == "Аналітика":
        analytics(dataset, active, bundle)
    else:
        registry_page(registry, runs, active)


if __name__ == "__main__":
    main()

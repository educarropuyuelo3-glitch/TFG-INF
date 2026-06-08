from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="TFG - Predicción de acciones vs Nasdaq", layout="wide")


# =====================================================
# Helpers
# =====================================================

def project_root() -> Path:
    cwd = Path.cwd()
    return cwd.parent if cwd.name == "notebook" else cwd


def load_csv(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        df = pd.read_csv(path)
        df.attrs["source_path"] = str(path)
        return df
    return None


def pct(v) -> str:
    if v is None or pd.isna(v):
        return "No disponible"
    return f"{100 * float(v):.2f}%"


def price_fmt(v) -> str:
    if v is None or pd.isna(v):
        return "No disponible"
    return f"{float(v):,.2f}"


def date_fmt(v) -> str:
    if v is None or pd.isna(v):
        return "No disponible"
    try:
        return pd.to_datetime(v).strftime("%Y-%m-%d")
    except Exception:
        return str(v)


def clean_horizon_label(x) -> str:
    s = str(x).strip().lower()
    mapping = {
        "1": "1m", "1.0": "1m", "1m": "1m",
        "3": "3m", "3.0": "3m", "3m": "3m",
        "6": "6m", "6.0": "6m", "6m": "6m",
        "12": "12m", "12.0": "12m", "12m": "12m",
    }
    return mapping.get(s, s)


def horizon_to_months(h):
    h = clean_horizon_label(h)
    return {"1m": 1, "3m": 3, "6m": 6, "12m": 12}.get(h)


def build_price_projection_chart(row: pd.Series, ticker: str, horizon: str):
    price_now = row.get("price_at_reference")
    q20 = row.get("pred_price_q20")
    q40 = row.get("pred_price_q40")
    q50 = row.get("pred_price_q50")
    q60 = row.get("pred_price_q60")
    q80 = row.get("pred_price_q80")

    if pd.isna(price_now) or pd.isna(q50):
        return None

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=["Precio actual", f"Objetivo {horizon}"],
        y=[price_now, q50],
        mode="lines+markers",
        name="Escenario central"
    ))

    if pd.notna(q40):
        fig.add_trace(go.Scatter(
            x=[f"Objetivo {horizon}"],
            y=[q40],
            mode="markers",
            name="Límite inferior central"
        ))
    if pd.notna(q60):
        fig.add_trace(go.Scatter(
            x=[f"Objetivo {horizon}"],
            y=[q60],
            mode="markers",
            name="Límite superior central"
        ))
    if pd.notna(q20):
        fig.add_trace(go.Scatter(
            x=[f"Objetivo {horizon}"],
            y=[q20],
            mode="markers",
            name="Límite inferior razonable"
        ))
    if pd.notna(q80):
        fig.add_trace(go.Scatter(
            x=[f"Objetivo {horizon}"],
            y=[q80],
            mode="markers",
            name="Límite superior razonable"
        ))

    fig.update_layout(
        title=f"Escenario de precio - {ticker} - {horizon}",
        yaxis_title="Precio",
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def build_return_chart(row: pd.Series, ticker: str, horizon: str):
    idx_ret = row.get("pred_index_return")
    q20 = row.get("pred_stock_return_q20")
    q40 = row.get("pred_stock_return_q40")
    q50 = row.get("pred_stock_return_q50")
    q60 = row.get("pred_stock_return_q60")
    q80 = row.get("pred_stock_return_q80")

    if pd.isna(idx_ret) and pd.isna(q50):
        return None

    fig = go.Figure()

    if pd.notna(idx_ret):
        fig.add_trace(go.Bar(
            x=["Nasdaq esperado"],
            y=[idx_ret],
            name="Nasdaq esperado"
        ))

    if pd.notna(q50):
        fig.add_trace(go.Bar(
            x=["Acción esperada"],
            y=[q50],
            name="Acción esperada"
        ))

    if pd.notna(q20) and pd.notna(q80):
        fig.add_trace(go.Scatter(
            x=["Acción esperada", "Acción esperada"],
            y=[q20, q80],
            mode="lines+markers",
            name="Rango razonable"
        ))

    if pd.notna(q40) and pd.notna(q60):
        fig.add_trace(go.Scatter(
            x=["Acción esperada", "Acción esperada"],
            y=[q40, q60],
            mode="lines+markers",
            name="Rango central"
        ))

    fig.update_layout(
        title=f"Rentabilidades esperadas - {ticker} - {horizon}",
        yaxis_title="Rentabilidad",
        yaxis_tickformat=".0%",
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
        barmode="group",
    )
    return fig


def build_historical_chart(dataset_final_ml: Optional[pd.DataFrame], ticker: str, ref_date):
    if dataset_final_ml is None:
        return None

    if not {"Date", "ticker", "close_month_end"}.issubset(dataset_final_ml.columns):
        return None

    df_hist = dataset_final_ml.copy()
    df_hist["Date"] = pd.to_datetime(df_hist["Date"], errors="coerce")
    df_hist["ticker"] = df_hist["ticker"].astype(str).str.strip().str.upper()

    tmp = df_hist[df_hist["ticker"] == ticker].copy().sort_values("Date")
    if tmp.empty:
        return None

    if ref_date is not None and not pd.isna(ref_date):
        ref_date = pd.to_datetime(ref_date)
        tmp = tmp[tmp["Date"] <= ref_date].tail(18)
    else:
        tmp = tmp.tail(18)

    if tmp.empty:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tmp["Date"],
        y=tmp["close_month_end"],
        mode="lines+markers",
        name="Precio histórico"
    ))

    fig.update_layout(
        title=f"Evolución histórica reciente del precio - {ticker}",
        xaxis_title="Fecha",
        yaxis_title="Precio",
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


# =====================================================
# Carga de datos SIN CACHÉ
# =====================================================

def load_data():
    root = project_root()
    processed = root / "data" / "processed"

    app_df = load_csv(processed / "app_predictions_final.csv")
    dataset_final_ml = load_csv(processed / "dataset_final_ml.csv")
    benchmark_results = load_csv(processed / "benchmark_results_v4.csv")
    interval_results = load_csv(processed / "interval_results_v4.csv")
    cls_results = load_csv(processed / "classification_results_v4.csv")

    return {
        "app_df": app_df,
        "dataset_final_ml": dataset_final_ml,
        "benchmark_results": benchmark_results,
        "interval_results": interval_results,
        "cls_results": cls_results,
    }


# =====================================================
# App
# =====================================================

data = load_data()
app_df = data["app_df"]
dataset_final_ml = data["dataset_final_ml"]
benchmark_results = data["benchmark_results"]
interval_results = data["interval_results"]
cls_results = data["cls_results"]

st.title("TFG - Predicción de acciones frente al Nasdaq-100")
st.caption(
    "Interfaz final basada en una tabla consolidada para consumo. "
    "La app ya no depende de archivos intermedios heterogéneos."
)

if app_df is None:
    st.error(
        "No se ha encontrado 'app_predictions_final.csv'. "
        "Primero ejecuta la celda del notebook que genera ese archivo."
    )
    st.stop()

required_cols = {"ticker", "horizon", "prediction_reference_date", "price_at_reference"}
missing_required = required_cols - set(app_df.columns)
if missing_required:
    st.error(f"Faltan columnas obligatorias en app_predictions_final.csv: {sorted(missing_required)}")
    st.stop()

app_df = app_df.copy()
app_df["ticker"] = app_df["ticker"].astype(str).str.strip().str.upper()
app_df["horizon"] = app_df["horizon"].map(clean_horizon_label)
app_df["prediction_reference_date"] = pd.to_datetime(app_df["prediction_reference_date"], errors="coerce")

if "prediction_target_date" in app_df.columns:
    app_df["prediction_target_date"] = pd.to_datetime(app_df["prediction_target_date"], errors="coerce")
else:
    app_df["prediction_target_date"] = app_df.apply(
        lambda r: (
            pd.to_datetime(r["prediction_reference_date"]) + pd.DateOffset(months=horizon_to_months(r["horizon"]))
        ) if pd.notna(r["prediction_reference_date"]) and horizon_to_months(r["horizon"]) is not None else pd.NaT,
        axis=1
    )
    app_df["prediction_target_date"] = app_df["prediction_target_date"] + pd.offsets.MonthEnd(0)

order_map = {"1m": 1, "3m": 3, "6m": 6, "12m": 12}
tickers = sorted(app_df["ticker"].dropna().unique().tolist())

with st.sidebar:
    st.header("Selección")
    selected_ticker = st.selectbox("Acción", tickers)

    horizons_for_ticker = sorted(
        app_df.loc[app_df["ticker"] == selected_ticker, "horizon"].dropna().unique().tolist(),
        key=lambda x: order_map.get(x, 999)
    )

    default_idx = horizons_for_ticker.index("12m") if "12m" in horizons_for_ticker else 0
    selected_horizon = st.selectbox("Horizonte", horizons_for_ticker, index=default_idx)

st.subheader("Fuente de datos utilizada")
st.write(app_df.attrs.get("source_path", "data/processed/app_predictions_final.csv"))

tmp = app_df[
    (app_df["ticker"] == selected_ticker) &
    (app_df["horizon"] == selected_horizon)
].copy()

if tmp.empty:
    st.warning("No hay datos para esa combinación.")
    st.stop()

tmp = tmp.sort_values("prediction_reference_date")
row = tmp.iloc[-1]

# KPIs
st.subheader("Resumen del escenario actual")

meta1, meta2, meta3 = st.columns(3)
meta1.write(f"**Acción:** {selected_ticker}")
meta2.write(f"**Horizonte:** {selected_horizon}")
meta3.write(f"**Fecha de referencia:** {date_fmt(row['prediction_reference_date'])}")

if "prediction_target_date" in row.index:
    st.write(f"**Fecha objetivo:** {date_fmt(row['prediction_target_date'])}")

kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Precio actual", price_fmt(row.get("price_at_reference")))
kpi2.metric("Nasdaq esperado", pct(row.get("pred_index_return")))
kpi3.metric("Rentabilidad central esperada de la acción", pct(row.get("pred_stock_return_q50")))

block1, block2 = st.columns(2)

with block1:
    st.markdown("### Rentabilidad esperada")
    st.write(f"**Escenario central:** {pct(row.get('pred_stock_return_q40'))} a {pct(row.get('pred_stock_return_q60'))}")
    st.write(f"**Rango razonable:** {pct(row.get('pred_stock_return_q20'))} a {pct(row.get('pred_stock_return_q80'))}")

with block2:
    st.markdown("### Precio esperado")
    st.write(f"**Precio central esperado:** {price_fmt(row.get('pred_price_q50'))}")
    st.write(f"**Escenario central:** {price_fmt(row.get('pred_price_q40'))} a {price_fmt(row.get('pred_price_q60'))}")
    st.write(f"**Rango razonable:** {price_fmt(row.get('pred_price_q20'))} a {price_fmt(row.get('pred_price_q80'))}")

st.subheader("Comentario automático")
comment = (
    f"El Nasdaq-100 tiene una rentabilidad esperada de {pct(row.get('pred_index_return'))} "
    f"para el horizonte {selected_horizon}. "
    f"En ese contexto, la acción {selected_ticker} presenta una rentabilidad central esperada de "
    f"{pct(row.get('pred_stock_return_q50'))}. "
    f"La banda central de rentabilidad se sitúa entre {pct(row.get('pred_stock_return_q40'))} "
    f"y {pct(row.get('pred_stock_return_q60'))}, mientras que el rango razonable se mueve entre "
    f"{pct(row.get('pred_stock_return_q20'))} y {pct(row.get('pred_stock_return_q80'))}. "
    f"En precio, el escenario central apunta a {price_fmt(row.get('pred_price_q50'))}, "
    f"dentro de un intervalo razonable entre {price_fmt(row.get('pred_price_q20'))} "
    f"y {price_fmt(row.get('pred_price_q80'))}."
)
st.info(comment)

st.subheader("Visualización del escenario")
tab1, tab2, tab3 = st.tabs(["Precio esperado", "Rentabilidades", "Histórico reciente"])

with tab1:
    fig1 = build_price_projection_chart(row, selected_ticker, selected_horizon)
    if fig1 is not None:
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.write("No hay suficientes datos para construir el gráfico de precio esperado.")

with tab2:
    fig2 = build_return_chart(row, selected_ticker, selected_horizon)
    if fig2 is not None:
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.write("No hay suficientes datos para construir el gráfico de rentabilidades.")

with tab3:
    fig3 = build_historical_chart(dataset_final_ml, selected_ticker, row.get("prediction_reference_date"))
    if fig3 is not None:
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.write("No hay suficientes datos para construir el gráfico histórico.")

st.subheader("Tabla resumen de la predicción seleccionada")
summary_df = pd.DataFrame([{
    "ticker": selected_ticker,
    "horizon": selected_horizon,
    "fecha_referencia": date_fmt(row.get("prediction_reference_date")),
    "fecha_objetivo": date_fmt(row.get("prediction_target_date")),
    "precio_actual": row.get("price_at_reference"),
    "nasdaq_esperado": row.get("pred_index_return"),
    "alpha_pred": row.get("alpha_pred"),
    "rentabilidad_central_accion": row.get("pred_stock_return_q50"),
    "rentab_central_inf": row.get("pred_stock_return_q40"),
    "rentab_central_sup": row.get("pred_stock_return_q60"),
    "rentab_razonable_inf": row.get("pred_stock_return_q20"),
    "rentab_razonable_sup": row.get("pred_stock_return_q80"),
    "precio_central": row.get("pred_price_q50"),
    "precio_central_inf": row.get("pred_price_q40"),
    "precio_central_sup": row.get("pred_price_q60"),
    "precio_razonable_inf": row.get("pred_price_q20"),
    "precio_razonable_sup": row.get("pred_price_q80"),
}])
st.dataframe(summary_df, use_container_width=True)

st.subheader("Contexto agregado del modelo")
agg1, agg2 = st.columns(2)

with agg1:
    if benchmark_results is not None and {"horizon", "mae", "rmse"}.issubset(benchmark_results.columns):
        plot_df = benchmark_results.copy()
        plot_df["horizon"] = plot_df["horizon"].map(clean_horizon_label)
        plot_df["order"] = plot_df["horizon"].map(order_map)
        plot_df = plot_df.sort_values("order")

        fig_bench = go.Figure()
        fig_bench.add_trace(go.Scatter(x=plot_df["horizon"], y=plot_df["mae"], mode="lines+markers", name="MAE"))
        fig_bench.add_trace(go.Scatter(x=plot_df["horizon"], y=plot_df["rmse"], mode="lines+markers", name="RMSE"))
        fig_bench.update_layout(
            title="Error del benchmark por horizonte",
            height=350,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_bench, use_container_width=True)
    else:
        st.write("No hay resultados agregados de benchmark disponibles.")

with agg2:
    if interval_results is not None and {"horizon", "coverage_reasonable_return"}.issubset(interval_results.columns):
        plot_df = interval_results.copy()
        plot_df["horizon"] = plot_df["horizon"].map(clean_horizon_label)
        plot_df["order"] = plot_df["horizon"].map(order_map)
        plot_df = plot_df.sort_values("order")

        fig_intervals = go.Figure()
        fig_intervals.add_trace(go.Scatter(
            x=plot_df["horizon"],
            y=plot_df["coverage_reasonable_return"],
            mode="lines+markers",
            name="Cobertura razonable"
        ))

        if "coverage_central_return" in plot_df.columns:
            fig_intervals.add_trace(go.Scatter(
                x=plot_df["horizon"],
                y=plot_df["coverage_central_return"],
                mode="lines+markers",
                name="Cobertura central"
            ))

        fig_intervals.update_layout(
            title="Cobertura de intervalos por horizonte",
            height=350,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_intervals, use_container_width=True)
    else:
        st.write("No hay resultados agregados de intervalos disponibles.")

with st.expander("Mostrar datos utilizados"):
    st.markdown("**Fila utilizada para la predicción actual**")
    st.dataframe(pd.DataFrame([row]), use_container_width=True)

    st.markdown("**Tabla consolidada app_predictions_final.csv**")
    st.dataframe(app_df.head(50), use_container_width=True)

    if benchmark_results is not None:
        st.markdown("**Benchmark**")
        st.dataframe(benchmark_results, use_container_width=True)

    if interval_results is not None:
        st.markdown("**Intervalos**")
        st.dataframe(interval_results, use_container_width=True)

    if cls_results is not None:
        st.markdown("**Clasificación**")
        st.dataframe(cls_results, use_container_width=True)
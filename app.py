"""
Tasa TAB AutoML Engine v3.1 — Interfaz Interactiva para Streamlit Community Cloud y Ejecución Local.
Reutiliza íntegramente el motor causal backend.* (Enfoque A Cero-Fuga, Walk-Forward CV,
calendario hábil bancario chileno, Split Conformal 95%, EDA econométrico e ingesta segura).
"""
from collections import OrderedDict
import copy
from datetime import date
import json
import math
import threading
import time
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.services.cloud_runner import (
    MODEL_PORTFOLIO_PROFILES,
    compute_csv_file_fingerprint,
    ensure_writable_data_dir,
    execute_streamlit_pipeline,
    get_model_color,
    ingest_manual_tab_record,
    ingest_uploaded_tab_bytes,
)

# Asegurar almacenamiento escribible aislado (TAB_DATA_DIR, KERAS_HOME, MPLCONFIGDIR) antes de importar servicios HTTP
ensure_writable_data_dir()

from backend.data.ingestion_manager import sync_cbf_historical_data_from_web  # noqa: E402
from backend.services.compliance_service import run_compliance_audit  # noqa: E402

st.set_page_config(
    page_title="Tasa TAB AutoML Engine v3.1 | CBF",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _is_finite_real(val: Any) -> bool:
    """Verifica que un valor sea numérico real (no booleano) y finito."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _fmt_num(val: Any, decimals: int = 4, suffix: str = "") -> str:
    """Formatea valores numéricos finitos de forma defensiva."""
    if _is_finite_real(val):
        return f"{float(val):.{decimals}f}{suffix}"
    return "—"


def _valid_xy_pairs(dates_seq: list[Any], vals_seq: list[Any]) -> tuple[list[str], list[float]]:
    """Extrae pares alineados (fecha, valor_finito) tolerando nulos, NaN y longitudes desiguales."""
    xs: list[str] = []
    ys: list[float] = []
    for d, v in zip(dates_seq, vals_seq):
        if d is not None and _is_finite_real(v):
            xs.append(str(d))
            ys.append(float(v))
    return xs, ys


class _HealthyPipelineCache:
    """
    Caché LRU/TTL thread-safe en memoria que almacena únicamente corridas íntegras
    (exogenous_degraded=False) para evitar envenenar el caché compartido ante fallos
    transitorios de mindicador.cl (contrato BE-11), manteniendo respaldo de sesión.
    """

    def __init__(self, ttl_seconds: float = 1800.0, max_entries: int = 6) -> None:
        self._ttl = float(ttl_seconds)
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._store: OrderedDict[tuple[str, int, str], tuple[float, dict[str, Any]]] = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __call__(self, data_fingerprint: str, horizon: int, profile_key: str) -> dict[str, Any]:
        key = (str(data_fingerprint), int(horizon), str(profile_key))
        now = time.monotonic()

        with self._lock:
            cached = self._store.get(key)
            if cached is not None:
                ts, payload = cached
                if (now - ts) < self._ttl:
                    self._store.move_to_end(key)
                    return copy.deepcopy(payload)
                self._store.pop(key, None)

        session_deg = st.session_state.get("_tab_session_degraded_cache")
        if isinstance(session_deg, dict) and key in session_deg:
            return copy.deepcopy(session_deg[key])

        with st.spinner("Ejecutando motor causal AutoML y calibración Split Conformal 95%..."):
            result = execute_streamlit_pipeline(
                horizon=int(horizon),
                profile_key=profile_key,
                timeout=180,
            )

        if not result.get("exogenous_degraded", False):
            with self._lock:
                self._store[key] = (time.monotonic(), copy.deepcopy(result))
                self._store.move_to_end(key)
                while len(self._store) > self._max_entries:
                    self._store.popitem(last=False)
            if isinstance(session_deg, dict):
                session_deg.pop(key, None)
        else:
            if not isinstance(session_deg, dict):
                session_deg = {}
            session_deg[key] = copy.deepcopy(result)
            st.session_state["_tab_session_degraded_cache"] = session_deg

        return copy.deepcopy(result)


@st.cache_resource
def _get_shared_pipeline_cache() -> _HealthyPipelineCache:
    return _HealthyPipelineCache(ttl_seconds=1800.0, max_entries=6)


_cached_run_pipeline = _get_shared_pipeline_cache()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_compliance_audit() -> dict[str, Any]:
    """Ejecuta y cachea brevemente el dictamen de auditoría para evitar re-escanear disco en cada clic."""
    return run_compliance_audit()


def _build_forecast_figure(automl: dict[str, Any], extra_models: list[str]) -> go.Figure:
    """Construye el gráfico financiero interactivo con cono sombreado Split Conformal al 95%."""
    fig = go.Figure()

    test_dates = list(automl.get("test_dates") or [])
    actuals = list(automl.get("actual_values") or [])
    forecasts = list(automl.get("forecast_values") or [])
    conf_upper = list(automl.get("confidence_upper") or [])
    conf_lower = list(automl.get("confidence_lower") or [])

    future_dates = list(automl.get("future_dates") or [])
    future_fc = list(automl.get("future_forecast") or [])
    future_up = list(automl.get("future_upper") or [])
    future_lo = list(automl.get("future_lower") or [])
    winner_name = str(automl.get("winner") or "Ganador")

    # Banda sombreada Split Conformal 95% (backtest + proyección futura continua)
    band_dates: list[str] = []
    band_upper: list[float] = []
    band_lower: list[float] = []

    for d, lo, hi in zip(test_dates, conf_lower, conf_upper):
        if d is not None and _is_finite_real(lo) and _is_finite_real(hi):
            band_dates.append(str(d))
            band_lower.append(float(lo))
            band_upper.append(float(hi))

    for d, lo, hi in zip(future_dates, future_lo, future_up):
        if d is not None and _is_finite_real(lo) and _is_finite_real(hi):
            band_dates.append(str(d))
            band_lower.append(float(lo))
            band_upper.append(float(hi))

    if band_dates:
        fig.add_trace(
            go.Scatter(
                x=band_dates + band_dates[::-1],
                y=band_upper + band_lower[::-1],
                fill="toself",
                fillcolor="rgba(59, 130, 246, 0.18)",
                line={"color": "rgba(59, 130, 246, 0.35)", "width": 1},
                hoverinfo="skip",
                name="Intervalo Split Conformal (95%)",
            )
        )

    # Serie histórica real alineada
    act_x, act_y = _valid_xy_pairs(test_dates, actuals)
    fig.add_trace(
        go.Scatter(
            x=act_x,
            y=act_y,
            mode="lines",
            name="Tasa TAB UF 360 Real (%)",
            line={"color": "#94a3b8", "width": 2},
        )
    )

    # Backtest último pliegue + extensión futura del ganador alineados por par (fecha, valor)
    bt_x, bt_y = _valid_xy_pairs(test_dates, forecasts)
    fut_x, fut_y = _valid_xy_pairs(future_dates, future_fc)
    fig.add_trace(
        go.Scatter(
            x=bt_x + fut_x,
            y=bt_y + fut_y,
            mode="lines",
            name=f"Proyección Ganador ({winner_name})",
            line={"color": "#3b82f6", "width": 3},
        )
    )

    # Modelos comparativos seleccionados
    all_forecasts = automl.get("all_forecasts") or {}
    for m_name in extra_models:
        if m_name == winner_name or m_name not in all_forecasts:
            continue
        m_series = list(all_forecasts[m_name] or [])
        m_dates, m_vals = _valid_xy_pairs(test_dates, m_series)
        if m_dates:
            fig.add_trace(
                go.Scatter(
                    x=m_dates,
                    y=m_vals,
                    mode="lines",
                    name=f"Backtest {m_name}",
                    line={"color": get_model_color(m_name), "width": 2, "dash": "dot"},
                )
            )

    fig.update_layout(
        template="plotly_dark",
        height=470,
        margin={"l": 20, "r": 20, "t": 35, "b": 20},
        xaxis_title="Fecha (Días Hábiles Bancarios Chilenos)",
        yaxis_title="Tasa TAB UF 360 (%)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        hovermode="x unified",
    )
    return fig


# ---------------- Barra Lateral de Control e Ingesta ----------------
with st.sidebar:
    st.header("⚙️ Control del Motor AutoML")

    selected_horizon = st.selectbox(
        "Horizonte (días hábiles bancarios CL)",
        options=[7, 30, 90, 180, 365],
        index=1,
        help="Proyección estrictamente sobre calendario hábil bancario chileno (excluye fines de semana y feriados CL).",
    )

    profile_options = list(MODEL_PORTFOLIO_PROFILES.keys())
    selected_profile = st.selectbox(
        "Perfil de Competencia",
        options=profile_options,
        index=0,
        format_func=lambda k: MODEL_PORTFOLIO_PROFILES[k]["label"],
        help="En Streamlit Community Cloud (1 GB RAM) se recomienda el modo Rápido o Cloud Optimizado.",
    )
    st.caption(MODEL_PORTFOLIO_PROFILES[selected_profile]["description"])

    if st.button("🚀 Recalcular Torneo AutoML", type="primary"):
        _cached_run_pipeline.clear()
        st.session_state.pop("_tab_session_degraded_cache", None)

    st.divider()
    with st.expander("📥 Ingesta Segura y Sincronización CBF", expanded=False):
        if st.button("🌐 Sincronizar Web Oficial CBF (HTTPS)"):
            try:
                added_web = sync_cbf_historical_data_from_web()
                st.session_state.pop("_tab_session_degraded_cache", None)
                st.success(f"Sincronización CBF completada. Nuevos registros netos: {added_web}.")
            except Exception as exc:
                st.warning(f"No fue posible sincronizar en línea con cbf.cl ({exc}). Se mantiene respaldo local.")

        st.markdown("**Ingreso Manual Validado (`TabRowSchema`)**")
        with st.form("manual_ingest_form", clear_on_submit=False):
            manual_date = st.date_input("Fecha de fijación", value=date.today())
            manual_rate = st.number_input("Tasa TAB UF 360 (%)", min_value=0.0, max_value=100.0, value=4.25, step=0.01)
            submitted_manual = st.form_submit_button("Guardar Registro Manual")
            if submitted_manual:
                try:
                    res_m = ingest_manual_tab_record(manual_date, manual_rate)
                    st.session_state.pop("_tab_session_degraded_cache", None)
                    st.success(
                        f"Registro {res_m['fecha']} ({res_m['tasa_tab']:.4f}%) procesado. Neto agregado: {res_m['net_added']}."
                    )
                except ValueError as err:
                    st.error(str(err))

        st.markdown("**Carga de Archivo (`.csv`, `.xlsx`, `.xls` ≤ 10 MB)**")
        uploaded = st.file_uploader(
            "Seleccionar archivo histórico",
            type=["csv", "xlsx", "xls"],
        )
        if uploaded is not None and st.button("Procesar Archivo Subido"):
            try:
                res_u = ingest_uploaded_tab_bytes(uploaded.name, uploaded.getvalue())
                st.session_state.pop("_tab_session_degraded_cache", None)
                st.success(
                    f"Archivo '{res_u['filename']}' acoplado. Neto agregado: {res_u['net_added']} (descartadas: {res_u['discarded_rows']})."
                )
            except ValueError as err:
                st.error(str(err))

# ---------------- Encabezado y Ejecución Principal ----------------
st.title("📈 Tasa TAB AutoML Engine v3.1")
st.caption(
    "Motor MLOps Cuantitativo Cero-Fuga (**Enfoque A**) · Validación Cruzada **Expanding-Window Walk-Forward CV** · "
    "Intervalos Empíricos **Split Conformal 95%** · Días Hábiles Bancarios Chilenos"
)

try:
    csv_fp = compute_csv_file_fingerprint()
    pipeline_out = _cached_run_pipeline(csv_fp, int(selected_horizon), selected_profile)
except Exception as pipeline_exc:
    st.error(f"No se pudo completar la corrida del motor AutoML: {pipeline_exc}")
    st.stop()

if pipeline_out.get("exogenous_degraded"):
    st.warning(
        "Modo Exógeno Degradado Activo: mindicador.cl no respondió a tiempo o retornó serie incompleta. "
        "El torneo operó de forma resiliente con respaldo univariado sin contaminar el caché compartido."
    )

automl_res = pipeline_out["automl"]
eda_res = pipeline_out["eda"]
win_metrics = automl_res.get("winner_metrics") or {}
future_dates_list = list(automl_res.get("future_dates") or [])
future_fc_list = list(automl_res.get("future_forecast") or [])
future_lo_list = list(automl_res.get("future_lower") or [])
future_up_list = list(automl_res.get("future_upper") or [])
terminal_val = future_fc_list[-1] if future_fc_list else None
terminal_bounds = (
    f"[{_fmt_num(future_lo_list[-1], 2)}%, {_fmt_num(future_up_list[-1], 2)}%]"
    if future_lo_list and future_up_list
    else "—"
)
raw_picp = win_metrics.get("picp_95")
picp_pct_val = (float(raw_picp) * 100.0) if _is_finite_real(raw_picp) else None

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "Última Tasa TAB UF 360",
    _fmt_num(pipeline_out.get("last_rate"), 4, "%"),
    f"Corte: {pipeline_out.get('last_date', '—')}",
)
col2.metric(
    "Modelo Ganador (CV)",
    str(automl_res.get("winner", "—")),
    f"{automl_res.get('cv_folds', 1)} pliegue(s) Walk-Forward",
)
col3.metric(
    "MAE Walk-Forward CV",
    _fmt_num(win_metrics.get("mae"), 4),
    f"MASE: {_fmt_num(win_metrics.get('mase'), 3)}",
)
col4.metric(
    "Cobertura PICP (95%)",
    _fmt_num(picp_pct_val, 1, "%"),
    f"Winkler: {_fmt_num(win_metrics.get('winkler_score'), 4)}",
)
col5.metric(
    f"Proyección +{selected_horizon}d Hábiles",
    _fmt_num(terminal_val, 4, "%"),
    f"IC 95%: {terminal_bounds}",
)

tab_proj, tab_board, tab_eda, tab_xai, tab_audit = st.tabs(
    [
        "📈 Proyección & Cono Conformal 95%",
        "🏆 Leaderboard & Métricas Financieras",
        "🔬 Diagnóstico EDA & Exógenas",
        "🧠 Explicabilidad (XAI) & Logs",
        "🛡️ Cumplimiento y Auditoría",
    ]
)

with tab_proj:
    scoreboard_rows = automl_res.get("scoreboard") or []
    other_models = [r["model"] for r in scoreboard_rows if r.get("model") != automl_res.get("winner")]
    chosen_models = st.multiselect(
        "Superponer backtest de otros algoritmos en competencia",
        options=other_models,
        default=[],
    )
    fig_main = _build_forecast_figure(automl_res, chosen_models)
    st.plotly_chart(fig_main)

    n_fut = min(len(future_dates_list), len(future_fc_list), len(future_lo_list), len(future_up_list))
    df_future_export = pd.DataFrame(
        {
            "Fecha_Habil_CL": future_dates_list[:n_fut],
            "Proyeccion_Tasa_TAB": future_fc_list[:n_fut],
            "Limite_Inferior_95_Conformal": future_lo_list[:n_fut],
            "Limite_Superior_95_Conformal": future_up_list[:n_fut],
        }
    )
    st.subheader(f"Tabla de Proyección Futura ({selected_horizon} días hábiles bancarios)")
    st.dataframe(df_future_export, hide_index=True)
    st.download_button(
        label="📥 Descargar Proyección Futura (CSV)",
        data=df_future_export.to_csv(index=False).encode("utf-8"),
        file_name=f"proyeccion_tab_uf360_{selected_horizon}d.csv",
        mime="text/csv",
    )

with tab_board:
    st.subheader("Ranking Competitivo Walk-Forward CV (Selección Primaria por MAE)")
    df_board = pd.DataFrame(automl_res.get("scoreboard") or [])
    if not df_board.empty:
        df_board = df_board.rename(
            columns={
                "model": "Algoritmo",
                "mae": "MAE",
                "rmse": "RMSE",
                "mase": "MASE (vs Naive)",
                "smape": "sMAPE (%)",
                "directional_accuracy": "Precisión Direccional",
                "bias": "Sesgo (Bias)",
            }
        )
        st.dataframe(df_board, hide_index=True)

with tab_eda:
    c_eda1, c_eda2 = st.columns(2)
    with c_eda1:
        st.subheader("Pruebas Formales de Estacionariedad")
        is_stat = eda_res.get("is_stationary")
        stat_badge = "✅ Estacionaria" if is_stat else ("❌ No Estacionaria" if is_stat is not None else "—")
        st.write(f"- **Estado (ADF α=5%):** {stat_badge}")
        st.write(f"- **Estadístico Dickey-Fuller (ADF):** `{_fmt_num(eda_res.get('ADF_Statistic'), 4)}` (p-value: `{_fmt_num(eda_res.get('p_value'), 4)}`)")
        st.write(f"- **Estadístico KPSS:** `{_fmt_num(eda_res.get('kpss_statistic'), 4)}` (p-value: `{_fmt_num(eda_res.get('kpss_p_value'), 4)}`)")
        st.write(f"- **Orden de Diferenciación Recomendado (`recommended_d`):** `{eda_res.get('recommended_d', '—')}`")
        st.write(f"- **Registros Históricos Validados:** `{pipeline_out.get('records_total', 0):,}` días hábiles")

    with c_eda2:
        st.subheader("Correlación Lineal con Variables Exógenas (TPM / IPC)")
        corrs = eda_res.get("exogenous_correlation") or {}
        if corrs:
            df_corr = pd.DataFrame(
                [{"Variable": k, "Correlación con Tasa TAB": v} for k, v in corrs.items()]
            )
            st.dataframe(df_corr, hide_index=True)
        else:
            st.info("Variables exógenas no disponibles en esta corrida.")

    lags_list = eda_res.get("recommended_lags") or []
    if lags_list:
        st.subheader("Rezagos Autocorrelacionados Relevantes (|PACF| > 0.15)")
        st.dataframe(pd.DataFrame(lags_list), hide_index=True)

with tab_xai:
    xai = automl_res.get("winner_xai") or {}
    c_x1, c_x2 = st.columns(2)
    with c_x1:
        st.subheader("Hiperparámetros Óptimos del Modelo Ganador")
        st.json(xai.get("params") or {})
    with c_x2:
        st.subheader("Importancias Normalizadas de Características (XAI)")
        fi_map = xai.get("feature_importances") or {}
        if fi_map:
            df_fi = pd.DataFrame(
                [{"Característica": k, "Importancia": float(v)} for k, v in fi_map.items()]
            ).sort_values("Importancia", ascending=False)
            st.dataframe(df_fi, hide_index=True)
        else:
            st.info("El modelo ganador es univariado puro y no emplea regresores tabulares adicionales.")

    st.subheader("Terminal de Trazabilidad (`run_id`)")
    st.code("\n".join(pipeline_out.get("logs") or []), language="text")

with tab_audit:
    st.subheader("🛡️ Certificación Automatizada de Cumplimiento y Mejores Prácticas (Olas 1–4 + Cloud)")
    if st.button("🔄 Re-ejecutar Auditoría en Vivo"):
        _cached_compliance_audit.clear()
    audit_report = _cached_compliance_audit()
    a1, a2, a3 = st.columns(3)
    a1.metric("Índice de Cumplimiento", f"{audit_report['compliance_pct']:.1f}%")
    a2.metric("Controles Aprobados", f"{audit_report['passed_checks']} / {audit_report['total_checks']}")
    a3.metric("Estado de Auditoría", "CERTIFICADO ✅" if audit_report["overall_passed"] else "OBSERVACIONES ⚠️")

    df_audit = pd.DataFrame(audit_report["checks"]).rename(
        columns={
            "id": "Código",
            "category": "Dominio",
            "title": "Control Verificado",
            "status": "Resultado",
            "evidence": "Evidencia Técnica",
        }
    )[["Código", "Dominio", "Control Verificado", "Resultado", "Evidencia Técnica"]]
    st.dataframe(df_audit, hide_index=True)
    st.download_button(
        label="📥 Descargar Dictamen de Auditoría (JSON)",
        data=json.dumps(audit_report, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="dictamen_cumplimiento_auditoria_v3_1.json",
        mime="application/json",
    )

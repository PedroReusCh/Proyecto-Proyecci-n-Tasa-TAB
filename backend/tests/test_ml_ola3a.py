import inspect
from pathlib import Path
import warnings

import holidays
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.automl.orchestrator import run_automl_tournament
from backend.data.external_api import build_exogenous_features
from backend.data.ingestion_manager import append_and_deduplicate, validate_tab_dataframe
from backend.features.engineering import build_features
from backend.main import app, compute_data_signature_base, execute_pipeline, state_manager
from backend.models import advanced_dl, boost_models, lstm_keras, lstm_torch, statistical_models


def _make_business_df(
    periods: int = 140,
    start: str = "2023-01-02",
    constant: bool = False,
    seed: int = 42,
    include_exo: bool = True,
) -> pd.DataFrame:
    """Genera un DataFrame sintético en días hábiles bancarios chilenos."""
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp(start)
    while len(dates) < periods:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)

    if constant:
        y = np.full(periods, 3.5, dtype=float)
    else:
        rng = np.random.default_rng(seed)
        y = 3.5 + np.cumsum(rng.normal(0.0, 0.03, size=periods))

    data = {
        "Tasa_TAB": y,
        "Tasa_TAB_lag_1": pd.Series(y).shift(1).bfill().to_numpy(),
        "Rolling_Mean_7": pd.Series(y).shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
    }
    if include_exo:
        data["TPM"] = np.full(periods, 5.0)
        data["IPC"] = np.full(periods, 0.3)

    return pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="Fecha"))


# ============================================================================
# ML-10: Naive (Benchmark) y Métricas Financieras Integrales
# ============================================================================


def test_ml10_train_naive_persistence_backtest_and_future():
    """train_naive_persistence ('Naive (Benchmark)') debe pronosticar y_T y soportar test_series=None."""
    assert hasattr(statistical_models, "train_naive_persistence")
    df = _make_business_df(periods=60)
    train_s = df["Tasa_TAB"].iloc[:-10]
    test_s = df["Tasa_TAB"].iloc[-10:]

    res_bt = statistical_models.train_naive_persistence(train_s, test_s)
    assert "error" not in res_bt
    assert res_bt["model_name"] == "Naive (Benchmark)"
    last_val = float(train_s.iloc[-1])
    assert len(res_bt["forecast"]) == 10
    assert np.allclose(res_bt["forecast"], last_val, atol=1e-12)
    assert res_bt["mae"] == pytest.approx(float(np.mean(np.abs(test_s.to_numpy() - last_val))))
    assert res_bt["rmse"] == pytest.approx(float(np.sqrt(np.mean((test_s.to_numpy() - last_val) ** 2))))

    # Modo futuro (test_series=None, horizon=12) y soporte DataFrame
    res_fut = statistical_models.train_naive_persistence(df, test_series=None, horizon=12)
    assert "error" not in res_fut
    assert res_fut["model_name"] == "Naive (Benchmark)"
    assert res_fut["mae"] is None
    assert res_fut["rmse"] is None
    assert len(res_fut["forecast"]) == 12
    assert np.allclose(res_fut["forecast"], float(df["Tasa_TAB"].iloc[-1]), atol=1e-12)


def test_ml10_tournament_includes_naive_and_all_financial_metrics(monkeypatch, tmp_path):
    """run_automl_tournament debe incluir Naive (Benchmark) y exponer mase, smape, directional_accuracy, bias, picp_95 y winkler_score."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=180)

    def _mock_model(attr, display_name, offset):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            y_train = (
                train_arg["Tasa_TAB"].to_numpy(dtype=float)
                if isinstance(train_arg, pd.DataFrame)
                else np.asarray(train_arg, dtype=float)
            )
            preds = [float(y_train[-1]) + offset * (i + 1) * 0.01 for i in range(h)]
            mae_v, rmse_v = None, None
            if test_arg is not None:
                y_test = (
                    test_arg["Tasa_TAB"].to_numpy(dtype=float)
                    if isinstance(test_arg, pd.DataFrame)
                    else np.asarray(test_arg, dtype=float)
                )
                mae_v = float(np.mean(np.abs(y_test - np.asarray(preds))))
                rmse_v = float(np.sqrt(np.mean((y_test - np.asarray(preds)) ** 2)))
            return {
                "model_name": display_name,
                "mae": mae_v,
                "rmse": rmse_v,
                "forecast": preds,
                "params": {"mock": True},
                "feature_importances": {},
            }

        _fn.__name__ = attr
        return _fn

    specs = [
        ("train_arima", "ARIMA", 0.1),
        ("train_prophet", "Prophet", 0.2),
        ("train_holt_winters", "Holt-Winters", 0.3),
        ("train_theta", "Theta Method", 0.4),
        ("train_xgboost", "XGBoost (Optuna)", 0.05),
        ("train_lightgbm", "LightGBM (Optuna)", 0.02),
        ("train_catboost", "CatBoost (Optuna)", 0.15),
        ("train_elasticnet", "ElasticNet (Optuna)", 0.25),
        ("train_nbeats", "N-BEATS (NeuralForecast)", 0.35),
        ("train_lstm_keras", "LSTM (Keras)", 0.45),
        ("train_lstm_torch", "LSTM (PyTorch)", 0.55),
    ]
    for attr, display, off in specs:
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _mock_model(attr, display, off))

    # Naive (Benchmark) corre real (sin mockear) junto a los otros 11 modelos
    res = run_automl_tournament(df, horizon=7, timeout=30, seed=42)

    scoreboard_names = [row["model"] for row in res["scoreboard"]]
    assert "Naive (Benchmark)" in scoreboard_names
    assert len(res["scoreboard"]) == 12

    required_sb_keys = {"model", "mae", "rmse", "mase", "smape", "directional_accuracy", "bias"}
    for row in res["scoreboard"]:
        assert required_sb_keys.issubset(row.keys())
        for k in ("mae", "rmse", "mase", "smape", "directional_accuracy", "bias"):
            assert np.isfinite(row[k]), f"Métrica {k} no finita en {row}"
        assert 0.0 <= row["directional_accuracy"] <= 1.0
        assert 0.0 <= row["smape"] <= 200.0

    # El scoreboard mantiene mae como criterio primario
    maes = [row["mae"] for row in res["scoreboard"]]
    assert maes == sorted(maes)

    wm = res["winner_metrics"]
    for k in ("mae", "rmse", "mase", "smape", "directional_accuracy", "bias", "picp_95", "winkler_score"):
        assert k in wm
        assert np.isfinite(wm[k]), f"winner_metrics[{k}] no finito: {wm[k]}"


def test_ml10_constant_series_no_zero_division_and_directional_accuracy_zero_diff(monkeypatch, tmp_path):
    """En serie constante (mae_naive_in_sample == 0), mase debe ser finito y directional_accuracy debe tratar 0.0 == 0.0."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df_const = _make_business_df(periods=120, constant=True)

    def _const_mock(attr, display, val=3.5):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            return {
                "model_name": display,
                "mae": None if test_arg is None else float(abs(val - 3.5)),
                "rmse": None if test_arg is None else float(abs(val - 3.5)),
                "forecast": [val] * h,
                "params": {"mock": True},
                "feature_importances": {},
            }

        _fn.__name__ = attr
        return _fn

    for attr, display in [
        ("train_arima", "ARIMA"),
        ("train_prophet", "Prophet"),
        ("train_holt_winters", "Holt-Winters"),
        ("train_theta", "Theta Method"),
        ("train_xgboost", "XGBoost (Optuna)"),
        ("train_lightgbm", "LightGBM (Optuna)"),
        ("train_catboost", "CatBoost (Optuna)"),
        ("train_elasticnet", "ElasticNet (Optuna)"),
        ("train_nbeats", "N-BEATS (NeuralForecast)"),
        ("train_lstm_keras", "LSTM (Keras)"),
        ("train_lstm_torch", "LSTM (PyTorch)"),
    ]:
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _const_mock(attr, display, val=3.5))

    res = run_automl_tournament(df_const, horizon=7, timeout=30, seed=42)
    naive_row = next(r for r in res["scoreboard"] if r["model"] == "Naive (Benchmark)")

    assert np.isfinite(naive_row["mase"])
    assert naive_row["mase"] == pytest.approx(0.0, abs=1e-12)
    assert naive_row["smape"] == pytest.approx(0.0, abs=1e-12)
    assert naive_row["bias"] == pytest.approx(0.0, abs=1e-12)
    # En serie constante, tanto delta_pred como delta_true son 0.0 => np.sign(0.0) == np.sign(0.0) => 1.0
    assert naive_row["directional_accuracy"] == pytest.approx(1.0, abs=1e-12)


def test_ml10_gemini_md_documents_naive_and_metrics():
    """GEMINI.md debe documentar Naive (Benchmark) y las métricas financieras de ML-10."""
    repo_root = Path(__file__).resolve().parents[2]
    text = (repo_root / "GEMINI.md").read_text(encoding="utf-8")
    for token in (
        "Naive (Benchmark)",
        "mase",
        "smape",
        "directional_accuracy",
        "bias",
        "picp_95",
        "winkler_score",
    ):
        assert token.lower() in text.lower(), f"Falta documentar '{token}' en GEMINI.md"


# ============================================================================
# ML-12: Longitud mínima unificada, estabilidad DL, timeouts y ConvergenceWarning
# ============================================================================


def test_ml12_short_series_len10_returns_controlled_error_for_all_models():
    """Entradas cortas (len=10) deben retornar {'model_name': ..., 'error': ...} controlado en todos los modelos."""
    df = _make_business_df(periods=15)
    df_train_10 = df.iloc[:10].copy()
    df_test_5 = df.iloc[10:15].copy()

    for fn in (
        statistical_models.train_arima,
        statistical_models.train_holt_winters,
        statistical_models.train_theta,
        statistical_models.train_naive_persistence,
    ):
        res = fn(df_train_10["Tasa_TAB"], df_test_5["Tasa_TAB"])
        assert "error" in res and res["error"], f"{fn.__name__} no retornó error en len=10"
        assert "model_name" in res

    for fn in (
        boost_models.train_xgboost,
        boost_models.train_lightgbm,
        boost_models.train_catboost,
        boost_models.train_elasticnet,
        advanced_dl.train_nbeats,
        lstm_keras.train_lstm_keras,
        lstm_torch.train_lstm_torch,
    ):
        res = fn(df_train_10, df_test_5)
        assert "error" in res and res["error"], f"{fn.__name__} no retornó error en len=10"
        assert "model_name" in res

    # En DL, len < max(seq_length + 2, 20) debe fallar controlado (ej. seq_length=20, len=21 < 22)
    df_21 = _make_business_df(periods=26)
    for fn in (lstm_keras.train_lstm_keras, lstm_torch.train_lstm_torch):
        res_seq = fn(df_21.iloc[:21], df_21.iloc[21:], seq_length=20, timeout=5)
        assert "error" in res_seq


def test_ml12_orchestrator_operational_minimum_by_horizon(tmp_path, monkeypatch):
    """orchestrator.py debe validar longitud mínima operativa según horizon antes de lanzar hilos."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df_25 = _make_business_df(periods=25)
    # Con horizon=7, 25 - 7 = 18 < 20 filas de entrenamiento => ValueError controlado
    with pytest.raises(ValueError, match="[Ss]erie insuficiente"):
        run_automl_tournament(df_25, horizon=7, timeout=10)

    # Con horizon=30, 25 <= 30 => ValueError controlado
    with pytest.raises(ValueError, match="[Ss]erie insuficiente"):
        run_automl_tournament(df_25, horizon=30, timeout=10)


def test_ml12_dl_clipnorm_early_stopping_and_epochs_30():
    """lstm_keras y lstm_torch deben usar gradient clipping <= 1.0, EarlyStopping(patience=5) y epochs=30."""
    keras_src = inspect.getsource(lstm_keras)
    torch_src = inspect.getsource(lstm_torch)

    assert "clipnorm=1.0" in keras_src
    assert "EarlyStopping" in keras_src
    assert "patience=5" in keras_src
    assert "restore_best_weights=True" in keras_src

    assert "clip_grad_norm_" in torch_src
    assert "max_norm=1.0" in torch_src
    assert "patience" in torch_src and "5" in torch_src

    df = _make_business_df(periods=70)
    df_train, df_test = df.iloc[:60], df.iloc[60:]

    res_k = lstm_keras.train_lstm_keras(df_train, df_test, seq_length=5, timeout=20, seed=42)
    assert "error" not in res_k
    assert res_k["params"]["epochs"] == 30

    res_t = lstm_torch.train_lstm_torch(df_train, df_test, seq_length=5, timeout=20, seed=42)
    assert "error" not in res_t
    assert res_t["params"]["epochs"] == 30

    # Preservar semántica de timeout=0 en lstm_torch (detención temprana sin retornar error)
    res_t0 = lstm_torch.train_lstm_torch(df_train, df_test, seq_length=5, timeout=0, seed=42)
    assert "error" not in res_t0
    assert len(res_t0["forecast"]) == len(df_test)

    # N-BEATS y estadísticos aceptan parámetro timeout
    for fn in (
        advanced_dl.train_nbeats,
        statistical_models.train_arima,
        statistical_models.train_holt_winters,
        statistical_models.train_theta,
        statistical_models.train_naive_persistence,
    ):
        assert "timeout" in inspect.signature(fn).parameters


def test_ml12_no_blind_warnings_ignore_and_convergence_warning_logged(monkeypatch, tmp_path):
    """statistical_models y boost_models deben capturar ConvergenceWarning con record=True y trazarlo al log."""
    stat_src = inspect.getsource(statistical_models)
    boost_src = inspect.getsource(boost_models)
    assert 'warnings.simplefilter("ignore")' not in stat_src
    assert "warnings.simplefilter('ignore')" not in stat_src
    assert 'warnings.simplefilter("ignore")' not in boost_src
    assert "warnings.simplefilter('ignore')" not in boost_src

    from sklearn.exceptions import ConvergenceWarning as SklearnConvWarning
    from statsmodels.tools.sm_exceptions import ConvergenceWarning as StatsConvWarning

    df = _make_business_df(periods=80)
    df_train, df_test = df.iloc[:70], df.iloc[70:]

    # Simular ConvergenceWarning durante ARIMA.fit
    real_arima = statistical_models.ARIMA

    class WarnARIMA(real_arima):
        def fit(self, *args, **kwargs):
            warnings.warn("MLE no convergió en prueba simulada", StatsConvWarning)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr("backend.models.statistical_models.ARIMA", WarnARIMA)
    res_arima = statistical_models.train_arima(df_train["Tasa_TAB"], df_test["Tasa_TAB"])
    assert "error" not in res_arima
    assert any("MLE no convergió" in w for w in res_arima.get("warnings", []))

    # Verificar que el orquestador traza las advertencias de convergencia en el log del torneo
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))

    def _warn_stub(attr, display):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            return {
                "model_name": display,
                "mae": None if test_arg is None else 0.2,
                "rmse": None if test_arg is None else 0.3,
                "forecast": [3.5] * h,
                "params": {"mock": True},
                "warnings": ["ConvergenceWarning: advertencia simulada"] if attr == "train_elasticnet" else [],
            }

        _fn.__name__ = attr
        return _fn

    for attr, display in [
        ("train_arima", "ARIMA"),
        ("train_prophet", "Prophet"),
        ("train_holt_winters", "Holt-Winters"),
        ("train_theta", "Theta Method"),
        ("train_xgboost", "XGBoost (Optuna)"),
        ("train_lightgbm", "LightGBM (Optuna)"),
        ("train_catboost", "CatBoost (Optuna)"),
        ("train_elasticnet", "ElasticNet (Optuna)"),
        ("train_nbeats", "N-BEATS (NeuralForecast)"),
        ("train_lstm_keras", "LSTM (Keras)"),
        ("train_lstm_torch", "LSTM (PyTorch)"),
    ]:
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _warn_stub(attr, display))

    logs = []
    run_automl_tournament(df, horizon=7, timeout=20, log_callback=logs.append, seed=42)
    assert any("ConvergenceWarning" in msg or "Convergencia" in msg for msg in logs)

    # Verificar también que train_elasticnet captura ConvergenceWarning si ocurre
    orig_en = boost_models.ElasticNet

    class WarnEN(orig_en):
        def fit(self, X, y, *args, **kwargs):
            warnings.warn("ElasticNet no convergió simulado", SklearnConvWarning)
            return super().fit(X, y, *args, **kwargs)

    monkeypatch.setattr("backend.models.boost_models.ElasticNet", WarnEN)
    res_en = boost_models.train_elasticnet(df_train, df_test, timeout=1, seed=42)
    assert "error" not in res_en
    assert any("ElasticNet no convergió simulado" in w for w in res_en.get("warnings", []))


# ============================================================================
# ML-11: TabRowSchema unificado, caché SHA-256 y preservación de 2022
# ============================================================================


def test_ml11_unified_tab_row_schema_in_upload_and_append(tmp_path, monkeypatch):
    """upload_file y append_and_deduplicate deben validar filas con TabRowSchema y descartar inválidas."""
    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.main.execute_pipeline", lambda horizon: None)
    monkeypatch.delenv("TAB_API_KEY", raising=False)

    client = TestClient(app)
    mixed_csv = (
        "Fecha;Tasa_TAB\n"
        "19-05-2026;5,45\n"
        "20-05-2026;-2,00\n"
        "21-05-2026;150,0\n"
        "fecha-mala;5,10\n"
    ).encode("utf-8")

    res = client.post(
        "/api/data/upload-file?horizon=30",
        files={"file": ("mixed.csv", mixed_csv, "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["net_added"] == 1
    assert body["discarded_rows"] == 3

    persisted = csv_master.read_text(encoding="utf-8")
    assert "19-05-2026" in persisted
    assert "20-05-2026" not in persisted
    assert "21-05-2026" not in persisted

    # append_and_deduplicate directo también aplica TabRowSchema
    df_bad_mix = pd.DataFrame([
        {"Fecha": "2026-05-22", "Tasa_TAB": 5.50},
        {"Fecha": "2026-05-23", "Tasa_TAB": -0.1},
        {"Fecha": "2026-05-24", "Tasa_TAB": 101.0},
    ])
    net, discarded = append_and_deduplicate(df_bad_mix, return_discarded=True)
    assert net == 1
    assert discarded == 2


def test_ml11_sha256_signature_includes_tab_exo_version_horizon_and_preserves_2022(tmp_path, monkeypatch):
    """La firma SHA-256 debe invalidar caché al editar tasa intermedia/exo/versión y conservar filas de 2022."""
    import backend.main as main_mod

    dates = pd.bdate_range("2022-01-03", periods=1000)
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(3.0, 5.0, len(dates))}, index=dates)
    exo_dates = pd.date_range("2021-01-01", "2026-12-31", freq="D")
    df_exo = pd.DataFrame({"TPM": np.full(len(exo_dates), 5.0), "IPC": np.full(len(exo_dates), 0.3)}, index=exo_dates)

    # Firma incluye df_tab, df_exo y PIPELINE_VERSION
    sig_base = compute_data_signature_base(df_tab, df_exo)
    assert len(sig_base) == 64

    df_tab_edited = df_tab.copy()
    df_tab_edited.iloc[400, 0] = 9.99  # Misma longitud y mismo max_date
    assert compute_data_signature_base(df_tab_edited, df_exo) != sig_base

    df_exo_edited = df_exo.copy()
    df_exo_edited.iloc[100, 0] = 7.75
    assert compute_data_signature_base(df_tab, df_exo_edited) != sig_base

    monkeypatch.setattr(main_mod, "PIPELINE_VERSION", "v99.9")
    assert compute_data_signature_base(df_tab, df_exo) != sig_base
    monkeypatch.setattr(main_mod, "PIPELINE_VERSION", "v2.0")

    # Verificar en execute_pipeline que tail(1000) desde 2022 pide start_year=2021 y conserva 2022 sin truncamiento
    state_manager.reset_idle()
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(tmp_path / "cache.json"))

    captured = {}

    def mock_get_exo(start_year=2023):
        captured["start_year"] = start_year
        e_dates = pd.date_range(f"{start_year}-01-01", "2026-12-31", freq="D")
        return pd.DataFrame({"TPM": 5.0, "IPC": 0.3}, index=e_dates)

    def mock_run_automl(df_feats, horizon=30, log_callback=None):
        captured["feats_index_min"] = df_feats.index.min()
        captured["feats_2022_rows"] = int((df_feats.index.year == 2022).sum())
        return {"winner": "Naive (Benchmark)", "winner_metrics": {"mae": 0.1}, "scoreboard": []}

    monkeypatch.setattr("backend.main.get_tab_data", lambda: df_tab)
    monkeypatch.setattr("backend.main.get_exogenous_data", mock_get_exo)
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", build_features)
    monkeypatch.setattr("backend.main.run_automl_tournament", mock_run_automl)

    execute_pipeline(30)
    assert captured["start_year"] == 2021
    # 2022 tiene ~260 días hábiles; descontando únicamente los 30 primeros de warmup de Rolling_Mean_30, quedan > 200 filas de 2022
    assert captured["feats_index_min"].year == 2022
    assert captured["feats_2022_rows"] > 200
    state_manager.reset_idle()

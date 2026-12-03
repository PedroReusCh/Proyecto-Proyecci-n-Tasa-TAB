import holidays
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.automl.orchestrator import run_automl_tournament
from backend.main import app, state_manager


def _make_business_df(start: str = "2023-01-02", periods: int = 320) -> pd.DataFrame:
    """Genera un DataFrame sintético en días hábiles bancarios chilenos."""
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp(start)
    while len(dates) < periods:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)

    idx = pd.DatetimeIndex(dates, name="Fecha")
    values = 3.0 + 0.005 * np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "Tasa_TAB": values,
            "Tasa_TAB_lag_1": values - 0.005,
            "TPM": np.full(periods, 5.0),
            "IPC": np.full(periods, 0.3),
        },
        index=idx,
    )


def _patch_all_models_with_spy(monkeypatch, failing_retrain_models=None, custom_maes=None):
    """Parchea los 12 modelos del orquestador registrando llamadas CV y reentrenamiento 100%."""
    failing_retrain_models = set(failing_retrain_models or [])
    custom_maes = dict(custom_maes or {})
    calls = []

    model_attrs = [
        ("train_arima", "ARIMA", 0.50, True),
        ("train_prophet", "Prophet", 0.40, False),
        ("train_holt_winters", "Holt-Winters", 0.60, True),
        ("train_theta", "Theta Method", 0.70, True),
        ("train_xgboost", "XGBoost (Optuna)", 0.20, False),
        ("train_lightgbm", "LightGBM (Optuna)", 0.10, False),
        ("train_catboost", "CatBoost (Optuna)", 0.30, False),
        ("train_elasticnet", "ElasticNet (Optuna)", 0.45, False),
        ("train_nbeats", "N-BEATS (NeuralForecast)", 0.35, False),
        ("train_lstm_keras", "LSTM (Keras)", 0.80, False),
        ("train_lstm_torch", "LSTM (PyTorch)", 0.90, False),
        ("train_naive_persistence", "Naive (Benchmark)", 0.95, True),
    ]

    for attr, display_name, default_mae, is_series in model_attrs:
        mae_val = custom_maes.get(attr, default_mae)

        def _make_fn(_attr=attr, _mae=mae_val, _is_series=is_series):
            def _fn(train_arg, test_arg=None, *args, **kwargs):
                is_future = test_arg is None
                h = int(kwargs.get("horizon")) if is_future else len(test_arg)
                calls.append(
                    {
                        "attr": _attr,
                        "is_future": is_future,
                        "train_len": len(train_arg),
                        "train_max": train_arg.index.max(),
                        "test_min": None if is_future else test_arg.index.min(),
                        "test_max": None if is_future else test_arg.index.max(),
                        "horizon": h,
                    }
                )
                if is_future and _attr in failing_retrain_models:
                    return {"model_name": _attr, "error": "Fallo simulado en reentrenamiento 100%"}

                # Valor distintivo por modelo para verificar qué modelo produjo future_forecast
                base_val = round(10.0 + _mae, 4)
                return {
                    "model_name": _attr,
                    "mae": None if is_future else _mae,
                    "rmse": None if is_future else _mae + 0.05,
                    "forecast": [base_val] * h,
                    "params": {"mock_mae": _mae},
                }

            _fn.__name__ = _attr
            return _fn

        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _make_fn())

    return calls


@pytest.mark.parametrize("horizon", [7, 30])
def test_ml04_walkforward_cv_folds_and_disjoint_origins(monkeypatch, tmp_path, horizon):
    """Para h in {7, 30} con serie >= 300 filas, debe correr cv_folds >= 3 sin solapamiento de orígenes."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=320)
    calls = _patch_all_models_with_spy(monkeypatch)

    result = run_automl_tournament(df, horizon=horizon, timeout=30)

    assert "cv_folds" in result
    assert result["cv_folds"] >= 3

    # Verificar que ARIMA evaluó K pliegues CV fuera de muestra con orígenes estrictamente crecientes y disjuntos
    arima_cv_calls = [c for c in calls if c["attr"] == "train_arima" and not c["is_future"]]
    assert len(arima_cv_calls) == result["cv_folds"]

    test_intervals = []
    train_maxes = []
    for c in arima_cv_calls:
        assert c["train_max"] < c["test_min"], "El origen de entrenamiento no puede invadir test"
        train_maxes.append(c["train_max"])
        test_intervals.append((c["test_min"], c["test_max"]))

    # Orígenes crecientes (expanding window)
    assert train_maxes == sorted(train_maxes)
    assert len(set(train_maxes)) == len(train_maxes)

    # Ventanas de evaluación sin solapamiento entre pliegues
    for i in range(len(test_intervals) - 1):
        assert test_intervals[i][1] < test_intervals[i + 1][0]


def test_ml04_adaptive_folds_short_series_without_empty_train(monkeypatch, tmp_path):
    """En serie corta (~100 filas, h=30), debe reducir K_eff adaptativamente sin df_train vacío."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=100)
    calls = _patch_all_models_with_spy(monkeypatch)

    result = run_automl_tournament(df, horizon=30, timeout=30)

    min_train = max(30, min(60, len(df) - 30))
    expected_k = min(5, max(1, (len(df) - min_train) // 30))
    assert result["cv_folds"] == expected_k
    assert result["cv_folds"] >= 1

    cv_calls = [c for c in calls if not c["is_future"]]
    assert all(c["train_len"] > 0 for c in cv_calls)


@pytest.mark.parametrize("horizon,expected_folds", [(90, 3), (180, 3), (365, 2)])
def test_ml04_long_horizons_fold_rules(monkeypatch, tmp_path, horizon, expected_folds):
    """Verifica K=3 para h in {90, 180} y K>=2 para h=365 con historia suficiente."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(start="2015-01-02", periods=1500)
    _patch_all_models_with_spy(monkeypatch)

    result = run_automl_tournament(df, horizon=horizon, timeout=30)

    assert result["cv_folds"] == expected_folds
    assert len(result["future_dates"]) == horizon
    assert len(result["future_forecast"]) == horizon


def test_ml04_future_forecast_fields_and_chilean_business_days(monkeypatch, tmp_path):
    """Debe emitir future_dates, future_forecast, future_upper, future_lower de longitud h en días hábiles posteriores."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(start="2024-01-02", periods=260)
    calls = _patch_all_models_with_spy(monkeypatch)

    horizon = 15
    result = run_automl_tournament(df, horizon=horizon, timeout=30)

    for key in ("future_dates", "future_forecast", "future_upper", "future_lower"):
        assert key in result
        assert len(result[key]) == horizon

    last_hist_date = df.index.max()
    cl_holidays = holidays.country_holidays("CL")
    parsed_future = pd.to_datetime(result["future_dates"])
    assert (parsed_future > last_hist_date).all()
    for dt in parsed_future:
        assert dt.weekday() < 5
        assert dt.date() not in cl_holidays

    # Confirma que se reentrenó el ganador sobre el 100% de df_engineered (df_test=None)
    future_calls = [c for c in calls if c["is_future"]]
    assert len(future_calls) >= 1
    assert any(c["train_len"] == len(df) and c["horizon"] == horizon for c in future_calls)

    # Banda no negativa provisional coherente
    for lo, pred, hi in zip(result["future_lower"], result["future_forecast"], result["future_upper"]):
        assert 0.0 <= lo <= pred <= hi


def test_ml04_winner_retrain_fallback_to_next_scoreboard_model(monkeypatch, tmp_path):
    """Si el ganador CV falla al reentrenarse al 100% (df_test=None), debe usar el siguiente mejor del scoreboard."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=220)
    # LightGBM gana en CV (mae=0.10), pero falla al reentrenar al 100%.
    # El 2do del scoreboard es XGBoost (mae=0.20), cuyo valor futuro es 10.20.
    calls = _patch_all_models_with_spy(
        monkeypatch,
        failing_retrain_models={"train_lightgbm"},
        custom_maes={"train_lightgbm": 0.10, "train_xgboost": 0.20},
    )

    horizon = 10
    result = run_automl_tournament(df, horizon=horizon, timeout=30)

    assert len(result["future_forecast"]) == horizon
    assert all(val == pytest.approx(10.20) for val in result["future_forecast"])

    future_attrs = [c["attr"] for c in calls if c["is_future"]]
    assert "train_lightgbm" in future_attrs
    assert "train_xgboost" in future_attrs


def test_ml04_execute_pipeline_full_history_and_dynamic_start_year(monkeypatch, tmp_path):
    """Para horizon >= 90 usa historia completa y start_year dinámico >= 2010; para <90 usa tail(1000)."""
    from backend.main import execute_pipeline

    state_manager.reset_idle()
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(tmp_path / "cache.json"))

    dates = pd.bdate_range("2010-05-17", periods=3500)
    df_full = pd.DataFrame({"Tasa_TAB": np.linspace(1.5, 4.0, len(dates))}, index=dates)

    captured = []

    def mock_get_tab_data():
        return df_full

    def mock_get_exo(start_year=2023):
        captured.append({"start_year": start_year})
        exo_dates = pd.date_range(f"{start_year}-01-01", "2026-12-31", freq="D")
        return pd.DataFrame({"TPM": 5.0, "IPC": 0.3}, index=exo_dates)

    def mock_run_eda(df_win, df_exo):
        captured.append({"eda_len": len(df_win), "eda_min_year": df_win.index.min().year})
        return {"ok": True}

    def mock_build_features(df_win, df_exo):
        # Simula el join + dropna real de engineering.py: si faltan exógenas previas a start_year se perderían
        joined = df_win.join(df_exo, how="left").dropna()
        captured.append({"feats_len": len(joined), "feats_min_year": joined.index.min().year})
        return joined

    def mock_run_automl(df_feats, horizon=30, log_callback=None):
        captured.append({"tournament_len": len(df_feats), "horizon": horizon})
        return {"winner": "ARIMA", "winner_metrics": {"mae": 0.05}, "scoreboard": []}

    monkeypatch.setattr("backend.main.get_tab_data", mock_get_tab_data)
    monkeypatch.setattr("backend.main.get_exogenous_data", mock_get_exo)
    monkeypatch.setattr("backend.main.run_eda", mock_run_eda)
    monkeypatch.setattr("backend.main.build_features", mock_build_features)
    monkeypatch.setattr("backend.main.run_automl_tournament", mock_run_automl)

    # 1. Horizonte largo (180 >= 90): debe usar toda la historia desde 2010 sin truncar a 1000
    execute_pipeline(180)
    assert captured[0]["start_year"] == 2010
    assert captured[1]["eda_len"] == len(df_full)
    assert captured[2]["feats_len"] == len(df_full)
    assert captured[2]["feats_min_year"] == 2010
    assert captured[3]["tournament_len"] == len(df_full)

    # 2. Horizonte corto (30 < 90): debe usar tail(1000) y start_year acorde al mínimo de tail(1000)
    captured.clear()
    execute_pipeline(30)
    expected_tail_min_year = int(df_full.tail(1000).index.min().year) - 1
    assert captured[0]["start_year"] == max(2010, expected_tail_min_year)
    assert captured[1]["eda_len"] == 1000
    assert captured[2]["feats_len"] == 1000

    state_manager.reset_idle()


def test_ml04_execute_pipeline_range_index_fallback(monkeypatch, tmp_path):
    """Si un mock retorna RangeIndex sin atributo .year, start_year debe hacer fallback seguro a 2023."""
    from backend.main import execute_pipeline

    state_manager.reset_idle()
    monkeypatch.setattr("backend.main.CACHE_FILE_PATH", str(tmp_path / "cache.json"))
    recorded_years = []

    monkeypatch.setattr("backend.main.get_tab_data", lambda: pd.DataFrame({"Tasa_TAB": [1.0] * 120}))
    monkeypatch.setattr(
        "backend.main.get_exogenous_data",
        lambda start_year=2023: recorded_years.append(start_year) or pd.DataFrame({"TPM": [1.0] * 120}),
    )
    monkeypatch.setattr("backend.main.run_eda", lambda df, exo: {"ok": True})
    monkeypatch.setattr("backend.main.build_features", lambda df, exo: df)
    monkeypatch.setattr("backend.main.run_automl_tournament", lambda df, **kw: {"winner": "ARIMA", "winner_metrics": {"mae": 0.1}})

    execute_pipeline(180)
    assert recorded_years == [2023]
    state_manager.reset_idle()


def test_fe03_ingest_endpoints_propagate_horizon_180(monkeypatch, tmp_path):
    """Los 4 endpoints de ingesta deben aceptar ?horizon=180 y propagarlo a trigger_retrain."""
    client = TestClient(app)
    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    retrain_horizons = []

    def spy_trigger_retrain(horizon=None, background_tasks=None):
        retrain_horizons.append(horizon)
        return True

    monkeypatch.setattr("backend.main.trigger_retrain", spy_trigger_retrain)
    monkeypatch.setattr("backend.main.append_and_deduplicate", lambda df: 1)
    monkeypatch.setattr("backend.main.check_and_import_local_downloads", lambda: ("CBF_test.xlsx", 2))
    monkeypatch.setattr("backend.main.sync_cbf_historical_data_from_web", lambda: 3)

    # 1. append-manual
    r1 = client.post(
        "/api/data/append-manual?horizon=180",
        json={"fecha": "19-05-2026", "tasa_tab": 5.40},
    )
    assert r1.status_code == 200
    assert r1.json()["horizon"] == 180

    # 2. upload-file
    r2 = client.post(
        "/api/data/upload-file?horizon=180",
        files={"file": ("valid.csv", b"Fecha;Tasa_TAB\n19-05-2026;5,45\n", "text/csv")},
    )
    assert r2.status_code == 200
    assert r2.json()["horizon"] == 180

    # 3. import-cbf-excel
    r3 = client.post("/api/data/import-cbf-excel?horizon=180")
    assert r3.status_code == 200
    assert r3.json()["horizon"] == 180

    # 4. sync-cbf-web
    r4 = client.post("/api/data/sync-cbf-web?horizon=180")
    assert r4.status_code == 200
    assert r4.json()["horizon"] == 180

    assert retrain_horizons == [180, 180, 180, 180]

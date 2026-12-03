import inspect
import json
import time
import warnings
from pathlib import Path

import holidays
import numpy as np
import optuna
import pandas as pd
import pytest

from backend.automl.orchestrator import get_tournament_history, run_automl_tournament
from backend.eda.exploratory import run_eda
from backend.models import advanced_dl, boost_models, lstm_keras, lstm_torch, prophet_model, statistical_models
from backend.utils.reproducibility import set_global_seed


def _make_business_df(
    periods: int = 260,
    start: str = "2023-01-02",
    seed: int = 42,
    include_exo: bool = True,
) -> pd.DataFrame:
    """Genera una serie sintética en días hábiles bancarios chilenos con Tasa_TAB y exógenas."""
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp(start)
    while len(dates) < periods:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.04, size=periods)
    y = np.empty(periods, dtype=float)
    y[0] = 3.5
    for i in range(1, periods):
        y[i] = max(0.2, 0.96 * y[i - 1] + 0.04 * 3.8 + noise[i])

    data = {
        "Tasa_TAB": y,
        "Tasa_TAB_lag_1": pd.Series(y).shift(1).bfill().to_numpy(),
        "Rolling_Mean_7": pd.Series(y).shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
    }
    if include_exo:
        data["TPM"] = 4.5 + 0.3 * np.sin(np.linspace(0, 4, periods))
        data["IPC"] = 0.3 + 0.1 * np.cos(np.linspace(0, 3, periods))

    return pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="Fecha"))


# ============================================================================
# ML-08: Determinismo real en concurrencia multihilo y desempate determinista
# ============================================================================


def test_ml08_reproducibility_and_model_determinism_contracts(monkeypatch):
    """Verifica TPESampler/MedianPruner, DataLoader generator, clear_session y NBEATS random_seed."""
    set_global_seed(42)
    import torch

    assert torch.are_deterministic_algorithms_enabled() is True

    boost_src = inspect.getsource(boost_models)
    assert "TPESampler" in boost_src
    assert "n_startup_trials=8" in boost_src
    assert "MedianPruner" in boost_src

    torch_src = inspect.getsource(lstm_torch)
    assert "torch.Generator" in torch_src
    assert "generator=" in torch_src

    keras_src = inspect.getsource(lstm_keras)
    assert "clear_session()" in keras_src

    captured = {}

    class SpyNBEATS:
        def __init__(self, **kwargs):
            captured["nbeats_kwargs"] = kwargs
            self.h = kwargs["h"]

    class SpyNF:
        def __init__(self, models, freq):
            self.h = models[0].h

        def fit(self, df, **kwargs):
            pass

        def predict(self):
            return pd.DataFrame({"NBEATS": np.full(self.h, 3.5)})

    monkeypatch.setattr("backend.models.advanced_dl.NBEATS", SpyNBEATS)
    monkeypatch.setattr("backend.models.advanced_dl.NeuralForecast", SpyNF)

    df = _make_business_df(periods=120, include_exo=False)
    res = advanced_dl.train_nbeats(df.iloc[:-10], df.iloc[-10:], seed=77)
    assert "error" not in res
    assert captured["nbeats_kwargs"].get("random_seed") == 77


def test_ml08_deterministic_tiebreak_independent_of_thread_order(monkeypatch, tmp_path):
    """El desempate debe ordenarse por (round(mae, 8), round(rmse, 8), model_name) sin depender de as_completed."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=120)

    def make_mock(attr, mae, rmse, delay):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            time.sleep(delay)
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            return {
                "model_name": attr,
                "mae": None if test_arg is None else mae,
                "rmse": None if test_arg is None else rmse,
                "forecast": [3.5] * h,
                "params": {"mock": True},
                "feature_importances": {},
            }

        _fn.__name__ = attr
        return _fn

    # Empate en mae (al octavo decimal) y rmse: ARIMA < Prophet alfabéticamente aunque ARIMA tarde más
    monkeypatch.setattr("backend.automl.orchestrator.train_arima", make_mock("train_arima", 0.100000001, 0.20, 0.08))
    monkeypatch.setattr("backend.automl.orchestrator.train_prophet", make_mock("train_prophet", 0.100000002, 0.20, 0.01))
    for attr in (
        "train_holt_winters",
        "train_theta",
        "train_xgboost",
        "train_lightgbm",
        "train_catboost",
        "train_elasticnet",
        "train_nbeats",
        "train_lstm_keras",
        "train_lstm_torch",
        "train_naive_persistence",
    ):
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", make_mock(attr, 0.5, 0.6, 0.01))

    res = run_automl_tournament(df, horizon=7, timeout=30, seed=42)
    assert res["winner"] == "ARIMA"


def test_ml08_two_consecutive_tournaments_identical_without_cache(monkeypatch, tmp_path):
    """Dos corridas consecutivas sin caché deben producir winner, scoreboard y forecast_values idénticos."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=85)

    # Mockear únicamente Prophet (CmdStan) y modelos DL pesados para rapidez determinista;
    # los 4 modelos tabulares (Optuna) + 3 estadísticos corren reales en paralelo.
    def _fast_stub(attr, base_val):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            return {
                "model_name": attr,
                "mae": None if test_arg is None else 0.99,
                "rmse": None if test_arg is None else 1.10,
                "forecast": [base_val] * h,
                "params": {"stub": True},
                "feature_importances": {},
            }

        _fn.__name__ = attr
        return _fn

    for attr in ("train_prophet", "train_nbeats", "train_lstm_keras", "train_lstm_torch"):
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _fast_stub(attr, 3.5))

    res1 = run_automl_tournament(df, horizon=7, timeout=60, seed=42)
    res2 = run_automl_tournament(df, horizon=7, timeout=60, seed=42)

    assert res1["winner"] == res2["winner"]
    assert res1["scoreboard"] == res2["scoreboard"]
    f1 = [v for v in res1["forecast_values"] if v is not None]
    f2 = [v for v in res2["forecast_values"] if v is not None]
    assert np.allclose(f1, f2, atol=1e-6)


# ============================================================================
# ML-06: No estacionariedad (KPSS + recommended_d), cambio de régimen y NBEATS
# ============================================================================


def test_ml06_run_eda_includes_kpss_and_recommended_d():
    """run_eda debe reportar kpss_statistic, kpss_p_value y recommended_d."""
    dates = pd.date_range("2023-01-02", periods=120, freq="B")
    # Serie no estacionaria (tendencia marcada)
    df_trend = pd.DataFrame({"Tasa_TAB": np.linspace(1.0, 5.0, 120)}, index=dates)
    rep_trend = run_eda(df_trend)
    assert "kpss_statistic" in rep_trend
    assert "kpss_p_value" in rep_trend
    assert "recommended_d" in rep_trend
    assert rep_trend["kpss_statistic"] is not None
    assert rep_trend["kpss_p_value"] is not None
    assert rep_trend["recommended_d"] == 1
    json.dumps(rep_trend, allow_nan=False)

    # Serie estacionaria (ruido alrededor de media fija)
    rng = np.random.default_rng(7)
    df_stat = pd.DataFrame({"Tasa_TAB": 3.5 + rng.normal(0, 0.1, 120)}, index=dates)
    rep_stat = run_eda(df_stat)
    assert rep_stat["recommended_d"] == 0
    json.dumps(rep_stat, allow_nan=False)


def test_ml06_regime_shift_no_saturation_and_zero_convergence_warning():
    """Ante cambio de régimen (train [1%, 3%], test [4%, 6%]), GBDTs, ElasticNet y LSTMs proyectan > 3% sin ConvergenceWarning."""
    total = 90
    dates = pd.bdate_range("2024-01-02", periods=total)
    # Train (75 filas) en [1.0, 3.0]; Test (15 filas) en [4.0, 6.0]
    y_train = np.linspace(1.0, 3.0, 75)
    y_test = np.linspace(4.0, 6.0, 15)
    y_all = np.concatenate([y_train, y_test])

    df = pd.DataFrame(
        {
            "Tasa_TAB": y_all,
            "Tasa_TAB_lag_1": pd.Series(y_all).shift(1).bfill().to_numpy(),
            "Rolling_Mean_7": pd.Series(y_all).shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
            "TPM": np.linspace(2.0, 5.5, total),
            "IPC": np.full(total, 0.4),
        },
        index=dates,
    )
    df_train = df.iloc[:75].copy()
    df_test = df.iloc[75:].copy()

    # ElasticNet: 0 ConvergenceWarning y proyección > 3.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_en = boost_models.train_elasticnet(df_train, df_test, timeout=15, seed=42)
    assert "error" not in res_en
    assert not any("ConvergenceWarning" in w.category.__name__ for w in caught)
    assert max(res_en["forecast"]) > 3.0

    # GBDTs: proyección > 3.0 (sin saturar en 3.0)
    for fn in (boost_models.train_xgboost, boost_models.train_lightgbm, boost_models.train_catboost):
        res = fn(df_train, df_test, timeout=20, seed=42)
        assert "error" not in res, f"{fn.__name__} falló: {res}"
        assert max(res["forecast"]) > 3.0, f"{fn.__name__} saturó <= 3.0: {res['forecast']}"

    # LSTMs diferenciadas + RobustScaler: proyección > 3.0
    assert "RobustScaler" in inspect.getsource(lstm_keras)
    assert "RobustScaler" in inspect.getsource(lstm_torch)

    for fn in (lstm_keras.train_lstm_keras, lstm_torch.train_lstm_torch):
        res = fn(df_train, df_test, seq_length=10, timeout=20, seed=42)
        assert "error" not in res, f"{fn.__name__} falló: {res}"
        assert max(res["forecast"]) > 3.0, f"{fn.__name__} saturó <= 3.0: {res['forecast']}"


def test_ml06_nbeats_robust_scaler_max_steps_200_and_early_stopping(monkeypatch):
    """NBEATS debe usar scaler_type='robust', max_steps=200 y early_stop_patience_steps=5 cuando haya validación."""
    captured = {}

    class SpyNBEATS:
        def __init__(self, **kwargs):
            captured["nbeats_kwargs"] = kwargs
            self.h = kwargs["h"]

    class SpyNF:
        def __init__(self, models, freq):
            self.h = models[0].h

        def fit(self, df, val_size=0):
            captured["fit_val_size"] = val_size

        def predict(self):
            return pd.DataFrame({"NBEATS": np.full(self.h, 3.5)})

    monkeypatch.setattr("backend.models.advanced_dl.NBEATS", SpyNBEATS)
    monkeypatch.setattr("backend.models.advanced_dl.NeuralForecast", SpyNF)

    df = _make_business_df(periods=120, include_exo=False)
    res = advanced_dl.train_nbeats(df.iloc[:-10], df.iloc[-10:], seed=42)
    assert "error" not in res
    assert captured["nbeats_kwargs"]["scaler_type"] == "robust"
    assert captured["nbeats_kwargs"]["max_steps"] == 200
    assert captured["nbeats_kwargs"]["early_stop_patience_steps"] == 5
    assert captured["fit_val_size"] > 0


# ============================================================================
# ML-09: Presupuestos Optuna, cotas anti-sobreajuste, CV interno y fallback
# ============================================================================


def test_ml09_optuna_budget_bounds_cv_and_best_iteration(monkeypatch):
    """XGBoost, LightGBM y CatBoost deben completar >= 20 trials (n_trials=30, n_startup=8, MedianPruner),
    respetar max_depth<=6 / num_leaves<=31 y usar best_iteration_ en ajuste final."""
    df = _make_business_df(periods=140)
    df_train, df_test = df.iloc[:-10], df.iloc[-10:]

    real_create_study = optuna.create_study
    recorded_studies = []

    def spy_create_study(*args, **kwargs):
        study = real_create_study(*args, **kwargs)
        recorded_studies.append((study, kwargs))
        return study

    monkeypatch.setattr("backend.models.boost_models.optuna.create_study", spy_create_study)

    for fn, depth_key in (
        (boost_models.train_xgboost, "max_depth"),
        (boost_models.train_lightgbm, "max_depth"),
        (boost_models.train_catboost, "depth"),
    ):
        recorded_studies.clear()
        res = fn(df_train, df_test, timeout=45, seed=42)
        assert "error" not in res, f"{fn.__name__} falló: {res}"
        assert len(recorded_studies) == 1
        study, study_kwargs = recorded_studies[0]

        assert isinstance(study_kwargs.get("sampler"), optuna.samplers.TPESampler)
        assert isinstance(study_kwargs.get("pruner"), optuna.pruners.MedianPruner)
        assert len(study.trials) >= 20, f"{fn.__name__} solo ejecutó {len(study.trials)} trials"

        for t in study.trials:
            if depth_key in t.params:
                assert t.params[depth_key] <= 6
            if "num_leaves" in t.params:
                assert t.params["num_leaves"] <= 31

        assert "params" in res and isinstance(res["params"], dict)
        assert "best_iteration_" in res["params"]
        assert int(res["params"]["best_iteration_"]) >= 1


def test_ml09_optuna_zero_trials_safe_fallback():
    """Con timeout=0 (0 trials completados), los 4 modelos Optuna deben caer limpiamente al fallback sin error."""
    df = _make_business_df(periods=80)
    df_train, df_test = df.iloc[:-10], df.iloc[-10:]

    for fn in (
        boost_models.train_xgboost,
        boost_models.train_lightgbm,
        boost_models.train_catboost,
        boost_models.train_elasticnet,
    ):
        res = fn(df_train, df_test, timeout=0, seed=42)
        assert "error" not in res, f"{fn.__name__} falló con 0 trials: {res}"
        assert len(res["forecast"]) == 10
        assert np.all(np.isfinite(res["forecast"]))
        assert isinstance(res.get("params"), dict) and len(res["params"]) > 0


# ============================================================================
# ML-07: Exógenas TPM/IPC en SARIMAX y Prophet + XAI en modelos e historial
# ============================================================================


def test_ml07_sarimax_integrates_exogenous_causally_and_degrades_cleanly():
    """train_arima debe usar SARIMAX causal con TPM/IPC si están presentes y degradar a univariado si faltan."""
    df = _make_business_df(periods=120, include_exo=True)
    df_train, df_test = df.iloc[:-10].copy(), df.iloc[-10:].copy()

    df_test_corrupt = df_test.copy()
    df_test_corrupt["TPM"] = 999.0
    df_test_corrupt["IPC"] = -50.0

    res_clean = statistical_models.train_arima(df_train, df_test)
    res_corrupt = statistical_models.train_arima(df_train, df_test_corrupt)

    assert "error" not in res_clean
    assert np.allclose(res_clean["forecast"], res_corrupt["forecast"], atol=1e-12)
    assert res_clean.get("params")
    assert "TPM" in res_clean.get("feature_importances", {})
    assert "IPC" in res_clean.get("feature_importances", {})
    assert sum(res_clean["feature_importances"].values()) == pytest.approx(1.0, abs=1e-6)

    # Degradación limpia a univariado sin TPM/IPC
    res_uni = statistical_models.train_arima(df_train["Tasa_TAB"], df_test["Tasa_TAB"])
    assert "error" not in res_uni
    assert res_uni.get("params")


def test_ml07_additive_model_integrates_exogenous_and_degrades_cleanly(monkeypatch):
    """train_prophet debe registrar TPM/IPC causales cuando existan y degradar limpiamente si faltan."""
    captured = {}

    class SpyProphet:
        def __init__(self, **kwargs):
            self.regressors = []
            self.extra_regressors = {}

        def add_regressor(self, name):
            self.regressors.append(name)
            self.extra_regressors[name] = {}

        def fit(self, df):
            captured["fit_cols"] = list(df.columns)
            captured["regressors"] = list(self.regressors)

        def predict(self, future):
            captured["future"] = future.copy()
            return pd.DataFrame({"ds": future["ds"], "yhat": np.full(len(future), 3.6)})

    monkeypatch.setattr("backend.models.prophet_model.Prophet", SpyProphet)

    df = _make_business_df(periods=100, include_exo=True)
    df_train, df_test = df.iloc[:-10].copy(), df.iloc[-10:].copy()
    df_test["TPM"] = 99.0
    df_test["IPC"] = 88.0

    res_exo = prophet_model.train_prophet(df_train, df_test)
    assert "error" not in res_exo
    assert set(captured["regressors"]) == {"TPM", "IPC"}
    # Debe congelar último valor de df_train, nunca leer 99.0 / 88.0 de df_test
    assert np.allclose(captured["future"]["TPM"], df_train["TPM"].iloc[-1])
    assert np.allclose(captured["future"]["IPC"], df_train["IPC"].iloc[-1])
    assert res_exo.get("params")
    assert "TPM" in res_exo.get("feature_importances", {})
    assert "IPC" in res_exo.get("feature_importances", {})

    # Degradación limpia sin TPM/IPC
    captured.clear()
    df_uni = df[["Tasa_TAB"]].copy()
    res_uni = prophet_model.train_prophet(df_uni.iloc[:-10], df_uni.iloc[-10:])
    assert "error" not in res_uni
    assert captured["regressors"] == []
    assert res_uni.get("params")


def test_ml07_all_models_params_and_gbdt_normalized_feature_importances():
    """Cada modelo debe retornar 'params' no vacío y GBDTs/ElasticNet 'feature_importances' normalizadas con TPM/IPC."""
    df = _make_business_df(periods=90, include_exo=True)
    df_train, df_test = df.iloc[:-8], df.iloc[-8:]

    for fn in (
        boost_models.train_xgboost,
        boost_models.train_lightgbm,
        boost_models.train_catboost,
        boost_models.train_elasticnet,
    ):
        res = fn(df_train, df_test, timeout=15, seed=42)
        assert "error" not in res
        assert isinstance(res.get("params"), dict) and len(res["params"]) > 0
        fi = res.get("feature_importances", {})
        assert "TPM" in fi and "IPC" in fi
        assert sum(fi.values()) == pytest.approx(1.0, abs=1e-6)

    for fn in (statistical_models.train_holt_winters, statistical_models.train_theta):
        res = fn(df_train["Tasa_TAB"], df_test["Tasa_TAB"])
        assert "error" not in res
        assert isinstance(res.get("params"), dict) and len(res["params"]) > 0


def test_ml07_orchestrator_and_history_expose_winner_xai(monkeypatch, tmp_path):
    """run_automl_tournament y automl_history.json deben incluir winner_xai."""
    hist_path = tmp_path / "automl_history.json"
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(hist_path))
    df = _make_business_df(periods=120, include_exo=True)

    def _stub(attr):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            return {
                "model_name": attr,
                "mae": None if test_arg is None else 0.9,
                "rmse": None if test_arg is None else 1.0,
                "forecast": [3.5] * h,
                "params": {"stub": True},
                "feature_importances": {},
            }

        _fn.__name__ = attr
        return _fn

    for attr in ("train_prophet", "train_nbeats", "train_lstm_keras", "train_lstm_torch"):
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _stub(attr))

    res = run_automl_tournament(df, horizon=7, timeout=30, seed=42)
    assert "winner_xai" in res
    assert isinstance(res["winner_xai"].get("params"), dict) and len(res["winner_xai"]["params"]) > 0
    assert isinstance(res["winner_xai"].get("feature_importances"), dict)

    history = get_tournament_history()
    assert len(history) == 1
    assert "winner_xai" in history[0]
    assert "feature_importances" in history[0]
    assert len(history[0]["params"]) > 0


# ============================================================================
# ML-05: Intervalos Split Conformal (PICP_95, Winkler Score) y GEMINI.md
# ============================================================================


def test_ml05_no_parametric_sqrt_formula_in_orchestrator():
    """orchestrator.py no debe conservar la fórmula paramétrica 1.96 * winner_mae * sqrt(t + 1)."""
    import backend.automl.orchestrator as orch

    src = inspect.getsource(orch)
    assert "1.96 * winner_mae" not in src
    assert "np.sqrt(t + 1)" not in src


@pytest.mark.parametrize("horizon", [7, 30])
def test_ml05_split_conformal_picp_and_winkler_calibrated(monkeypatch, tmp_path, horizon):
    """Sobre serie sintética AR(1), los intervalos Split Conformal deben lograr 0.90 <= picp_95 <= 0.98."""
    monkeypatch.setattr("backend.automl.orchestrator.LOG_FILE_PATH", str(tmp_path / "hist.json"))
    df = _make_business_df(periods=320, seed=101, include_exo=True)

    # Usamos un modelo ganador rápido con ruido realista en CV y desactivamos DL/Prophet lentos
    def _mock_model(attr, mae_bias):
        def _fn(train_arg, test_arg=None, *args, **kwargs):
            h = int(kwargs.get("horizon")) if test_arg is None else len(test_arg)
            last_y = float(train_arg["Tasa_TAB"].iloc[-1]) if isinstance(train_arg, pd.DataFrame) else float(train_arg.iloc[-1])
            preds = [last_y + mae_bias * ((-1) ** i) * 0.1 for i in range(h)]
            mae_val = None
            rmse_val = None
            if test_arg is not None:
                actuals = test_arg["Tasa_TAB"].to_numpy(dtype=float) if isinstance(test_arg, pd.DataFrame) else np.asarray(test_arg, dtype=float)
                mae_val = float(np.mean(np.abs(actuals - np.asarray(preds))))
                rmse_val = float(np.sqrt(np.mean((actuals - np.asarray(preds)) ** 2)))
            return {
                "model_name": attr,
                "mae": mae_val,
                "rmse": rmse_val,
                "forecast": preds,
                "params": {"persistence_offset": mae_bias},
                "feature_importances": {"TPM": 0.5, "IPC": 0.5},
            }

        _fn.__name__ = attr
        return _fn

    for attr in ("train_prophet", "train_nbeats", "train_lstm_keras", "train_lstm_torch", "train_xgboost", "train_lightgbm", "train_catboost"):
        monkeypatch.setattr(f"backend.automl.orchestrator.{attr}", _mock_model(attr, 5.0))
    # ElasticNet / estadísticos con persistencia simple sobre la serie AR(1)
    monkeypatch.setattr("backend.automl.orchestrator.train_elasticnet", _mock_model("train_elasticnet", 0.0))

    res = run_automl_tournament(df, horizon=horizon, timeout=30, seed=42)
    wm = res["winner_metrics"]
    assert "picp_95" in wm
    assert "winkler_score" in wm
    assert np.isfinite(wm["picp_95"])
    assert np.isfinite(wm["winkler_score"]) and wm["winkler_score"] > 0.0
    assert 0.90 <= wm["picp_95"] <= 0.98, f"PICP_95 fuera de [0.90, 0.98] para h={horizon}: {wm['picp_95']}"

    # Coherencia de bandas históricas y futuras
    for lo, pred, hi in zip(res["confidence_lower"], res["forecast_values"], res["confidence_upper"]):
        if pred is not None:
            assert 0.0 <= lo <= pred <= hi
    for lo, pred, hi in zip(res["future_lower"], res["future_forecast"], res["future_upper"]):
        assert 0.0 <= lo <= pred <= hi


def test_ml05_gemini_md_updated_with_split_conformal():
    """GEMINI.md debe reflejar la especificación Split Conformal / cuantiles empíricos en español."""
    repo_root = Path(__file__).resolve().parents[2]
    text = (repo_root / "GEMINI.md").read_text(encoding="utf-8")
    assert "1.96" not in text
    assert "sqrt{t + 1}" not in text
    assert "Split Conformal" in text
    assert "cuantiles empíricos" in text.lower()

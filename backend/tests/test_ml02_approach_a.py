import asyncio
import inspect
import numpy as np
import pandas as pd
import pytest
import requests

from backend.data.external_api import build_exogenous_features, get_exogenous_data
from backend.models.boost_models import (
    train_catboost,
    train_elasticnet,
    train_lightgbm,
    train_xgboost,
)
from backend.models.lstm_keras import train_lstm_keras
from backend.models.lstm_torch import train_lstm_torch


def _make_synthetic_tab_df(n_train: int = 120, horizon: int = 10, seed: int = 123):
    rng = np.random.default_rng(seed)
    total = n_train + horizon
    dates = pd.bdate_range("2024-01-02", periods=total)
    steps = rng.normal(0.0, 0.02, size=total)
    y = 3.5 + np.cumsum(steps)
    df = pd.DataFrame(
        {
            "Tasa_TAB": y,
            "Tasa_TAB_lag_1": pd.Series(y).shift(1).bfill().values,
            "Rolling_Mean_7": pd.Series(y).shift(1).rolling(7, min_periods=1).mean().bfill().values,
            "TPM": np.linspace(5.0, 4.5, total),
            "IPC": np.linspace(0.3, 0.5, total),
        },
        index=dates,
    )
    return df.iloc[:n_train].copy(), df.iloc[n_train:].copy()


def test_external_api_ipc_publication_lag_signature_and_shift(monkeypatch):
    sig = inspect.signature(build_exogenous_features)
    assert "ipc_publication_lag_days" in sig.parameters
    assert sig.parameters["ipc_publication_lag_days"].default == 14

    sig_sync = inspect.signature(get_exogenous_data)
    assert "ipc_publication_lag_days" in sig_sync.parameters
    assert sig_sync.parameters["ipc_publication_lag_days"].default == 14

    class MockResponse:
        def __init__(self, url: str):
            self.status_code = 200
            self.url = url

        def json(self):
            if "/tpm/" in self.url:
                return {"serie": [{"fecha": "2024-01-01T03:00:00.000Z", "valor": 8.25}]}
            return {"serie": [{"fecha": "2024-01-01T03:00:00.000Z", "valor": 0.7}]}

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: MockResponse(url))

    loop = asyncio.new_event_loop()
    try:
        df_lagged = loop.run_until_complete(build_exogenous_features(2024, 2024))
        df_nolag = loop.run_until_complete(
            build_exogenous_features(2024, 2024, ipc_publication_lag_days=0)
        )
    finally:
        loop.close()

    # Con rezago por defecto (14 días), el IPC de 2024-01-01 no debe estar disponible antes del 2024-01-15
    assert pd.isna(df_lagged.loc[pd.Timestamp("2024-01-01"), "IPC"])
    assert df_lagged.loc[pd.Timestamp("2024-01-15"), "IPC"] == pytest.approx(0.7)
    assert df_lagged.loc[pd.Timestamp("2024-01-01"), "TPM"] == pytest.approx(8.25)

    # Con rezago 0, ambos coinciden en 2024-01-01
    assert len(df_nolag) == 1
    assert df_nolag.loc[pd.Timestamp("2024-01-01"), "IPC"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "train_fn,extra_kwargs,atol",
    [
        (train_xgboost, {"timeout": 10}, 0.0),
        (train_lightgbm, {"timeout": 10}, 0.0),
        (train_catboost, {"timeout": 10}, 0.0),
        (train_elasticnet, {"timeout": 10}, 0.0),
        (train_lstm_keras, {"seq_length": 10, "timeout": 15}, 1e-6),
        (train_lstm_torch, {"seq_length": 10, "timeout": 15}, 1e-6),
    ],
)
def test_zero_leakage_invariance_against_corrupted_df_test(train_fn, extra_kwargs, atol):
    df_train, df_test = _make_synthetic_tab_df(n_train=90, horizon=8)

    df_test_nan = df_test.copy()
    df_test_nan.loc[:, :] = np.nan

    df_test_999 = df_test.copy()
    df_test_999.loc[:, :] = 999.0

    res_clean = train_fn(df_train, df_test, seed=42, **extra_kwargs)
    res_nan = train_fn(df_train, df_test_nan, seed=42, **extra_kwargs)
    res_999 = train_fn(df_train, df_test_999, seed=42, **extra_kwargs)

    assert "error" not in res_clean, f"Fallo en clean: {res_clean}"
    assert "error" not in res_nan, f"Fallo con df_test=NaN: {res_nan}"
    assert "error" not in res_999, f"Fallo con df_test=999: {res_999}"

    assert len(res_clean["forecast"]) == len(df_test)
    assert np.all(np.isfinite(res_clean["forecast"]))
    assert np.allclose(res_clean["forecast"], res_nan["forecast"], atol=atol, rtol=0.0)
    assert np.allclose(res_clean["forecast"], res_999["forecast"], atol=atol, rtol=0.0)


def test_boost_subsampling_deterministic_for_long_horizon():
    from backend.models import boost_models

    assert hasattr(boost_models, "_get_horizon_steps")
    steps_90 = boost_models._get_horizon_steps(90, 90)
    steps_365 = boost_models._get_horizon_steps(365, 365)

    for s_req, steps in [(90, steps_90), (365, steps_365)]:
        assert len(steps) <= 20
        for anchor in [1, 2, 3, 5, 7, 10, 14, 21, 30, s_req]:
            assert anchor in steps
        assert list(steps) == sorted(set(steps))

    steps_short = boost_models._get_horizon_steps(15, 15)
    assert list(steps_short) == list(range(1, 16))


def test_boost_direct_horizon_causal_dataset_and_short_series():
    from backend.models import boost_models

    df_train, df_test = _make_synthetic_tab_df(n_train=25, horizon=30)
    for fn in (train_xgboost, train_lightgbm, train_catboost, train_elasticnet):
        res = fn(df_train, df_test, timeout=5, seed=42)
        assert "error" not in res, f"Error en serie corta para {fn.__name__}: {res}"
        assert len(res["forecast"]) == 30
        assert np.all(np.isfinite(res["forecast"]))

    # Verificar construcción causal estricta sobre segmento pequeño
    df_seg, _ = _make_synthetic_tab_df(n_train=30, horizon=5)
    feature_cols = list(df_seg.columns)
    X_mat, y_delta = boost_models._build_direct_horizon_dataset(
        df_seg, feature_cols=feature_cols, target_col="Tasa_TAB", steps=[1, 3]
    )
    # t+1 < 30 -> 29 orígenes; t+3 < 30 -> 27 orígenes => 56 filas
    assert X_mat.shape == (56, len(feature_cols) + 1)
    # La primera fila corresponde a t=0, s=1: nivel y_0 incluido y target = y_1 - y_0
    tab_idx = feature_cols.index("Tasa_TAB")
    assert X_mat[0, tab_idx] == pytest.approx(df_seg["Tasa_TAB"].iloc[0])
    assert X_mat[0, -1] == 1.0
    assert y_delta[0] == pytest.approx(
        df_seg["Tasa_TAB"].iloc[1] - df_seg["Tasa_TAB"].iloc[0]
    )


@pytest.mark.parametrize(
    "train_fn,extra_kwargs",
    [
        (train_xgboost, {"timeout": 8}),
        (train_lightgbm, {"timeout": 8}),
        (train_catboost, {"timeout": 8}),
        (train_elasticnet, {"timeout": 8}),
        (train_lstm_keras, {"seq_length": 10, "timeout": 12}),
        (train_lstm_torch, {"seq_length": 10, "timeout": 12}),
    ],
)
def test_retrain_full_without_df_test_returns_horizon_forecast(train_fn, extra_kwargs):
    df_train, _ = _make_synthetic_tab_df(n_train=90, horizon=10)
    res = train_fn(df_train, df_test=None, horizon=12, seed=42, **extra_kwargs)

    assert "error" not in res, f"Error en reentrenamiento al 100%: {res}"
    assert res.get("mae") is None
    assert res.get("rmse") is None
    assert len(res["forecast"]) == 12
    assert np.all(np.isfinite(res["forecast"]))


def test_boost_long_horizon_90_fast_subsampling():
    import warnings

    df_train, df_test = _make_synthetic_tab_df(n_train=180, horizon=90)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_en = train_elasticnet(df_train, df_test, timeout=10, seed=42)
    assert "error" not in res_en
    assert len(res_en["forecast"]) == 90
    assert np.all(np.isfinite(res_en["forecast"]))
    assert not any("ConvergenceWarning" in w.category.__name__ for w in caught)

    res_xgb = train_xgboost(df_train, df_test, timeout=10, seed=42)
    assert "error" not in res_xgb
    assert len(res_xgb["forecast"]) == 90
    assert np.all(np.isfinite(res_xgb["forecast"]))


def test_lstm_mimo_scalers_exclude_internal_validation():
    from backend.models import lstm_keras, lstm_torch

    y_base = np.linspace(2.0, 4.0, 80)
    y_perturbed_val = y_base.copy()
    # Perturbar únicamente el último punto (que cae en validación interna, fuera de train_sub)
    y_perturbed_val[-1] += 50.0

    for mod in (lstm_keras, lstm_torch):
        res_a = mod._build_mimo_sequences(y_base, seq_length=10, horizon=5)
        res_b = mod._build_mimo_sequences(y_perturbed_val, seq_length=10, horizon=5)
        y_scaler_a = res_a[-1]
        y_scaler_b = res_b[-1]
        X_train_a, Y_train_a = res_a[0], res_a[1]
        X_train_b, Y_train_b = res_b[0], res_b[1]

        assert np.allclose(y_scaler_a.mean_, y_scaler_b.mean_, atol=0.0)
        assert np.allclose(y_scaler_a.scale_, y_scaler_b.scale_, atol=0.0)
        assert np.allclose(X_train_a, X_train_b, atol=0.0)
        assert np.allclose(Y_train_a, Y_train_b, atol=0.0)


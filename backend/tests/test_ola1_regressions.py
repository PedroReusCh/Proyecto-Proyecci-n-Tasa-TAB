import asyncio
from pathlib import Path

import holidays
import httpx
import numpy as np
import pandas as pd
import pytest
import requests

from backend.automl.orchestrator import run_automl_tournament
from backend.data.external_api import build_exogenous_features
from backend.features.engineering import build_features
from backend.models.boost_models import (
    train_catboost,
    train_elasticnet,
    train_lightgbm,
    train_xgboost,
)
from backend.models.lstm_keras import train_lstm_keras
from backend.models.lstm_torch import train_lstm_torch


def _make_bdate_df(n: int, start: str = "2023-01-02", constant: bool = False, seed: int = 42) -> pd.DataFrame:
    """Genera un DataFrame sintético en días hábiles bancarios chilenos."""
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp(start)
    while len(dates) < n:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)

    rng = np.random.default_rng(seed)
    y = np.full(n, 3.5, dtype=float) if constant else 3.5 + np.cumsum(rng.normal(0.0, 0.02, size=n))
    return pd.DataFrame(
        {
            "Tasa_TAB": y,
            "Tasa_TAB_lag_1": pd.Series(y).shift(1).bfill().to_numpy(),
            "Rolling_Mean_7": pd.Series(y).shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
            "TPM": np.full(n, 5.0),
            "IPC": np.full(n, 0.3),
        },
        index=pd.DatetimeIndex(dates, name="Fecha"),
    )


def test_ml02_catboost_handles_constant_series_without_error():
    """Regresión: en serie constante (delta y == 0), CatBoost debe predecir y_origin igual que XGB/LGBM/ElasticNet."""
    df_const = _make_bdate_df(50, constant=True)
    df_train, df_test = df_const.iloc[:40], df_const.iloc[40:]

    res_cat = train_catboost(df_train, df_test, timeout=15, seed=42)
    assert "error" not in res_cat, f"CatBoost falló en serie constante: {res_cat}"
    assert len(res_cat["forecast"]) == 10
    assert np.allclose(res_cat["forecast"], 3.5, atol=1e-6)
    assert res_cat["mae"] == pytest.approx(0.0, abs=1e-6)


def test_ml02_lstm_boundary_near_seq_length_plus_horizon():
    """Verifica el borde exacto seq_length + h (error controlado) y seq_length + h + 1 (n_windows=1)."""
    df = _make_bdate_df(100)
    df_test_30 = df.iloc[-30:]

    for fn in (train_lstm_keras, train_lstm_torch):
        res_44 = fn(df.iloc[:44], df_test_30, seq_length=14, timeout=15, seed=42)
        assert "error" in res_44

        res_45 = fn(df.iloc[:45], df_test_30, seq_length=14, timeout=15, seed=42)
        assert "error" not in res_45
        assert len(res_45["forecast"]) == 30
        assert np.all(np.isfinite(res_45["forecast"]))


def test_ml02_ipc_lag_14d_with_reverse_ordered_api_and_recent_jump(monkeypatch):
    """Verifica rezago de 14 días en IPC cuando la API entrega fechas en orden cronológico inverso."""
    class MockResp:
        def __init__(self, url: str):
            self.status_code = 200
            self.url = url

        def json(self):
            if "/tpm/" in self.url:
                return {
                    "serie": [
                        {"fecha": "2026-03-05T03:00:00.000Z", "valor": 4.75},
                        {"fecha": "2026-02-01T03:00:00.000Z", "valor": 5.00},
                    ]
                }
            return {
                "serie": [
                    {"fecha": "2026-03-01T03:00:00.000Z", "valor": 1.8},
                    {"fecha": "2026-02-01T03:00:00.000Z", "valor": 0.2},
                    {"fecha": "2026-01-01T03:00:00.000Z", "valor": 0.1},
                ]
            }

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: MockResp(url))
    loop = asyncio.new_event_loop()
    try:
        df_exo = loop.run_until_complete(build_exogenous_features(2026, 2026, ipc_publication_lag_days=14))
    finally:
        loop.close()

    assert df_exo.loc[pd.Timestamp("2026-03-10"), "IPC"] == pytest.approx(0.2)
    assert df_exo.loc[pd.Timestamp("2026-03-14"), "IPC"] == pytest.approx(0.2)
    assert df_exo.loc[pd.Timestamp("2026-03-15"), "IPC"] == pytest.approx(1.8)

    dates_tab = pd.bdate_range("2026-01-15", "2026-03-10")
    df_tab = pd.DataFrame({"Tasa_TAB": np.linspace(4.0, 4.5, len(dates_tab))}, index=dates_tab)
    df_feat = build_features(df_tab, df_exo)
    assert (df_feat["IPC"] < 1.0).all()
    assert df_feat["IPC"].iloc[-1] == pytest.approx(0.2)


def test_be04_ssrf_blocks_http_downgrade_and_redirect_loop(tmp_path, monkeypatch):
    """Verifica bloqueo de downgrade HTTP y bucle infinito de redirecciones en sync_cbf_historical_data_from_web."""
    from backend.data import ingestion_manager as im

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n18-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    real_client_cls = httpx.Client
    transport_downgrade = httpx.MockTransport(
        lambda req: httpx.Response(302, headers={"Location": "http://cbf.cl/datos-historicos/"})
    )
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *a, **kw: real_client_cls(
            transport=transport_downgrade,
            follow_redirects=kw.get("follow_redirects", False),
        ),
    )
    with pytest.raises(ValueError, match="SSRF|https|cbf\\.cl"):
        im.sync_cbf_historical_data_from_web()

    transport_loop = httpx.MockTransport(
        lambda req: httpx.Response(302, headers={"Location": "https://www.cbf.cl/loop"})
    )
    monkeypatch.setattr(
        "backend.data.ingestion_manager.httpx.Client",
        lambda *a, **kw: real_client_cls(
            transport=transport_loop,
            follow_redirects=kw.get("follow_redirects", False),
        ),
    )
    with pytest.raises(RuntimeError, match="redirecciones"):
        im.sync_cbf_historical_data_from_web()

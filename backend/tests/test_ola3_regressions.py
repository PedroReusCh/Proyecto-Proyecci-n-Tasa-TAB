import holidays
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.models import prophet_model


def _make_bdate_df(periods: int = 15, seed: int = 42) -> pd.DataFrame:
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp("2025-01-02")
    while len(dates) < periods:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)
    rng = np.random.default_rng(seed)
    y = 4.2 + np.cumsum(rng.normal(0.0, 0.02, size=periods))
    return pd.DataFrame(
        {
            "Tasa_TAB": y,
            "TPM": np.full(periods, 5.0),
            "IPC": np.full(periods, 0.3),
        },
        index=pd.DatetimeIndex(dates, name="Fecha"),
    )


def test_be11_health_returns_503_on_unreadable_non_utf8_csv(tmp_path, monkeypatch):
    """
    Regresión BE-11: si CSV_PATH existe pero es ilegible por codificación corrupta (bytes no-UTF8),
    GET /health debe retornar HTTP 503 con csv_readable=False en lugar de HTTP 500 (UnicodeDecodeError).
    """
    bad_csv = tmp_path / "tab_corrupt.csv"
    bad_csv.write_bytes(b"\xff\xfe\x80\x81\x00invalid")

    monkeypatch.setenv("TAB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TAB_CSV_PATH", str(bad_csv))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(bad_csv))

    client = TestClient(app, raise_server_exceptions=False)
    res = client.get("/health")

    assert res.status_code == 503, f"Se esperaba 503 ante CSV ilegible, recibido {res.status_code}: {res.text}"
    body = res.json()
    assert body["status"] == "unhealthy"
    assert body["csv_readable"] is False


def test_ml12_prophet_rejects_short_series_len10_with_controlled_error(monkeypatch):
    """
    Regresión ML-12: train_prophet debe validar la longitud mínima unificada (len < 20)
    y retornar {'model_name': 'Prophet', 'error': ...} antes de instanciar/ajustar Prophet en len=10.
    """
    instantiated = []

    class DummyProphet:
        def __init__(self, *args, **kwargs):
            instantiated.append(True)

        def add_regressor(self, *args, **kwargs):
            pass

        def fit(self, df):
            return self

        def predict(self, future):
            return pd.DataFrame({"yhat": np.full(len(future), 4.0)})

    monkeypatch.setattr("backend.models.prophet_model.Prophet", DummyProphet)

    df = _make_bdate_df(periods=15)
    res = prophet_model.train_prophet(df.iloc[:10], df.iloc[10:15])

    assert res["model_name"] == "Prophet"
    assert instantiated == [], "No debe instanciar Prophet si len(df_train) < 20"
    assert "error" in res and res["error"], f"Se esperaba error controlado en len=10, recibido: {res}"

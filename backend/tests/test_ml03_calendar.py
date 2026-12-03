import holidays
import numpy as np
import pandas as pd
import pytest

from backend.models.advanced_dl import train_nbeats
from backend.models.prophet_model import train_prophet
from backend.models.statistical_models import (
    train_arima,
    train_holt_winters,
    train_theta,
)


def _make_chilean_business_series(
    start: str = "2024-01-02",
    periods: int = 240,
    slope: float = 0.01,
    base: float = 2.0,
) -> pd.DataFrame:
    """Genera una serie diaria en días hábiles bancarios chilenos (sin sáb/dom ni feriados CL)."""
    cl_holidays = holidays.country_holidays("CL")
    dates = []
    cur = pd.Timestamp(start)
    while len(dates) < periods:
        if cur.weekday() < 5 and cur.date() not in cl_holidays:
            dates.append(cur)
        cur += pd.Timedelta(days=1)

    idx = pd.DatetimeIndex(dates, name="Fecha")
    values = base + slope * np.arange(periods, dtype=float)
    return pd.DataFrame({"Tasa_TAB": values}, index=idx)


@pytest.mark.parametrize("h", [7, 30, 90])
def test_theta_business_day_alignment_without_weekend_drift(h):
    """ThetaModel debe operar 1-a-1 en días hábiles con RangeIndex sin expandir fines de semana."""
    df = _make_chilean_business_series(periods=220, slope=0.02, base=2.0)
    df_train = df.iloc[:-h]
    df_test = df.iloc[-h:]

    res_dates = train_theta(df_train["Tasa_TAB"], df_test["Tasa_TAB"])
    # Serie equivalente sin DatetimeIndex (solo pasos hábiles ordinales 0..N-1)
    train_ordinal = pd.Series(df_train["Tasa_TAB"].to_numpy(), index=pd.RangeIndex(0, len(df_train)))
    test_ordinal = pd.Series(df_test["Tasa_TAB"].to_numpy(), index=pd.RangeIndex(0, len(df_test)))
    res_ordinal = train_theta(train_ordinal, test_ordinal)

    assert "error" not in res_dates
    assert "error" not in res_ordinal
    assert len(res_dates["forecast"]) == h
    # Si no hay asfreq('D', method='ffill'), ambas predicciones son idénticas paso a paso
    assert np.allclose(res_dates["forecast"], res_ordinal["forecast"], atol=1e-12)


def test_theta_passes_range_index_and_no_deseasonalize(monkeypatch):
    """Verifica que ThetaModel reciba RangeIndex(0, len(train)) sin asfreq('D') y deseasonalize=False."""
    from statsmodels.tsa.forecasting.theta import ThetaModel as RealThetaModel

    captured = {}

    class SpyThetaModel(RealThetaModel):
        def __init__(self, endog, *args, **kwargs):
            captured["index"] = endog.index
            captured["len"] = len(endog)
            captured["deseasonalize"] = kwargs.get("deseasonalize")
            super().__init__(endog, *args, **kwargs)

    monkeypatch.setattr("backend.models.statistical_models.ThetaModel", SpyThetaModel)

    df = _make_chilean_business_series(periods=120)
    res = train_theta(df["Tasa_TAB"].iloc[:-30], df["Tasa_TAB"].iloc[-30:])
    assert "error" not in res
    assert isinstance(captured["index"], pd.RangeIndex)
    assert captured["len"] == 90
    assert captured["deseasonalize"] is False


@pytest.mark.parametrize("h", [7, 30, 90])
def test_statistical_models_support_future_mode_without_test(h):
    """ARIMA, Holt-Winters y Theta deben soportar test_series=None y horizon=h."""
    df = _make_chilean_business_series(periods=180, slope=0.01, base=3.0)
    train_s = df["Tasa_TAB"]

    for fn in (train_arima, train_holt_winters, train_theta):
        res = fn(train_s, test_series=None, horizon=h)
        assert "error" not in res
        assert res["mae"] is None
        assert res["rmse"] is None
        assert len(res["forecast"]) == h
        assert all(np.isfinite(res["forecast"]))


def test_statistical_models_reject_invalid_horizon_when_no_test():
    """Si test_series is None y horizon es inválido, deben retornar error controlado."""
    df = _make_chilean_business_series(periods=60)
    for fn in (train_arima, train_holt_winters, train_theta):
        res = fn(df["Tasa_TAB"], test_series=None, horizon=None)
        assert "error" in res
        res_zero = fn(df["Tasa_TAB"], test_series=None, horizon=0)
        assert "error" in res_zero


@pytest.mark.parametrize("h", [7, 30, 90])
def test_nbeats_uses_ordinal_business_index_and_freq_one(monkeypatch, h):
    """N-BEATS debe entrenar con ds entero secuencial y NeuralForecast(..., freq=1) sin huecos de fin de semana."""
    captured = {}

    class SpyNF:
        def __init__(self, models, freq):
            captured["models"] = models
            captured["freq"] = freq

        def fit(self, df):
            captured["fit_df"] = df.copy()

        def predict(self):
            return pd.DataFrame({"NBEATS": np.linspace(3.5, 3.6, h)})

    monkeypatch.setattr("backend.models.advanced_dl.NeuralForecast", SpyNF)

    df = _make_chilean_business_series(periods=200)
    df_train = df.iloc[:-h]
    df_test = df.iloc[-h:]

    res = train_nbeats(df_train, df_test)
    assert "error" not in res
    assert len(res["forecast"]) == h
    assert captured["freq"] == 1
    ds = captured["fit_df"]["ds"]
    assert np.issubdtype(ds.dtype, np.integer)
    assert ds.tolist() == list(range(len(df_train)))


@pytest.mark.parametrize("h", [7, 30, 90])
def test_nbeats_supports_future_mode_without_test(monkeypatch, h):
    """N-BEATS debe soportar df_test=None y horizon=h retornando mae/rmse None."""

    class SpyNF:
        def __init__(self, models, freq):
            self.h = models[0].h
            self.freq = freq

        def fit(self, df):
            assert self.freq == 1
            assert np.issubdtype(df["ds"].dtype, np.integer)

        def predict(self):
            return pd.DataFrame({"NBEATS": np.full(self.h, 4.2)})

    monkeypatch.setattr("backend.models.advanced_dl.NeuralForecast", SpyNF)

    df = _make_chilean_business_series(periods=150)
    res = train_nbeats(df, df_test=None, horizon=h)
    assert "error" not in res
    assert res["mae"] is None
    assert res["rmse"] is None
    assert len(res["forecast"]) == h


@pytest.mark.parametrize("h", [7, 30, 90])
def test_additive_model_backtest_uses_exact_test_dates(monkeypatch, h):
    """Prophet en backtest debe desactivar weekly_seasonality y predecir exactamente sobre df_test.index."""
    captured = {}

    class SpyProphet:
        def __init__(self, **kwargs):
            captured["init_kwargs"] = kwargs

        def fit(self, df):
            captured["fit_df"] = df.copy()

        def make_future_dataframe(self, *args, **kwargs):
            raise AssertionError("No debe usar make_future_dataframe en calendario hábil")

        def predict(self, future):
            captured["future"] = future.copy()
            return pd.DataFrame(
                {
                    "ds": future["ds"],
                    "yhat": np.linspace(3.0, 3.1, len(future)),
                }
            )

    monkeypatch.setattr("backend.models.prophet_model.Prophet", SpyProphet)

    df = _make_chilean_business_series(periods=200)
    df_train = df.iloc[:-h]
    df_test = df.iloc[-h:]

    res = train_prophet(df_train, df_test)
    assert "error" not in res
    assert captured["init_kwargs"].get("weekly_seasonality") is False
    assert len(res["forecast"]) == h
    assert pd.DatetimeIndex(captured["future"]["ds"]).equals(pd.DatetimeIndex(df_test.index))


@pytest.mark.parametrize("h", [7, 30, 90])
def test_additive_model_future_mode_generates_chilean_business_days(monkeypatch, h):
    """Prophet con df_test=None debe generar h días hábiles chilenos posteriores a df_train.index.max()."""
    captured = {}

    class SpyProphet:
        def __init__(self, **kwargs):
            captured["init_kwargs"] = kwargs

        def fit(self, df):
            captured["fit_df"] = df.copy()

        def make_future_dataframe(self, *args, **kwargs):
            raise AssertionError("No debe usar make_future_dataframe en calendario hábil")

        def predict(self, future):
            captured["future"] = future.copy()
            return pd.DataFrame(
                {
                    "ds": future["ds"],
                    "yhat": np.full(len(future), 3.25),
                }
            )

    monkeypatch.setattr("backend.models.prophet_model.Prophet", SpyProphet)

    # Incluye 18 y 19 de septiembre (Fiestas Patrias en Chile) dentro de la ventana futura
    df = _make_chilean_business_series(start="2025-01-02", periods=175)
    res = train_prophet(df, df_test=None, horizon=h)

    assert "error" not in res
    assert res["mae"] is None
    assert res["rmse"] is None
    assert len(res["forecast"]) == h

    future_dates = pd.DatetimeIndex(captured["future"]["ds"])
    assert len(future_dates) == h
    assert (future_dates > df.index.max()).all()

    cl_holidays = holidays.country_holidays("CL")
    for dt in future_dates:
        assert dt.weekday() < 5, f"{dt} es fin de semana"
        assert dt.date() not in cl_holidays, f"{dt} es feriado chileno"


@pytest.mark.parametrize("h", [7, 30])
def test_prophet_real_business_calendar_integration(h):
    """Prueba de integración real de Prophet (requiere CmdStan fuera del AppContainer)."""
    df = _make_chilean_business_series(periods=140, slope=0.01, base=2.5)
    df_train = df.iloc[:-h]
    df_test = df.iloc[-h:]

    res_bt = train_prophet(df_train, df_test)
    assert "error" not in res_bt
    assert len(res_bt["forecast"]) == h
    assert res_bt["mae"] is not None

    res_fut = train_prophet(df, df_test=None, horizon=h)
    assert "error" not in res_fut
    assert res_fut["mae"] is None
    assert res_fut["rmse"] is None
    assert len(res_fut["forecast"]) == h

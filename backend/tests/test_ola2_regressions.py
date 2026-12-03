import numpy as np
import optuna
import pandas as pd

from backend.data.ingestion_manager import append_and_deduplicate, validate_tab_dataframe
from backend.models import boost_models


def test_be06_validate_tab_dataframe_supports_pandas3_string_comma_decimals(tmp_path, monkeypatch):
    """
    Regresión (pandas 3.1+ StringDtype): validate_tab_dataframe y append_and_deduplicate
    deben normalizar tasas con coma decimal cuando la columna Tasa_TAB tiene dtype string ('str'),
    no solo cuando dtype == object.
    """
    df_str = pd.DataFrame(
        {
            "Fecha": ["20-05-2026", "21-05-2026"],
            "Tasa_TAB": ["5,42", "3,15"],
        }
    )
    valid_df, discarded = validate_tab_dataframe(df_str)
    assert discarded == 0
    assert len(valid_df) == 2
    assert np.allclose(valid_df["Tasa_TAB"].to_numpy(dtype=float), [5.42, 3.15])

    csv_master = tmp_path / "master.csv"
    csv_master.write_text("Fecha;Tasa_TAB\n19-05-2026;5,35\n", encoding="utf-8")
    monkeypatch.setattr("backend.data.ingestion_manager.CSV_PATH", str(csv_master))
    monkeypatch.setattr("backend.data.ingestion.CSV_PATH", str(csv_master))

    net_added = append_and_deduplicate(df_str)
    assert net_added == 2


def test_ml09_ml08_xgboost_completes_min_trials_within_budget_and_is_deterministic(monkeypatch):
    """
    Regresión ML-08/ML-09: bajo timeout=10s sobre una serie estándar (90 filas, h=8),
    train_xgboost debe completar >= 20 trials efectivos de Optuna sin ser truncado por
    contención/lentitud en ~13 trials, garantizando determinismo estricto entre corridas.
    """
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=98)
    y = 3.5 + np.cumsum(rng.normal(0.0, 0.02, size=98))
    df = pd.DataFrame(
        {
            "Tasa_TAB": y,
            "Tasa_TAB_lag_1": pd.Series(y).shift(1).bfill().to_numpy(),
            "Rolling_Mean_7": pd.Series(y).shift(1).rolling(7, min_periods=1).mean().bfill().to_numpy(),
            "TPM": np.linspace(5.0, 4.5, 98),
            "IPC": np.linspace(0.3, 0.5, 98),
        },
        index=dates,
    )
    df_train, df_test = df.iloc[:90].copy(), df.iloc[90:].copy()

    orig_create = optuna.create_study
    studies = []

    def spy_create(*args, **kwargs):
        study = orig_create(*args, **kwargs)
        studies.append(study)
        return study

    monkeypatch.setattr("backend.models.boost_models.optuna.create_study", spy_create)

    res1 = boost_models.train_xgboost(df_train, df_test, timeout=10, seed=42)
    assert "error" not in res1
    assert len(studies) == 1
    assert len(studies[0].trials) >= 20, (
        f"XGBoost solo ejecutó {len(studies[0].trials)} trials bajo timeout=10s (esperado >= 20)."
    )

    res2 = boost_models.train_xgboost(df_train, df_test, timeout=10, seed=42)
    assert "error" not in res2
    assert res1["params"] == res2["params"]
    assert np.allclose(res1["forecast"], res2["forecast"], atol=0.0)

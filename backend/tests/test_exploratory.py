import pytest
import pandas as pd
import numpy as np
from backend.eda.exploratory import run_eda

def test_run_eda_without_exogenous():
    dates = pd.date_range("2020-01-01", periods=100)
    # A simple linear trend with noise to test ADF
    y = np.linspace(1, 10, 100) + np.random.normal(0, 0.1, 100)
    df_tab = pd.DataFrame({'Tasa_TAB': y}, index=dates)
    
    report = run_eda(df_tab)
    assert 'ADF_Statistic' in report
    assert 'p_value' in report
    assert 'is_stationary' in report
    assert 'recommended_lags' in report
    assert report['exogenous_correlation'] == {}

def test_run_eda_with_exogenous():
    dates = pd.date_range("2020-01-01", periods=100)
    y = np.linspace(1, 10, 100) + np.random.normal(0, 0.1, 100)
    df_tab = pd.DataFrame({'Tasa_TAB': y}, index=dates)
    
    # Exogenous correlated with y
    df_exo = pd.DataFrame({'Exo1': y * 2, 'Exo2': y * -1}, index=dates)
    
    report = run_eda(df_tab, df_exo)
    assert 'Exo1' in report['exogenous_correlation']
    assert 'Exo2' in report['exogenous_correlation']
    assert report['exogenous_correlation']['Exo1'] > 0.8
    assert report['exogenous_correlation']['Exo2'] < -0.8

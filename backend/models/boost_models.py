import logging
import os
from pathlib import Path
import tempfile
import warnings
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Apagar logs innecesarios de optuna para no ensuciar la consola
optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


def _get_catboost_train_dir() -> str:
    """Retorna un directorio temporal/runtime aislado para artefactos de CatBoost."""
    runtime_env = (os.environ.get("TAB_RUNTIME_DIR") or "").strip()
    target = Path(runtime_env) / "catboost_info" if runtime_env else Path(tempfile.gettempdir()) / "tab_catboost_info"
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def _extract_convergence_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Extrae y deduplica advertencias de convergencia capturadas sin silenciarlas ciegamente."""
    messages: list[str] = []
    seen: set[str] = set()
    for w in caught:
        cat_name = getattr(w.category, "__name__", str(w.category))
        msg_text = str(w.message).strip()
        if "ConvergenceWarning" in cat_name or "converg" in msg_text.lower():
            formatted = f"{cat_name}: {msg_text}"
            if formatted not in seen:
                seen.add(formatted)
                messages.append(formatted)
                if len(messages) >= 5:
                    break
    return messages


def _get_horizon_steps(horizon: int, max_step: int) -> list[int]:
    """
    Construye la grilla determinista de pasos s para Direct-Horizon Conditioning.
    Si horizon < 90 retorna todos los pasos [1..s_max].
    Si horizon >= 90 retorna ~17-19 pasos ancla incluyendo pasos cortos clave y s_max.
    """
    h = int(horizon)
    s_max = max(1, min(h, int(max_step)))
    if h < 90:
        return list(range(1, s_max + 1))

    geom = np.unique(np.round(np.geomspace(1, s_max, 14)).astype(int))
    anchors = np.array([1, 2, 3, 5, 7, 10, 14, 21, 30, s_max], dtype=int)
    anchors = anchors[(anchors >= 1) & (anchors <= s_max)]
    steps = np.unique(np.concatenate([geom, anchors]))
    return [int(s) for s in steps]


def _build_direct_horizon_dataset(
    df_seg: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    steps: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Genera pares causales (X_t + horizon_step=s, delta_y = y_{t+s} - y_t)
    respetando estrictamente la cota t + s < len(df_seg).
    """
    n = len(df_seg)
    base_features = df_seg[feature_cols].to_numpy(dtype=float)
    y = df_seg[target_col].to_numpy(dtype=float)

    x_blocks = []
    y_blocks = []
    for s in steps:
        if s < 1 or s >= n:
            continue
        n_origins = n - s
        step_col = np.full((n_origins, 1), float(s), dtype=float)
        x_blocks.append(np.hstack([base_features[:n_origins], step_col]))
        y_blocks.append(y[s:] - y[:n_origins])

    if not x_blocks:
        raise ValueError(
            f"No fue posible construir pares causales Direct-Horizon con n={n} y steps={steps}."
        )
    return np.vstack(x_blocks), np.concatenate(y_blocks)


def _build_validation_pairs_core(
    train_sub: pd.DataFrame,
    val_sub: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construye el conjunto de validación desde el origen de corte (última fila de train_sub)
    hacia val_sub sin invadir df_test.
    """
    val_horizon = min(int(horizon), max(1, len(val_sub)))
    origin_row = train_sub.iloc[-1]
    y_origin = float(origin_row[target_col])
    x_origin = origin_row[feature_cols].to_numpy(dtype=float)

    steps_cut = np.arange(1, val_horizon + 1, dtype=float)
    X_cut = np.column_stack([np.tile(x_origin, (val_horizon, 1)), steps_cut])
    y_cut = val_sub[target_col].iloc[:val_horizon].to_numpy(dtype=float) - y_origin

    if len(val_sub) >= 4:
        s_max_val = min(val_horizon, max(1, len(val_sub) - 2))
        steps_val = _get_horizon_steps(val_horizon, s_max_val)
        X_int, y_int = _build_direct_horizon_dataset(
            val_sub, feature_cols=feature_cols, target_col=target_col, steps=steps_val
        )
        return np.vstack([X_cut, X_int]), np.concatenate([y_cut, y_int])

    return X_cut, y_cut


def _build_validation_pairs(
    train_sub: pd.DataFrame,
    val_sub: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrapper público interno de pares de validación para split único."""
    return _build_validation_pairs_core(train_sub, val_sub, feature_cols, target_col, horizon)


def _build_internal_cv_folds(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    horizon: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Construye pliegues internos temporales expanding-window acordes al horizonte solicitado,
    respetando estrictamente la cota causal t + s < len(train_sub_k).
    """
    n = len(df_train)
    val_h = min(int(horizon), max(5, min(int(horizon), n // 4)))
    min_train = max(12, n // 3)
    if n - min_train < val_h:
        val_h = max(1, min(15, n // 5))
    k_cv = min(2, max(1, (n - min_train) // val_h))

    folds = []
    for fold_idx in range(k_cv):
        split_k = n - (k_cv - fold_idx) * val_h
        if split_k < 6 or split_k >= n:
            continue
        train_sub_k = df_train.iloc[:split_k]
        val_sub_k = df_train.iloc[split_k : split_k + val_h]
        s_max_k = min(int(horizon), max(1, len(train_sub_k) - 2))
        steps_k = _get_horizon_steps(int(horizon), s_max_k)
        X_tk, y_tk = _build_direct_horizon_dataset(train_sub_k, feature_cols, target_col, steps_k)
        X_vk, y_vk = _build_validation_pairs_core(
            train_sub_k, val_sub_k, feature_cols, target_col, int(horizon)
        )
        folds.append((X_tk, y_tk, X_vk, y_vk))

    return folds


def _prepare_optuna_splits(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    horizon: int = None,
    val_size: int = None,
) -> dict:
    """
    Valida entradas y prepara particiones Direct-Horizon + CV interno cero-fuga
    compartidas por los 4 modelos tabulares/lineales optimizados con Optuna.
    """
    if df_train is None or df_train.empty:
        raise ValueError("df_train está vacío.")
    if target_col not in df_train.columns:
        raise ValueError(f"Columna objetivo '{target_col}' no encontrada en df_train.")
    if len(df_train) < 20:
        raise ValueError(
            f"Serie de entrenamiento insuficiente ({len(df_train)} filas; mínimo 20)."
        )

    h = len(df_test) if df_test is not None else horizon
    if h is None or int(h) <= 0:
        raise ValueError("El horizonte de predicción debe ser un entero positivo.")
    h = int(h)

    feature_cols = list(df_train.columns)

    if val_size is None:
        val_size = min(15, max(1, len(df_train) // 5))
    else:
        val_size = max(1, min(int(val_size), len(df_train) - 6))
    if len(df_train) - val_size < 6:
        val_size = max(1, len(df_train) - 6)
    train_sub = df_train.iloc[:-val_size]
    val_sub = df_train.iloc[-val_size:]

    s_max_sub = min(h, max(1, len(train_sub) - 2))
    steps_sub = _get_horizon_steps(h, s_max_sub)
    X_t, y_t = _build_direct_horizon_dataset(train_sub, feature_cols, target_col, steps_sub)
    X_v, y_v = _build_validation_pairs(train_sub, val_sub, feature_cols, target_col, h)

    cv_folds = _build_internal_cv_folds(df_train, feature_cols, target_col, h)
    if not cv_folds:
        cv_folds = [(X_t, y_t, X_v, y_v)]

    s_max_full = min(h, max(1, len(df_train) - 2))
    steps_full = _get_horizon_steps(h, s_max_full)
    X_full, y_full = _build_direct_horizon_dataset(df_train, feature_cols, target_col, steps_full)

    # Inferencia cero-fuga: solo la última fila conocida de df_train (T) replicada para s = 1..h
    origin_row = df_train.iloc[-1]
    y_origin = float(origin_row[target_col])
    x_origin = origin_row[feature_cols].to_numpy(dtype=float)
    X_pred = np.column_stack([np.tile(x_origin, (h, 1)), np.arange(1, h + 1, dtype=float)])

    return {
        "h": h,
        "feature_cols": feature_cols,
        "X_t": X_t,
        "y_t": y_t,
        "X_v": X_v,
        "y_v": y_v,
        "cv_folds": cv_folds,
        "X_full": X_full,
        "y_full": y_full,
        "X_pred": X_pred,
        "y_origin": y_origin,
    }


def _prepare_direct_horizon_splits(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    horizon: int = None,
) -> dict:
    """Alias retrocompatible de _prepare_optuna_splits."""
    return _prepare_optuna_splits(df_train, df_test=df_test, target_col=target_col, horizon=horizon)


def _evaluate_metrics(df_test: pd.DataFrame, target_col: str, forecast: np.ndarray) -> tuple:
    """Calcula RMSE y MAE solo si df_test contiene valores reales finitos."""
    if df_test is not None and target_col in df_test.columns:
        y_test = df_test[target_col].to_numpy(dtype=float)
        if len(y_test) == len(forecast) and np.all(np.isfinite(y_test)):
            rmse = float(np.sqrt(mean_squared_error(y_test, forecast)))
            mae = float(mean_absolute_error(y_test, forecast))
            return rmse, mae
    return None, None


def _normalize_feature_importances(names: list[str], raw_values: np.ndarray) -> dict[str, float]:
    """Normaliza importancias o magnitudes de coeficientes para que sumen 1.0."""
    if not names:
        return {}
    vals = np.abs(np.asarray(raw_values, dtype=float))
    vals = np.where(np.isfinite(vals), vals, 0.0)
    total = float(np.sum(vals))
    if total > 0.0:
        norm = vals / total
    else:
        norm = np.full(len(names), 1.0 / len(names), dtype=float)
    return {str(name): float(val) for name, val in zip(names, norm)}


def _extract_best_params(study: optuna.Study, default_params: dict, iter_key: str = None) -> dict:
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        params = dict(default_params)
        if iter_key and iter_key in params:
            params["best_iteration_"] = int(params[iter_key])
        return params

    best_trial = study.best_trial
    params = dict(best_trial.params)
    if iter_key and "best_iteration" in best_trial.user_attrs:
        best_iter = int(best_trial.user_attrs["best_iteration"])
        best_iter = max(10, min(int(params.get(iter_key, best_iter)), best_iter))
        params[iter_key] = best_iter
        params["best_iteration_"] = best_iter
    elif iter_key and iter_key in params:
        params["best_iteration_"] = int(params[iter_key])
    return params


def _effective_timeout(timeout):
    if timeout is None:
        return 45.0
    return min(float(timeout), 45.0)


def _run_optuna_study(
    objective,
    default_params: dict,
    n_trials: int = 30,
    timeout=None,
    seed: int = 42,
    iter_key: str = None,
) -> dict:
    """Ejecuta un estudio Optuna con TPESampler reproducible y MedianPruner."""
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=8)
    pruner = optuna.pruners.MedianPruner()
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    eff_timeout = _effective_timeout(timeout)
    if eff_timeout > 0 and n_trials > 0:
        study.optimize(objective, n_trials=n_trials, timeout=eff_timeout)
    return _extract_best_params(study, default_params, iter_key=iter_key)


def _optimize_xgboost(
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials=30,
    timeout=None,
    seed: int = 42,
    cv_folds=None,
):
    """Busca hiperparámetros óptimos para XGBoost con TPE reproducible, MedianPruner y CV temporal."""
    default_params = {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1e-2,
        "reg_lambda": 1.0,
    }
    folds = cv_folds if cv_folds else [(X_train, y_train, X_val, y_val)]
    dmatrix_folds = [
        (xgb.DMatrix(X_tr, label=y_tr), xgb.DMatrix(X_va, label=y_va), np.asarray(y_va, dtype=float))
        for X_tr, y_tr, X_va, y_va in folds
    ]

    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 15, 35)
        xgb_params = {
            "eta": trial.suggest_float("learning_rate", 0.06, 0.30, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "tree_method": "hist",
            "max_bin": 16,
            "eval_metric": "mae",
            "seed": seed,
            "nthread": 1,
        }

        fold_maes = []
        best_iters = []
        for idx, (dtrain, dval, y_va) in enumerate(dmatrix_folds):
            booster = xgb.train(
                xgb_params,
                dtrain,
                num_boost_round=n_estimators,
                evals=[(dval, "val")],
                early_stopping_rounds=3,
                verbose_eval=False,
            )
            preds = booster.predict(dval)
            fold_maes.append(mean_absolute_error(y_va, preds))
            bi = getattr(booster, "best_iteration", None)
            best_iters.append((int(bi) + 1) if bi is not None else n_estimators)

            running_mean = float(np.mean(fold_maes))
            trial.report(running_mean, step=idx)
            if idx + 1 < len(dmatrix_folds) and trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("best_iteration", int(round(np.mean(best_iters))))
        return float(np.mean(fold_maes))

    return _run_optuna_study(
        objective,
        default_params,
        n_trials=n_trials,
        timeout=timeout,
        seed=seed,
        iter_key="n_estimators",
    )


def train_xgboost(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    horizon: int = None,
    timeout: int = None,
    seed: int = 42,
) -> dict:
    try:
        data = _prepare_optuna_splits(df_train, df_test, target_col, horizon)
        best_params = _optimize_xgboost(
            data["X_t"],
            data["y_t"],
            data["X_v"],
            data["y_v"],
            n_trials=30,
            timeout=timeout,
            seed=seed,
            cv_folds=data["cv_folds"],
        )
        logger.debug("[Optuna XGBoost] Mejores parámetros: %s", best_params)

        fit_params = {k: v for k, v in best_params.items() if k != "best_iteration_"}
        final_model = xgb.XGBRegressor(**fit_params, tree_method="hist", max_bin=16, random_state=seed, n_jobs=1)
        final_model.fit(data["X_full"], data["y_full"])

        delta_pred = final_model.predict(data["X_pred"])
        forecast = data["y_origin"] + delta_pred
        rmse, mae = _evaluate_metrics(df_test, target_col, forecast)

        col_names = data["feature_cols"] + ["horizon_step"]
        fi = _normalize_feature_importances(col_names, final_model.feature_importances_)

        return {
            "model_name": "XGBoost (Optuna)",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": best_params,
            "feature_importances": fi,
        }
    except Exception as e:
        return {"model_name": "XGBoost (Optuna)", "error": str(e)}


def _optimize_lightgbm(
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials=30,
    timeout=None,
    seed: int = 42,
    cv_folds=None,
):
    """Busca hiperparámetros óptimos para LightGBM con TPE reproducible, MedianPruner y CV temporal."""
    default_params = {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 10,
        "subsample": 0.8,
        "reg_alpha": 1e-2,
        "reg_lambda": 1.0,
    }
    folds = cv_folds if cv_folds else [(X_train, y_train, X_val, y_val)]

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": seed,
            "max_bin": 63,
            "n_jobs": 1,
            "verbose": -1,
        }

        fold_maes = []
        best_iters = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            for idx, (X_tr, y_tr, X_va, y_va) in enumerate(folds):
                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(15, verbose=False)],
                )
                preds = model.predict(X_va)
                fold_maes.append(mean_absolute_error(y_va, preds))
                bi = getattr(model, "best_iteration_", None)
                best_iters.append(int(bi) if (bi is not None and bi > 0) else params["n_estimators"])

                running_mean = float(np.mean(fold_maes))
                trial.report(running_mean, step=idx)
                if idx + 1 < len(folds) and trial.should_prune():
                    raise optuna.TrialPruned()

        trial.set_user_attr("best_iteration", int(round(np.mean(best_iters))))
        return float(np.mean(fold_maes))

    return _run_optuna_study(
        objective,
        default_params,
        n_trials=n_trials,
        timeout=timeout,
        seed=seed,
        iter_key="n_estimators",
    )


def train_lightgbm(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    horizon: int = None,
    timeout: int = None,
    seed: int = 42,
) -> dict:
    try:
        data = _prepare_optuna_splits(df_train, df_test, target_col, horizon)
        best_params = _optimize_lightgbm(
            data["X_t"],
            data["y_t"],
            data["X_v"],
            data["y_v"],
            n_trials=30,
            timeout=timeout,
            seed=seed,
            cv_folds=data["cv_folds"],
        )
        logger.debug("[Optuna LightGBM] Mejores parámetros: %s", best_params)

        fit_params = {k: v for k, v in best_params.items() if k != "best_iteration_"}
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            final_model = lgb.LGBMRegressor(**fit_params, max_bin=63, random_state=seed, n_jobs=1, verbose=-1)
            final_model.fit(data["X_full"], data["y_full"])
            delta_pred = final_model.predict(data["X_pred"])
        conv_warnings = _extract_convergence_warnings(caught_warnings)

        forecast = data["y_origin"] + delta_pred
        rmse, mae = _evaluate_metrics(df_test, target_col, forecast)

        col_names = data["feature_cols"] + ["horizon_step"]
        fi = _normalize_feature_importances(col_names, final_model.feature_importances_)

        return {
            "model_name": "LightGBM (Optuna)",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": best_params,
            "feature_importances": fi,
            "warnings": conv_warnings,
        }
    except Exception as e:
        return {"model_name": "LightGBM (Optuna)", "error": str(e)}


def _optimize_catboost(
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials=30,
    timeout=None,
    seed: int = 42,
    cv_folds=None,
):
    """Busca hiperparámetros óptimos para CatBoost con TPE reproducible, MedianPruner y CV temporal."""
    default_params = {
        "iterations": 100,
        "learning_rate": 0.05,
        "depth": 4,
        "l2_leaf_reg": 3.0,
    }
    if len(y_train) == 0 or np.ptp(y_train) == 0.0:
        out = dict(default_params)
        out["best_iteration_"] = out["iterations"]
        return out

    folds = cv_folds if cv_folds else [(X_train, y_train, X_val, y_val)]

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 50, 200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 2, 6),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "random_seed": seed,
            "border_count": 64,
            "thread_count": 1,
            "verbose": 0,
            "allow_writing_files": False,
            "train_dir": _get_catboost_train_dir(),
        }

        fold_maes = []
        best_iters = []
        for idx, (X_tr, y_tr, X_va, y_va) in enumerate(folds):
            if np.ptp(y_tr) == 0.0:
                preds = np.full(len(y_va), float(y_tr[0]), dtype=float)
                fold_maes.append(mean_absolute_error(y_va, preds))
                best_iters.append(params["iterations"])
                continue

            model = CatBoostRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=15, verbose=False)
            preds = model.predict(X_va)
            fold_maes.append(mean_absolute_error(y_va, preds))
            bi = model.get_best_iteration()
            best_iters.append((int(bi) + 1) if (bi is not None and bi >= 0) else params["iterations"])

            running_mean = float(np.mean(fold_maes))
            trial.report(running_mean, step=idx)
            if idx + 1 < len(folds) and trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("best_iteration", int(round(np.mean(best_iters))))
        return float(np.mean(fold_maes))

    return _run_optuna_study(
        objective,
        default_params,
        n_trials=n_trials,
        timeout=timeout,
        seed=seed,
        iter_key="iterations",
    )


def train_catboost(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    horizon: int = None,
    timeout: int = None,
    seed: int = 42,
) -> dict:
    """Entrena un modelo CatBoostRegressor con Direct-Horizon Conditioning y Optuna."""
    try:
        data = _prepare_optuna_splits(df_train, df_test, target_col, horizon)
        y_full = data["y_full"]
        col_names = data["feature_cols"] + ["horizon_step"]

        if np.ptp(y_full) == 0.0:
            best_params = {
                "iterations": 100,
                "learning_rate": 0.05,
                "depth": 4,
                "l2_leaf_reg": 3.0,
                "best_iteration_": 100,
            }
            delta_pred = np.full(data["h"], float(y_full[0]), dtype=float)
            fi = _normalize_feature_importances(col_names, np.zeros(len(col_names)))
        else:
            best_params = _optimize_catboost(
                data["X_t"],
                data["y_t"],
                data["X_v"],
                data["y_v"],
                n_trials=30,
                timeout=timeout,
                seed=seed,
                cv_folds=data["cv_folds"],
            )
            logger.debug("[Optuna CatBoost] Mejores parámetros: %s", best_params)

            fit_params = {k: v for k, v in best_params.items() if k != "best_iteration_"}
            final_model = CatBoostRegressor(
                **fit_params,
                border_count=64,
                random_seed=seed,
                thread_count=1,
                verbose=0,
                allow_writing_files=False,
                train_dir=_get_catboost_train_dir(),
            )
            final_model.fit(data["X_full"], y_full)
            delta_pred = final_model.predict(data["X_pred"])
            fi = _normalize_feature_importances(col_names, final_model.get_feature_importance())

        forecast = data["y_origin"] + delta_pred
        rmse, mae = _evaluate_metrics(df_test, target_col, forecast)

        return {
            "model_name": "CatBoost (Optuna)",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": best_params,
            "feature_importances": fi,
        }
    except Exception as e:
        return {"model_name": "CatBoost (Optuna)", "error": str(e)}


def _optimize_elasticnet(
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials=30,
    timeout=None,
    seed: int = 42,
    cv_folds=None,
):
    """Busca hiperparámetros óptimos para ElasticNet estandarizado con TPE reproducible y CV temporal."""
    default_params = {"alpha": 0.01, "l1_ratio": 0.5}
    folds = cv_folds if cv_folds else [(X_train, y_train, X_val, y_val)]

    def objective(trial):
        params = {
            "alpha": trial.suggest_float("alpha", 1e-4, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
            "random_state": seed,
            "max_iter": 20000,
            "tol": 1e-3,
        }

        fold_maes = []
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            for idx, (X_tr, y_tr, X_va, y_va) in enumerate(folds):
                model = make_pipeline(StandardScaler(), ElasticNet(**params))
                model.fit(X_tr, y_tr)
                preds = model.predict(X_va)
                fold_maes.append(mean_absolute_error(y_va, preds))

                running_mean = float(np.mean(fold_maes))
                trial.report(running_mean, step=idx)
                if idx + 1 < len(folds) and trial.should_prune():
                    raise optuna.TrialPruned()

        return float(np.mean(fold_maes))

    return _run_optuna_study(
        objective,
        default_params,
        n_trials=n_trials,
        timeout=timeout,
        seed=seed,
    )


def train_elasticnet(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame = None,
    target_col: str = "Tasa_TAB",
    horizon: int = None,
    timeout: int = None,
    seed: int = 42,
) -> dict:
    """Entrena un regresor lineal ElasticNet estandarizado con Direct-Horizon Conditioning."""
    try:
        data = _prepare_optuna_splits(df_train, df_test, target_col, horizon)
        best_params = _optimize_elasticnet(
            data["X_t"],
            data["y_t"],
            data["X_v"],
            data["y_v"],
            n_trials=30,
            timeout=timeout,
            seed=seed,
            cv_folds=data["cv_folds"],
        )
        logger.debug("[Optuna ElasticNet] Mejores parámetros: %s", best_params)

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            final_model = make_pipeline(
                StandardScaler(),
                ElasticNet(**best_params, random_state=seed, max_iter=20000, tol=1e-3),
            )
            final_model.fit(data["X_full"], data["y_full"])
            delta_pred = final_model.predict(data["X_pred"])
        conv_warnings = _extract_convergence_warnings(caught_warnings)

        forecast = data["y_origin"] + delta_pred
        rmse, mae = _evaluate_metrics(df_test, target_col, forecast)

        col_names = data["feature_cols"] + ["horizon_step"]
        coefs = final_model[-1].coef_
        fi = _normalize_feature_importances(col_names, coefs)

        return {
            "model_name": "ElasticNet (Optuna)",
            "rmse": rmse,
            "mae": mae,
            "forecast": forecast.tolist(),
            "params": best_params,
            "feature_importances": fi,
            "warnings": conv_warnings,
        }
    except Exception as e:
        return {"model_name": "ElasticNet (Optuna)", "error": str(e)}

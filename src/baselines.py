"""
Baseline Machine Learning Models for Genomic Prediction
========================================================
Implements Linear Regularized (Ridge, LASSO, ElasticNet)
and Tree Ensembles (Random Forest, XGBoost, LightGBM) with fold-safe
feature prescreening to handle the HDLSS (P >> N) regime.
"""

import numpy as np
from typing import Dict, Any, Tuple
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


def select_top_features_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int = 500
) -> np.ndarray:
    """
    Selects top-k features using absolute Pearson correlation computed
    strictly on training split to eliminate data leakage.
    """
    P = X_train.shape[1]
    if k >= P:
        return np.arange(P)
        
    y_c = y_train - np.mean(y_train)
    y_norm = np.linalg.norm(y_c)
    if y_norm == 0:
        y_norm = 1.0
        
    X_c = X_train - np.mean(X_train, axis=0)
    X_norms = np.linalg.norm(X_c, axis=0)
    X_norms[X_norms == 0] = 1.0
    
    corrs = np.abs(np.dot(y_c, X_c) / (y_norm * X_norms))
    corrs = np.nan_to_num(corrs, nan=0.0)
    top_indices = np.argsort(corrs)[::-1][:k]
    return np.sort(top_indices)


def get_model_instances() -> Dict[str, Any]:
    """Returns configured baseline model instances."""
    return {
        "Ridge": Ridge(alpha=100.0, random_state=42),
        "LASSO": Lasso(alpha=0.1, max_iter=2000, random_state=42),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
    }


def fit_predict_baseline(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k_features: int = 500
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fits the specified baseline model on prescreened features and returns predictions
    along with the indices of selected features.
    """
    top_idx = select_top_features_train(X_train, y_train, k=k_features)
    X_tr_sub = X_train[:, top_idx]
    X_te_sub = X_test[:, top_idx]
    
    models = get_model_instances()
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")
        
    model = models[model_name]
    model.fit(X_tr_sub, y_train)
    y_pred = model.predict(X_te_sub)
    
    return y_pred, top_idx

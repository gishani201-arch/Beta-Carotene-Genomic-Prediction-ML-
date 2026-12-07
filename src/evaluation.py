"""
Evaluation Metrics for Genomic Prediction & Feature Stability
==============================================================
Includes standard regression metrics (R2, RMSE, MAPE, Pearson r)
and the Jaccard Stability Index across cross-validation folds.
"""

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error
from typing import Dict, List, Set


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    
    if len(y_true) > 1 and np.std(y_pred) > 1e-9 and np.std(y_true) > 1e-9:
        r, _ = pearsonr(y_true, y_pred)
        r = float(r)
    else:
        r = 0.0
        
    return {
        "r2": r2,
        "rmse": rmse,
        "mape": mape,
        "pearson_r": r
    }


def compute_jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    if union == 0:
        return 1.0
    return float(intersection / union)


def compute_mean_jaccard_stability(feature_sets: List[Set[str]]) -> float:
    n_folds = len(feature_sets)
    if n_folds < 2:
        return 1.0
    similarities = []
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            similarities.append(compute_jaccard_similarity(feature_sets[i], feature_sets[j]))
    return float(np.mean(similarities))

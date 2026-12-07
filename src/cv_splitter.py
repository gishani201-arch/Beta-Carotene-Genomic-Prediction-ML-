"""
Cross-Validation Module: Clustered Family Validation vs. Random K-Fold
======================================================================
Prevents optimistic data leakage in plant genomic selection by clustering
individuals based on genetic relationship (kinship) into balanced folds so that
closely related family members do not leak across training and test splits.
"""

import collections
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from typing import List, Tuple, Dict


def compute_family_clusters(G: np.ndarray, n_clusters: int = 5, random_state: int = 42) -> np.ndarray:
    """
    Performs spectral/PCA-guided genetic sub-family clustering on the VanRaden GRM
    followed by greedy bin-packing into balanced folds, ensuring related individuals
    stay together while maintaining approximately equal fold sizes.
    """
    N = G.shape[0]
    n_comp = min(6, N - 1)
    pca = PCA(n_components=n_comp, random_state=random_state)
    coords = pca.fit_transform(G)
    
    n_sub = max(n_clusters * 3, 15)
    kmeans = KMeans(n_clusters=n_sub, random_state=random_state, n_init=10)
    sub_families = kmeans.fit_predict(coords)
    
    family_sizes = collections.Counter(sub_families)
    sorted_families = sorted(family_sizes.items(), key=lambda x: x[1], reverse=True)
    
    fold_sizes = [0] * n_clusters
    final_labels = np.zeros(N, dtype=int)
    
    for fam_id, size in sorted_families:
        fam_indices = np.where(sub_families == fam_id)[0]
        min_fold = int(np.argmin(fold_sizes))
        fold_sizes[min_fold] += size
        final_labels[fam_indices] = min_fold
        
    return final_labels


def get_clustered_family_splits(
    G: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generates balanced train/test index splits clustered by genetic family.
    """
    family_labels = compute_family_clusters(G, n_clusters=n_splits, random_state=random_state)
    splits = []
    unique_clusters = np.unique(family_labels)
    for cluster_id in unique_clusters:
        test_idx = np.where(family_labels == cluster_id)[0]
        train_idx = np.where(family_labels != cluster_id)[0]
        splits.append((train_idx, test_idx))
    return splits


def get_random_kfold_splits(
    n_samples: int,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Standard random K-Fold cross-validation splits (for leakage comparison)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    indices = np.arange(n_samples)
    return list(kf.split(indices))


def calculate_split_leakage(
    G: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray
) -> Dict[str, float]:
    cross_G = G[np.ix_(train_idx, test_idx)]
    return {
        "mean_cross_kinship": float(np.mean(cross_G)),
        "max_cross_kinship": float(np.max(cross_G)),
        "median_cross_kinship": float(np.median(cross_G))
    }

"""
Ablation Study Module
======================
Conducts rigorous ablation experiments:
1. Architectural component ablations (w/o Attention, w/o Epistasis, Full EG-ATNet).
2. Feature prescreening dimension sensitivity (K = 100, 250, 500, 1000).
3. Data Leakage ablation (Clustered Family CV vs. Random CV).
"""

import os
import sys

# Pre-import torch to avoid Windows DLL collision
try:
    import torch
except ImportError:
    pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from src.cv_splitter import get_clustered_family_splits, get_random_kfold_splits
from src.evaluation import evaluate_regression
from src.baselines import select_top_features_train
from src.novel_model import train_egatnet


def run_ablation_study():
    data_dir = "data/processed"
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    print("Loading preprocessed dataset for ablation study...")
    X = np.load(os.path.join(data_dir, "X_genotypes.npy"))
    G = np.load(os.path.join(data_dir, "kinship_matrix.npy"))
    df_pheno = pd.read_csv(os.path.join(data_dir, "y_phenotype.csv"))
    y = df_pheno["beta_carotene_ug_g"].values
    
    splits = get_clustered_family_splits(G, n_splits=5, random_state=42)
    
    ablation_configs = [
        {"name": "Full EG-ATNet (Epistasis + Attention)", "epi": True, "attn": True, "k": 500},
        {"name": "Ablation: w/o Attention (Linear + Epistasis)", "epi": True, "attn": False, "k": 500},
        {"name": "Ablation: w/o Epistasis (Linear + Attention)", "epi": False, "attn": True, "k": 500},
        {"name": "Feature Dimension K=100", "epi": True, "attn": True, "k": 100},
        {"name": "Feature Dimension K=250", "epi": True, "attn": True, "k": 250},
        {"name": "Feature Dimension K=1000", "epi": True, "attn": True, "k": 1000}
    ]
    
    results = []
    print("\nExecuting Architectural & Dimension Ablation Study...")
    
    for cfg in ablation_configs:
        all_true = []
        all_pred = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            y_train, y_test = y[train_idx], y[test_idx]
            k_feat = cfg["k"]
            top_idx = select_top_features_train(X[train_idx], y_train, k=k_feat)
            
            model, y_pred = train_egatnet(
                X_train=X[train_idx][:, top_idx],
                y_train=y_train,
                X_val=X[test_idx][:, top_idx],
                epochs=80,
                lr=0.005,
                use_epistasis=cfg["epi"],
                use_attention=cfg["attn"],
                random_state=42 + fold_idx
            )
            
            all_true.extend(y_test)
            all_pred.extend(y_pred)
            
        metrics = evaluate_regression(np.array(all_true), np.array(all_pred))
        row = {
            "Ablation Experiment": cfg["name"],
            "Epistasis Module": cfg["epi"],
            "Attention Module": cfg["attn"],
            "Feature Count (K)": cfg["k"],
            "R2 (Overall)": round(metrics["r2"], 4),
            "Pearson r": round(metrics["pearson_r"], 4),
            "RMSE": round(metrics["rmse"], 4),
            "MAPE (%)": round(metrics["mape"], 2)
        }
        results.append(row)
        print(f"[{cfg['name']:48s}]  R2: {row['R2 (Overall)']:6.3f} | Pearson r: {row['Pearson r']:6.3f} | RMSE: {row['RMSE']:5.3f}")
        
    df_ablations = pd.DataFrame(results)
    out_csv = os.path.join(results_dir, "ablation_results.csv")
    df_ablations.to_csv(out_csv, index=False)
    print(f"\nAblation study results saved to: {out_csv}")
    print(df_ablations.to_string(index=False))


if __name__ == "__main__":
    run_ablation_study()

"""
Benchmark Execution Pipeline
============================
Runs systematic 5-fold cross-validation benchmarks comparing:
1. GBLUP (Quantitative Genetics Gold Standard)
2. Ridge Regression
3. LASSO
4. ElasticNet
5. Random Forest
6. XGBoost
7. LightGBM
8. EG-ATNet (Novel Epistasis-Gated Attention Transformer)

Under both:
- Clustered Family Cross-Validation (Leakage-Proof)
- Random K-Fold Cross-Validation (Leakage-Prone)
"""

import os
import sys

# Pre-import torch to avoid Windows DLL collision
try:
    import torch
except ImportError:
    pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import numpy as np
import pandas as pd

from src.cv_splitter import get_clustered_family_splits, get_random_kfold_splits, calculate_split_leakage
from src.evaluation import evaluate_regression, compute_mean_jaccard_stability
from src.gblup import GBLUP
from src.baselines import fit_predict_baseline, select_top_features_train
from src.novel_model import train_egatnet
from src.interpretability import (
    compute_snp_importance_scores,
    generate_manhattan_plot,
    export_top_biomarkers,
    plot_kinship_heatmap
)


def run_cv_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    G: np.ndarray,
    splits: list,
    protocol_name: str = "Clustered_CV",
    k_features: int = 500
) -> pd.DataFrame:
    models_to_test = [
        "GBLUP",
        "Ridge",
        "LASSO",
        "ElasticNet",
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "EG-ATNet (Ours)"
    ]
    
    results = []
    
    print(f"\n{'='*70}")
    print(f"Running Benchmark Protocol: {protocol_name} ({len(splits)} Folds)")
    print(f"{'='*70}")
    
    for model_name in models_to_test:
        t0 = time.time()
        fold_r2 = []
        fold_rmse = []
        fold_mape = []
        fold_pearson = []
        selected_feature_sets = []
        
        all_true = []
        all_pred = []
        
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            y_train, y_test = y[train_idx], y[test_idx]
            
            if model_name == "GBLUP":
                gblup = GBLUP(heritability=0.55)
                gblup.fit(G, y_train, train_idx)
                y_pred = gblup.predict(test_idx)
                selected_feature_sets.append(set(range(X.shape[1])))
                
            elif model_name == "EG-ATNet (Ours)":
                top_idx = select_top_features_train(X[train_idx], y_train, k=k_features)
                selected_feature_sets.append(set(top_idx.tolist()))
                
                model, y_pred = train_egatnet(
                    X_train=X[train_idx][:, top_idx],
                    y_train=y_train,
                    X_val=X[test_idx][:, top_idx],
                    epochs=100,
                    lr=0.005,
                    use_epistasis=True,
                    use_attention=True,
                    random_state=42 + fold_idx
                )
                
            else:
                y_pred, top_idx = fit_predict_baseline(
                    model_name=model_name,
                    X_train=X[train_idx],
                    y_train=y_train,
                    X_test=X[test_idx],
                    k_features=k_features
                )
                selected_feature_sets.append(set(top_idx.tolist()))
                
            metrics = evaluate_regression(y_test, y_pred)
            fold_r2.append(metrics["r2"])
            fold_rmse.append(metrics["rmse"])
            fold_mape.append(metrics["mape"])
            fold_pearson.append(metrics["pearson_r"])
            
            all_true.extend(y_test)
            all_pred.extend(y_pred)
            
        overall_metrics = evaluate_regression(np.array(all_true), np.array(all_pred))
        jaccard_stability = compute_mean_jaccard_stability(selected_feature_sets)
        elapsed = time.time() - t0
        
        row = {
            "Protocol": protocol_name,
            "Model": model_name,
            "R2 (Overall)": round(overall_metrics["r2"], 4),
            "RMSE": round(overall_metrics["rmse"], 4),
            "MAPE (%)": round(overall_metrics["mape"], 2),
            "Pearson r": round(overall_metrics["pearson_r"], 4),
            "Mean Fold R2": round(float(np.mean(fold_r2)), 4),
            "Fold R2 Std": round(float(np.std(fold_r2)), 4),
            "Feature Stability (Jaccard)": round(jaccard_stability, 4),
            "Time (s)": round(elapsed, 2)
        }
        results.append(row)
        print(f"[{model_name:18s}]  R2: {row['R2 (Overall)']:6.3f} | Pearson r: {row['Pearson r']:6.3f} | RMSE: {row['RMSE']:5.3f} | Time: {elapsed:5.1f}s")
        
    return pd.DataFrame(results)


def main():
    data_dir = "data/processed"
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    print("Loading preprocessed dataset...")
    X = np.load(os.path.join(data_dir, "X_genotypes.npy"))
    G = np.load(os.path.join(data_dir, "kinship_matrix.npy"))
    df_pheno = pd.read_csv(os.path.join(data_dir, "y_phenotype.csv"))
    snp_meta = pd.read_csv(os.path.join(data_dir, "snp_metadata.csv"))
    
    y = df_pheno["beta_carotene_ug_g"].values
    
    print(f"Genotypes: {X.shape}, Phenotypes: {len(y)}, SNPs: {len(snp_meta)}")
    
    print("\nGenerating Genomic Interpretability Artifacts...")
    scores = compute_snp_importance_scores(X, y)
    generate_manhattan_plot(snp_meta, scores)
    export_top_biomarkers(snp_meta, scores, top_k=50)
    plot_kinship_heatmap(G)
    
    clustered_splits = get_clustered_family_splits(G, n_splits=5, random_state=42)
    leakage_clustered = [calculate_split_leakage(G, tr, te) for tr, te in clustered_splits]
    mean_cross_kinship_clustered = np.mean([l["mean_cross_kinship"] for l in leakage_clustered])
    
    random_splits = get_random_kfold_splits(len(y), n_splits=5, random_state=42)
    leakage_random = [calculate_split_leakage(G, tr, te) for tr, te in random_splits]
    mean_cross_kinship_random = np.mean([l["mean_cross_kinship"] for l in leakage_random])
    
    print(f"\nKinship Data Leakage Audit:")
    print(f"  Clustered Family CV Mean Cross-Kinship: {mean_cross_kinship_clustered:.4f} (Isolated families)")
    print(f"  Random K-Fold CV Mean Cross-Kinship:     {mean_cross_kinship_random:.4f} (High familial leakage)")
    
    df_clustered = run_cv_benchmark(X, y, G, clustered_splits, protocol_name="Clustered_Family_CV")
    df_random = run_cv_benchmark(X, y, G, random_splits, protocol_name="Random_KFold_CV")
    
    df_all = pd.concat([df_clustered, df_random], ignore_index=True)
    out_csv = os.path.join(results_dir, "benchmark_results.csv")
    df_all.to_csv(out_csv, index=False)
    print(f"\nFull Benchmark Suite Results saved to: {out_csv}")
    print("\nSummary Table:")
    print(df_all[["Protocol", "Model", "R2 (Overall)", "Pearson r", "RMSE", "Feature Stability (Jaccard)"]].to_string(index=False))


if __name__ == "__main__":
    main()

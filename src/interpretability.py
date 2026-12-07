"""
Interpretability & Genomic Discovery Module
============================================
Generates Chromosome Manhattan plots, top SNP biomarker prioritization,
and kinship relationship heatmaps.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple


def compute_snp_importance_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Computes univariate association -log10(p) scores for each SNP
    across the genome for Manhattan plotting.
    """
    from scipy.stats import pearsonr
    N, P = X.shape
    y_c = y - np.mean(y)
    scores = np.zeros(P, dtype=np.float32)
    
    for i in range(P):
        r, pval = pearsonr(X[:, i], y)
        if np.isnan(pval) or pval <= 0:
            scores[i] = 0.0
        else:
            scores[i] = -np.log10(max(pval, 1e-30))
            
    return scores


def generate_manhattan_plot(
    snp_meta: pd.DataFrame,
    scores: np.ndarray,
    output_path: str = "results/figures/manhattan_plot.png",
    threshold: float = 3.0
) -> pd.DataFrame:
    """
    Generates a publication-grade Manhattan plot across cassava chromosomes.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df_plot = snp_meta.copy()
    df_plot["score"] = scores
    
    # Sort by chromosome and position
    # Extract chromosome number for natural sorting
    def get_chrom_num(c):
        digits = "".join([ch for ch in str(c) if ch.isdigit()])
        return int(digits) if digits else 99
        
    df_plot["chrom_num"] = df_plot["chrom"].apply(get_chrom_num)
    df_plot["pos"] = pd.to_numeric(df_plot["pos"], errors="coerce").fillna(0)
    df_plot = df_plot.sort_values(["chrom_num", "pos"]).reset_index(drop=True)
    
    # Calculate cumulative position for x-axis
    df_plot["cumulative_pos"] = 0
    curr_pos = 0
    chrom_ticks = []
    chrom_labels = []
    
    for chrom, group in df_plot.groupby("chrom_num"):
        df_plot.loc[group.index, "cumulative_pos"] = group["pos"] + curr_pos
        mid = curr_pos + (group["pos"].max() / 2.0)
        chrom_ticks.append(mid)
        chrom_labels.append(f"Chr{chrom:02d}")
        curr_pos += group["pos"].max() + 5000000
        
    # Plotting
    plt.figure(figsize=(15, 6), dpi=300)
    colors = ["#1f77b4", "#aec7e8"]
    
    for i, (chrom, group) in enumerate(df_plot.groupby("chrom_num")):
        color = colors[i % 2]
        plt.scatter(
            group["cumulative_pos"],
            group["score"],
            c=color,
            s=8,
            alpha=0.8,
            label=f"Chr {chrom}" if i == 0 else ""
        )
        
    plt.axhline(y=threshold, color="red", linestyle="--", linewidth=1.2, label=f"Significance (-log10 p={threshold})")
    plt.xticks(chrom_ticks, chrom_labels, rotation=45, fontsize=9)
    plt.xlabel("Cassava Chromosomes (Manihot esculenta)", fontsize=12, fontweight="bold")
    plt.ylabel("-log10(p-value)", fontsize=12, fontweight="bold")
    plt.title("Genomic Architecture of Beta-Carotene Yield (Manhattan Plot)", fontsize=14, fontweight="bold", pad=12)
    plt.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    
    print(f"Manhattan plot saved to: {output_path}")
    return df_plot


def export_top_biomarkers(
    snp_meta: pd.DataFrame,
    scores: np.ndarray,
    output_path: str = "results/top_biomarkers.csv",
    top_k: int = 50
) -> pd.DataFrame:
    """Exports top-K prioritized candidate SNPs."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = snp_meta.copy()
    df["association_score"] = scores
    top_df = df.sort_values("association_score", ascending=False).head(top_k).reset_index(drop=True)
    top_df.to_csv(output_path, index=False)
    print(f"Top {top_k} biomarkers saved to: {output_path}")
    return top_df


def plot_kinship_heatmap(
    G: np.ndarray,
    output_path: str = "results/figures/kinship_heatmap.png"
):
    """Plots and saves the VanRaden Genomic Relationship Matrix heatmap."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(9, 7), dpi=300)
    sns.heatmap(G, cmap="viridis", cbar_kws={"label": "Kinship Coefficient"})
    plt.title("VanRaden Genomic Relationship Matrix (GRM) Heatmap (N=93)", fontsize=13, fontweight="bold")
    plt.xlabel("Cassava Genotypes", fontsize=11)
    plt.ylabel("Cassava Genotypes", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Kinship heatmap saved to: {output_path}")

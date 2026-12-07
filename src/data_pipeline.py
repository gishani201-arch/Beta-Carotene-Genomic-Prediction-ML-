"""
Data Engineering Pipeline for Genomic Prediction of Beta-Carotene Yield
========================================================================
Parses HapMap genotype file, encodes alleles to discrete dosages {0, 1, 2},
performs quality control (Call Rate >= 0.80, MAF >= 0.05), mean imputation,
computes the VanRaden Genomic Relationship Matrix (GRM), and aligns with
phenotypic chromatography measurements.
Automatically downloads raw data from Zenodo if not present.
"""

import os
import time
import requests
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

ZENODO_PHENO_URL = "https://zenodo.org/api/records/21702898/files/Phenoypic_data.csv/content"
ZENODO_HAPMAP_URL = "https://zenodo.org/api/records/21702898/files/Report_DCas24-3007_SNP_HapMap.csv/content"


def ensure_raw_data_downloaded(raw_dir: str = RAW_DIR):
    """Downloads Zenodo dataset files if not already present."""
    os.makedirs(raw_dir, exist_ok=True)
    pheno_path = os.path.join(raw_dir, "Phenoypic_data.csv")
    hapmap_path = os.path.join(raw_dir, "Report_DCas24-3007_SNP_HapMap.csv")

    if not os.path.exists(pheno_path):
        print(f"Downloading Phenoypic_data.csv from Zenodo...")
        r = requests.get(ZENODO_PHENO_URL, timeout=30)
        with open(pheno_path, "wb") as f:
            f.write(r.content)
        print(f"Saved: {pheno_path}")

    if not os.path.exists(hapmap_path):
        print(f"Downloading Report_DCas24-3007_SNP_HapMap.csv from Zenodo (20.7 MB)...")
        r = requests.get(ZENODO_HAPMAP_URL, stream=True, timeout=60)
        with open(hapmap_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        print(f"Saved: {hapmap_path}")


def normalize_sample_id(sample_id: str) -> str:
    """Normalize sample IDs (e.g., CAS01 -> CAS1, CAS1 -> CAS1) for robust alignment."""
    sample_id = str(sample_id).strip().upper()
    if sample_id.startswith("CAS"):
        num_part = sample_id[3:]
        if num_part.isdigit():
            return f"CAS{int(num_part)}"
    return sample_id


def load_phenotype_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="latin1")
    df = df.dropna(subset=["Genotype ID"]).copy()
    df["norm_id"] = df["Genotype ID"].apply(normalize_sample_id)

    target_col = None
    for col in df.columns:
        if "ppm" in col.lower() or "g/g" in col.lower():
            target_col = col
            break
    if target_col is None:
        target_col = "Beta carotene (mg/100g)"
        df["beta_carotene_ug_g"] = df[target_col] * 10.0
    else:
        df["beta_carotene_ug_g"] = df[target_col].astype(float)

    color_col = [c for c in df.columns if "color" in c.lower() or "flesh" in c.lower()]
    if color_col:
        df["flesh_color"] = df[color_col[0]].astype(float)
    else:
        df["flesh_color"] = np.nan

    df = df[["Genotype ID", "norm_id", "beta_carotene_ug_g", "flesh_color"]]
    return df


def parse_and_filter_hapmap(
    hapmap_path: str,
    target_sample_ids: list,
    call_rate_threshold: float = 0.80,
    maf_threshold: float = 0.05
) -> Tuple[np.ndarray, pd.DataFrame, list]:
    t0 = time.time()
    df_raw = pd.read_csv(hapmap_path, encoding="latin1")
    raw_sample_cols = df_raw.columns[11:]

    col_norm_map = {c: normalize_sample_id(c) for c in raw_sample_cols}
    valid_cols = [c for c in raw_sample_cols if col_norm_map[c] in target_sample_ids]
    aligned_samples = [col_norm_map[c] for c in valid_cols]

    alleles_split = df_raw["alleles"].astype(str).str.split("/", expand=True)
    a1 = alleles_split[0].values
    a2 = alleles_split[1].values

    ref_homo = a1 + a1
    het1 = a1 + a2
    het2 = a2 + a1
    alt_homo = a2 + a2

    data_matrix = df_raw[valid_cols].values
    num_snps, num_samples = data_matrix.shape
    encoded = np.full((num_snps, num_samples), np.nan, dtype=np.float32)

    for j in range(num_samples):
        col_vals = data_matrix[:, j]
        encoded[col_vals == ref_homo, j] = 0.0
        encoded[(col_vals == het1) | (col_vals == het2), j] = 1.0
        encoded[col_vals == alt_homo, j] = 2.0

    missing_rate = np.mean(np.isnan(encoded), axis=1)
    call_rate = 1.0 - missing_rate
    call_rate_mask = call_rate >= call_rate_threshold

    encoded_qc = encoded[call_rate_mask, :]
    df_qc = df_raw.iloc[call_rate_mask].copy().reset_index(drop=True)
    call_rate_qc = call_rate[call_rate_mask]

    locus_means = np.nanmean(encoded_qc, axis=1, keepdims=True)
    nan_mask = np.isnan(encoded_qc)
    encoded_qc[nan_mask] = np.take(locus_means, np.where(nan_mask)[0])

    p_i = np.mean(encoded_qc, axis=1) / 2.0
    maf = np.minimum(p_i, 1.0 - p_i)
    maf_mask = maf >= maf_threshold

    final_encoded = encoded_qc[maf_mask, :]
    final_df = df_qc.iloc[maf_mask].copy().reset_index(drop=True)
    final_maf = maf[maf_mask]
    final_call_rate = call_rate_qc[maf_mask]

    snp_meta = pd.DataFrame({
        "snp_id": final_df["rs#"],
        "chrom": final_df["chrom"],
        "pos": final_df["pos"],
        "alleles": final_df["alleles"],
        "maf": final_maf,
        "call_rate": final_call_rate
    })

    X = final_encoded.T

    print(f"Genotype QC Complete in {time.time() - t0:.2f}s:")
    print(f"  Raw SNPs: {num_snps}")
    print(f"  Passed Call Rate (>= {call_rate_threshold}): {len(encoded_qc)}")
    print(f"  Passed MAF (>= {maf_threshold}): {X.shape[1]}")
    print(f"  Final Genotype Matrix Shape: {X.shape} (Samples x SNPs)")

    return X, snp_meta, aligned_samples


def compute_vanraden_grm(X: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    N, P = X.shape
    p = np.mean(X, axis=0) / 2.0
    Z = X - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom == 0:
        denom = 1.0
    G = np.dot(Z, Z.T) / denom
    G_reg = (1.0 - shrinkage) * G + shrinkage * np.eye(N, dtype=np.float32)
    return G_reg


def run_data_pipeline(
    raw_dir: str = RAW_DIR,
    processed_dir: str = PROCESSED_DIR,
    call_rate_thresh: float = 0.80,
    maf_thresh: float = 0.05
) -> Dict[str, Any]:
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    ensure_raw_data_downloaded(raw_dir)

    pheno_file = os.path.join(raw_dir, "Phenoypic_data.csv")
    hapmap_file = os.path.join(raw_dir, "Report_DCas24-3007_SNP_HapMap.csv")

    print("Step 1: Loading phenotype data...")
    df_pheno = load_phenotype_data(pheno_file)
    target_ids = set(df_pheno["norm_id"].tolist())

    print("Step 2: Parsing HapMap & performing QC...")
    X, snp_meta, aligned_samples = parse_and_filter_hapmap(
        hapmap_file,
        target_sample_ids=target_ids,
        call_rate_threshold=call_rate_thresh,
        maf_threshold=maf_thresh
    )

    sample_to_idx = {s: i for i, s in enumerate(aligned_samples)}
    df_pheno["matrix_idx"] = df_pheno["norm_id"].map(sample_to_idx)
    df_pheno_aligned = df_pheno.dropna(subset=["matrix_idx"]).sort_values("matrix_idx").reset_index(drop=True)

    print("Step 3: Computing VanRaden GRM...")
    G = compute_vanraden_grm(X)

    print("Step 4: Saving processed data...")
    np.save(os.path.join(processed_dir, "X_genotypes.npy"), X)
    np.save(os.path.join(processed_dir, "kinship_matrix.npy"), G)
    df_pheno_aligned.to_csv(os.path.join(processed_dir, "y_phenotype.csv"), index=False)
    snp_meta.to_csv(os.path.join(processed_dir, "snp_metadata.csv"), index=False)

    print(f"Data pipeline finished. Processed matrices saved to '{processed_dir}'.")
    return {
        "X": X,
        "y": df_pheno_aligned["beta_carotene_ug_g"].values,
        "color": df_pheno_aligned["flesh_color"].values,
        "G": G,
        "snp_meta": snp_meta,
        "samples": aligned_samples
    }


if __name__ == "__main__":
    run_data_pipeline()

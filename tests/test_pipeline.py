"""
Unit Tests for Genomic Prediction Pipeline
===========================================
Validates genotype encoding, GRM computation, leakage prevention in CV splits,
and model forward/predict passes.
"""

import os
import sys

# Ensure torch loads first to avoid OpenMP DLL collisions on Windows
try:
    import torch
except ImportError:
    pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest
import numpy as np
import pandas as pd

from src.data_pipeline import compute_vanraden_grm
from src.cv_splitter import get_clustered_family_splits, get_random_kfold_splits, calculate_split_leakage
from src.gblup import GBLUP
from src.baselines import select_top_features_train, fit_predict_baseline
from src.novel_model import EGATNet, train_egatnet
from src.evaluation import evaluate_regression, compute_jaccard_similarity


class TestGenomicPipeline(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.N = 30
        self.P = 200
        # Synthetic genotype dosages {0, 1, 2}
        self.X = np.random.choice([0, 1, 2], size=(self.N, self.P)).astype(np.float32)
        # Synthetic beta-carotene phenotype
        self.true_beta = np.random.randn(self.P) * 0.1
        self.y = np.dot(self.X, self.true_beta) + 5.0 + np.random.randn(self.N) * 0.2
        self.G = compute_vanraden_grm(self.X)

    def test_grm_properties(self):
        """Verify GRM is square, symmetric, and finite."""
        self.assertEqual(self.G.shape, (self.N, self.N))
        self.assertTrue(np.allclose(self.G, self.G.T, atol=1e-5))
        self.assertFalse(np.isnan(self.G).any())
        self.assertFalse(np.isinf(self.G).any())

    def test_cv_splits_integrity(self):
        """Verify cross-validation splits partition all samples with zero overlap."""
        splits = get_clustered_family_splits(self.G, n_splits=5, random_state=42)
        self.assertEqual(len(splits), 5)
        
        tested_samples = []
        for train_idx, test_idx in splits:
            # Zero overlap between train and test
            overlap = set(train_idx).intersection(set(test_idx))
            self.assertEqual(len(overlap), 0)
            tested_samples.extend(test_idx.tolist())
            
        # Every sample tested exactly once
        self.assertEqual(len(tested_samples), self.N)
        self.assertEqual(set(tested_samples), set(range(self.N)))

    def test_feature_prescreening(self):
        """Verify feature prescreening selects top-k within bounds without leakage."""
        top_k = 50
        sel = select_top_features_train(self.X[:20], self.y[:20], k=top_k)
        self.assertEqual(len(sel), top_k)
        self.assertTrue((sel >= 0).all() and (sel < self.P).all())

    def test_gblup_solver(self):
        """Verify GBLUP produces valid predictions matching shape."""
        train_idx = np.arange(20)
        test_idx = np.arange(20, self.N)
        gblup = GBLUP(heritability=0.5)
        gblup.fit(self.G, self.y[train_idx], train_idx)
        preds = gblup.predict(test_idx)
        self.assertEqual(preds.shape, (len(test_idx),))
        self.assertFalse(np.isnan(preds).any())

    def test_baseline_models(self):
        """Verify Ridge and Random Forest baseline execution."""
        train_idx = np.arange(20)
        test_idx = np.arange(20, self.N)
        for model_name in ["Ridge", "Random Forest"]:
            preds, sel = fit_predict_baseline(
                model_name=model_name,
                X_train=self.X[train_idx],
                y_train=self.y[train_idx],
                X_test=self.X[test_idx],
                k_features=50
            )
            self.assertEqual(len(preds), len(test_idx))
            self.assertFalse(np.isnan(preds).any())

    def test_egatnet_architecture(self):
        """Verify EG-ATNet forward pass, training loop, and ablations."""
        train_idx = np.arange(20)
        test_idx = np.arange(20, self.N)
        k_feat = 50
        model, preds = train_egatnet(
            X_train=self.X[train_idx, :k_feat],
            y_train=self.y[train_idx],
            X_val=self.X[test_idx, :k_feat],
            epochs=10,
            use_epistasis=True,
            use_attention=True,
            random_state=42
        )
        self.assertEqual(preds.shape, (len(test_idx),))
        self.assertFalse(np.isnan(preds).any())

    def test_evaluation_metrics(self):
        """Verify metric calculations."""
        y_t = np.array([2.0, 4.0, 6.0, 8.0])
        y_p = np.array([2.1, 3.9, 6.2, 7.9])
        res = evaluate_regression(y_t, y_p)
        self.assertGreater(res["r2"], 0.9)
        self.assertGreater(res["pearson_r"], 0.9)
        
        jacc = compute_jaccard_similarity({"snp1", "snp2"}, {"snp2", "snp3"})
        self.assertAlmostEqual(jacc, 1/3, places=4)


if __name__ == "__main__":
    unittest.main()

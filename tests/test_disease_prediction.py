"""
Unit Tests for Disease Prediction Engine
========================================
Validates both the Clinical VAD/Xerophthalmia Classifier and the
Crop Genomic CBSD Viral Disease Model.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.disease_prediction import (
    generate_clinical_cohort_data,
    ClinicalDiseasePredictor,
    train_crop_disease_model,
    DISEASE_CLASSES
)


class TestDiseasePredictionEngine(unittest.TestCase):
    def setUp(self):
        self.df_cohort = generate_clinical_cohort_data(n_samples=200, random_state=42)
        self.predictor = ClinicalDiseasePredictor(n_estimators=30, random_state=42)
        
    def test_cohort_generation(self):
        """Verify clinical cohort schema and bounds."""
        self.assertEqual(len(self.df_cohort), 200)
        self.assertTrue((self.df_cohort["disease_stage"] >= 0).all())
        self.assertTrue((self.df_cohort["disease_stage"] <= 4).all())
        self.assertTrue((self.df_cohort["serum_beta_carotene_umol"] > 0).all())
        
    def test_clinical_model_training_and_inference(self):
        """Verify clinical classifier fits and performs realistic predictions."""
        metrics = self.predictor.fit(self.df_cohort)
        self.assertIn("accuracy", metrics)
        self.assertGreater(metrics["accuracy"], 0.80)
        
        # Test individual patient inference (Severely depleted patient)
        patient_severe = self.predictor.predict_patient(
            age=3.5,
            gender=0,
            dietary_beta_carotene_ug=150.0,
            fat_intake_level=1,
            serum_beta_carotene_umol=0.08,
            night_blindness=1,
            conjunctival_dryness=1,
            bitot_spots=1,
            recurrent_infections=1
        )
        self.assertIn(patient_severe["predicted_diagnosis"], DISEASE_CLASSES)
        self.assertGreater(patient_severe["severity_score"], 50.0)
        self.assertGreater(patient_severe["prescription_g_day"], 250.0)
        
        # Test individual patient inference (Healthy well-nourished patient)
        patient_healthy = self.predictor.predict_patient(
            age=25.0,
            gender=1,
            dietary_beta_carotene_ug=4500.0,
            fat_intake_level=3,
            serum_beta_carotene_umol=1.45,
            night_blindness=0,
            conjunctival_dryness=0,
            bitot_spots=0,
            recurrent_infections=0
        )
        self.assertEqual(patient_healthy["predicted_class_idx"], 0)
        self.assertLess(patient_healthy["severity_score"], 20.0)
        
    def test_crop_disease_model(self):
        """Verify genomic multi-trait plant disease prediction."""
        N, P = 30, 600
        X_mock = np.random.choice([0, 1, 2], size=(N, P)).astype(np.float32)
        df_pheno_mock = pd.DataFrame({
            "Genotype ID": [f"CAS{i}" for i in range(N)],
            "beta_carotene_ug_g": np.random.uniform(1.0, 9.0, size=N)
        })
        model, df_dual = train_crop_disease_model(X_mock, df_pheno_mock, random_state=42)
        self.assertEqual(len(df_dual), N)
        self.assertIn("cbsd_severity_score", df_dual.columns)
        self.assertIn("dual_selection_index", df_dual.columns)
        self.assertIn("is_elite_dual_target", df_dual.columns)


if __name__ == "__main__":
    unittest.main()

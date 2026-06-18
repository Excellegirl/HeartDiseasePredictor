"""
System-Wide Integration and Unit Testing Framework.
Validates processing features, network dimensions, and explanation layers.
"""
import unittest
import numpy as np
import pandas as pd
from feature_engineering.advanced_features import ClinicalFeatureEngineer
from explainability.clinical_reasoning_layer import MedicalReasoningEngine


class CoreComponentIntegrationTests(unittest.TestCase):
    def setUp(self):
        """Initializes baseline evaluation parameters before each test run."""
        self.engineer = ClinicalFeatureEngineer()
        self.reasoner = MedicalReasoningEngine()

        self.test_profile = pd.DataFrame({
            'BMI': [24.0, 32.0],
            'HighBP': [0, 1],
            'HighChol': [0, 1],
            'Smoker': [0, 1],
            'Stroke': [0, 0],
            'Diabetes': [0, 0]
        })

    def test_feature_engineering_shapes_and_values(self):
        """Validates that engineered features calculate interaction terms correctly."""
        processed_df = self.engineer.compute_engineered_metrics(self.test_profile)

        # Verify columns are added properly
        self.assertIn('BMI_BP_Interaction', processed_df.columns)
        self.assertIn('Health_Risk_Score', processed_df.columns)

        # Verify specific calculation values
        self.assertEqual(processed_df.loc[0, 'BMI_BP_Interaction'], 0.0)
        self.assertEqual(processed_df.loc[1, 'BMI_BP_Interaction'], 32.0)
        self.assertEqual(processed_df.loc[1, 'Health_Risk_Score'], 3.0)

    def test_medical_reasoning_bounds(self):
        """Validates that clinical probabilities map to the correct risk categories."""
        high_risk_profile = self.reasoner.synthesize_interpretation_profile(0.85)
        low_risk_profile = self.reasoner.synthesize_interpretation_profile(0.20)

        self.assertEqual(high_risk_profile['Risk_Category'], "Severe Cardiovascular Risk")
        self.assertEqual(low_risk_profile['Risk_Category'], "Low Cardiovascular Risk Profile")
        self.assertEqual(high_risk_profile['Confidence_Level'], "Strong")


if __name__ == "__main__":
    unittest.main()
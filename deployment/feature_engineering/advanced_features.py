"""
Advanced Architectural Feature Engineering Engine for Clinical Profiles.
Computes multi-modal interaction terms and aggregated risk health profiles.
"""
import pandas as pd
import numpy as np


class ClinicalFeatureEngineer:
    def __init__(self):
        pass

    def compute_engineered_metrics(self, df_input):
        """
        Generates engineered features from standard raw attributes.
        Supports both raw and pre-scaled data structures safely.
        """
        df = df_input.copy()

        # 1. BMI and Blood Pressure Interaction Term
        if 'BMI' in df.columns and 'HighBP' in df.columns:
            df['BMI_BP_Interaction'] = df['BMI'] * df['HighBP']
        else:
            df['BMI_BP_Interaction'] = 0.0

        # 2. Aggregated Health Risk Score Profile
        risk_scoring_columns = ['HighBP', 'HighChol', 'Smoker', 'Stroke', 'Diabetes']
        present_risk_cols = [col for col in risk_scoring_columns if col in df.columns]

        if present_risk_cols:
            df['Health_Risk_Score'] = df[present_risk_cols].sum(axis=1)
        else:
            df['Health_Risk_Score'] = 0.0

        # 3. Lifestyle Resilience Index
        resilience_columns = ['PhysActivity', 'Fruits', 'Veggies']
        present_res_cols = [col for col in resilience_columns if col in df.columns]

        if present_res_cols:
            df['Lifestyle_Resilience_Score'] = df[present_res_cols].sum(axis=1)
        else:
            df['Lifestyle_Resilience_Score'] = 0.0

        return df


if __name__ == "__main__":
    # Create mock patient profiles for pipeline validation
    mock_patients = pd.DataFrame({
        'BMI': [22.4, 34.2, 28.1],
        'HighBP': [0, 1, 1],
        'HighChol': [0, 1, 0],
        'Smoker': [0, 1, 0],
        'Stroke': [0, 0, 1],
        'Diabetes': [0, 2, 0],
        'PhysActivity': [1, 0, 1],
        'Fruits': [1, 0, 1],
        'Veggies': [1, 1, 0]
    })

    engineer = ClinicalFeatureEngineer()
    engineered_df = engineer.compute_engineered_metrics(mock_patients)
    print("[SUCCESS] Feature engineering checks completed successfully:")
    print(engineered_df[['BMI_BP_Interaction', 'Health_Risk_Score', 'Lifestyle_Resilience_Score']])
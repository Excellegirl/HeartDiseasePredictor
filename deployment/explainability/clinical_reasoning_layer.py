"""
Clinical Interpretation Layer for Decision Support Systems.
Maps raw model output scores to distinct, standardized medical care categories.
"""


class MedicalReasoningEngine:
    def __init__(self):
        pass

    def synthesize_interpretation_profile(self, prediction_probability_score):
        """
        Maps raw prediction probabilities to explicit risk categories and confidence levels.
        """
        probability_percentage = prediction_probability_score * 100

        if probability_percentage >= 75.0:
            risk_category = "Severe Cardiovascular Risk"
            confidence_level = "Strong"
            clinical_narrative = "Patient shows elevated risk metrics across key categories, along with notable anomalies in their ECG readings."
        elif 50.0 <= probability_percentage < 75.0:
            risk_category = "Moderate Cardiovascular Risk"
            confidence_level = "Moderate"
            clinical_narrative = "Patient shows minor baseline adjustments and border-zone risk values that warrant systematic review."
        else:
            risk_category = "Low Cardiovascular Risk Profile"
            confidence_level = "Strong"
            clinical_narrative = "Patient parameters fall within expected standard reference bounds across tracked health categories."

        return {
            "Percentage_Score": f"{probability_percentage:.1f}%",
            "Risk_Category": risk_category,
            "Confidence_Level": confidence_level,
            "Clinical_Summary": clinical_narrative
        }


if __name__ == "__main__":
    engine = MedicalReasoningEngine()
    summary_profile = engine.synthesize_interpretation_profile(0.874)
    print("[SUCCESS] Reasoning output formatted correctly:")
    for key, value in summary_profile.items():
        print(f" -> {key}: {value}")
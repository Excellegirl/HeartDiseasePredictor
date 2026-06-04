"""
Diagnostic Model Evaluation Pipeline.
Computes and reports ROC-AUC, classification matrices, and performance summaries.
"""
import os
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix


class ClinicalEvaluationEngine:
    def __init__(self):
        pass

    def evaluate_model_predictions(self, true_labels, prediction_probabilities, output_file_path=None):
        """
        Runs validation checks against target labels and saves performance logs.
        """
        # Convert continuous probabilities into binary metrics using a standard 0.5 threshold
        binary_predictions = (prediction_probabilities >= 0.5).astype(int)

        auc_score = roc_auc_score(true_labels, prediction_probabilities)
        conf_matrix = confusion_matrix(true_labels, binary_predictions)
        report_text = classification_report(true_labels, binary_predictions, target_names=['Low Risk', 'High Risk'])

        evaluation_digest = f"""=========================================================
SYSTEM DIAGNOSTIC VALIDATION SUMMARY
=========================================================
Area Under Receiver Operating Characteristic (ROC-AUC): {auc_score:.4f}

Confusion Matrix Layout:
True Negatives (TN): {conf_matrix[0][0]} | False Positives (FP): {conf_matrix[0][1]}
False Negatives (FN): {conf_matrix[1][0]} | True Positives (TP): {conf_matrix[1][1]}

Detailed Performance Report:
{report_text}
========================================================="""

        print(evaluation_digest)

        if output_file_path:
            os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
            with open(output_file_path, 'w', encoding='utf-8') as writer:
                writer.write(evaluation_digest)
            print(f"[SUCCESS] Evaluation summary saved to: {output_file_path}")

        return auc_score, conf_matrix


if __name__ == "__main__":
    # Verify reporting formatting with mock evaluation outputs
    mock_true = np.array([0, 0, 1, 1, 0, 1])
    mock_preds = np.array([0.12, 0.45, 0.88, 0.65, 0.22, 0.31])

    evaluator = ClinicalEvaluationEngine()
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    test_log = os.path.join(project_root, "outputs", "evaluation_report.txt")

    evaluator.evaluate_model_predictions(mock_true, mock_preds, output_file_path=test_log)
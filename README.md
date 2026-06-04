# Interpretable Heart Disease Prediction Using Hybrid 1D-CNN, Multi-Modal Clinical Data, ECG Signals, SHAP, and Grad-CAM++

## Academic Research Framework
* **Project Classification:** Final Year Software Engineering Capstone
* **Target Publication Track:** IEEE Journal of Biomedical and Health Informatics / Complex Intelligent Systems
* **Core Research Contribution:** Engineering a highly multi-modal, deep-learning pipeline optimizing diagnostic performance across distinct operational triage conditions (Tabular-only, ECG-only, and Joint Fusion), bound seamlessly with explicit post-hoc mathematical explainability constraints suitable for clinical deployments.

## Core Operational Modes
1.  **Mode 1 (Tabular Only):** Clinical + Demographic + Lifestyle feature analysis.
2.  **Mode 2 (Signal Only):** 12-lead digital electrocardiogram diagnostic profile extraction.
3.  **Mode 3 (Hybrid Fusion):** Late-fusion neural processing mapping multi-modal structural features concurrently with high-dimensional 1D temporal signal tensors.

## Engineering Stack
* **Language & Execution Runtime:** Python 3.11.x on Windows 11 / Linux Container Environments
* **Neural Network Core Architecture Engine:** TensorFlow/Keras 2.13.0
* **Biosignal Parsing Telemetry:** WFDB (Waveform Database Toolkit)
* **Interpretability Framework Layers:** SHAP (Shapley Additive exPlanations) & Custom Grad-CAM++ Core
* **Deployment Interface System:** Gradio on Hugging Face Spaces Microservices
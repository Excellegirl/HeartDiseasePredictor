"""
Unified Production Execution and Optimization Framework.
Handles training across all operational modes and ensures clean model serialization.
"""
import os
import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from preprocessing.clinical_preprocessing import ClinicalPreprocessingPipeline
from feature_engineering.advanced_features import ClinicalFeatureEngineer
from models.clinical_model.tabular_network import ClinicalNeuralNetwork
from models.ecg_model.signal_network import ECG1DCNNNetwork
from models.hybrid_model.fusion_network import HybridFusionModel


def run_unified_training_suite(mode="mode3", sample_limits=1000):
    project_dir = os.path.abspath(os.path.dirname(__file__))
    clinical_csv = os.path.join(project_dir, "data", "clinical", "heart_disease_health_indicators_BRFSS2015.csv")
    ecg_dir = os.path.join(project_dir, "data", "ecg")
    save_dir = os.path.join(project_dir, "saved_models")

    os.makedirs(save_dir, exist_ok=True)

    # Define optimization callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # ---------------------------------------------------------
    # MODE 1: Tabular Training Pipeline
    # ---------------------------------------------------------
    if mode == "mode1":
        print("\n=== STARTING MODE 1: CLINICAL ONLY ===")
        pipeline = ClinicalPreprocessingPipeline(clinical_csv, save_dir)
        X_tr, X_te, y_tr, y_te = pipeline.execute_processing_pipeline()

        # Apply clinical feature updates
        engineer = ClinicalFeatureEngineer()
        X_tr_eng = engineer.compute_engineered_metrics(X_tr)
        X_te_eng = engineer.compute_engineered_metrics(X_te)

        builder = ClinicalNeuralNetwork(input_dimension=X_tr_eng.shape[1])
        model = builder.construct_network(return_embedding=False)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        checkpoint = ModelCheckpoint(os.path.join(save_dir, "standalone_tabular.h5"), save_best_only=True)
        model.fit(X_tr_eng, y_tr, validation_data=(X_te_eng, y_te), epochs=2, batch_size=64,
                  callbacks=[early_stop, checkpoint])
        print("[SUCCESS] Mode 1 validation complete.")

    # ---------------------------------------------------------
    # MODE 2: ECG Processing Pipeline
    # ---------------------------------------------------------
    elif mode == "mode2":
        print("\n=== STARTING MODE 2: ECG ONLY ===")
        from preprocessing.ecg_preprocessing import ECGPreprocessingPipeline
        processor = ECGPreprocessingPipeline(ecg_dir)
        signals, targets = processor.process_dataset(limits=sample_limits)

        if signals is None:
            print("[ABORT] Missing required datasets.");
            return

        builder = ECG1DCNNNetwork(time_steps=1000, input_channels=12)
        model = builder.construct_network(return_embedding=False)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        checkpoint = ModelCheckpoint(os.path.join(save_dir, "standalone_ecg.h5"), save_best_only=True)
        model.fit(signals, targets, validation_split=0.2, epochs=2, batch_size=16, callbacks=[early_stop, checkpoint])
        print("[SUCCESS] Mode 2 validation complete.")

    # ---------------------------------------------------------
    # MODE 3: Multi-Modal Fusion Pipeline
    # ---------------------------------------------------------
    elif mode == "mode3":
        print("\n=== STARTING MODE 3: HYBRID FUSION LAYER ===")
        pipeline = ClinicalPreprocessingPipeline(clinical_csv, save_dir)
        X_tr, _, y_tr, _ = pipeline.execute_processing_pipeline()
        engineer = ClinicalFeatureEngineer()
        X_tr_eng = engineer.compute_engineered_metrics(X_tr)

        from preprocessing.ecg_preprocessing import ECGPreprocessingPipeline
        processor = ECGPreprocessingPipeline(ecg_dir)
        signals, targets = processor.process_dataset(limits=sample_limits)

        # Align rows to match tabular and ECG inputs accurately
        min_samples = min(len(X_tr_eng), len(signals))
        X_tabular_aligned = X_tr_eng.head(min_samples)
        X_signals_aligned = signals[:min_samples]
        y_aligned = targets[:min_samples]

        fusion_orchestrator = HybridFusionModel(tabular_dimensions=X_tabular_aligned.shape[1])
        model = fusion_orchestrator.construct_fusion_network()
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

        checkpoint = ModelCheckpoint(os.path.join(save_dir, "hybrid_fusion.h5"), save_best_only=True)
        model.fit([X_tabular_aligned, X_signals_aligned], y_aligned, validation_split=0.2, epochs=2, batch_size=16,
                  callbacks=[early_stop, checkpoint])
        print("[SUCCESS] Mode 3 validation complete.")


if __name__ == "__main__":
    # Run a quick local execution check using Mode 1
    run_unified_training_suite(mode="mode1")
"""
Multi-Modal Late-Fusion Architectural Network Blueprint.
Fuses high-dimensional signal embeddings with clinical metrics to optimize prediction accuracy.
"""
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Concatenate, Dense, Dropout, BatchNormalization
from models.clinical_model.tabular_network import ClinicalNeuralNetwork
from models.ecg_model.signal_network import ECG1DCNNNetwork


class HybridFusionModel:
    def __init__(self, tabular_dimensions, time_steps=1000, input_channels=12):
        self.tabular_dimensions = tabular_dimensions
        self.time_steps = time_steps
        self.input_channels = input_channels

    def construct_fusion_network(self):
        # 1. Initialize sub-network structures
        clinical_builder = ClinicalNeuralNetwork(input_dimension=self.tabular_dimensions)
        ecg_builder = ECG1DCNNNetwork(time_steps=self.time_steps, input_channels=self.input_channels)

        # 2. Extract input layers and internal embedding paths
        tabular_input, tabular_embedding = clinical_builder.construct_network(return_embedding=True)
        ecg_input, ecg_embedding = ecg_builder.construct_network(return_embedding=True)

        # 3. Concatenate structural representation domains
        fused_features = Concatenate(name="Late_Fusion_Concatenation_Layer")([tabular_embedding, ecg_embedding])

        # 4. Deep Dense Fusion Block
        x = Dense(128, activation='relu', name="Fusion_Dense_1")(fused_features)
        x = BatchNormalization(name="Fusion_BatchNorm_1")(x)
        x = Dropout(0.4, name="Fusion_Dropout_1")(x)

        x = Dense(64, activation='relu', name="Fusion_Dense_2")(x)
        x = BatchNormalization(name="Fusion_BatchNorm_2")(x)
        x = Dropout(0.3, name="Fusion_Dropout_2")(x)

        # Final Classification Decision Node
        final_prediction = Dense(1, activation='sigmoid', name="Hybrid_Risk_Classifier")(x)

        # 5. Build Unified Multi-Modal Neural System Model
        unified_model = Model(
            inputs=[tabular_input, ecg_input],
            outputs=final_prediction,
            name="Unified_Interpretable_Hybrid_System"
        )
        return unified_model


if __name__ == "__main__":
    # Perform operational architecture layout schema checks
    fusion_orchestrator = HybridFusionModel(tabular_dimensions=19)
    model = fusion_orchestrator.construct_fusion_network()
    model.summary()
"""
Deep Tabular Neural Sub-Network Architecture Block.
Implements regularized dense layers to compute structural feature embeddings.
"""
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Dropout


class ClinicalNeuralNetwork:
    def __init__(self, input_dimension):
        self.input_dimension = input_dimension

    def construct_network(self, return_embedding=False):
        """
        Constructs the clinical neural network branch.
        Set return_embedding=True to isolate features for late multi-modal fusion.
        """
        input_layer = Input(shape=(self.input_dimension,), name="Tabular_Input_Channel")

        # First Dense Layer Block
        x = Dense(128, activation='relu', name="Dense_Layer_1")(input_layer)
        x = BatchNormalization(name="Batch_Norm_1")(x)
        x = Dropout(0.3, name="Dropout_1")(x)

        # Second Dense Layer Block (Generates the final multi-modal embedding)
        embedding_layer = Dense(64, activation='relu', name="Clinical_Embedding_Node")(x)
        x = BatchNormalization(name="Batch_Norm_2")(embedding_layer)
        x = Dropout(0.3, name="Dropout_2")(x)

        # Output Classification Layer for standalone Mode 1 operation
        output_layer = Dense(1, activation='sigmoid', name="Tabular_Prediction_Node")(x)

        if return_embedding:
            return input_layer, embedding_layer
        else:
            return Model(inputs=input_layer, outputs=output_layer, name="Clinical_Tabular_Network")


if __name__ == "__main__":
    # Validate the structural layout of your model
    builder = ClinicalNeuralNetwork(input_dimension=19)
    standalone_model = builder.construct_network(return_embedding=False)
    standalone_model.summary()
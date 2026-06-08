"""
1D Convolutional Neural Network Architecture for Multi-Lead ECG Processing.
Designed to ingest high-resolution biological signals and output diagnostic classifications.
"""
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, MaxPooling1D, GlobalAveragePooling1D, Dense, \
    Dropout


class ECG1DCNNNetwork:
    def __init__(self, time_steps=1000, input_channels=12):
        self.time_steps = time_steps
        self.input_channels = input_channels

    def construct_network(self, return_embedding=False):
        """
        Constructs the 1D-CNN signal processing branch.
        Set return_embedding=True to route outputs into late multi-modal fusion networks.
        """
        input_layer = Input(shape=(self.time_steps, self.input_channels), name="ECG_Signal_Input")

        # Convolutional Block 1
        x = Conv1D(filters=32, kernel_size=7, padding='same', activation='relu', name="Conv1D_Block_1")(input_layer)
        x = BatchNormalization(name="ECG_BatchNorm_1")(x)
        x = MaxPooling1D(pool_size=2, name="ECG_MaxPool_1")(x)

        # Convolutional Block 2
        x = Conv1D(filters=64, kernel_size=5, padding='same', activation='relu', name="Conv1D_Block_2")(x)
        x = BatchNormalization(name="ECG_BatchNorm_2")(x)
        x = MaxPooling1D(pool_size=2, name="ECG_MaxPool_2")(x)

        # Convolutional Block 3
        x = Conv1D(filters=128, kernel_size=3, padding='same', activation='relu', name="Conv1D_Block_3")(x)
        x = BatchNormalization(name="ECG_BatchNorm_3")(x)

        # Global Pooling and Feature Reduction
        x = GlobalAveragePooling1D(name="ECG_Global_Average_Pooling")(x)

        # Fully Connected Feature Extraction Layer
        embedding_layer = Dense(128, activation='relu', name="ECG_Embedding_Node")(x)
        x = Dropout(0.4, name="ECG_Dropout_Final")(embedding_layer)

        # Output Classification Layer for standalone Mode 2 operation
        output_layer = Dense(1, activation='sigmoid', name="ECG_Prediction_Node")(x)

        if return_embedding:
            return input_layer, embedding_layer
        else:
            return Model(inputs=input_layer, outputs=output_layer, name="ECG_Signal_CNN_Network")


if __name__ == "__main__":
    # Validate the network's structural design
    builder = ECG1DCNNNetwork()
    standalone_model = builder.construct_network(return_embedding=False)
    standalone_model.summary()
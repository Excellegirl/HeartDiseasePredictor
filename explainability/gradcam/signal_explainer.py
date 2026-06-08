"""
Advanced 1D Grad-CAM++ Feature Localization Engine.
Analyzes internal convolutional activations to identify structural anomalies in 12-lead ECG signals.
"""
import tensorflow as tf
import numpy as np


class SignalGradCAMPlusPlus:
    def __init__(self, trained_fusion_model, target_convolutional_layer_name):
        self.model = trained_fusion_model
        self.layer_name = target_convolutional_layer_name

    def compute_activation_heatmap(self, input_signal_tensor):
        """
        Calculates Grad-CAM++ heatmaps to track structural anomalies across ECG segments.
        Supports multi-lead signal inputs.
        """
        # Isolate the target convolutional layer inside our sub-network layout
        grad_model = tf.keras.models.Model(
            inputs=[self.model.get_layer("ECG_Signal_Input").input],
            outputs=[self.model.get_layer(self.layer_name).output, self.model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, final_predictions = grad_model(input_signal_tensor)
            loss_value = final_predictions[:, 0]

        # Extract gradients relative to the target convolutional activation space
        gradients = tape.gradient(loss_value, conv_outputs)

        # Calculate positive first derivatives to capture risk-increasing trends
        first_derivatives = tf.exp(loss_value)[:, tf.newaxis, tf.newaxis] * gradients
        second_derivatives = first_derivatives * gradients
        third_derivatives = second_derivatives * gradients

        global_sums = tf.reduce_sum(conv_outputs, axis=1, keepdims=True)

        alpha_numerators = second_derivatives
        alpha_denominators = (2.0 * second_derivatives) + (global_sums * third_derivatives)
        alpha_denominators = tf.where(alpha_denominators != 0.0, alpha_denominators, 1e-8)

        alphas = alpha_numerators / alpha_denominators
        weights = tf.reduce_sum(alphas * tf.maximum(gradients, 0.0), axis=1)

        # Compute weighted averages across spatial map channels
        heatmap = tf.reduce_sum(weights[:, tf.newaxis, :] * conv_outputs, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)  # Apply ReLU to focus strictly on positive risk attributes

        max_val = tf.reduce_max(heatmap)
        if max_val != 0.0:
            heatmap = heatmap / max_val

        return heatmap.numpy()[0]


if __name__ == "__main__":
    # Verify processing logic using a functional Keras 1D-CNN mock architecture
    inputs = tf.keras.layers.Input(shape=(1000, 12), name="ECG_Signal_Input")
    x = tf.keras.layers.Conv1D(32, 3, padding='same', activation='relu', name="Target_Conv_Layer")(inputs)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid')(tf.keras.layers.Flatten()(x))
    mock_model = tf.keras.models.Model(inputs, outputs)

    explainer = SignalGradCAMPlusPlus(mock_model, "Target_Conv_Layer")
    mock_signal = np.random.randn(1, 1000, 12).astype(np.float32)

    heatmap_array = explainer.compute_activation_heatmap(mock_signal)
    print(f"[SUCCESS] Grad-CAM++ processing complete. Generated heatmap resolution: {heatmap_array.shape}")

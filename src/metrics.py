import tensorflow as tf
import keras

@keras.saving.register_keras_serializable()
class MaskedSparseCategoricalAccuracy(tf.keras.metrics.Metric):
    """
    Computes accuracy while ignoring a specific padding value.
    """
    def __init__(self, mask_value=0, name="masked_accuracy", **kwargs):
        super().__init__(name=name, **kwargs)
        self.mask_value = mask_value
        self.total_correct = self.add_weight(name="total_correct", initializer="zeros")
        self.total_count = self.add_weight(name="total_count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Find the predicted classes
        y_pred_classes = tf.argmax(y_pred, axis=-1)
        
        # Cast y_true to match y_pred_classes dtype
        y_true = tf.cast(y_true, y_pred_classes.dtype)

        # Create mask
        mask = tf.not_equal(y_true, self.mask_value)
        
        # Determine correct predictions
        correct_predictions = tf.equal(y_true, y_pred_classes)
        
        # Apply mask to correct predictions
        masked_correct = tf.logical_and(correct_predictions, mask)
        
        # Update weights (cast to float32 for summation)
        self.total_correct.assign_add(tf.reduce_sum(tf.cast(masked_correct, tf.float32)))
        self.total_count.assign_add(tf.reduce_sum(tf.cast(mask, tf.float32)))

    def result(self):
        return tf.math.divide_no_nan(self.total_correct, self.total_count)

    def reset_state(self):
        self.total_correct.assign(0.0)
        self.total_count.assign(0.0)

    def get_config(self):
        config = super().get_config()
        config.update({"mask_value": self.mask_value})
        return config
import tensorflow as tf
import keras


@keras.saving.register_keras_serializable()
class MaskedSparseCategoricalCrossentropy(tf.keras.losses.Loss):
    """
    A custom Sparse Categorical Crossentropy loss that ignores a specific padding value.
    """
    def __init__(self, mask_value=0, name="masked_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.mask_value = mask_value
        # Instantiate the base loss function once during initialization
        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True,
            reduction='none'
        )

    def call(self, y_true, y_pred):
        # Calculate base loss
        loss = self.loss_fn(y_true, y_pred)
        
        # Create mask based on the configurable mask_value
        mask = tf.cast(tf.not_equal(y_true, self.mask_value), tf.float32)
        loss = loss * mask
        
        # Use divide_no_nan to prevent catastrophic NaN errors
        sum_loss = tf.reduce_sum(loss)
        sum_mask = tf.reduce_sum(mask)
        return tf.math.divide_no_nan(sum_loss, sum_mask)

    def get_config(self):
        # Ensure the mask_value is saved when the model is exported
        config = super().get_config()
        config.update({
            "mask_value": self.mask_value
        })
        return config

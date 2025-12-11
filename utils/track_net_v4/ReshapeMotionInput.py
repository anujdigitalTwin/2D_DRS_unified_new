import tensorflow as tf
from tensorflow.keras.layers import Layer

@tf.keras.utils.register_keras_serializable()
class ReshapeMotionInput(Layer):
    def __init__(self, height=288, width=512, **kwargs):
        super().__init__(**kwargs)
        self.height = height
        self.width = width

    def call(self, inputs):
        # Inputs expected as (B, 9, H, W)
        B = tf.shape(inputs)[0]
        # Output must be (B, 3, 3, H, W)
        return tf.reshape(inputs, [B, 3, 3, self.height, self.width])

    def get_config(self):
        config = super().get_config()
        config.update({
            "height": self.height,
            "width": self.width
        })
        return config

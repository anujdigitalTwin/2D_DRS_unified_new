import tensorflow as tf
from tensorflow.keras.layers import Layer

@tf.keras.utils.register_keras_serializable()
class TransposeLayer(Layer):
    def __init__(self, perm=[0, 3, 1, 2], **kwargs):
        super().__init__(**kwargs)
        self.perm = perm

    def call(self, inputs):
        return tf.transpose(inputs, perm=self.perm)

    def get_config(self):
        config = super().get_config()
        config.update({"perm": self.perm})
        return config

import argparse
import os
import sys
from pathlib import Path

import tensorflow as tf
import tf2onnx


DEFAULT_KERAS_MODEL = "/data/TrackNetV4/models/20260505_173536/best_model.keras"
DEFAULT_ONNX_MODEL = "/root/data/tracknetv4_best_model_20260505_173536.onnx"
TRACKNET_SRC = "/data/TrackNetV4/src"


def load_tracknet_model(model_path: str):
    if TRACKNET_SRC not in sys.path:
        sys.path.insert(0, TRACKNET_SRC)

    from models.TrackNetV4 import FusionLayerTypeA, FusionLayerTypeB
    from models.TrackNetV4Fast import MotionPromptLayer
    from util import custom_loss

    return tf.keras.models.load_model(
        model_path,
        custom_objects={
            "MotionPromptLayer": MotionPromptLayer,
            "FusionLayerTypeA": FusionLayerTypeA,
            "FusionLayerTypeB": FusionLayerTypeB,
            "custom_loss": custom_loss,
        },
        compile=False,
    )


def convert(model_path: str, output_path: str, opset: int):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model = load_tracknet_model(model_path)
    print(f"Loaded Keras model: {model_path}")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")

    input_signature = [
        tf.TensorSpec([None, 9, 288, 512], tf.float32, name="input")
    ]
    tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=opset,
        output_path=output_path,
    )
    print(f"ONNX model written to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert TrackNetV4 Keras model to ONNX")
    parser.add_argument("--model_path", default=DEFAULT_KERAS_MODEL)
    parser.add_argument("--output_path", default=DEFAULT_ONNX_MODEL)
    parser.add_argument("--opset", type=int, default=13)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(
        model_path=str(Path(args.model_path)),
        output_path=str(Path(args.output_path)),
        opset=args.opset,
    )

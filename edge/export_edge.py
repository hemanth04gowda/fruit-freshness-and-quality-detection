"""
Model export and quantization utilities for edge deployment.
Converts models to ONNX, TorchScript, and TFLite (INT8/FP16) for NVIDIA Jetson,
Raspberry Pi, Google Coral Edge TPU, and mobile accelerators.
"""

from pathlib import Path
from typing import Tuple, Optional, Union
import numpy as np


class EdgeModelExporter:
    """Provides tools to convert and quantize PyTorch and TensorFlow models for edge devices."""

    @staticmethod
    def export_pytorch_to_onnx(
        pytorch_model,
        output_path: Union[str, Path],
        input_size: Tuple[int, int] = (160, 160),
        opset_version: int = 14
    ) -> Path:
        """
        Exports a PyTorch model to ONNX format with dynamic batch axis.
        """
        import torch

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        dummy_input = torch.randn(1, 3, input_size[0], input_size[1], dtype=torch.float32)
        pytorch_model.eval()

        try:
            # Use legacy TorchScript-based ONNX exporter for broader compatibility
            torch.onnx.export(
                pytorch_model,
                dummy_input,
                str(out_p),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["input_tensor"],
                output_names=["output_logits"],
                dynamic_axes={"input_tensor": {0: "batch_size"}, "output_logits": {0: "batch_size"}}
            )
        except Exception as e:
            # If onnx or onnxscript is not installed, provide clean advice
            raise RuntimeError(
                f"ONNX export requires 'onnx' and 'onnxscript'. Error: {e}. "
                "You can also use export_pytorch_to_torchscript() which requires zero external dependencies."
            ) from e
        return out_p

    @staticmethod
    def export_pytorch_to_torchscript(
        pytorch_model,
        output_path: Union[str, Path],
        input_size: Tuple[int, int] = (160, 160)
    ) -> Path:
        """Traces and serializes PyTorch model to TorchScript."""
        import torch

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        dummy_input = torch.randn(1, 3, input_size[0], input_size[1], dtype=torch.float32)
        pytorch_model.eval()

        traced = torch.jit.trace(pytorch_model, dummy_input)
        traced.save(str(out_p))
        return out_p

    @staticmethod
    def export_keras_to_tflite(
        keras_model,
        output_path: Union[str, Path],
        quantize_fp16: bool = True,
        quantize_int8: bool = False,
        representative_data_gen = None
    ) -> Path:
        """
        Converts a Keras model to ultra-compact TFLite with FP16 or INT8 quantization.
        """
        import tensorflow as tf

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)

        if quantize_int8 and representative_data_gen is not None:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = representative_data_gen
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        elif quantize_fp16:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]

        tflite_model = converter.convert()
        with open(out_p, "wb") as f:
            f.write(tflite_model)

        return out_p

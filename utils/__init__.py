"""Small cross-version runtime helpers."""

from utils.torch_compat import load_checkpoint, set_highest_float32_matmul_precision

__all__ = ["load_checkpoint", "set_highest_float32_matmul_precision"]

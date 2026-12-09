"""Compress one complete ERA5 timestamp into an independent ECHO container."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coder import compress_structured_bitstream
from configs.datasets import DATASET_NAMES, validate_dataset_variable
from dataset.data_module import (
    dtype_from_metadata,
    read_metadata,
    tensor_shape_from_metadata,
)
from evaluation.compress import _load_json, _load_predictor
from models.runtime.codec import encode_field


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--var-name", choices=("u", "q", "t", "z"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _read_field(
    data_root: Path,
    var_name: str,
    input_path: Path,
) -> torch.Tensor:
    metadata = read_metadata(data_root)
    if var_name not in metadata.get("variables", {}):
        raise KeyError(f"variable {var_name!r} is absent from metadata.json")
    dtype = dtype_from_metadata(metadata, var_name)
    shape = tensor_shape_from_metadata(metadata, var_name)
    expected_values = int(np.prod(shape, dtype=np.int64))
    expected_bytes = expected_values * dtype.itemsize
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if input_path.stat().st_size != expected_bytes:
        raise ValueError(
            f"input size is {input_path.stat().st_size} bytes; "
            f"expected {expected_bytes} for shape {shape} and dtype {dtype}"
        )
    values = np.fromfile(input_path, dtype=dtype)
    return torch.as_tensor(values.reshape(shape), dtype=torch.float32)


def main() -> None:
    args = build_parser().parse_args()
    validate_dataset_variable(args.dataset, args.var_name)
    data_root = args.data_root.expanduser().resolve()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {output_path}")
    if output_path == input_path:
        raise ValueError("input and output paths must differ")
    if not torch.cuda.is_available() or not 0 <= args.gpu < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.gpu} is unavailable")

    manifest = _load_json(manifest_path)
    manifest_var = manifest.get("arguments", {}).get("var_name")
    if manifest_var != args.var_name:
        raise ValueError(
            f"manifest variable is {manifest_var!r}, expected {args.var_name!r}"
        )
    validate_dataset_variable(
        args.dataset, args.var_name, tuple(manifest["model_config"]["field_shape"])
    )
    device = torch.device(f"cuda:{args.gpu}")
    predictor, checkpoint = _load_predictor(checkpoint_path, manifest, device)
    field = _read_field(data_root, args.var_name, input_path)
    validate_dataset_variable(args.dataset, args.var_name, tuple(field.shape))
    training_args = manifest["arguments"]
    stream, _ = encode_field(
        field,
        predictor,
        float(training_args["error_bound"]),
        radius=training_args.get("radius"),
        verify_reconstruction=True,
    )
    payload, stats = compress_structured_bitstream(
        stream,
        zstd_level=args.zstd_level,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(payload)
    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "input_bytes": field.numel() * field.element_size(),
                "compressed_bytes": len(payload),
                "cpr": field.numel() * field.element_size() / len(payload),
                "error_bound": stream.error_bound,
                "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
                "symbol_count": stats.symbol_count,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

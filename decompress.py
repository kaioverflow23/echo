"""Decompress one independent ECHO container into a raw floating-point field."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from coder import decompress_structured_bitstream
from evaluation.compress import _load_json, _load_predictor
from models.runtime.codec import decode_field


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {output_path}")
    if output_path == input_path:
        raise ValueError("input and output paths must differ")
    if not torch.cuda.is_available() or not 0 <= args.gpu < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.gpu} is unavailable")

    stream = decompress_structured_bitstream(input_path.read_bytes())
    manifest = _load_json(manifest_path)
    device = torch.device(f"cuda:{args.gpu}")
    predictor, checkpoint = _load_predictor(checkpoint_path, manifest, device)
    reconstructed = decode_field(stream, predictor).detach().to("cpu")
    source_dtype = stream.blocks[0].quantized.source_dtype
    if source_dtype not in (torch.float32, torch.float64):
        raise TypeError(f"raw output does not support source dtype {source_dtype}")
    reconstructed = reconstructed.to(dtype=source_dtype).contiguous()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reconstructed.numpy().tofile(output_path)
    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "compressed_bytes": input_path.stat().st_size,
                "output_bytes": output_path.stat().st_size,
                "shape": list(reconstructed.shape),
                "dtype": str(source_dtype),
                "error_bound": stream.error_bound,
                "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Compress real climate fields with a trained ECHO checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from coder import (
    compress_structured_bitstream,
    decompress_structured_bitstream,
)
from utils.memory_guard import start_memory_guard
from configs.data import climate_data_config
from configs.datasets import DATASET_NAMES, dataset_spec, validate_dataset_variable
from configs.model import ECHOModelConfig
from dataset.data_module import ClimateCausalDataModule, ClimateTensorDataset
from models.runtime.codec import decode_field, encode_field
from utils.torch_compat import load_checkpoint


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compress held-out climate fields with ECHO and Huffman+Zstd."
    )
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--var-name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root containing metadata.json and VARIABLE/YYYY/MM/*.fp32.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="test",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Explicitly enable writing .echo artifacts and report.json under this "
            "new directory. By default evaluation remains entirely in memory."
        ),
    )
    return parser


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _load_predictor(
    checkpoint_path: Path,
    manifest: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    start_memory_guard()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    model_config = ECHOModelConfig(**manifest["model_config"])
    predictor = model_config.build()
    checkpoint = load_checkpoint(checkpoint_path)
    raw_state = checkpoint.get("state_dict")
    if not isinstance(raw_state, dict):
        raise ValueError("checkpoint does not contain a Lightning state_dict")
    prefix = "predictor."
    predictor_state = {
        name[len(prefix) :]: value
        for name, value in raw_state.items()
        if name.startswith(prefix)
    }
    if not predictor_state:
        raise ValueError("checkpoint does not contain predictor parameters")
    predictor.load_state_dict(predictor_state, strict=True)
    predictor.to(device)
    predictor.eval()
    return predictor, checkpoint


def _evaluation_dataset(
    manifest: dict[str, Any],
    dataset_name: str,
    var_name: str,
    data_root: Path,
    split: str,
) -> tuple[torch.utils.data.Dataset, ClimateTensorDataset]:
    raw_config = dict(manifest["data_config"])
    preset = dataset_spec(dataset_name)
    raw_config.update(
        dataset_name=dataset_name,
        var_name=var_name,
        batch_size=1,
        num_workers=0,
    )
    if raw_config.get("split_ratios") is None:
        if raw_config.get("train_years") is None:
            raw_config["train_years"] = preset.train_years
        if raw_config.get("val_years") is None and raw_config.get("train_ratio") is None:
            raw_config["val_years"] = preset.val_years
            raw_config["train_ratio"] = preset.train_ratio
        if raw_config.get("test_years") is None:
            raw_config["test_years"] = preset.test_years
    raw_config["data_root"] = str(data_root.expanduser().resolve())
    config = climate_data_config(raw_config)
    if split == "all":
        tensor_dataset = ClimateTensorDataset(
            data_root=config.data_root,
            dataset_name=config.dataset_name,
            var_name=config.var_name,
        )
        return tensor_dataset, tensor_dataset
    data_module = ClimateCausalDataModule(config)
    if split == "test":
        data_module.setup("test")
        selected = data_module.test_dataset
    else:
        data_module.setup("fit")
        selected = (
            data_module.train_dataset if split == "train" else data_module.val_dataset
        )
    tensor_dataset = (
        selected.dataset if isinstance(selected, torch.utils.data.Subset) else selected
    )
    if not isinstance(tensor_dataset, ClimateTensorDataset):
        raise RuntimeError("failed to construct the requested field split")
    return selected, tensor_dataset


def _base_index(dataset: torch.utils.data.Dataset, local_index: int) -> int:
    if isinstance(dataset, torch.utils.data.Subset):
        return int(dataset.indices[local_index])
    return int(local_index)


def _canonical_vertical_coords(predictor: torch.nn.Module, levels: int) -> torch.Tensor | None:
    del predictor, levels
    return None


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _symbol_metrics(bitstream) -> dict[str, float | int]:
    counts = Counter()
    escape_count = 0
    for block in bitstream.blocks:
        q = block.quantized
        counts.update(int(value) for value in q.effective_symbols()[q.valid_mask].tolist())
        escape_count += q.escape_count
    total = sum(counts.values())
    entropy = -sum(
        (count / total) * math.log2(count / total) for count in counts.values()
    )
    return {
        "symbol_count": total,
        "unique_symbol_count": len(counts),
        "zero_symbol_fraction": counts.get(0, 0) / total,
        "mean_absolute_symbol": sum(abs(symbol) * count for symbol, count in counts.items()) / total,
        "empirical_symbol_entropy_bits": entropy,
        "escape_symbol_count": escape_count,
        "escape_symbol_fraction": escape_count / total,
    }


def run(args: argparse.Namespace) -> Path | dict[str, Any]:
    validate_dataset_variable(args.dataset, args.var_name)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ECHO compression evaluation")
    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.device} is unavailable")

    manifest_path = args.manifest.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    manifest = _load_json(manifest_path)
    if manifest.get("arguments", {}).get("var_name") != args.var_name:
        raise ValueError("manifest variable does not match --var-name")
    validate_dataset_variable(
        args.dataset, args.var_name, tuple(manifest["model_config"]["field_shape"])
    )
    device = torch.device(f"cuda:{args.device}")
    predictor, checkpoint = _load_predictor(checkpoint_path, manifest, device)
    dataset, tensor_dataset = _evaluation_dataset(
        manifest,
        args.dataset,
        args.var_name,
        args.data_root,
        args.split,
    )
    count = len(dataset)
    if count <= 0:
        raise ValueError("selected dataset split is empty")

    output_dir = (
        args.output_dir.expanduser().resolve() if args.output_dir is not None else None
    )
    if output_dir is not None:
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=False)

    training_args = manifest["arguments"]
    error_bound = float(training_args["error_bound"])
    results: list[dict[str, Any]] = []
    aggregate_raw_bytes = 0
    aggregate_compressed_bytes = 0
    aggregate_values = 0

    for local_index in range(count):
        base_index = _base_index(dataset, local_index)
        source_path = tensor_dataset.files[base_index]
        field_cpu = dataset[local_index]
        field = field_cpu.to(device=device, non_blocking=False)
        vertical_coords = _canonical_vertical_coords(predictor, int(field.shape[0]))

        _synchronize(device)
        started = time.perf_counter()
        structured, encoder_reconstruction = encode_field(
            field,
            predictor,
            error_bound,
            radius=training_args.get("radius"),
            vertical_coords=vertical_coords,
            verify_reconstruction=True,
        )
        _synchronize(device)
        model_encode_seconds = time.perf_counter() - started

        started = time.perf_counter()
        payload, entropy_stats = compress_structured_bitstream(
            structured,
            zstd_level=args.zstd_level,
        )
        entropy_encode_seconds = time.perf_counter() - started

        artifact_path = (
            output_dir / f"{source_path.stem}.echo"
            if output_dir is not None
            else None
        )
        if artifact_path is not None:
            artifact_path.write_bytes(payload)

        started = time.perf_counter()
        restored = decompress_structured_bitstream(payload)
        entropy_decode_seconds = time.perf_counter() - started

        _synchronize(device)
        started = time.perf_counter()
        decoder_reconstruction = decode_field(restored, predictor)
        _synchronize(device)
        model_decode_seconds = time.perf_counter() - started

        if not torch.equal(decoder_reconstruction, encoder_reconstruction):
            raise RuntimeError("serialized decoder reconstruction differs from encoder")
        errors = (field - decoder_reconstruction).abs()
        raw_bytes = field.numel() * field.element_size()
        compressed_bytes = len(payload)
        symbol_metrics = _symbol_metrics(structured)
        item = {
            "local_split_index": local_index,
            "source_index": base_index,
            "source_path": str(source_path),
            "artifact_path": str(artifact_path) if artifact_path is not None else None,
            "shape": list(field.shape),
            "dtype": str(field.dtype),
            "value_count": field.numel(),
            "raw_bytes": raw_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": raw_bytes / compressed_bytes,
            "compressed_bits_per_value": 8.0 * compressed_bytes / field.numel(),
            "huffman_bits_per_value": entropy_stats.huffman_bits_per_symbol,
            "pre_zstd_bits_per_value": 8.0 * entropy_stats.pre_zstd_bytes / field.numel(),
            "max_absolute_error": float(errors.max().item()),
            "mean_absolute_error": float(errors.mean().item()),
            "encoder_decoder_identical": True,
            "model_encode_seconds": model_encode_seconds,
            "entropy_encode_seconds": entropy_encode_seconds,
            "entropy_decode_seconds": entropy_decode_seconds,
            "model_decode_seconds": model_decode_seconds,
            "entropy_stats": asdict(entropy_stats),
            "symbol_metrics": symbol_metrics,
            "profile_id": structured.profile_id,
        }
        results.append(item)
        aggregate_raw_bytes += raw_bytes
        aggregate_compressed_bytes += compressed_bytes
        aggregate_values += field.numel()
        print(
            f"var={args.var_name} source={source_path.name} "
            f"ratio={item['compression_ratio']:.6f} "
            f"bpp={item['compressed_bits_per_value']:.6f} "
            f"max_error={item['max_absolute_error']:.17g} "
            f"encode_s={model_encode_seconds:.6f} "
            f"entropy_s={entropy_encode_seconds:.6f}",
            flush=True,
        )

    report = {
        "format": "ECHO field-global C++ Huffman + Zstd",
        "zstd_level": args.zstd_level,
        "variable": args.var_name,
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_global_step": int(checkpoint.get("global_step", -1)),
        "manifest": str(manifest_path),
        "cuda_device": torch.cuda.get_device_name(args.device),
        "error_bound": error_bound,
        "model_checkpoint_bytes_excluded_as_shared_side_information": checkpoint_path.stat().st_size,
        "aggregate": {
            "tensor_count": len(results),
            "value_count": aggregate_values,
            "raw_bytes": aggregate_raw_bytes,
            "compressed_bytes": aggregate_compressed_bytes,
            "compression_ratio": aggregate_raw_bytes / aggregate_compressed_bytes,
            "compressed_bits_per_value": 8.0
            * aggregate_compressed_bytes
            / aggregate_values,
        },
        "tensors": results,
    }
    if output_dir is None:
        print("report=not-written (in-memory evaluation)", flush=True)
        return report
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report={report_path}", flush=True)
    return report_path


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

"""Evaluate full-test codec metrics across inference batch sizes."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from _common import (  # noqa: E402
    nonnegative_int,
    positive_int,
    resolve_runs,
    synchronize,
    write_csv,
)
from coder import (  # noqa: E402
    compress_structured_bitstreams,
    iter_decompress_structured_bitstreams,
)
from configs.error_bounds import UNIFIED_ALPHA  # noqa: E402
from configs.datasets import (  # noqa: E402
    DATASET_NAMES,
    validate_dataset_variable,
)
from configs.paths import DEFAULT_EXPERIMENT_ROOT  # noqa: E402
from evaluation.compress import (  # noqa: E402
    _canonical_vertical_coords,
    _evaluation_dataset,
    _load_predictor,
)
from utils.cpu_memory import check_cpu_allocation
from models.runtime.codec import decode_fields, encode_fields  # noqa: E402


DEFAULT_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
DEFAULT_VARIABLES = ("u", "q", "t", "z")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--vars", nargs="+", default=list(DEFAULT_VARIABLES))
    parser.add_argument("--run-name")
    parser.add_argument(
        "--log-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "logs" / "pw" / "rate_proxy",
    )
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
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_BATCH_SIZES),
    )
    parser.add_argument("--num-workers", type=nonnegative_int, default=2)
    parser.add_argument("--coder-workers", type=nonnegative_int, default=0)
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument(
        "--preload-batch-size",
        type=positive_int,
        default=16,
        help="I/O-only preload batch size; excluded from measured throughput.",
    )
    parser.add_argument(
        "--expected-samples",
        type=positive_int,
        help="Require the selected dataset scope to contain exactly this many samples.",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "results" / "metrics_vs_batch.csv",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _preload_fields(
    dataset: torch.utils.data.Dataset,
    *,
    batch_size: int,
    num_workers: int,
) -> tuple[torch.Tensor, bool]:
    sample = dataset[0]
    shape = (len(dataset), *sample.shape)
    check_cpu_allocation(math.prod(shape) * sample.element_size())
    try:
        fields = torch.empty(shape, dtype=sample.dtype, pin_memory=True)
        pinned = True
    except RuntimeError:
        fields = torch.empty(shape, dtype=sample.dtype)
        pinned = False
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
    offset = 0
    for batch in loader:
        fields[offset : offset + batch.shape[0]].copy_(batch)
        offset += batch.shape[0]
    if offset != len(dataset):
        raise RuntimeError(f"preloaded {offset} samples, expected {len(dataset)}")
    return fields, pinned


def _compress_batch(
    fields_cpu: torch.Tensor,
    predictor: torch.nn.Module,
    *,
    device: torch.device,
    error_bound: float,
    radius: int | None,
    vertical_coords: torch.Tensor | None,
    zstd_level: int,
    coder_workers: int | None,
) -> list[bytes]:
    fields = fields_cpu.to(device=device, non_blocking=True)
    synchronize(device)
    streams, _ = encode_fields(
        fields,
        predictor,
        error_bound,
        radius=radius,
        vertical_coords=vertical_coords,
        verify_reconstruction=False,
    )
    synchronize(device)
    payloads, _ = compress_structured_bitstreams(
        streams,
        zstd_level=zstd_level,
        max_workers=coder_workers,
    )
    return payloads


def _decompress_batch(
    payloads: list[bytes],
    predictor: torch.nn.Module,
    *,
    device: torch.device,
    coder_workers: int | None,
) -> torch.Tensor:
    restored = iter_decompress_structured_bitstreams(
        payloads,
        max_workers=coder_workers,
    )
    reconstructed = decode_fields(restored, predictor)
    synchronize(device)
    return reconstructed.to(device="cpu", non_blocking=False)


def _measure_batch_size(
    *,
    fields: torch.Tensor,
    batch_size: int,
    predictor: torch.nn.Module,
    device: torch.device,
    error_bound: float,
    radius: int | None,
    vertical_coords: torch.Tensor | None,
    zstd_level: int,
    coder_workers: int | None,
) -> dict[str, float | int]:
    warmup_fields = fields[: min(batch_size, fields.shape[0])]
    warmup_payloads = _compress_batch(
        warmup_fields,
        predictor,
        device=device,
        error_bound=error_bound,
        radius=radius,
        vertical_coords=vertical_coords,
        zstd_level=zstd_level,
        coder_workers=coder_workers,
    )
    warmup_output = _decompress_batch(
        warmup_payloads,
        predictor,
        device=device,
        coder_workers=coder_workers,
    )
    del warmup_payloads, warmup_output

    synchronize(device)
    compression_started = time.perf_counter()
    payload_batches: list[list[bytes]] = []
    for offset in range(0, fields.shape[0], batch_size):
        payload_batches.append(
            _compress_batch(
                fields[offset : offset + batch_size],
                predictor,
                device=device,
                error_bound=error_bound,
                radius=radius,
                vertical_coords=vertical_coords,
                zstd_level=zstd_level,
                coder_workers=coder_workers,
            )
        )
    synchronize(device)
    compression_seconds = time.perf_counter() - compression_started

    synchronize(device)
    decompression_started = time.perf_counter()
    output_samples = 0
    for payloads in payload_batches:
        output = _decompress_batch(
            payloads,
            predictor,
            device=device,
            coder_workers=coder_workers,
        )
        output_samples += int(output.shape[0])
        del output
    synchronize(device)
    decompression_seconds = time.perf_counter() - decompression_started
    if output_samples != fields.shape[0]:
        raise RuntimeError(
            f"decompressed {output_samples} samples, expected {fields.shape[0]}"
        )

    return {
        "measured_batches": len(payload_batches),
        "samples": int(fields.shape[0]),
        "numel": int(fields.numel()),
        "input_bytes": int(fields.numel() * fields.element_size()),
        "compressed_bytes": sum(
            len(payload) for payloads in payload_batches for payload in payloads
        ),
        "compression_time_sec": compression_seconds,
        "decompression_time_sec": decompression_seconds,
    }


@torch.no_grad()
def _reconstruction_metrics(
    fields: torch.Tensor,
    predictor: torch.nn.Module,
    *,
    batch_size: int,
    device: torch.device,
    error_bound: float,
    radius: int | None,
    vertical_coords: torch.Tensor | None,
) -> dict[str, float | int]:
    squared_error = 0.0
    absolute_error = 0.0
    max_absolute_error = 0.0
    source_minimum = math.inf
    source_maximum = -math.inf
    for offset in range(0, fields.shape[0], batch_size):
        source_cpu = fields[offset : offset + batch_size]
        source = source_cpu.to(device=device, non_blocking=True)
        _, reconstruction = encode_fields(
            source,
            predictor,
            error_bound,
            radius=radius,
            vertical_coords=vertical_coords,
            verify_reconstruction=True,
        )
        error = reconstruction - source
        squared_error += float((error * error).sum().item())
        absolute_error += float(error.abs().sum().item())
        max_absolute_error = max(
            max_absolute_error,
            float(error.abs().max().item()),
        )
        source_minimum = min(source_minimum, float(source.min().item()))
        source_maximum = max(source_maximum, float(source.max().item()))
    values = int(fields.numel())
    mse = squared_error / values
    data_range = source_maximum - source_minimum
    psnr = (
        math.inf
        if mse == 0.0
        else -math.inf
        if data_range <= 0.0
        else 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)
    )
    return {
        "mae": absolute_error / values,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "psnr": psnr,
        "max_absolute_error": max_absolute_error,
    }


def _read_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = build_parser().parse_args()
    for var_name in args.vars:
        validate_dataset_variable(args.dataset, var_name)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not 0 <= args.device < torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.device} is unavailable")
    output = args.results_path.expanduser().resolve()
    records = [] if args.overwrite else _read_existing(output)
    expected_scope = (
        "preloaded_memory_to_memory_single_outer_timer_per_complete_pass"
    )
    for record in records:
        if record.get("throughput_scope") != expected_scope:
            raise ValueError("existing CSV has a different throughput scope")
    completed = {
        (str(record["var"]), int(record["batch_size"]))
        for record in records
        if record.get("var") and record.get("batch_size")
    }

    specs = resolve_runs(args.log_root, args.vars, args.run_name, dataset_name=args.dataset)
    device = torch.device(f"cuda:{args.device}")
    try:
        available_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        available_cpus = os.cpu_count() or 1
    configured_coder_workers = args.coder_workers or None
    worker_limit = (
        available_cpus
        if configured_coder_workers is None
        else configured_coder_workers
    )

    total = len(specs) * len(args.batch_sizes)
    point = 0
    for spec in specs:
        predictor, checkpoint = _load_predictor(
            spec.checkpoint_path,
            spec.manifest,
            device,
        )
        dataset, _ = _evaluation_dataset(
            spec.manifest,
            args.dataset,
            spec.var_name,
            args.data_root,
            args.split,
        )
        if args.expected_samples is not None and len(dataset) != args.expected_samples:
            raise ValueError(
                f"selected {len(dataset)} samples, expected {args.expected_samples}"
            )
        fields, host_memory_pinned = _preload_fields(
            dataset,
            batch_size=args.preload_batch_size,
            num_workers=args.num_workers,
        )
        training_args = spec.manifest["arguments"]
        error_bound = float(training_args["error_bound"])
        radius = training_args.get("radius")
        vertical_coords = _canonical_vertical_coords(
            predictor,
            int(fields.shape[1]),
        )
        reconstruction_metrics = _reconstruction_metrics(
            fields,
            predictor,
            batch_size=args.preload_batch_size,
            device=device,
            error_bound=error_bound,
            radius=radius,
            vertical_coords=vertical_coords,
        )

        for batch_size in args.batch_sizes:
            point += 1
            if (spec.var_name, batch_size) in completed:
                print(
                    f"[{point}/{total}] skipping completed "
                    f"var={spec.var_name} batch_size={batch_size}",
                    flush=True,
                )
                continue
            print(
                f"[{point}/{total}] starting external observer "
                f"var={spec.var_name} batch_size={batch_size}",
                flush=True,
            )
            values = _measure_batch_size(
                fields=fields,
                batch_size=batch_size,
                predictor=predictor,
                device=device,
                error_bound=error_bound,
                radius=radius,
                vertical_coords=vertical_coords,
                zstd_level=args.zstd_level,
                coder_workers=configured_coder_workers,
            )
            input_bytes = int(values["input_bytes"])
            compressed_bytes = int(values["compressed_bytes"])
            compression_seconds = float(values["compression_time_sec"])
            decompression_seconds = float(values["decompression_time_sec"])
            record = {
                "scheme": "ECHO",
                "dataset": args.dataset,
                "structure": "pw",
                "loss": "rate_proxy",
                "alpha": UNIFIED_ALPHA,
                "var": spec.var_name,
                "run_name": spec.run_name,
                "batch_size": batch_size,
                "device": str(device),
                "gpu": torch.cuda.get_device_name(args.device),
                "checkpoint": str(spec.checkpoint_path),
                "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
                "error_bound": error_bound,
                "zstd_level": args.zstd_level,
                "coder_workers": (
                    "auto_available_cpus"
                    if configured_coder_workers is None
                    else configured_coder_workers
                ),
                "available_cpus": available_cpus,
                "effective_coder_workers": min(batch_size, worker_limit),
                "throughput_scope": expected_scope,
                "timing_method": "one_perf_counter_wall_clock_around_each_full_pass",
                "disk_io_included": False,
                "model_and_dataset_setup_included": False,
                "warmup_included": False,
                "python_batch_loop_and_dispatch_included": True,
                "cpu_gpu_endpoint_transfers_included": True,
                "host_memory_pinned": host_memory_pinned,
                "dataset_scope": "all_selected_split_timestamps",
                "expected_samples": (
                    "" if args.expected_samples is None else args.expected_samples
                ),
                **values,
                **reconstruction_metrics,
                "cpr": input_bytes / compressed_bytes,
                "compression_ratio": input_bytes / compressed_bytes,
                "bpd": 8.0 * compressed_bytes / int(values["numel"]),
                "compression_samples_per_sec": (
                    int(values["samples"]) / compression_seconds
                ),
                "decompression_samples_per_sec": (
                    int(values["samples"]) / decompression_seconds
                ),
                "compression_mib_per_sec": (
                    input_bytes / (1024**2) / compression_seconds
                ),
                "decompression_mib_per_sec": (
                    input_bytes / (1024**2) / decompression_seconds
                ),
            }
            records.append(record)
            completed.add((spec.var_name, batch_size))
            write_csv(output, records)
            print(
                f"[{point}/{total}] saved var={spec.var_name} bs={batch_size} "
                f"comp={record['compression_samples_per_sec']:.6f} samples/s "
                f"decomp={record['decompression_samples_per_sec']:.6f} samples/s",
                flush=True,
            )
        del fields, predictor
        torch.cuda.empty_cache()
    print(f"Saved CSV to {output}", flush=True)


if __name__ == "__main__":
    main()

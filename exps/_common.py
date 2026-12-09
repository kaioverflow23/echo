"""Shared ECHO experiment runtime without an alpha CLI surface."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from coder import compress_structured_bitstreams, iter_decompress_structured_bitstreams
from configs.datasets import dataset_spec
from configs.error_bounds import UNIFIED_ALPHA
from evaluation.compress import (
    _canonical_vertical_coords,
    _evaluation_dataset,
    _load_json,
    _load_predictor,
)
from models.runtime.codec import decode_fields, encode_fields
from utils.cpu_memory import workspace_workers


DEFAULT_VARIABLES = ("u", "q", "t", "z")
_EPOCH_RE = re.compile(r"epoch-(\d+)\.ckpt$")


@dataclass(frozen=True)
class RunSpec:
    var_name: str
    run_name: str
    manifest_path: Path
    checkpoint_path: Path
    manifest: dict[str, Any]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("value must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError("value must be non-negative")
    return parsed


def _best_checkpoint(checkpoint_dir: Path) -> Path:
    compressed_bytes_best = checkpoint_dir / "best_compressed_bytes.ckpt"
    if compressed_bytes_best.is_file():
        return compressed_bytes_best
    candidates: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("epoch-*.ckpt"):
        match = _EPOCH_RE.fullmatch(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    last = checkpoint_dir / "last.ckpt"
    if last.is_file():
        return last
    raise FileNotFoundError(f"no ECHO checkpoint found in {checkpoint_dir}")


def resolve_run(
    log_root: Path, var_name: str, run_name: str | None, *, dataset_name: str
) -> RunSpec:
    var_root = log_root.expanduser().resolve() / var_name
    expected_shape = dataset_spec(dataset_name).field_shape
    manifests = (
        [var_root / run_name / "manifest.json"]
        if run_name is not None
        else sorted(var_root.glob("*/manifest.json"), reverse=True)
    )
    failures: list[str] = []
    for manifest_path in manifests:
        if not manifest_path.is_file():
            failures.append(f"missing {manifest_path}")
            continue
        manifest = _load_json(manifest_path)
        field_shape = tuple(manifest["model_config"]["field_shape"])
        if field_shape != expected_shape:
            failures.append(
                f"{manifest_path} has shape {field_shape}, expected {expected_shape}"
            )
            continue
        checkpoint_dir_value = manifest.get("paths", {}).get("checkpoint_dir")
        if checkpoint_dir_value is None:
            failures.append(f"manifest has no checkpoint_dir: {manifest_path}")
            continue
        checkpoint_dir = Path(checkpoint_dir_value).expanduser()
        try:
            checkpoint = _best_checkpoint(checkpoint_dir)
        except FileNotFoundError as exc:
            failures.append(str(exc))
            continue
        return RunSpec(
            var_name=var_name,
            run_name=manifest_path.parent.name,
            manifest_path=manifest_path.resolve(),
            checkpoint_path=checkpoint.resolve(),
            manifest=manifest,
        )
    detail = "; ".join(failures) if failures else f"no manifests under {var_root}"
    raise FileNotFoundError(f"cannot resolve ECHO run for {var_name}: {detail}")


def resolve_runs(
    log_root: Path,
    variables: Iterable[str] | None,
    run_name: str | None,
    *,
    dataset_name: str,
) -> list[RunSpec]:
    requested = list(variables) if variables is not None else list(DEFAULT_VARIABLES)
    resolved: list[RunSpec] = []
    skipped: list[str] = []
    for var_name in requested:
        try:
            resolved.append(
                resolve_run(log_root, var_name, run_name, dataset_name=dataset_name)
            )
        except FileNotFoundError as exc:
            if variables is not None:
                raise
            skipped.append(str(exc))
    if skipped:
        print("Skipping unavailable default variables: " + " | ".join(skipped), flush=True)
    if not resolved:
        raise FileNotFoundError("no variables have both a manifest and checkpoint")
    return resolved


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_batch(
    fields_cpu: torch.Tensor,
    predictor: torch.nn.Module,
    *,
    device: torch.device,
    error_bound: float,
    radius: int | None,
    vertical_coords: torch.Tensor | None,
    zstd_level: int,
    verify_reconstruction: bool,
    coder_workers: int | None,
    include_endpoint_transfers: bool,
) -> dict[str, float | int]:
    synchronize(device)
    compression_started = time.perf_counter()
    transfer_started = time.perf_counter()
    fields = fields_cpu.to(device=device, non_blocking=True)
    synchronize(device)
    input_transfer_seconds = time.perf_counter() - transfer_started

    started = time.perf_counter()
    streams, encoder_reconstruction = encode_fields(
        fields,
        predictor,
        error_bound,
        radius=radius,
        vertical_coords=vertical_coords,
        verify_reconstruction=verify_reconstruction,
    )
    synchronize(device)
    model_encode_seconds = time.perf_counter() - started

    started = time.perf_counter()
    payloads, coder_stats = compress_structured_bitstreams(
        streams,
        zstd_level=zstd_level,
        max_workers=coder_workers,
    )
    unpred_count = sum(stream.unpred_count for stream in streams)
    del streams
    entropy_encode_seconds = time.perf_counter() - started
    compression_wall_seconds = time.perf_counter() - compression_started

    decompression_started = time.perf_counter()
    started = time.perf_counter()
    restored = iter_decompress_structured_bitstreams(
        payloads,
        max_workers=coder_workers,
    )

    synchronize(device)
    started = time.perf_counter()
    decoder_reconstruction = decode_fields(restored, predictor)
    synchronize(device)
    entropy_decode_seconds = restored.seconds
    model_decode_seconds = max(
        0.0, time.perf_counter() - started - entropy_decode_seconds
    )

    output_transfer_seconds = 0.0
    if include_endpoint_transfers:
        transfer_started = time.perf_counter()
        decoder_reconstruction_cpu = decoder_reconstruction.to(
            device="cpu",
            non_blocking=False,
        )
        synchronize(device)
        output_transfer_seconds = time.perf_counter() - transfer_started
        if decoder_reconstruction_cpu.shape != fields_cpu.shape:
            raise RuntimeError("decoded host tensor shape differs from source tensor")
    decompression_wall_seconds = time.perf_counter() - decompression_started

    if not torch.equal(decoder_reconstruction, encoder_reconstruction):
        raise RuntimeError("batched serialized decoder differs from encoder reconstruction")
    del encoder_reconstruction, restored
    error = decoder_reconstruction - fields
    return {
        "samples": int(fields.shape[0]),
        "numel": int(fields.numel()),
        "input_bytes": int(fields.numel() * fields.element_size()),
        "compressed_bytes": sum(len(payload) for payload in payloads),
        "unpred_count": unpred_count,
        "unpred_raw_bytes": sum(item.unpred_raw_bytes for item in coder_stats),
        "unpred_zstd_bytes": sum(item.unpred_zstd_bytes for item in coder_stats),
        "model_encode_seconds": model_encode_seconds,
        "entropy_encode_seconds": entropy_encode_seconds,
        "input_transfer_seconds": input_transfer_seconds,
        "compression_wall_seconds": compression_wall_seconds,
        "model_decode_seconds": model_decode_seconds,
        "entropy_decode_seconds": entropy_decode_seconds,
        "output_transfer_seconds": output_transfer_seconds,
        "decompression_wall_seconds": decompression_wall_seconds,
        "sse": float(torch.sum(error * error).item()),
        "sae": float(torch.sum(error.abs()).item()),
        "max_absolute_error": float(error.abs().max().item()),
        "source_min": float(fields.min().item()),
        "source_max": float(fields.max().item()),
    }


def evaluate_run(
    spec: RunSpec,
    *,
    dataset_name: str,
    batch_size: int,
    split: str,
    data_root: Path,
    num_workers: int,
    warmup_batches: int,
    device_index: int,
    zstd_level: int,
    verify_reconstruction: bool = False,
    coder_workers: int | None = None,
    progress_bar: bool = True,
    alpha: float = UNIFIED_ALPHA,
    error_bound_override: float | None = None,
    include_endpoint_transfers: bool = False,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ECHO experiments")
    if not 0 <= device_index < torch.cuda.device_count():
        raise ValueError(f"CUDA device {device_index} is unavailable")
    device = torch.device(f"cuda:{device_index}")
    predictor, checkpoint = _load_predictor(
        spec.checkpoint_path,
        spec.manifest,
        device,
    )
    dataset, _ = _evaluation_dataset(
        spec.manifest,
        dataset_name,
        spec.var_name,
        data_root,
        split,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        **({"prefetch_factor": 1} if num_workers else {}),
        drop_last=False,
    )
    training_args = spec.manifest["arguments"]
    error_bound = (
        float(training_args["error_bound"])
        if error_bound_override is None
        else float(error_bound_override)
    )
    if not math.isfinite(error_bound) or error_bound <= 0.0:
        raise ValueError("error_bound_override must be finite and positive")
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive")
    radius = training_args.get("radius")
    levels = int(dataset[0].shape[0])
    vertical_coords = _canonical_vertical_coords(predictor, levels)

    warmup_count = min(warmup_batches, len(loader))
    if warmup_count:
        warmup_progress = tqdm(
            islice(loader, warmup_count),
            total=warmup_count,
            desc=f"{spec.var_name} bs={batch_size} warmup",
            unit="batch",
            dynamic_ncols=True,
            disable=not progress_bar,
        )
        for fields_cpu in warmup_progress:
            _run_batch(
                fields_cpu,
                predictor,
                device=device,
                error_bound=error_bound,
                radius=radius,
                vertical_coords=vertical_coords,
                zstd_level=zstd_level,
                verify_reconstruction=verify_reconstruction,
                coder_workers=coder_workers,
                include_endpoint_transfers=include_endpoint_transfers,
            )

    totals: dict[str, float] = {
        "samples": 0,
        "numel": 0,
        "input_bytes": 0,
        "compressed_bytes": 0,
        "unpred_count": 0,
        "unpred_raw_bytes": 0,
        "unpred_zstd_bytes": 0,
        "model_encode_seconds": 0.0,
        "entropy_encode_seconds": 0.0,
        "input_transfer_seconds": 0.0,
        "compression_wall_seconds": 0.0,
        "model_decode_seconds": 0.0,
        "entropy_decode_seconds": 0.0,
        "output_transfer_seconds": 0.0,
        "decompression_wall_seconds": 0.0,
        "sse": 0.0,
        "sae": 0.0,
        "max_absolute_error": 0.0,
        "source_min": math.inf,
        "source_max": -math.inf,
    }
    measured_batches = 0
    measured_count = len(loader)
    progress = tqdm(
        loader,
        total=measured_count,
        desc=f"{spec.var_name} bs={batch_size}",
        unit="batch",
        dynamic_ncols=True,
        disable=not progress_bar,
    )
    for fields_cpu in progress:
        values = _run_batch(
            fields_cpu,
            predictor,
            device=device,
            error_bound=error_bound,
            radius=radius,
            vertical_coords=vertical_coords,
            zstd_level=zstd_level,
            verify_reconstruction=verify_reconstruction,
            coder_workers=coder_workers,
            include_endpoint_transfers=include_endpoint_transfers,
        )
        measured_batches += 1
        for key in totals:
            if key == "max_absolute_error":
                totals[key] = max(totals[key], float(values[key]))
            elif key == "source_min":
                totals[key] = min(totals[key], float(values[key]))
            elif key == "source_max":
                totals[key] = max(totals[key], float(values[key]))
            else:
                totals[key] += float(values[key])
    if measured_batches == 0:
        raise RuntimeError("no measured batches were processed")

    samples = int(totals["samples"])
    numel = int(totals["numel"])
    input_bytes = int(totals["input_bytes"])
    compressed_bytes = int(totals["compressed_bytes"])
    compression_seconds = (
        totals["compression_wall_seconds"]
        if include_endpoint_transfers
        else totals["model_encode_seconds"] + totals["entropy_encode_seconds"]
    )
    decompression_seconds = (
        totals["decompression_wall_seconds"]
        if include_endpoint_transfers
        else totals["entropy_decode_seconds"] + totals["model_decode_seconds"]
    )
    try:
        available_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        available_cpus = os.cpu_count() or 1
    worker_limit = workspace_workers(
        coder_workers, batch_size, math.prod(predictor.field_shape)
    )
    mse = totals["sse"] / numel
    data_range = totals["source_max"] - totals["source_min"]
    psnr = (
        math.inf
        if mse == 0
        else -math.inf
        if data_range <= 0
        else 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)
    )
    record = {
        "scheme": "ECHO",
        "alpha": alpha,
        "var": spec.var_name,
        "run_name": spec.run_name,
        "split": split,
        "batch_size": batch_size,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device_index),
        "checkpoint": str(spec.checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "manifest": str(spec.manifest_path),
        "error_bound": error_bound,
        "zstd_level": zstd_level,
        "coder_workers": "auto_bounded" if coder_workers is None else coder_workers,
        "available_cpus": available_cpus,
        "effective_coder_workers": min(batch_size, worker_limit),
        "entropy_parallelism": "independent_time_level",
        "throughput_scope": (
            "memory_to_memory_including_cpu_gpu_endpoint_transfers_excluding_disk_io"
            if include_endpoint_transfers
            else "codec_pipeline_excluding_endpoint_transfers_and_disk_io"
        ),
        "reconstruction_check_enabled": verify_reconstruction,
        "strict_unpred_fallback_enabled": True,
        "decode_stage_timing": "CPU-result wait and remaining bounded decode pipeline",
        "dataset_scope": "all_selected_split_timestamps",
        "warmup_batches": warmup_batches,
        "measured_batches": measured_batches,
        "samples": samples,
        "numel": numel,
        "input_bytes": input_bytes,
        "compressed_bytes": compressed_bytes,
        "unpred_count": int(totals["unpred_count"]),
        "unpred_ratio": totals["unpred_count"] / numel,
        "unpred_raw_bytes": int(totals["unpred_raw_bytes"]),
        "unpred_zstd_bytes": int(totals["unpred_zstd_bytes"]),
        "cpr": input_bytes / compressed_bytes,
        "compression_ratio": input_bytes / compressed_bytes,
        "bpd": 8.0 * compressed_bytes / numel,
        "mae": totals["sae"] / numel,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "psnr": psnr,
        "max_absolute_error": totals["max_absolute_error"],
        "model_encode_seconds": totals["model_encode_seconds"],
        "entropy_encode_seconds": totals["entropy_encode_seconds"],
        "input_transfer_seconds": totals["input_transfer_seconds"],
        "compression_time_sec": compression_seconds,
        "entropy_decode_seconds": totals["entropy_decode_seconds"],
        "model_decode_seconds": totals["model_decode_seconds"],
        "output_transfer_seconds": totals["output_transfer_seconds"],
        "decompression_time_sec": decompression_seconds,
        "compression_samples_per_sec": samples / compression_seconds,
        "decompression_samples_per_sec": samples / decompression_seconds,
        "compression_mib_per_sec": input_bytes / (1024**2) / compression_seconds,
        "decompression_mib_per_sec": input_bytes / (1024**2) / decompression_seconds,
    }
    del predictor
    torch.cuda.empty_cache()
    return record


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def print_record(record: dict[str, Any]) -> None:
    print(json.dumps(record, ensure_ascii=False, allow_nan=True), flush=True)

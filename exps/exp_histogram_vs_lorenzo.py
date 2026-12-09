"""Compare ECHO and classical Lorenzo on one complete timestamp."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from _common import nonnegative_int, resolve_run  # noqa: E402
from coder import compress_structured_bitstream  # noqa: E402
from configs.datasets import (  # noqa: E402
    DATASET_NAMES,
    validate_dataset_variable,
)
from configs.paths import DEFAULT_EXPERIMENT_ROOT  # noqa: E402
from dataset.data_module import ClimateTensorDataset, timestamp_key  # noqa: E402
from evaluation.compress import _load_predictor  # noqa: E402
from evaluation.compression_test import ClassicalLorenzoPredictor  # noqa: E402
from models.runtime.codec import encode_field  # noqa: E402
from models.runtime.quantizer import UNPRED_SYMBOL  # noqa: E402


TIMESTAMP_RE = re.compile(r"^\d{10}$")


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--var-name", choices=("u", "q", "t", "z"), required=True)
    parser.add_argument("--timestamp", required=True, help="YYYYMMDDHH")
    parser.add_argument("--error-bound", type=_positive_float, required=True)
    parser.add_argument(
        "--log-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "logs" / "pw" / "rate_proxy",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--device", "--gpu", dest="device", type=nonnegative_int, default=0)
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Must not already exist.",
    )
    parser.add_argument(
        "--save-arrays",
        action="store_true",
        help="Also save full prediction, residual, and reconstruction arrays.",
    )
    return parser


def _field_at_timestamp(
    dataset_name: str,
    data_root: Path,
    var_name: str,
    timestamp: str,
) -> torch.Tensor:
    dataset = ClimateTensorDataset(
        data_root=str(data_root),
        dataset_name=dataset_name,
        var_name=var_name,
        years=(timestamp[:4],),
    )
    matches = [
        index
        for index, path in enumerate(dataset.files)
        if timestamp_key(path) == timestamp
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one {timestamp}.fp32 for {var_name}, found {len(matches)}"
        )
    return dataset[matches[0]]


def _symbols_and_unpred(
    stream: Any,
) -> tuple[Counter[int], dict[str, float] | None]:
    counter: Counter[int] = Counter()
    unpred_count = 0
    unpred_sum = 0.0
    unpred_square_sum = 0.0
    unpred_minimum = math.inf
    unpred_maximum = -math.inf
    for block in stream.blocks:
        quantized = block.quantized
        valid = quantized.valid_mask
        unpred = quantized.unpred_mask
        assert unpred is not None
        effective = quantized.effective_symbols()
        coded = torch.where(
            unpred,
            torch.full_like(effective, UNPRED_SYMBOL),
            effective,
        )
        unique, counts = torch.unique(coded[valid], return_counts=True)
        counter.update(
            {
                int(symbol): int(count)
                for symbol, count in zip(unique.tolist(), counts.tolist())
            }
        )
        values = quantized.unpred_values
        assert values is not None
        selected = values[valid & unpred].double()
        if selected.numel():
            unpred_count += int(selected.numel())
            unpred_sum += float(selected.sum().item())
            unpred_square_sum += float((selected * selected).sum().item())
            unpred_minimum = min(unpred_minimum, float(selected.min().item()))
            unpred_maximum = max(unpred_maximum, float(selected.max().item()))
    if not unpred_count:
        return counter, None
    mean = unpred_sum / unpred_count
    variance = max(0.0, unpred_square_sum / unpred_count - mean * mean)
    return counter, {
        "minimum": unpred_minimum,
        "maximum": unpred_maximum,
        "mean": mean,
        "standard_deviation": math.sqrt(variance),
    }


def _tensor_stats(values: torch.Tensor) -> dict[str, float]:
    work = values.detach().double()
    return {
        "minimum": float(work.min().item()),
        "maximum": float(work.max().item()),
        "mean": float(work.mean().item()),
        "standard_deviation": float(work.std(unbiased=False).item()),
    }


def _prediction_histogram(values: torch.Tensor, bins: int = 256) -> tuple[np.ndarray, np.ndarray]:
    minimum = float(values.min().item())
    maximum = float(values.max().item())
    if minimum == maximum:
        edges = np.array([minimum - 0.5, maximum + 0.5], dtype=np.float64)
        return edges, np.array([values.numel()], dtype=np.float64)
    counts = torch.histc(
        values.detach().float().cpu(),
        bins=bins,
        min=minimum,
        max=maximum,
    )
    edges = np.linspace(minimum, maximum, bins + 1, dtype=np.float64)
    return edges, counts.double().cpu().numpy()


def _scheme_result(
    name: str,
    predictor: torch.nn.Module,
    field_cpu: torch.Tensor,
    *,
    error_bound: float,
    radius: int | None,
    zstd_level: int,
    output_dir: Path,
    save_arrays: bool,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray], Counter[int]]:
    anchor = next(predictor.parameters())
    field = field_cpu.to(device=anchor.device, dtype=anchor.dtype)
    stream, reconstruction = encode_field(
        field,
        predictor,
        error_bound,
        radius=radius,
        verify_reconstruction=True,
    )
    prediction = predictor(reconstruction.unsqueeze(0))[0]
    residual = field - prediction
    counter, unpred_stats = _symbols_and_unpred(stream)
    payload, coder_stats = compress_structured_bitstream(
        stream,
        zstd_level=zstd_level,
    )
    total_symbols = sum(counter.values())
    entropy = -sum(
        (count / total_symbols) * math.log2(count / total_symbols)
        for count in counter.values()
    )
    unpred_count = int(stream.unpred_count)
    result = {
        "scheme": name,
        "error_bound": error_bound,
        "quantization_step": 2.0 * error_bound,
        "values": int(field.numel()),
        "input_bytes": int(field.numel() * field.element_size()),
        "compressed_bytes": len(payload),
        "cpr": field.numel() * field.element_size() / len(payload),
        "prediction": _tensor_stats(prediction),
        "residual": _tensor_stats(residual),
        "reconstruction_max_absolute_error": float(
            (field - reconstruction).abs().max().item()
        ),
        "symbol_count": total_symbols,
        "unique_symbol_count": len(counter),
        "zero_symbol_count": counter.get(0, 0),
        "zero_symbol_frequency": counter.get(0, 0) / total_symbols,
        "empirical_symbol_entropy_bits": entropy,
        "unpred_count": unpred_count,
        "unpred_frequency": unpred_count / total_symbols,
        "unpred_values": unpred_stats,
        "huffman_bit_count": coder_stats.huffman_bit_count,
        "codebook_bytes": coder_stats.codebook_bytes,
        "zstd_payload_bytes": coder_stats.zstd_payload_bytes,
    }
    if save_arrays:
        np.savez_compressed(
            output_dir / f"{name.lower()}_arrays.npz",
            prediction=prediction.detach().cpu().numpy(),
            residual=residual.detach().cpu().numpy(),
            reconstruction=reconstruction.detach().cpu().numpy(),
        )
    return result, _prediction_histogram(prediction), counter


def _write_frequencies(
    path: Path,
    counters: dict[str, Counter[int]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("scheme", "symbol", "count", "frequency"),
        )
        writer.writeheader()
        for scheme, counter in counters.items():
            total = sum(counter.values())
            for symbol in sorted(counter):
                writer.writerow(
                    {
                        "scheme": scheme,
                        "symbol": "UNPRED" if symbol == UNPRED_SYMBOL else symbol,
                        "count": counter[symbol],
                        "frequency": counter[symbol] / total,
                    }
                )


def _write_prediction_bins(
    path: Path,
    prediction_histograms: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scheme", "bin_left", "bin_right", "count"))
        for scheme, (edges, counts) in prediction_histograms.items():
            for left, right, count in zip(edges[:-1], edges[1:], counts):
                writer.writerow((scheme, left, right, int(count)))


def main() -> None:
    args = build_parser().parse_args()
    if TIMESTAMP_RE.fullmatch(args.timestamp) is None:
        raise ValueError("--timestamp must have format YYYYMMDDHH")
    validate_dataset_variable(args.dataset, args.var_name)
    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    data_root = args.data_root.expanduser().resolve()
    spec = resolve_run(args.log_root, args.var_name, args.run_name, dataset_name=args.dataset)
    device = torch.device(f"cuda:{args.device}")
    echo, checkpoint = _load_predictor(spec.checkpoint_path, spec.manifest, device)
    lorenzo = ClassicalLorenzoPredictor(echo)
    field = _field_at_timestamp(
        args.dataset,
        data_root,
        args.var_name,
        args.timestamp,
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (
            DEFAULT_EXPERIMENT_ROOT
            / "results"
            / "histogram_vs_lorenzo"
            / args.dataset
            / args.var_name
            / args.timestamp
        ).resolve()
    )
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    radius = spec.manifest["arguments"].get("radius")
    results: dict[str, dict[str, Any]] = {}
    prediction_histograms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    counters: dict[str, Counter[int]] = {}
    for name, predictor in (("ECHO", echo), ("Lorenzo", lorenzo)):
        result, prediction_histogram, counter = _scheme_result(
            name,
            predictor,
            field,
            error_bound=args.error_bound,
            radius=radius,
            zstd_level=args.zstd_level,
            output_dir=output_dir,
            save_arrays=args.save_arrays,
        )
        results[name] = result
        prediction_histograms[name] = prediction_histogram
        counters[name] = counter
    report = {
        "dataset": args.dataset,
        "var_name": args.var_name,
        "timestamp": args.timestamp,
        "source": str(
            data_root
            / args.var_name
            / args.timestamp[:4]
            / args.timestamp[4:6]
            / f"{args.timestamp}.fp32"
        ),
        "run_name": spec.run_name,
        "checkpoint": str(spec.checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "schemes": results,
    }
    (output_dir / "statistics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_frequencies(output_dir / "symbol_frequencies.csv", counters)
    _write_prediction_bins(output_dir / "prediction_bins.csv", prediction_histograms)
    print(f"Saved histogram experiment to {output_dir}", flush=True)


if __name__ == "__main__":
    main()

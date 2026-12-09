"""Evaluate full-test codec metrics across error-bound alpha values."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import sys
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from _common import (  # noqa: E402
    evaluate_run,
    nonnegative_int,
    positive_int,
    print_record,
    resolve_run,
    write_csv,
)
from configs.error_bounds import BASE_ERROR_BOUND_BY_VARIABLE  # noqa: E402
from configs.datasets import (  # noqa: E402
    DATASET_NAMES,
    validate_dataset_variable,
)
from configs.paths import DEFAULT_EXPERIMENT_ROOT  # noqa: E402
from utils.argparse_compat import BooleanOptionalAction  # noqa: E402


DEFAULT_VARIABLES = ("u", "q", "t", "z")
DEFAULT_ALPHAS = tuple(Decimal(index) / Decimal(10) for index in range(1, 11))


def _positive_decimal(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"invalid decimal value: {value}") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise argparse.ArgumentTypeError("alpha must be finite and positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument(
        "--vars",
        nargs="+",
        default=list(DEFAULT_VARIABLES),
        choices=sorted(BASE_ERROR_BOUND_BY_VARIABLE),
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=_positive_decimal,
        default=list(DEFAULT_ALPHAS),
        help="Error-bound multipliers; default: 0.1,0.2,...,1.0.",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "logs" / "pw" / "rate_proxy",
        help="Root containing VAR/RUN/manifest.json for PW+rate-proxy.",
    )
    parser.add_argument(
        "--run-name",
        help="Optional exact run name; normally omitted to resolve each variable.",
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
        help="Dataset scope.",
    )
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--num-workers", type=nonnegative_int, default=2)
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument(
        "--coder-workers",
        type=nonnegative_int,
        default=0,
        help="Parallel timestamp coder workers; 0 uses available CPUs.",
    )
    parser.add_argument("--warmup-batches", type=nonnegative_int, default=1)
    parser.add_argument(
        "--results-path",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "results" / "metrics_vs_alpha.csv",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing result instead of resuming completed points.",
    )
    parser.add_argument(
        "--progress-bar",
        action=BooleanOptionalAction,
        default=True,
    )
    return parser


def _read_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _completed_keys(records: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {
        (str(record["var"]), str(Decimal(str(record["alpha"])).normalize()))
        for record in records
        if record.get("var") and record.get("alpha")
    }


def _validate_existing(
    records: list[dict[str, Any]],
    *,
    batch_size: int,
    split: str,
    zstd_level: int,
) -> None:
    for record in records:
        if record.get("batch_size") != str(batch_size):
            raise ValueError("existing sweep uses a different batch size")
        if record.get("split") != split:
            raise ValueError("existing sweep uses a different dataset split")
        if record.get("zstd_level") != str(zstd_level):
            raise ValueError("existing sweep uses a different Zstd level")


def main() -> None:
    args = build_parser().parse_args()
    variables = list(dict.fromkeys(args.vars))
    for var_name in variables:
        validate_dataset_variable(args.dataset, var_name)
    alphas = list(dict.fromkeys(args.alphas))
    if len(variables) != len(args.vars):
        raise ValueError("duplicate variables are not allowed")
    if len(alphas) != len(args.alphas):
        raise ValueError("duplicate alpha values are not allowed")

    output = args.results_path.expanduser().resolve()
    records = [] if args.overwrite else _read_existing(output)
    if records:
        _validate_existing(
            records,
            batch_size=args.batch_size,
            split=args.split,
            zstd_level=args.zstd_level,
        )
    completed = _completed_keys(records)

    specs = {
        var_name: resolve_run(
            args.log_root.expanduser().resolve(),
            var_name,
            args.run_name,
            dataset_name=args.dataset,
        )
        for var_name in variables
    }
    total = len(variables) * len(alphas)
    point = 0
    for var_name in variables:
        base_error_bound = float(BASE_ERROR_BOUND_BY_VARIABLE[var_name])
        for alpha_decimal in alphas:
            point += 1
            alpha_key = str(alpha_decimal.normalize())
            if (var_name, alpha_key) in completed:
                print(
                    f"[{point}/{total}] skipping completed "
                    f"var={var_name} alpha={alpha_decimal}",
                    flush=True,
                )
                continue
            alpha = float(alpha_decimal)
            error_bound = float(alpha_decimal * Decimal(str(base_error_bound)))
            if not math.isfinite(error_bound) or error_bound <= 0.0:
                raise ValueError("resolved error bound must be finite and positive")
            print(
                f"[{point}/{total}] starting var={var_name} alpha={alpha_decimal} "
                f"error_bound={error_bound} batch_size={args.batch_size}",
                flush=True,
            )
            record = evaluate_run(
                specs[var_name],
                dataset_name=args.dataset,
                batch_size=args.batch_size,
                split=args.split,
                data_root=args.data_root,
                num_workers=args.num_workers,
                warmup_batches=args.warmup_batches,
                device_index=args.device,
                zstd_level=args.zstd_level,
                coder_workers=args.coder_workers or None,
                progress_bar=args.progress_bar,
                alpha=alpha,
                error_bound_override=error_bound,
            )
            record.update(
                dataset=args.dataset,
                structure="pw",
                loss="rate_proxy",
                base_error_bound=base_error_bound,
                quantization_step=2.0 * error_bound,
            )
            records.append(record)
            write_csv(output, records)
            completed.add((var_name, alpha_key))
            print_record(record)
            print(
                f"[{point}/{total}] saved var={var_name} alpha={alpha_decimal} "
                f"CPR={record['cpr']:.6f} PSNR={record['psnr']:.6f} "
                f"to {output}",
                flush=True,
            )
    print(f"Completed error-bound sweep: {output}", flush=True)


if __name__ == "__main__":
    main()

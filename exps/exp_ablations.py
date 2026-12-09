"""Evaluate full-test structure and loss ablations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

try:
    import lightning.pytorch as pl
except ModuleNotFoundError:
    import pytorch_lightning as pl
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from _common import nonnegative_int, positive_int, resolve_run
from configs.data import climate_data_config
from configs.datasets import (
    DATASET_NAMES,
    dataset_spec,
    resolve_data_root,
    validate_dataset_variable,
)
from configs.paths import DEFAULT_EXPERIMENT_ROOT
from dataset.data_module import ClimateCausalDataModule
from evaluation.compress import _canonical_vertical_coords, _load_predictor
from evaluation.compression_test import FullCompressionTestModule
from utils.argparse_compat import BooleanOptionalAction


STRUCTURES = ("baseline", "pw")
LOSS_TAGS = ("mse", "rate_proxy", "nll")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--structures",
        nargs="+",
        choices=STRUCTURES,
        default=list(STRUCTURES),
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=LOSS_TAGS,
        default=list(LOSS_TAGS),
    )
    parser.add_argument("--var-name", required=True)
    parser.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    parser.add_argument(
        "--log-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "logs",
    )
    parser.add_argument(
        "--run-name",
        help="Explicit run name; valid only when one ablation item is selected.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root containing metadata.json and VARIABLE/YYYY/MM/*.fp32.",
    )
    parser.add_argument("--test-years", nargs="+", help="Override manifest test years.")
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--num-workers", type=nonnegative_int, default=2)
    parser.add_argument(
        "--device",
        "--gpu",
        dest="device",
        type=nonnegative_int,
        default=0,
    )
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument(
        "--coder-workers",
        type=nonnegative_int,
        default=0,
        help="0 selects up to two workers within the CPU memory budget.",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        help="CSV output path; compressed byte streams are never written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing result CSV.",
    )
    parser.add_argument(
        "--progress-bar",
        action=BooleanOptionalAction,
        default=True,
    )
    return parser


def _default_results_path(var_name: str, items: list[tuple[str, str]]) -> Path:
    label = "__".join(
        f"{structure}_{loss_tag}" for structure, loss_tag in items
    )
    return (
        DEFAULT_EXPERIMENT_ROOT
        / "results"
        / "ablations"
        / var_name
        / f"{label}.csv"
    )


def _parameter_bytes(model: torch.nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )


def main() -> None:
    args = build_parser().parse_args()
    validate_dataset_variable(args.dataset, args.var_name)
    structures = list(dict.fromkeys(args.structures))
    losses = list(dict.fromkeys(args.losses))
    items = [
        (structure, loss_tag)
        for structure in structures
        for loss_tag in losses
    ]
    if args.run_name is not None and len(items) != 1:
        raise ValueError("--run-name requires exactly one ablation item")
    if not torch.cuda.is_available() or args.device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    pl.seed_everything(42, workers=True)

    specs = {}
    for structure, loss_tag in items:
        item = f"{structure}/{loss_tag}"
        item_log_root = args.log_root.expanduser().resolve() / structure / loss_tag
        spec = resolve_run(
            item_log_root, args.var_name, args.run_name, dataset_name=args.dataset
        )
        manifest = spec.manifest
        training_args = manifest["arguments"]
        if manifest["model_config"]["ablation"] != structure:
            raise ValueError(f"{item} manifest has a different model ablation")
        expected_loss = "rate" if loss_tag == "rate_proxy" else loss_tag
        if training_args["loss"] != expected_loss:
            raise ValueError(f"{item} manifest has loss={training_args['loss']}")
        specs[item] = spec

    reference_manifest = next(iter(specs.values())).manifest
    for item, spec in specs.items():
        if spec.manifest["data_config"] != reference_manifest["data_config"]:
            raise ValueError(f"{item} uses a different data configuration")
        for key in ("error_bound", "radius", "Hb", "Wb", "ph", "pw"):
            if spec.manifest["arguments"].get(key) != reference_manifest[
                "arguments"
            ].get(key):
                raise ValueError(f"{item} differs in training argument {key}")

    device = torch.device(f"cuda:{args.device}")
    predictors: dict[str, torch.nn.Module] = {}
    metadata: dict[str, dict[str, object]] = {}
    for item, spec in specs.items():
        predictor, checkpoint = _load_predictor(
            spec.checkpoint_path, spec.manifest, device
        )
        scheme = item.replace("/", "_")
        training_args = spec.manifest["arguments"]
        predictors[scheme] = predictor
        metadata[scheme] = {
            "ablation_item": item,
            "structure": spec.manifest["model_config"]["ablation"],
            "loss_tag": item.split("/", 1)[1],
            "primary_loss": training_args["loss"],
            "standard_regularization": training_args["standard_regularization"],
            "smoothness_regularization": training_args["smoothness_regularization"],
            "run_name": spec.run_name,
            "checkpoint": spec.checkpoint_path,
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            "manifest": spec.manifest_path,
            "model_parameter_bytes": _parameter_bytes(predictor),
        }

    raw_data_config = dict(reference_manifest["data_config"])
    raw_data_config.update(
        var_name=args.var_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    if args.test_years is not None:
        raw_data_config["test_years"] = args.test_years
    elif (
        raw_data_config.get("split_ratios") is None
        and raw_data_config.get("test_years") is None
    ):
        raw_data_config["test_years"] = dataset_spec(args.dataset).test_years
    raw_data_config["dataset_name"] = args.dataset
    raw_data_config["data_root"] = resolve_data_root(
        args.dataset,
        args.data_root,
    )
    data_module = ClimateCausalDataModule(climate_data_config(raw_data_config))
    data_module.setup("test")
    if data_module.test_dataset is None:
        raise RuntimeError("Lightning test dataset was not created")
    selected_samples = len(data_module.test_dataset)
    expected_samples = selected_samples

    results_path = (
        args.results_path.expanduser().resolve()
        if args.results_path is not None
        else _default_results_path(args.var_name, items).resolve()
    )
    if results_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"result already exists: {results_path}; pass --overwrite to replace it"
        )
    training_args = reference_manifest["arguments"]
    levels = int(data_module.test_dataset[0].shape[0])
    reference_predictor = next(iter(predictors.values()))
    module = FullCompressionTestModule(
        predictors,
        var_name=args.var_name,
        scheme_metadata=metadata,
        error_bound=float(training_args["error_bound"]),
        radius=training_args.get("radius"),
        vertical_coords=_canonical_vertical_coords(reference_predictor, levels),
        zstd_level=args.zstd_level,
        coder_workers=args.coder_workers or None,
        results_path=results_path,
        expected_samples=expected_samples,
        test_scope=(
            "shuffled_test_split" if raw_data_config.get("split_ratios") is not None
            else "full_explicit_test_years"
        ),
    )

    print(
        f"Starting ablation metrics var={args.var_name} items={list(specs)} "
        f"samples={expected_samples} test_scope=full "
        f"batch_size={args.batch_size} "
        f"device={device} output={results_path}",
        flush=True,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[args.device],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=args.progress_bar,
        deterministic=False,
        num_sanity_val_steps=0,
        limit_test_batches=1.0,
    )
    trainer.test(module, datamodule=data_module)


if __name__ == "__main__":
    main()

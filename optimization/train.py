"""Command-line training entry point for closed-loop ECHO optimization."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
from typing import Any

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
except ModuleNotFoundError:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
import torch

from configs.data import ClimateDataConfig
from configs.datasets import (
    DATASET_NAMES,
    dataset_spec,
    resolve_data_root,
    validate_dataset_variable,
)
from configs.error_bounds import (
    BASE_ERROR_BOUND_BY_VARIABLE,
    UNIFIED_ALPHA,
    resolve_error_bound,
)
from configs.model import ECHOModelConfig
from configs.paths import DEFAULT_EXPERIMENT_ROOT
from dataset.data_module import ClimateCausalDataModule
from dataset.vertical import (
    discover_pressure_levels_hpa,
    pressure_level_metadata_from_values,
)
from optimization.training import ECHOTrainingModule, LOSS_KINDS
from optimization.coder_checkpoint import (
    CompressedBytesCheckpoint,
    LatestStateCheckpoint,
)
from utils.torch_compat import (
    load_checkpoint,
    set_highest_float32_matmul_precision,
)
from utils.argparse_compat import BooleanOptionalAction


TRAINING_SEED = 42


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _ratio(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed < 1.0:
        raise argparse.ArgumentTypeError("value must be in (0, 1)")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train learned Lorenzo ablations on complete fields."
    )

    data = parser.add_argument_group("data")
    data.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    data.add_argument(
        "--data-root",
        required=True,
        help="Root containing metadata.json and VARIABLE/YYYY/MM/*.fp32.",
    )
    data.add_argument("--var-name", default="u")
    data.add_argument(
        "--split-ratios",
        nargs=3,
        type=float,
        metavar=("TRAIN", "VAL", "TEST"),
        help="Shuffle all timestamps into train/val/test, e.g. 6 2 2; no years.",
    )
    data.add_argument(
        "--train-ratio",
        type=_ratio,
        help=(
            "Split --train-years by timestamp into train/validation sets. "
            "Without ratio options, use the dataset's year preset."
        ),
    )
    data.add_argument(
        "--train-years",
        nargs="+",
        help="Training years, or the complete pool for ratio-based splitting.",
    )
    data.add_argument(
        "--val-years",
        nargs="+",
        help=(
            "Full validation years; forbidden with --train-ratio or --split-ratios."
        ),
    )
    data.add_argument("--batch-size", type=_positive_int, default=2)
    data.add_argument("--num-workers", type=_nonnegative_int, default=2)
    data.add_argument("--split-seed", type=int, default=42)
    data.add_argument(
        "--pressure-levels-hpa",
        nargs="+",
        type=float,
        help=(
            "Explicit pressure coordinates in tensor level order. By default they "
            "are read from verified metadata, with the recorded source NetCDF "
            "as fallback."
        ),
    )

    geometry = parser.add_argument_group("geometry")
    geometry.add_argument("--hb", dest="Hb", type=_positive_int, default=16)
    geometry.add_argument("--wb", dest="Wb", type=_positive_int, default=32)
    geometry.add_argument("--ph", type=_positive_int, default=2)
    geometry.add_argument("--pw", type=_positive_int, default=4)

    model = parser.add_argument_group("model")
    model.add_argument(
        "--ablation",
        choices=("baseline", "pw"),
        required=True,
        help=(
            "baseline learns one globally shared six-parameter 3D stencil; "
            "pw learns one six-parameter stencil per complete-history position."
        ),
    )

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument(
        "--error-bound",
        type=float,
        help=(
            "Explicit absolute error bound. By default it is resolved from "
            "--var-name using the fixed alpha=0.1 experiment convention."
        ),
    )
    optimization.add_argument(
        "--loss",
        choices=LOSS_KINDS,
        default="rate",
        help="Primary data objective before optional stencil regularization.",
    )
    optimization.add_argument(
        "--lr",
        type=float,
        default=1.0e-3,
        help=(
            "Peak AdamW learning rate. Training warms up from 0.1*lr for 20 "
            "optimizer steps. Ordinary losses then use ReduceLROnPlateau; the "
            "MSE+NLL curriculum switches to its lower cosine schedule."
        ),
    )
    optimization.add_argument("--weight-decay", type=float, default=0.0)
    optimization.add_argument(
        "--soft-histogram-radius",
        type=_positive_int,
        default=4096,
        help="Inclusive symbol radius used by the differentiable entropy histogram.",
    )
    optimization.add_argument(
        "--soft-histogram-tail-weight",
        type=float,
        default=1.0,
        help="Linear guard applied only outside the soft histogram support.",
    )
    optimization.add_argument(
        "--auxiliary-loss-weight",
        type=float,
        default=1.0e-2,
        help="Weight of the rate or entropy term in a composite MSE objective.",
    )
    optimization.add_argument("--mse-min-epochs", type=_positive_int, default=20)
    optimization.add_argument("--mse-max-epochs", type=_positive_int, default=50)
    optimization.add_argument("--mse-plateau-patience", type=_positive_int, default=5)
    optimization.add_argument("--mse-plateau-threshold", type=float, default=1.0e-3)
    optimization.add_argument("--rate-ramp-epochs", type=_positive_int, default=10)
    optimization.add_argument("--rate-max-weight", type=float, default=5.0e-2)
    optimization.add_argument("--finetune-lr-factor", type=float, default=0.2)
    optimization.add_argument("--finetune-min-lr-factor", type=float, default=0.02)
    optimization.add_argument(
        "--standard-regularization",
        type=float,
        default=1.0e-4,
        help="Penalty on each local stencil's deviation from classical Lorenzo.",
    )
    optimization.add_argument(
        "--smoothness-regularization",
        type=float,
        default=1.0e-3,
        help="Penalty on coefficient differences between adjacent grid positions.",
    )
    optimization.add_argument("--radius", type=_nonnegative_int)

    trainer = parser.add_argument_group("trainer")
    trainer.add_argument("--epochs", type=_positive_int, default=1)
    trainer.add_argument(
        "--device",
        "--gpu",
        dest="device",
        type=_nonnegative_int,
        default=0,
    )
    trainer.add_argument("--precision", default="32-true")
    trainer.add_argument("--log-every-n-steps", type=_positive_int, default=1)
    trainer.add_argument(
        "--coder-validation",
        action=BooleanOptionalAction,
        default=True,
        help=(
            "Run true Huffman+Zstd CPR validation during training. "
            "Use --no-coder-validation to disable it without changing "
            "--coder-every-n-epochs."
        ),
    )
    trainer.add_argument("--coder-every-n-epochs", type=_positive_int, default=5)
    trainer.add_argument("--zstd-level", type=int, default=3)
    trainer.add_argument("--coder-workers", type=_positive_int)
    trainer.add_argument(
        "--log-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "logs",
        help="Artifact log root; structure/loss/variable/run is appended.",
    )
    trainer.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_EXPERIMENT_ROOT / "ckpt",
        help="Artifact checkpoint root; structure/loss/variable/run is appended.",
    )
    trainer.add_argument("--run-name")
    trainer.add_argument("--resume", type=Path)
    trainer.add_argument(
        "--init-checkpoint",
        type=Path,
        help=(
            "Initialize predictor weights from a checkpoint but start a fresh "
            "optimizer, scheduler, epoch count, and output run."
        ),
    )
    trainer.add_argument(
        "--progress-bar",
        action=BooleanOptionalAction,
        default=True,
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    validate_dataset_variable(args.dataset, args.var_name)
    if args.split_ratios is not None:
        ClimateDataConfig(
            data_root=args.data_root,
            dataset_name=args.dataset,
            split_ratios=args.split_ratios,
            split_seed=args.split_seed,
            train_years=args.train_years,
            val_years=args.val_years,
            train_ratio=args.train_ratio,
        )
    elif args.train_ratio is not None:
        if args.train_years is None:
            raise ValueError("--train-ratio requires --train-years")
        if args.val_years is not None:
            raise ValueError("--val-years is forbidden with --train-ratio")
    elif args.train_years is None or args.val_years is None:
        raise ValueError(
            "without --train-ratio, --train-years and --val-years are both required"
        )
    if args.val_years is not None:
        overlap = sorted(set(args.train_years).intersection(args.val_years))
        if overlap:
            raise ValueError(f"train/validation years overlap: {overlap}")
    if args.error_bound <= 0:
        raise ValueError("error-bound must be positive")
    if args.lr <= 0:
        raise ValueError("lr must be positive")
    if args.weight_decay < 0:
        raise ValueError("weight-decay must be non-negative")
    if (
        not math.isfinite(args.soft_histogram_tail_weight)
        or args.soft_histogram_tail_weight < 0
    ):
        raise ValueError("soft-histogram-tail-weight must be finite and non-negative")
    if not math.isfinite(args.auxiliary_loss_weight) or args.auxiliary_loss_weight < 0:
        raise ValueError("auxiliary-loss-weight must be finite and non-negative")
    if args.mse_max_epochs < args.mse_min_epochs:
        raise ValueError("mse-max-epochs must be >= mse-min-epochs")
    for name in (
        "mse_plateau_threshold",
        "rate_max_weight",
        "finetune_lr_factor",
        "finetune_min_lr_factor",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name.replace('_', '-')} must be finite and positive")
    if args.mse_plateau_threshold >= 1.0:
        raise ValueError("mse-plateau-threshold must be less than one")
    if args.finetune_lr_factor > 1.0:
        raise ValueError("finetune-lr-factor must be <= 1")
    if args.finetune_min_lr_factor > args.finetune_lr_factor:
        raise ValueError("finetune-min-lr-factor must not exceed finetune-lr-factor")
    if args.standard_regularization < 0:
        raise ValueError("standard-regularization must be non-negative")
    if args.smoothness_regularization < 0:
        raise ValueError("smoothness-regularization must be non-negative")
    if args.pressure_levels_hpa is not None and any(
        not math.isfinite(value) or value <= 0 for value in args.pressure_levels_hpa
    ):
        raise ValueError("pressure-levels-hpa values must be finite and positive")
    if args.Hb % args.ph != 0 or args.Wb % args.pw != 0:
        raise ValueError("Hb/Wb must be divisible by ph/pw")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training entry point")
    if args.device >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device {args.device} is unavailable; found {torch.cuda.device_count()} device(s)"
        )
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {args.resume}")
    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        raise FileNotFoundError(
            f"initialization checkpoint not found: {args.init_checkpoint}"
        )
    if args.resume is not None and args.init_checkpoint is not None:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")


def _initialize_predictor(
    predictor: torch.nn.Module,
    checkpoint_path: Path,
) -> None:
    checkpoint = load_checkpoint(checkpoint_path)
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"checkpoint has no Lightning state_dict: {checkpoint_path}")
    prefix = "predictor."
    predictor_state = {
        key[len(prefix) :]: value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }
    if not predictor_state:
        raise ValueError(f"checkpoint has no predictor weights: {checkpoint_path}")
    incompatible = predictor.load_state_dict(predictor_state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(
            "initialization checkpoint is structurally incompatible: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )


def _serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            values[key] = str(value)
        else:
            values[key] = value
    return values


def _apply_dataset_split_defaults(args: argparse.Namespace) -> None:
    if (
        args.split_ratios is not None
        or args.train_ratio is not None
        or args.train_years is not None
        or args.val_years is not None
    ):
        return
    spec = dataset_spec(args.dataset)
    args.train_ratio = spec.train_ratio
    args.train_years = list(spec.train_years)
    args.val_years = None if spec.val_years is None else list(spec.val_years)


def run(args: argparse.Namespace) -> Path:
    args.data_root = resolve_data_root(args.dataset, args.data_root)
    _apply_dataset_split_defaults(args)
    error_bound_was_overridden = args.error_bound is not None
    args.error_bound = resolve_error_bound(args.var_name, args.error_bound)
    _validate_args(args)
    pl.seed_everything(TRAINING_SEED, workers=True)
    set_highest_float32_matmul_precision()

    run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run-name must be one non-empty path component")
    loss_tag = "rate_proxy" if args.loss == "rate" else args.loss
    log_dir = (
        args.log_root.expanduser().resolve()
        / args.ablation
        / loss_tag
        / args.var_name
        / run_name
    )
    checkpoint_dir = (
        args.checkpoint_root.expanduser().resolve()
        / args.ablation
        / loss_tag
        / args.var_name
        / run_name
    )
    existing = [path for path in (log_dir, checkpoint_dir) if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite an existing training run path: "
            + ", ".join(str(path) for path in existing)
        )
    log_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    data_config = ClimateDataConfig(
        data_root=args.data_root,
        dataset_name=args.dataset,
        var_name=args.var_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split_seed=args.split_seed,
        train_years=args.train_years,
        val_years=args.val_years,
        train_ratio=args.train_ratio,
        test_years=(
            None if args.split_ratios is not None else dataset_spec(args.dataset).test_years
        ),
        split_ratios=args.split_ratios,
    )
    data_module = ClimateCausalDataModule(data_config)
    data_module.setup("fit")
    assert data_module.train_dataset is not None
    assert data_module.val_dataset is not None

    if args.pressure_levels_hpa is None:
        pressure_metadata = discover_pressure_levels_hpa(args.data_root, args.var_name)
    else:
        pressure_metadata = pressure_level_metadata_from_values(
            args.data_root,
            args.var_name,
            args.pressure_levels_hpa,
            source="command line --pressure-levels-hpa",
        )

    sample = data_module.train_dataset[0]
    if not isinstance(sample, torch.Tensor) or sample.ndim != 3:
        raise ValueError("field dataset must return tensors with shape [L,H,W]")
    dimensions = 2 if int(sample.shape[0]) == 1 else 3

    model_config = ECHOModelConfig(
        dimensions=dimensions,
        field_shape=tuple(int(value) for value in sample.shape),
        ablation=args.ablation,
        Hb=args.Hb,
        Wb=args.Wb,
        ph=args.ph,
        pw=args.pw,
    )
    predictor = model_config.build()
    if args.init_checkpoint is not None:
        _initialize_predictor(predictor, args.init_checkpoint.expanduser().resolve())
    module = ECHOTrainingModule(
        predictor,
        error_bound=args.error_bound,
        loss_kind=args.loss,
        max_learning_rate=args.lr,
        weight_decay=args.weight_decay,
        standard_regularization=args.standard_regularization,
        smoothness_regularization=args.smoothness_regularization,
        soft_histogram_radius=args.soft_histogram_radius,
        soft_histogram_tail_weight=args.soft_histogram_tail_weight,
        auxiliary_loss_weight=args.auxiliary_loss_weight,
        curriculum_mse_min_epochs=args.mse_min_epochs,
        curriculum_mse_max_epochs=args.mse_max_epochs,
        curriculum_plateau_patience=args.mse_plateau_patience,
        curriculum_plateau_threshold=args.mse_plateau_threshold,
        curriculum_rate_ramp_epochs=args.rate_ramp_epochs,
        curriculum_rate_max_weight=args.rate_max_weight,
        curriculum_finetune_lr_factor=args.finetune_lr_factor,
        curriculum_finetune_min_lr_factor=args.finetune_min_lr_factor,
        radius=args.radius,
    )

    manifest = {
        "arguments": _serializable_args(args),
        "data_config": asdict(data_config),
        "model_config": asdict(model_config),
        "train_samples": len(data_module.train_dataset),
        "validation_timestamps": len(data_module.val_dataset),
        "test_timestamps": (
            len(data_module.test_dataset) if data_module.test_dataset is not None else None
        ),
        "model_parameters": sum(parameter.numel() for parameter in predictor.parameters()),
        "prediction_mode": predictor.architecture_config()["prediction_mode"],
        "training_context": "detached_exact_closed_loop_reconstruction",
        "error_bound_convention": {
            "base_error_bound": BASE_ERROR_BOUND_BY_VARIABLE.get(args.var_name),
            "alpha": UNIFIED_ALPHA,
            "absolute_error_bound": args.error_bound,
            "quantization_step": 2.0 * args.error_bound,
            "explicit_override": error_bound_was_overridden,
        },
        "training_objective": {
            "primary": args.loss,
            "rate": "log1p_quantized_residual_magnitude_proxy",
            "mse": "prediction_residual_mean_squared_error",
            "entropy": "per_timestamp_two_bin_soft_histogram_entropy",
            "nll": "hard_symbol_self_information_with_centered_ste_gradient",
            "qmse": "straight_through_runtime_quantized_symbol_mse",
            "mse_rate": "mse_plus_weighted_log1p_symbol_magnitude",
            "mse_entropy": "mse_plus_weighted_soft_histogram_entropy",
            "mse_nll": "mse_plus_weighted_hard_symbol_nll",
            "mse_nll_curriculum": (
                "pure_mse_then_scale_normalized_hard_symbol_nll"
            ),
            "soft_histogram_radius": args.soft_histogram_radius,
            "soft_histogram_tail_weight": args.soft_histogram_tail_weight,
            "auxiliary_loss_weight": args.auxiliary_loss_weight,
            "standard_regularization": args.standard_regularization,
            "smoothness_regularization": args.smoothness_regularization,
            "curriculum": {
                "mse_min_epochs": args.mse_min_epochs,
                "mse_max_epochs": args.mse_max_epochs,
                "plateau_patience": args.mse_plateau_patience,
                "plateau_relative_threshold": args.mse_plateau_threshold,
                "rate_ramp_epochs": args.rate_ramp_epochs,
                "rate_max_weight": args.rate_max_weight,
                "nll_scaling": "lambda_times_transition_mse_over_transition_nll",
                "finetune_lr_factor": args.finetune_lr_factor,
                "finetune_min_lr_factor": args.finetune_min_lr_factor,
                "other_regularization_applied": False,
            },
        },
        "seed": TRAINING_SEED,
        "initialization_checkpoint": (
            str(args.init_checkpoint.expanduser().resolve())
            if args.init_checkpoint is not None
            else None
        ),
        "lr_schedule": (
            {
                "name": "mse_plateau_transition_then_cosine_finetune",
                "max_lr": args.lr,
                "warmup_steps": 20,
                "warmup_start_factor": 0.1,
                "transition_lr_factor": args.finetune_lr_factor,
                "minimum_lr_factor": args.finetune_min_lr_factor,
            }
            if args.loss == "mse_nll_curriculum"
            else {
                "name": "linear_warmup_reduce_on_plateau",
                "max_lr": args.lr,
                "warmup_steps": 20,
                "warmup_start_factor": 0.1,
                "minimum_lr_factor": 0.01,
                "plateau_metric": module.validation_metric,
                "plateau_factor": 0.5,
                "plateau_patience": 1,
                "plateau_threshold": 0.001,
                "plateau_threshold_mode": "rel",
            }
        ),
        "cuda_device": torch.cuda.get_device_name(args.device),
        "paths": {
            "log_dir": str(log_dir),
            "checkpoint_dir": str(checkpoint_dir),
        },
        "coder_checkpoint_selection": {
            "enabled": args.coder_validation,
            "metric": "true_cpp_huffman_zstd_compressed_bytes",
            "scope": "full_validation_set",
            "samples": len(data_module.val_dataset),
            "every_n_epochs": args.coder_every_n_epochs,
            "zstd_level": args.zstd_level,
            "coder_workers": args.coder_workers,
            "compressed_streams_written": False,
        },
        "vertical_coordinates": (
            {
                "kind": "pressure",
                "units": "hPa",
                "values": list(pressure_metadata.values_hpa),
                "source": pressure_metadata.source,
                "usage": "records the level order indexing position-wise weights",
            }
            if pressure_metadata is not None
            else {
                "kind": "normalized_ordinal",
                "source": "model runtime fallback",
            }
        ),
    }
    (log_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=list),
        encoding="utf-8",
    )

    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best_proxy",
        auto_insert_metric_name=False,
        monitor=module.validation_metric,
        mode="min",
        save_top_k=1,
        save_last=False,
        save_on_train_epoch_end=False,
    )
    vertical_coords = (
        list(pressure_metadata.values_hpa)
        if pressure_metadata is not None else None
    )
    last_checkpoint_path = checkpoint_dir / "last.ckpt"
    latest_checkpoint = LatestStateCheckpoint(last_checkpoint_path)
    callbacks: list[pl.Callback] = [checkpoint]
    coder_checkpoint: CompressedBytesCheckpoint | None = None
    if args.coder_validation:
        coder_checkpoint = CompressedBytesCheckpoint(
            data_module.val_dataset,
            checkpoint_dir=checkpoint_dir,
            metrics_path=log_dir / "coder_metrics.csv",
            every_n_epochs=args.coder_every_n_epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            error_bound=args.error_bound,
            radius=args.radius,
            vertical_coords=vertical_coords,
            zstd_level=args.zstd_level,
            coder_workers=args.coder_workers,
        )
        callbacks.append(coder_checkpoint)
    callbacks.append(latest_checkpoint)
    logger = CSVLogger(save_dir=log_dir, name="metrics", version="")
    precision = args.precision
    if str(pl.__version__).split(".", 1)[0] == "1" and precision == "32-true":
        precision = 32
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[args.device],
        precision=precision,
        max_epochs=args.epochs,
        logger=logger,
        callbacks=callbacks,
        default_root_dir=log_dir,
        deterministic=False,
        benchmark=False,
        num_sanity_val_steps=0,
        limit_train_batches=1.0,
        limit_val_batches=1.0,
        log_every_n_steps=args.log_every_n_steps,
        enable_progress_bar=args.progress_bar,
        enable_checkpointing=True,
    )

    print(
        f"log_dir={log_dir} checkpoint_dir={checkpoint_dir} "
        f"train_samples={len(data_module.train_dataset)} "
        f"validation_timestamps={len(data_module.val_dataset)} "
        f"batch_size={args.batch_size} "
        f"split={args.split_ratios or ('ratio' if args.train_ratio is not None else 'years')} "
        f"error_bound={args.error_bound} "
        f"quantization_step={2.0 * args.error_bound} "
        f"gpu={torch.cuda.get_device_name(args.device)} "
        f"vertical_coordinates={manifest['vertical_coordinates']}",
        flush=True,
    )
    trainer.fit(
        module,
        datamodule=data_module,
        ckpt_path=str(args.resume) if args.resume is not None else None,
    )

    # A resumed coder callback retains the previous best byte count.  If no
    # later epoch improves it, carry the corresponding old checkpoint into the
    # new run so best_compressed_bytes.ckpt remains resolvable locally.
    if (
        coder_checkpoint is not None
        and args.resume is not None
        and coder_checkpoint.best_compressed_bytes is not None
        and not coder_checkpoint.best_checkpoint_path.is_file()
    ):
        previous_best = (
            args.resume.expanduser().resolve().parent
            / "best_compressed_bytes.ckpt"
        )
        carry_forward = (
            previous_best
            if previous_best.is_file()
            else args.resume.expanduser().resolve()
        )
        shutil.copy2(carry_forward, coder_checkpoint.best_checkpoint_path)
        print(
            f"carried_forward_best_checkpoint={carry_forward}",
            flush=True,
        )

    print(f"last_checkpoint={last_checkpoint_path}", flush=True)
    if coder_checkpoint is None:
        print("best_checkpoint=disabled best_compressed_bytes=None", flush=True)
    else:
        print(
            f"best_checkpoint={coder_checkpoint.best_checkpoint_path} "
            f"best_compressed_bytes={coder_checkpoint.best_compressed_bytes}",
            flush=True,
        )
    print(f"best_proxy_checkpoint={checkpoint.best_model_path}", flush=True)
    return log_dir


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()

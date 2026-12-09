"""Lightning compression comparison for learned and classical Lorenzo."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from collections.abc import Mapping
from typing import Any

try:
    import lightning.pytorch as pl
except ModuleNotFoundError:
    import pytorch_lightning as pl
import torch
from torch import nn

from coder import (
    compress_structured_bitstreams,
    iter_decompress_structured_bitstreams,
)
from models.model import LearnedLorenzoPredictor
from models.runtime.codec import decode_fields, encode_fields


class ClassicalLorenzoPredictor(LearnedLorenzoPredictor):
    """The exact zero-deviation member of the learned Lorenzo family."""

    def __init__(self, reference: nn.Module) -> None:
        super().__init__(
            dimensions=int(reference.dimensions),
            field_shape=tuple(reference.field_shape),
            ablation="baseline",
            Hb=int(reference.Hb),
            Wb=int(reference.Wb),
            ph=int(reference.ph),
            pw=int(reference.pw),
        )
        anchor = next(reference.parameters())
        self.to(device=anchor.device, dtype=anchor.dtype)
        self.requires_grad_(False)

    def architecture_config(self) -> dict[str, Any]:
        return {
            **super().architecture_config(),
            "model": "ClassicalLorenzoPredictor",
            "prediction_mode": f"classical_lorenzo{self.dimensions}d",
        }


class FullCompressionTestModule(pl.LightningModule):
    """Accumulate true whole-dataset bytes for several predictors in one test."""

    def __init__(
        self,
        predictors: Mapping[str, nn.Module],
        *,
        var_name: str,
        scheme_metadata: Mapping[str, Mapping[str, Any]],
        error_bound: float,
        radius: int | None,
        vertical_coords: torch.Tensor | None,
        zstd_level: int,
        coder_workers: int | None,
        results_path: Path,
        expected_samples: int,
        test_scope: str = "lightning_test_dataloader_full_dataset",
    ) -> None:
        super().__init__()
        if not predictors:
            raise ValueError("predictors must not be empty")
        if "ClassicalLorenzo" in predictors:
            raise ValueError("ClassicalLorenzo is generated from a learned predictor")
        self.predictors = nn.ModuleDict(dict(predictors))
        reference = next(iter(self.predictors.values()))
        self.predictors["ClassicalLorenzo"] = ClassicalLorenzoPredictor(reference)
        self.scheme_metadata = {
            name: dict(scheme_metadata.get(name, {})) for name in self.predictors
        }
        self.var_name = str(var_name)
        self.error_bound = float(error_bound)
        self.radius = radius
        self.vertical_coords = vertical_coords
        self.zstd_level = int(zstd_level)
        self.coder_workers = coder_workers
        self.results_path = Path(results_path)
        self.expected_samples = int(expected_samples)
        self.test_scope = str(test_scope)
        self._totals: dict[str, dict[str, float]] = {}
        self.records: list[dict[str, Any]] = []

    def on_test_start(self) -> None:
        names = (
            "samples",
            "numel",
            "input_bytes",
            "compressed_bytes",
            "unpred_count",
            "unpred_raw_bytes",
            "unpred_zstd_bytes",
            "huffman_bit_count",
            "huffman_bitstream_bytes",
            "codebook_bytes",
            "metadata_bytes",
            "pre_zstd_bytes",
            "zstd_payload_bytes",
            "sse",
            "sae",
            "max_absolute_error",
            "source_min",
            "source_max",
        )
        self._totals = {
            scheme: {name: 0.0 for name in names}
            for scheme in self.predictors
        }
        for totals in self._totals.values():
            totals["source_min"] = math.inf
            totals["source_max"] = -math.inf

    def _run_codec(
        self,
        fields: torch.Tensor,
        predictor: nn.Module,
    ) -> dict[str, Any]:
        streams, encoder_reconstruction = encode_fields(
            fields,
            predictor,
            self.error_bound,
            radius=self.radius,
            vertical_coords=self.vertical_coords,
            verify_reconstruction=False,
        )
        payloads, stats = compress_structured_bitstreams(
            streams,
            zstd_level=self.zstd_level,
            max_workers=self.coder_workers,
        )
        if sum(len(payload) for payload in payloads) != sum(
            item.container_bytes for item in stats
        ):
            raise RuntimeError("native coder byte count disagrees with payload sizes")

        unpred_count = sum(stream.unpred_count for stream in streams)
        del streams
        restored = iter_decompress_structured_bitstreams(
            payloads,
            max_workers=self.coder_workers,
        )
        decoder_reconstruction = decode_fields(restored, predictor)

        if not torch.equal(decoder_reconstruction, encoder_reconstruction):
            raise RuntimeError(
                "serialized decoder reconstruction differs from encoder reconstruction"
            )
        del encoder_reconstruction, restored
        error = decoder_reconstruction - fields
        return {
            "unpred_count": unpred_count,
            "payloads": payloads,
            "stats": stats,
            "sse": float(error.square().sum().item()),
            "sae": float(error.abs().sum().item()),
            "max_absolute_error": float(error.abs().amax().item()),
            "source_min": float(fields.amin().item()),
            "source_max": float(fields.amax().item()),
        }

    def _accumulate(
        self,
        scheme: str,
        fields: torch.Tensor,
        result: Mapping[str, Any],
    ) -> None:
        totals = self._totals[scheme]
        payloads = result["payloads"]
        stats = result["stats"]
        totals["samples"] += fields.shape[0]
        totals["numel"] += fields.numel()
        totals["input_bytes"] += fields.numel() * fields.element_size()
        totals["compressed_bytes"] += sum(len(payload) for payload in payloads)
        totals["unpred_count"] += int(result["unpred_count"])
        for name in (
            "sse",
            "sae",
        ):
            totals[name] += float(result[name])
        totals["max_absolute_error"] = max(
            totals["max_absolute_error"], float(result["max_absolute_error"])
        )
        totals["source_min"] = min(
            totals["source_min"], float(result["source_min"])
        )
        totals["source_max"] = max(
            totals["source_max"], float(result["source_max"])
        )
        for item in stats:
            for name in (
                "unpred_raw_bytes",
                "unpred_zstd_bytes",
                "huffman_bit_count",
                "huffman_bitstream_bytes",
                "codebook_bytes",
                "metadata_bytes",
                "pre_zstd_bytes",
                "zstd_payload_bytes",
            ):
                totals[name] += float(getattr(item, name))

    @torch.no_grad()
    def test_step(self, fields: torch.Tensor, batch_idx: int) -> None:
        del batch_idx
        for scheme, predictor in self.predictors.items():
            self._accumulate(scheme, fields, self._run_codec(fields, predictor))

    def on_test_end(self) -> None:
        lorenzo_cpr = (
            self._totals["ClassicalLorenzo"]["input_bytes"]
            / self._totals["ClassicalLorenzo"]["compressed_bytes"]
        )
        records: list[dict[str, Any]] = []
        for scheme in self.predictors:
            totals = self._totals[scheme]
            metadata = self.scheme_metadata[scheme]
            samples = int(totals["samples"])
            numel = int(totals["numel"])
            input_bytes = int(totals["input_bytes"])
            compressed_bytes = int(totals["compressed_bytes"])
            model_parameter_bytes = int(metadata.get("model_parameter_bytes", 0))
            if samples != self.expected_samples:
                raise RuntimeError(
                    f"test_dataloader yielded {samples}, expected {self.expected_samples}"
                )
            mse = totals["sse"] / numel
            data_range = totals["source_max"] - totals["source_min"]
            psnr = (
                math.inf
                if mse == 0.0
                else -math.inf
                if data_range <= 0.0
                else 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)
            )
            record = {
                "scheme": scheme,
                "var": self.var_name,
                "ablation_item": str(metadata.get("ablation_item", "classical")),
                "structure": str(metadata.get("structure", "classical")),
                "loss_tag": str(metadata.get("loss_tag", "")),
                "primary_loss": str(metadata.get("primary_loss", "")),
                "standard_regularization": metadata.get(
                    "standard_regularization", ""
                ),
                "smoothness_regularization": metadata.get(
                    "smoothness_regularization", ""
                ),
                "run_name": str(metadata.get("run_name", "")),
                "test_scope": self.test_scope,
                "samples": samples,
                "numel": numel,
                "input_bytes": input_bytes,
                "compressed_bytes": compressed_bytes,
                "cpr": input_bytes / compressed_bytes,
                "bpd": 8.0 * compressed_bytes / numel,
                "model_parameter_bytes": model_parameter_bytes,
                "cpr_including_raw_model_parameters": (
                    input_bytes / (compressed_bytes + model_parameter_bytes)
                ),
                "bpd_including_raw_model_parameters": (
                    8.0 * (compressed_bytes + model_parameter_bytes) / numel
                ),
                "mae": totals["sae"] / numel,
                "mse": mse,
                "rmse": math.sqrt(mse),
                "psnr": psnr,
                "max_absolute_error": totals["max_absolute_error"],
                "error_bound_satisfied": (
                    totals["max_absolute_error"] <= self.error_bound
                ),
                "error_bound": self.error_bound,
                "zstd_level": self.zstd_level,
                "entropy_backend": "cpp_huffman_zstd",
                "entropy_grouping": "field_global_per_timestamp",
                "compressed_streams_written": False,
                "strict_unpred_fallback_enabled": True,
                "unpred_count": int(totals["unpred_count"]),
                "unpred_ratio": totals["unpred_count"] / numel,
                "unpred_raw_bytes": int(totals["unpred_raw_bytes"]),
                "unpred_zstd_bytes": int(totals["unpred_zstd_bytes"]),
                "huffman_bit_count": int(totals["huffman_bit_count"]),
                "huffman_bitstream_bytes": int(totals["huffman_bitstream_bytes"]),
                "codebook_bytes": int(totals["codebook_bytes"]),
                "metadata_bytes": int(totals["metadata_bytes"]),
                "pre_zstd_bytes": int(totals["pre_zstd_bytes"]),
                "zstd_payload_bytes": int(totals["zstd_payload_bytes"]),
                "huffman_bits_per_value": totals["huffman_bit_count"] / numel,
                "pre_zstd_bits_per_value": 8.0 * totals["pre_zstd_bytes"] / numel,
                "checkpoint": str(metadata.get("checkpoint", "")),
                "checkpoint_epoch": metadata.get("checkpoint_epoch", ""),
                "manifest": str(metadata.get("manifest", "")),
                "cpr_delta_vs_lorenzo": (
                    input_bytes / compressed_bytes - lorenzo_cpr
                    if scheme != "ClassicalLorenzo"
                    else 0.0
                ),
                "cpr_relative_change_percent": (
                    100.0 * ((input_bytes / compressed_bytes) / lorenzo_cpr - 1.0)
                    if scheme != "ClassicalLorenzo"
                    else 0.0
                ),
            }
            records.append(record)

        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        with self.results_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        self.records = records
        for record in records:
            print(record, flush=True)
        print(f"Saved comparison CSV to {self.results_path}", flush=True)


__all__ = ["ClassicalLorenzoPredictor", "FullCompressionTestModule"]

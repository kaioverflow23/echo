"""Deterministic codec runtime profiles.

Encoder and decoder predictions are part of the bitstream contract.  This
module records the environment, numerical policy, model configuration and
weights in a stable identity and rejects silent profile drift.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from utils.torch_compat import set_highest_float32_matmul_precision


class RuntimeProfileMismatchError(RuntimeError):
    """Raised when decoder execution is incompatible with an encoded stream."""


def _canonical_value(value: Any) -> Any:
    """Convert common configuration objects into stable JSON values."""

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _canonical_value(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        canonical = [_canonical_value(item) for item in value]
        return sorted(canonical, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": _hash_tensor(tensor),
        }
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest(), "length": len(value)}
    if isinstance(value, float):
        if not (float("-inf") < value < float("inf")):
            return repr(value)
        return value
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if hasattr(value, "tolist"):
        return _canonical_value(value.tolist())
    return repr(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _hash_tensor(tensor: torch.Tensor) -> str:
    tensor = tensor.detach().cpu()
    if tensor.layout != torch.strided:
        tensor = tensor.to_dense()
    tensor = tensor.contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    if tensor.numel():
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(raw)
    return digest.hexdigest()


def hash_model_weights(model: nn.Module) -> str:
    """Hash every state-dict tensor in deterministic name order."""

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode("utf-8"))
        if not isinstance(value, torch.Tensor):
            digest.update(_canonical_json(value).encode("utf-8"))
            continue
        digest.update(_hash_tensor(value).encode("ascii"))
    return digest.hexdigest()


def _model_device(model: nn.Module, requested: torch.device | str | None) -> torch.device:
    if requested is not None:
        device = torch.device(requested)
    else:
        parameter = next(model.parameters(), None)
        if parameter is None:
            parameter = next(model.buffers(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a CUDA runtime profile was requested but CUDA is unavailable")
    return device


def _model_dtype(model: nn.Module) -> torch.dtype:
    parameter = next(model.parameters(), None)
    if parameter is None:
        parameter = next(model.buffers(), None)
    return parameter.dtype if parameter is not None else torch.float32


def configure_deterministic_runtime(
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Apply the strongest supported deterministic eager inference policy.

    The selected policy is environment-aware: CUDA-only switches are changed
    only when CUDA is selected.  The return value is suitable for recording in
    a runtime profile.
    """

    selected = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA deterministic policy requested but CUDA is unavailable")

    # This environment variable must be present before CUDA BLAS workspace use.
    if selected.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    set_highest_float32_matmul_precision()

    cudnn_available = bool(torch.backends.cudnn.is_available())
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False

    return {
        "device_type": selected.type,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_available": cudnn_available,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(getattr(torch.backends.cudnn, "allow_tf32", False)),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }


def _lightning_version() -> str:
    try:
        import lightning  # type: ignore[import-not-found]

        return str(lightning.__version__)
    except Exception:
        return "unavailable"


def _environment_identity() -> str:
    conda_name = os.environ.get("CONDA_DEFAULT_ENV", "")
    conda_prefix = os.environ.get("CONDA_PREFIX", "")
    return _canonical_json(
        {
            "conda_name": conda_name,
            "conda_prefix": conda_prefix,
            "python_prefix": sys.prefix,
            "executable": sys.executable,
        }
    )


def _infer_model_config(model: nn.Module) -> Mapping[str, Any]:
    architecture_config = getattr(model, "architecture_config", None)
    if callable(architecture_config):
        config = architecture_config()
        if not isinstance(config, Mapping):
            raise TypeError("model.architecture_config() must return a mapping")
        return config

    names = (
        "Hb",
        "Wb",
        "ph",
        "pw",
        "dimensions",
        "field_shape",
    )
    result: dict[str, Any] = {"model": type(model).__qualname__}
    for name in names:
        if hasattr(model, name):
            result[name] = getattr(model, name)
    return result


@dataclass(frozen=True)
class DeterministicRuntimeProfile:
    """Serializable numerical contract shared by encoder and decoder."""

    environment_identity: str
    python_version: str
    platform: str
    torch_version: str
    lightning_version: str
    model_class: str
    model_weight_hash: str
    model_config_json: str
    normalization_hash: str
    device_backend: str
    inference_precision: str
    deterministic_policy_json: str
    execution_mode: str
    profile_id: str

    def identity_payload(self) -> dict[str, Any]:
        """Return every identity-bearing field except ``profile_id`` itself."""

        return {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
            if field.name != "profile_id"
        }

    def computed_profile_id(self) -> str:
        return _sha256_json(self.identity_payload())

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def generate_runtime_profile(
    model: nn.Module,
    *,
    model_config: Mapping[str, Any] | Any | None = None,
    normalization_metadata: Any | None = None,
    device: torch.device | str | None = None,
    inference_precision: str | torch.dtype | None = None,
    execution_mode: str = "eager",
) -> DeterministicRuntimeProfile:
    """Configure deterministic inference and generate a stable profile identity."""

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    selected_device = _model_device(model, device)
    if execution_mode != "eager":
        raise ValueError("only deterministic eager execution is supported")
    policy = configure_deterministic_runtime(selected_device)
    if model_config is None:
        model_config = _infer_model_config(model)
    if inference_precision is None:
        inference_precision = str(_model_dtype(model))
    elif isinstance(inference_precision, torch.dtype):
        inference_precision = str(inference_precision)
    else:
        inference_precision = str(inference_precision)

    fields: dict[str, Any] = {
        "environment_identity": _environment_identity(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "lightning_version": _lightning_version(),
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_weight_hash": hash_model_weights(model),
        "model_config_json": _canonical_json(model_config),
        "normalization_hash": _sha256_json(normalization_metadata),
        "device_backend": selected_device.type,
        "inference_precision": inference_precision,
        "deterministic_policy_json": _canonical_json(policy),
        "execution_mode": execution_mode,
    }
    fields["profile_id"] = _sha256_json(fields)
    return DeterministicRuntimeProfile(**fields)


def _ensure_self_consistent(profile: DeterministicRuntimeProfile, label: str) -> None:
    computed = profile.computed_profile_id()
    if computed != profile.profile_id:
        raise RuntimeProfileMismatchError(
            f"{label} profile_id is not consistent with its profile contents"
        )


def validate_runtime_profile(
    expected: DeterministicRuntimeProfile | str,
    actual: DeterministicRuntimeProfile | str,
) -> DeterministicRuntimeProfile | str:
    """Validate exact encoder/decoder runtime-profile compatibility.

    Either side may be a profile identifier string.  When full dataclasses are
    supplied their IDs are first checked against their contents, which prevents
    a modified profile from retaining a stale identifier.
    """

    if isinstance(expected, DeterministicRuntimeProfile):
        _ensure_self_consistent(expected, "expected")
        expected_id = expected.profile_id
    elif isinstance(expected, str) and expected:
        expected_id = expected
    else:
        raise TypeError("expected must be a runtime profile or non-empty profile_id")

    if isinstance(actual, DeterministicRuntimeProfile):
        _ensure_self_consistent(actual, "actual")
        actual_id = actual.profile_id
    elif isinstance(actual, str) and actual:
        actual_id = actual
    else:
        raise TypeError("actual must be a runtime profile or non-empty profile_id")

    if expected_id != actual_id:
        detail = ""
        if isinstance(expected, DeterministicRuntimeProfile) and isinstance(
            actual, DeterministicRuntimeProfile
        ):
            differences = [
                field.name
                for field in dataclasses.fields(expected)
                if field.name != "profile_id"
                and getattr(expected, field.name) != getattr(actual, field.name)
            ]
            if differences:
                detail = f"; differing fields: {', '.join(differences)}"
        raise RuntimeProfileMismatchError(
            f"runtime profile mismatch: expected {expected_id}, got {actual_id}{detail}"
        )
    return actual


__all__ = [
    "DeterministicRuntimeProfile",
    "RuntimeProfileMismatchError",
    "configure_deterministic_runtime",
    "generate_runtime_profile",
    "hash_model_weights",
    "validate_runtime_profile",
]

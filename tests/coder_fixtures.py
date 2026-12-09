"""Small legacy block streams used to check container compatibility."""

import torch
from models.runtime.codec import EncodedBlock, StructuredBitstream
from models.runtime.quantizer import QuantizedResidual, UNPRED_SYMBOL


def legacy_stream(constant=False, radius=None, raw=False, dtype=torch.float32):
    shape = (3, 5, 7)
    levels, height, width = shape
    symbols = (
        torch.arange(levels * height * width, dtype=torch.int64).reshape(shape) % 17 - 8
    )
    if constant:
        symbols.zero_()
    values = torch.zeros(shape, dtype=dtype)
    mask = torch.zeros(shape, dtype=torch.bool)
    if raw:
        mask.reshape(-1)[[0, 19, 70, 104]] = True
        values.reshape(-1)[[0, 19, 70, 104]] = torch.tensor(
            [1.25, -2.5, 7.0, 0.0], dtype=dtype
        )
    blocks = []
    for a in range(2):
        for b in range(2):
            vh, vw = (min(4, height - a * 4), min(4, width - b * 4))
            q = torch.zeros((levels, 4, 4), dtype=torch.int64)
            valid = torch.zeros_like(q, dtype=torch.bool)
            valid[:, :vh, :vw] = True
            q[:, :vh, :vw] = symbols[:, a * 4 : a * 4 + vh, b * 4 : b * 4 + vw]
            unpred = torch.zeros_like(valid)
            unpred[:, :vh, :vw] = mask[:, a * 4 : a * 4 + vh, b * 4 : b * 4 + vw]
            raw_values = torch.zeros_like(q, dtype=dtype)
            raw_values[:, :vh, :vw] = values[:, a * 4 : a * 4 + vh, b * 4 : b * 4 + vw]
            escape = (
                torch.zeros_like(valid)
                if radius is None
                else valid & ~unpred & (q.abs() > radius)
            )
            effective = torch.where(unpred, torch.zeros_like(q), q)
            encoded = QuantizedResidual(
                symbols=torch.where(valid & ~escape, effective, torch.zeros_like(q)),
                escape_mask=escape,
                escape_symbols=torch.where(escape, effective, torch.zeros_like(q)),
                valid_mask=valid,
                error_bound=0.1,
                radius=radius,
                source_dtype=dtype,
                unpred_mask=unpred,
                unpred_values=raw_values,
            )
            blocks.append(EncodedBlock(a, b, vh, vw, "learned_lorenzo", encoded))
    return StructuredBitstream(
        shape, (4, 4), (1, 2), 0.1, radius, "cpu-fixture-v1", tuple(blocks)
    )


def fixture_cases():
    return {
        "constant": legacy_stream(constant=True),
        "signed": legacy_stream(),
        "escape_raw": legacy_stream(radius=2, raw=True),
        "raw64": legacy_stream(raw=True, dtype=torch.float64),
    }

"""Compatibility, bounded ownership, native-buffer and codec round-trip checks."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import torch
from coder_fixtures import fixture_cases, legacy_stream
from coder import (
    compress_structured_bitstream,
    compress_structured_bitstreams,
    decompress_structured_bitstream,
    iter_decompress_structured_bitstreams,
)
from coder.backend import _library, _CStats, container_symbol_count
from coder.stream import _field_quantized_payload, _rebuild_bitstream
from models.model import LearnedLorenzoPredictor
from models.runtime.codec import encode_fields, decode_fields
from utils.cpu_memory import bounded_map, workspace_workers, check_cpu_allocation


class CoderTest(unittest.TestCase):

    def test_original_container_bytes_and_compact_roundtrip(self):
        golden = json.loads(Path(__file__).with_name("coder_golden.json").read_text())
        for name, stream in fixture_cases().items():
            with self.subTest(name=name):
                payload, stats = compress_structured_bitstream(stream)
                self.assertEqual(
                    hashlib.sha256(payload).hexdigest(), golden[name]["sha256"]
                )
                self.assertEqual(len(payload), golden[name]["bytes"])
                self.assertEqual(stats.container_bytes, len(payload))
                decoded = decompress_structured_bitstream(payload)
                self.assertIsNotNone(decoded.compact)
                self.assertNotIsInstance(decoded.blocks, tuple)
                self.assertEqual(compress_structured_bitstream(decoded)[0], payload)
                expected_q, expected_raw, _ = _field_quantized_payload(stream)
                q, raw, _ = _field_quantized_payload(decoded)
                self.assertTrue(torch.equal(q, expected_q))
                self.assertTrue(torch.equal(raw, expected_raw))
                for left, right in zip(stream.blocks, decoded.blocks):
                    self.assertTrue(
                        torch.equal(
                            left.quantized.effective_symbols(),
                            right.quantized.effective_symbols(),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            left.quantized.unpred_mask, right.quantized.unpred_mask
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            left.quantized.unpred_values, right.quantized.unpred_values
                        )
                    )

    def test_symbol_diagnostics_match_legacy_block_values(self):
        from evaluation.compress import _symbol_metrics
        from collections import Counter
        import math

        stream = legacy_stream(radius=2, raw=True)
        values = [
            int(value)
            for block in stream.blocks
            for value in block.quantized.effective_symbols()[
                block.quantized.valid_mask
            ].tolist()
        ]
        counts = Counter(values)
        result = _symbol_metrics(stream)
        self.assertEqual(result["symbol_count"], len(values))
        self.assertEqual(result["unique_symbol_count"], len(counts))
        self.assertEqual(
            result["mean_absolute_symbol"], sum(map(abs, values)) / len(values)
        )
        self.assertEqual(
            result["empirical_symbol_entropy_bits"],
            -sum(
                (count / len(values)) * math.log2(count / len(values))
                for count in counts.values()
            ),
        )
        payload, _ = compress_structured_bitstream(stream)
        self.assertEqual(
            _symbol_metrics(decompress_structured_bitstream(payload)), result
        )

    def test_parallel_order_and_raw_dtypes(self):
        streams = [
            legacy_stream(raw=True, dtype=dtype)
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ]
        expected = [compress_structured_bitstream(stream)[0] for stream in streams]
        payloads, _ = compress_structured_bitstreams(streams, max_workers=2)
        self.assertEqual(list(payloads), expected)
        decoder = iter_decompress_structured_bitstreams(payloads, max_workers=2)
        for decoded, payload in zip(decoder, payloads):
            self.assertEqual(compress_structured_bitstream(decoded)[0], payload)
        self.assertGreaterEqual(decoder.seconds, 0)
        decoder.close()

    def test_native_output_capacity_is_checked_before_writing(self):
        payload, _ = compress_structured_bitstream(legacy_stream())
        library = _library()
        data = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        target = torch.full((2,), 123, dtype=torch.int64)
        metadata = ctypes.POINTER(ctypes.c_uint8)()
        raw = ctypes.POINTER(ctypes.c_uint8)()
        msize, rsize = (ctypes.c_size_t(), ctypes.c_size_t())
        stats = _CStats()
        status = library.echo_coder_decompress_into(
            data,
            len(payload),
            ctypes.byref(metadata),
            ctypes.byref(msize),
            ctypes.cast(target.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            2,
            ctypes.byref(raw),
            ctypes.byref(rsize),
            ctypes.byref(stats),
        )
        self.assertNotEqual(status, 0)
        self.assertTrue(torch.equal(target, torch.full_like(target, 123)))
        self.assertFalse(metadata)
        self.assertFalse(raw)

    def test_legacy_native_allocation_api(self):
        payload, _ = compress_structured_bitstream(legacy_stream(raw=True))
        library = _library()
        data = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        metadata, raw = (
            ctypes.POINTER(ctypes.c_uint8)(),
            ctypes.POINTER(ctypes.c_uint8)(),
        )
        symbols = ctypes.POINTER(ctypes.c_int64)()
        msize, rsize, count = (ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t())
        stats = _CStats()
        status = library.echo_coder_decompress(
            data,
            len(payload),
            ctypes.byref(metadata),
            ctypes.byref(msize),
            ctypes.byref(symbols),
            ctypes.byref(count),
            ctypes.byref(raw),
            ctypes.byref(rsize),
            ctypes.byref(stats),
        )
        try:
            self.assertEqual(status, 0)
            self.assertEqual(count.value, container_symbol_count(payload))
        finally:
            library.echo_coder_free(metadata)
            library.echo_coder_free(symbols)
            library.echo_coder_free(raw)

    def test_corrupt_container_and_counts_fail_without_large_allocations(self):
        payload, _ = compress_structured_bitstream(legacy_stream(raw=True))
        corrupt = bytearray(payload)
        corrupt[-1] ^= 255
        with self.assertRaises(RuntimeError):
            decompress_structured_bitstream(corrupt)
        corrupt = bytearray(payload)
        corrupt[38:46] = (2**62).to_bytes(8, "little")
        with self.assertRaises(MemoryError):
            decompress_structured_bitstream(corrupt)
        with self.assertRaises(ValueError):
            decompress_structured_bitstream(b"bad")

    def test_cpu_budget_limits_workers_and_rejects_oversized_jobs(self):
        with patch.dict(os.environ, {"ECHO_CPU_WORKSPACE_GB": "8"}), patch(
            "utils.cpu_memory.available_bytes", return_value=None
        ):
            self.assertEqual(workspace_workers(8, 32, 37 * 721 * 1440), 2)
            self.assertEqual(workspace_workers(None, 32, 37 * 721 * 1440), 2)
            with self.assertRaises(MemoryError):
                workspace_workers(1, 1, 2**40)
        with patch("utils.cpu_memory.available_bytes", return_value=1024):
            with self.assertRaises(MemoryError):
                workspace_workers(1, 1, 10)

    def test_backpressure_includes_completed_results(self):
        lock = threading.Lock()
        prepared = []
        live = [0, 0]

        class Result:

            def __init__(self, value):
                self.value = value
                with lock:
                    live[0] += 1
                    live[1] = max(live)

            def __del__(self):
                with lock:
                    live[0] -= 1

        def inputs():
            for value in range(20):
                prepared.append(value)
                yield value

        iterator = bounded_map(Result, inputs(), 2)
        result = next(iterator)
        time.sleep(0.03)
        self.assertEqual(len(prepared), 2)
        self.assertLessEqual(live[1], 2)
        self.assertEqual(result.value, 0)
        del result
        values = [0]
        while True:
            try:
                result = next(iterator)
            except StopIteration:
                break
            values.append(result.value)
            del result
        self.assertEqual(values, list(range(20)))
        self.assertLessEqual(live[1], 2)
        self.assertEqual(live[0], 0)

    def test_sparse_raw_values_preserve_nan_payload_and_signed_zero(self):
        stream = legacy_stream(raw=True)
        stream.blocks[0].quantized.unpred_values.view(torch.int32)[0, 0, 0] = 2143363909
        stream.blocks[-1].quantized.unpred_values.view(torch.int32)[
            2, 0, 2
        ] = -2147483648
        expected = _field_quantized_payload(stream)[1]
        payload, _ = compress_structured_bitstream(stream)
        decoded = decompress_structured_bitstream(payload)
        self.assertTrue(torch.equal(_field_quantized_payload(decoded)[1], expected))
        self.assertEqual(compress_structured_bitstream(decoded)[0], payload)

    def test_cpu_preload_is_rejected_before_allocation(self):
        with self.assertRaises(MemoryError):
            check_cpu_allocation(2**50)

    def test_decode_closes_source_on_consumer_error(self):

        class Source:
            closed = False

            def __iter__(self):
                return self

            def __next__(self):
                return object()

            def close(self):
                self.closed = True

        source = Source()
        model = LearnedLorenzoPredictor(
            dimensions=3, field_shape=(3, 5, 7), ablation="baseline"
        )
        with self.assertRaises(TypeError):
            decode_fields(source, model)
        self.assertTrue(source.closed)

    def test_watchdog_terminates_only_its_job_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            info = Path(temp) / "child.pid"
            env = dict(
                os.environ, ECHO_CPU_MEMORY_GB="0.02", ECHO_CPU_RESERVE_GB="0.001"
            )
            code = "from utils.memory_guard import start_memory_guard\nimport subprocess,sys,time\nfrom pathlib import Path\nchild=subprocess.Popen([sys.executable,'-c','import time;time.sleep(15)'])\nPath(sys.argv[1]).write_text(str(child.pid))\nstart_memory_guard()\ndata=bytearray(32*1024**2)\ntime.sleep(15)\n"
            sibling = subprocess.Popen(
                [sys.executable, "-c", "import time;time.sleep(15)"]
            )
            try:
                job = subprocess.Popen(
                    [sys.executable, "-c", code, str(info)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                stdout, stderr = job.communicate(timeout=8)
                self.assertNotEqual(job.returncode, 0)
                self.assertIn(b"echo_cpu_memory_limit", stderr)
                self.assertIsNone(sibling.poll())
                child = int(info.read_text())
                stat = Path("/proc") / str(child) / "stat"
                if stat.exists():
                    self.assertEqual(stat.read_text().rsplit(")", 1)[1].split()[0], "Z")
            finally:
                sibling.terminate()
                sibling.wait(timeout=3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class GpuCodecTest(unittest.TestCase):
    def test_gpu_sparse_fallbacks_match_legacy(self):
        torch.manual_seed(23)
        model = LearnedLorenzoPredictor(
            dimensions=3,
            field_shape=(3, 5, 7),
            ablation="baseline",
            Hb=4,
            Wb=4,
            ph=1,
            pw=2,
        ).cuda()
        with torch.no_grad():
            model.theta.uniform_(-0.01, 0.01)
        fields = (torch.randn(2, 3, 5, 7) * 1e6).cuda()
        legacy, expected_reconstruction = encode_fields(
            fields, model, 0.05, compact=False
        )
        compact, reconstruction = encode_fields(fields, model, 0.05)
        self.assertGreater(sum(stream.unpred_count for stream in compact), 0)
        expected, _ = compress_structured_bitstreams(legacy, max_workers=1)
        payloads, _ = compress_structured_bitstreams(compact, max_workers=2)
        self.assertEqual(payloads, expected)
        self.assertTrue(torch.equal(reconstruction, expected_reconstruction))
        decoded = decode_fields(
            iter_decompress_structured_bitstreams(payloads, max_workers=2), model
        )
        self.assertTrue(torch.equal(decoded, reconstruction))
        self.assertLessEqual(float((decoded - fields).abs().max()), 0.05)

    def test_compact_matches_legacy_on_partial_tiles_and_custom_stream(self):
        torch.manual_seed(7)
        for levels in (1, 3):
            with self.subTest(levels=levels):
                model = LearnedLorenzoPredictor(
                    dimensions=2 if levels == 1 else 3,
                    field_shape=(levels, 5, 7),
                    ablation="baseline",
                    Hb=4,
                    Wb=4,
                    ph=1,
                    pw=2,
                ).cuda()
                with torch.no_grad():
                    model.theta.uniform_(-0.01, 0.01)
                fields = (torch.randn(2, levels, 5, 7) * 5).cuda()
                torch.cuda.synchronize()
                old, old_reconstruction = encode_fields(
                    fields, model, 0.05, radius=2, compact=False
                )
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    new, reconstruction = encode_fields(fields, model, 0.05, radius=2)
                payloads, _ = compress_structured_bitstreams(new, max_workers=2)
                expected, _ = compress_structured_bitstreams(old, max_workers=1)
                self.assertEqual(payloads, expected)
                self.assertTrue(all((field.compact.symbols.is_cuda for field in new)))
                self.assertTrue(torch.equal(reconstruction, old_reconstruction))
                restored = decode_fields(
                    iter_decompress_structured_bitstreams(payloads, max_workers=2),
                    model,
                )
                self.assertTrue(torch.equal(restored, reconstruction))
                self.assertLessEqual(float((restored - fields).abs().max()), 0.05)
                sys.path.insert(
                    0, str(Path(__file__).resolve().parents[1] / "exps")
                )
                from _common import _run_batch

                metrics = _run_batch(
                    fields.cpu(),
                    model,
                    device=torch.device("cuda:0"),
                    error_bound=0.05,
                    radius=2,
                    vertical_coords=None,
                    zstd_level=3,
                    verify_reconstruction=False,
                    coder_workers=2,
                    include_endpoint_transfers=True,
                )
                self.assertEqual(metrics["samples"], 2)
                self.assertEqual(metrics["compressed_bytes"], sum(map(len, payloads)))
                self.assertLessEqual(metrics["max_absolute_error"], 0.05)
                self.assertGreaterEqual(metrics["entropy_decode_seconds"], 0)
                self.assertGreaterEqual(metrics["model_decode_seconds"], 0)
                from evaluation.compression_test import FullCompressionTestModule

                with tempfile.TemporaryDirectory() as temp:
                    module = FullCompressionTestModule(
                        {"test": model},
                        var_name="u",
                        scheme_metadata={},
                        error_bound=0.05,
                        radius=2,
                        vertical_coords=None,
                        zstd_level=3,
                        coder_workers=2,
                        results_path=Path(temp) / "metrics.csv",
                        expected_samples=2,
                    )
                    module.on_test_start()
                    result = module._run_codec(fields, model)
                    module._accumulate("test", fields, result)
                    self.assertEqual(module._totals["test"]["samples"], 2)
                    self.assertEqual(
                        int(module._totals["test"]["compressed_bytes"]),
                        sum(map(len, payloads)),
                    )


if __name__ == "__main__":
    unittest.main()

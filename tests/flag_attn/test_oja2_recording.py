# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-only regression checks for Oja2 benchmark phase matching."""

import contextlib
import io
import sys
import types
import unittest
from unittest.mock import patch

from benchmark import recording


class TestOja2Recording(unittest.TestCase):
    def record(self, *, op="chunk_oja2", phase="forward_backward", base_phase=None, local=None):
        shape = (1, 8192, 96, 128)
        config = {} if base_phase is None else {"phase": base_phase}
        base_data = {
            op: {"shapes": {str(list(shape)): {
                "torch.bfloat16": {"latency_ms": 10.0, "config": config},
            }}},
        }
        backend = types.SimpleNamespace(
            runtime=types.SimpleNamespace(device=types.SimpleNamespace(vendor_name="nvidia")),
            get_device_name=lambda: "NVIDIA H20",
        )
        testing = types.ModuleType("flag_attn.testing")
        testing.backend = backend
        modules = {"flag_attn": types.ModuleType("flag_attn"), "flag_attn.testing": testing}
        records = []
        with patch.dict(sys.modules, modules), patch.object(recording, "_BASE_DATA", base_data):
            with contextlib.redirect_stdout(io.StringIO()):
                recorder = recording.BenchmarkRecorder(
                    lambda _, detail: records.append(detail),
                    op_name=op, dtype="torch.bfloat16", mode="operator", phase=phase,
                )
                recorder.add(shape_detail=shape, latency=20.0, latency_base=local)
                recorder.record()
        return records[0]

    def test_backward_does_not_use_unphased_or_forward_nv_baseline(self):
        for base_phase in (None, "forward"):
            for local in (None, 30.0):
                with self.subTest(base_phase=base_phase, local=local):
                    detail = self.record(base_phase=base_phase, local=local)
                    metric = detail["result"][0]
                    self.assertIsNone(metric["compared_speedup"])
                    self.assertIn("phase", metric["base_miss_reason"])
                    self.assertEqual(metric["latency_base"], local)
                    self.assertEqual(metric["speedup"], None if local is None else 1.5)
                    if local is None:
                        self.assertIn("native_baseline_skip_reason", detail)
                    else:
                        self.assertNotIn("native_baseline_skip_reason", detail)

    def test_backward_accepts_explicit_matching_nv_phase(self):
        metric = self.record(base_phase="forward_backward")["result"][0]
        self.assertEqual(metric["compared_speedup"], 0.5)
        self.assertIsNone(metric["base_miss_reason"])

    def test_forward_and_other_operator_matching_is_unchanged(self):
        for op, phase in (("chunk_oja2", "forward"), ("chunk_gla", "forward_backward")):
            with self.subTest(op=op, phase=phase):
                metric = self.record(op=op, phase=phase)["result"][0]
                self.assertEqual(metric["compared_speedup"], 0.5)
                self.assertIsNone(metric["base_miss_reason"])


if __name__ == "__main__":
    unittest.main()

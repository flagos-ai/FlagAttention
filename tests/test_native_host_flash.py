# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests. Run directly with Python to avoid importing a device runtime."""

from hashlib import sha256
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1] / "src/flag_attn/native_host"
FA2 = runpy.run_path(str(ROOT / "codegen_nvidia_fa2.py"))
FA3 = runpy.run_path(str(ROOT / "codegen_nvidia_fa3.py"))


def digest(root):
    result = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            name = path.relative_to(root).as_posix()
            result.update(f"{sha256(path.read_bytes()).hexdigest()}  {name}\n".encode())
    return result.hexdigest()


class NativeHostFlash(unittest.TestCase):
    def test_source_drift(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            api = root / "flash_api.cpp"
            api.write_text("unsupported")
            with self.assertRaisesRegex(ValueError, "PyTorch v2.10.0"):
                FA2["generate"](api, root, root / "out")
            (root / "flash_attn_interface.py").write_text("unsupported")
            with self.assertRaisesRegex(ValueError, "FA3 v1.0.3"):
                FA3["deterministic_interface"](root)

    def test_determinism_is_opt_in(self):
        source = "import torch\nctx.deterministic = deterministic\n"
        transform = FA3["deterministic_interface"]
        with patch.dict(transform.__globals__, {"_read": lambda *_: source}):
            interface = transform(ROOT)
        for env in ("", "0", "1"):
            for requested in (False, True):
                ctx = type("Context", (), {})()
                with patch.dict(os.environ, FLASH_ATTENTION_DETERMINISTIC=env):
                    with patch.dict("sys.modules", torch=object()):
                        exec(interface, {"ctx": ctx, "deterministic": requested})
                self.assertEqual(ctx.deterministic, requested or env == "1")

    # Output snapshots from Torch-FL 7bd364d9b using the same pinned sources.
    @unittest.skipUnless(os.getenv("FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE"), "requires PyTorch sources")
    def test_fa2_generated_sources(self):
        root = Path(os.environ["FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE"])
        with TemporaryDirectory() as directory:
            out = Path(directory)
            FA2["generate"](
                root / "aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp",
                root / "third_party/flash-attention/csrc/flash_attn/src",
                out,
            )
            self.assertEqual(digest(out), "39285509000700bf594bc405ca9a9cd12276ef1ac07f1b9cbad5dc93dabf8015")

    @unittest.skipUnless(os.getenv("FLAGOS_NVIDIA_FA3_SOURCE"), "requires FA3 sources")
    def test_fa3_generated_sources(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            FA3["generate"](Path(os.environ["FLAGOS_NVIDIA_FA3_SOURCE"]), out)
            self.assertEqual(digest(out), "7d76d10a0cb40fd6347a044498aa38efb862e91aa3ed3b16dc2c726582ba008e")


if __name__ == "__main__":
    unittest.main()

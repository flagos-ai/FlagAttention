# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared AscendC header lookup and TLE compilation compatibility."""

import os
import re
import shutil
import threading
from pathlib import Path

_compile_lock = threading.RLock()


def _ascendc_include_dirs():
    """Locate AscendC headers from the active CANN environment or compiler.

    TLE locates ccec itself. Additional include directories are needed only
    for kernel_operator.h and its AscendC API headers.
    """
    roots = []
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME"):
        value = os.environ.get(name)
        if value:
            roots.append(Path(value).expanduser())
    compiler = os.environ.get("CCEC") or shutil.which("ccec")
    if not compiler and os.environ.get("TRITON_NPU_COMPILER_PATH"):
        compiler = str(Path(os.environ["TRITON_NPU_COMPILER_PATH"]) / "ccec")
    if compiler:
        roots.extend(Path(compiler).resolve().parents)
    for root in dict.fromkeys(roots):
        candidates = [root / "asc", root / "compiler/ascendc", root]
        # CANN can place architecture-specific headers below the toolkit root.
        candidates.extend(root.glob("*-linux/asc"))
        candidates.extend(root.glob("*-linux/compiler/ascendc"))
        for candidate in candidates:
            if (candidate / "include/kernel_operator.h").is_file():
                return [
                    str(path)
                    for path in (
                        candidate,
                        candidate / "include",
                        candidate / "include/basic_api",
                        candidate / "impl/basic_api",
                    )
                    if path.is_dir()
                ]
    # CPATH/CPLUS_INCLUDE_PATH can also provide headers to the compiler.
    return []


def _bind_compilation_translation(kernel, symbol):
    """Apply the CANN ToTensor grammar translation only on compilation misses."""
    original_compile = kernel._do_compile

    def compile_compatible(*args, **kwargs):
        from triton.backends.ascend import compiler

        # All kernels that temporarily replace the process-wide parser share this lock.
        with _compile_lock:
            original = compiler._parse_linalg_metadata

            def parse(linalg, metadata):
                text, meta = original(linalg, metadata)
                if symbol in text:
                    # CANN 9.2.1 infers the result type and rejects LLVM 22's explicit "to tensor" suffix.
                    text = re.sub(r"(bufferization\.to_tensor[^\n]*: memref<[^\n]+>) to tensor<[^\n>]+>", r"\1", text)
                return text, meta

            compiler._parse_linalg_metadata = parse
            try:
                return original_compile(*args, **kwargs)
            finally:
                # Restore the parser even if compilation fails; installed files are untouched.
                compiler._parse_linalg_metadata = original

    kernel._do_compile = compile_compatible

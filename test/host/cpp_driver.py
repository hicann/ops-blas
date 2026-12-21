# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared compile-and-run helpers for the host C++ regression drivers."""

import shutil
import subprocess

import pytest


def compile_cpp(tmp_path, sources, binary_name, include_dirs=(), flags=("-O0",)):
    """Compile C++ sources with the repo headers under tmp_path; skip without a compiler."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("A C++17 host compiler is required.")
    binary = tmp_path / binary_name
    cmd = [compiler, "-std=c++17", *flags]
    for directory in include_dirs:
        cmd += ["-I", str(directory)]
    cmd += [str(source) for source in sources]
    cmd += ["-o", str(binary)]
    built = subprocess.run(cmd, capture_output=True, text=True, check=False)
    # G.TES.01: no assert in non-test modules (stripped under optimised bytecode);
    # fail the owning test explicitly instead.
    if built.returncode != 0:
        pytest.fail("compile failed: " + built.stdout + built.stderr)
    return binary


def run_binary(binary, args=()):
    return subprocess.run([str(binary), *[str(arg) for arg in args]],
                          capture_output=True, text=True, check=False)

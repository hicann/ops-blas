# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Verify _ops_blas_register_all_runner canonicalizes and deduplicates shared sources."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TEST_CMAKE = ROOT / "cmake" / "test.cmake"

CMAKELISTS_TEMPLATE = """cmake_minimum_required(VERSION 3.16)
project(ops_blas_all_runner_dedup CXX)

include("${CMAKE_SOURCE_DIR}/cmake/test.cmake")

function(_ops_blas_ensure_gtest_found)
endfunction()
function(_ops_blas_ensure_refblas_found)
endfunction()

set(ASCEND_CANN_PACKAGE_PATH "${CMAKE_BINARY_DIR}/cann_stub")
set(GTEST_INCLUDE_DIR "${CMAKE_BINARY_DIR}/inc_stub")
set(REFBLAS_INCLUDE_DIR "${CMAKE_BINARY_DIR}/inc_stub")
set(SOC_ARCH_DIRS "")
set(BLAS_ASCENDCL_LIB "")
set(GTEST_LIB "")
set(REFBLAS_LIB "")
set(REFLAPACK_LIB "")
file(MAKE_DIRECTORY "${GTEST_INCLUDE_DIR}")
foreach(_stub IN ITEMS dummy_ops tiling_api platform register c_sec unified_dlog)
    add_library(${_stub} INTERFACE)
endforeach()

add_executable(op_a_test
    "${CMAKE_SOURCE_DIR}/test/op_a/a.cpp"
    "${CMAKE_SOURCE_DIR}/test/op_a/../arch22/shared_acceptance.cpp"
)
add_executable(op_b_test
    "${CMAKE_SOURCE_DIR}/test/op_b/b.cpp"
    "${CMAKE_SOURCE_DIR}/test/op_b/../arch22/shared_acceptance.cpp"
)
set_property(GLOBAL PROPERTY OPS_BLAS_GTEST_TARGETS op_a_test op_b_test)

_ops_blas_register_all_runner(dummy_ops)
get_target_property(_all_srcs blas_all_test SOURCES)
message(STATUS "BLAS_ALL_SRCS=${_all_srcs}")
"""


def _prepare_dedup_fixture(src_root):
    for rel in (
        "cmake",
        "include",
        "test/frame",
        "test/utils",
        "test/arch22",
        "test/op_a",
        "test/op_b",
        "blas/common/helper",
    ):
        (src_root / rel).mkdir(parents=True)

    (src_root / "cmake/reference_blas.cmake").write_text("", encoding="utf-8")
    (src_root / "cmake/test.cmake").write_text(
        TEST_CMAKE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (src_root / "test/frame/test_main.cpp").write_text(
        "int main() { return 0; }\n", encoding="utf-8"
    )
    (src_root / "test/frame/localize_launcher.sh").write_text(
        '#!/usr/bin/env bash\nshift\nexec "$@"\n', encoding="utf-8"
    )
    (src_root / "test/frame/amalgamate_conflicts.py").write_text(
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('-o', required=True)\n"
        "args, _ = p.parse_known_args()\nopen(args.o, 'w').close()\n",
        encoding="utf-8",
    )
    (src_root / "test/arch22/shared_acceptance.cpp").write_text(
        "namespace shared_ns { int helper() { return 42; } }\n", encoding="utf-8"
    )
    (src_root / "test/op_a/a.cpp").write_text(
        "// INSTANTIATE_TEST_SUITE_P(OpA, SuiteA, testing::Values(1));\n"
        "namespace shared_ns { int helper(); }\nint test_a() { return shared_ns::helper(); }\n",
        encoding="utf-8",
    )
    (src_root / "test/op_b/b.cpp").write_text(
        "// INSTANTIATE_TEST_SUITE_P(OpB, SuiteB, testing::Values(1));\n"
        "namespace shared_ns { int helper(); }\nint test_b() { return shared_ns::helper(); }\n",
        encoding="utf-8",
    )
    (src_root / "CMakeLists.txt").write_text(CMAKELISTS_TEMPLATE, encoding="utf-8")


def test_all_runner_deduplicates_canonical_shared_sources(tmp_path):
    """Equivalent relative paths to a shared test source must appear only once in blas_all_test."""
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        pytest.skip("cmake is required")
    src_root = tmp_path / "src"
    build_dir = tmp_path / "build"
    _prepare_dedup_fixture(src_root)

    cfg = subprocess.run(
        [cmake_bin, "-S", str(src_root), "-B", str(build_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg.returncode == 0, cfg.stdout + cfg.stderr
    lines = [ln for ln in cfg.stdout.splitlines() if "BLAS_ALL_SRCS=" in ln]
    assert len(lines) == 1, cfg.stdout
    srcs = lines[0].split("BLAS_ALL_SRCS=", 1)[1].split(";")
    shared_entries = [s for s in srcs if s.endswith("shared_acceptance.cpp")]
    assert len(shared_entries) == 1, shared_entries

    build = subprocess.run(
        [cmake_bin, "--build", str(build_dir), "--target", "blas_all_test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stdout + build.stderr

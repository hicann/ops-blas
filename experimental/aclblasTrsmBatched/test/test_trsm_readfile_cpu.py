# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the actual STRSM test driver on the CPU with ACL call tracing."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ACL_STUB = r"""
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;

inline aclError aclInit(const char*) { return ACL_SUCCESS; }
inline aclError aclrtSetDevice(int) { return ACL_SUCCESS; }
inline aclError aclrtCreateStream(aclrtStream* stream)
{
    static int handle;
    *stream = &handle;
    return ACL_SUCCESS;
}

inline aclError aclrtDestroyStream(aclrtStream)
{
    std::puts("ACL destroy stream");
    return ACL_SUCCESS;
}

inline aclError aclrtResetDevice(int)
{
    std::puts("ACL reset device");
    return ACL_SUCCESS;
}

inline aclError aclFinalize()
{
    std::puts("ACL finalize");
    return ACL_SUCCESS;
}

inline aclError aclrtMallocHost(void** ptr, size_t size)
{
    *ptr = std::calloc(1, size);
    std::puts("ACL alloc host");
    return *ptr != nullptr ? ACL_SUCCESS : 1;
}

inline aclError aclrtMalloc(void** ptr, size_t size, int)
{
    *ptr = std::calloc(1, size);
    std::puts("ACL alloc device");
    return *ptr != nullptr ? ACL_SUCCESS : 1;
}

inline aclError aclrtFreeHost(void* ptr)
{
    std::free(ptr);
    std::puts("ACL free host");
    return ACL_SUCCESS;
}

inline aclError aclrtFree(void* ptr)
{
    std::free(ptr);
    std::puts("ACL free device");
    return ACL_SUCCESS;
}

inline aclError aclrtMemcpy(void* dst, size_t, const void* src, size_t size, int kind)
{
    std::puts(kind == ACL_MEMCPY_HOST_TO_DEVICE ? "ACL H2D" : "ACL D2H");
    std::copy_n(static_cast<const unsigned char*>(src), size, static_cast<unsigned char*>(dst));
    return ACL_SUCCESS;
}
"""

DRIVER = r"""
#include "trsm_batched_test.cpp"

aclblasStatus_t aclblasStrsmBatchedEx(
    aclblasHandle_t, aclblasSideMode_t, aclblasFillMode_t, aclblasOperation_t, aclblasDiagType_t, int64_t,
    int64_t, const float*, const float* const[], int64_t, float* const[], int64_t, int64_t)
{
    std::puts("ACL launch");
    return ACLBLAS_STATUS_SUCCESS;
}
"""


class TestTrsmReadFileCpu(unittest.TestCase):
    @staticmethod
    def _prepare_case_dir(root, *, config, fault):
        inputs = root / "case" if config else root / "input"
        outputs = inputs if config else root / "output"
        inputs.mkdir()
        outputs.mkdir(exist_ok=True)
        # Fail in batch 1 so cleanup must include already loaded batch 0.
        for batch in range(2):
            if fault != "missing_a" or batch != 1:
                (inputs / f"input_a_{batch}.bin").write_bytes(b"\x00\x00\x80\x3f")
            is_short = fault == "short_b" and batch == 1
            data = b"\x00" if is_short else b"\x00\x00\x00\x40"
            (inputs / f"input_b_{batch}.bin").write_bytes(data)
        if config:
            (root / "cases.cfg").write_text("1 1 2 0 0 0 0 1 case\n", encoding="utf-8")
            return inputs.name, outputs, ["cases.cfg"]
        return inputs.name, outputs, ["1", "1", "2"]

    @classmethod
    def setUpClass(cls):
        workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.build = Path(workspace.name)
        (cls.build / "acl").mkdir()
        (cls.build / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
        source = cls.build / "driver.cpp"
        source.write_text(DRIVER, encoding="utf-8")
        cls.driver = cls.build / "trsm_batched_test"
        cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            raise unittest.SkipTest("No C++ compiler (clang++/g++) found")
        result = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-I",
                str(cls.build),
                "-I",
                str(Path(__file__).resolve().parent),
                str(source),
                "-o",
                str(cls.driver),
            ],
            cwd=cls.build,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)

    def run_case(self, *, config, fault=None):
        with tempfile.TemporaryDirectory(dir=self.build) as work:
            root = Path(work)
            inputs_name, outputs, args = self._prepare_case_dir(
                root, config=config, fault=fault
            )
            result = subprocess.run(
                [str(self.driver), *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            output_paths = sorted(outputs.glob("output_b_*.bin"))
            written = [path.read_bytes() for path in output_paths]
        self._verify_trace(result.stdout, config=config, fault=fault)
        self._verify_result(result, written, inputs_name, fault)

    def test_single_missing_a(self):
        self.run_case(config=False, fault="missing_a")

    def test_single_short_b(self):
        self.run_case(config=False, fault="short_b")

    def test_single_valid_inputs(self):
        self.run_case(config=False)

    def test_config_missing_a(self):
        self.run_case(config=True, fault="missing_a")

    def test_config_short_b(self):
        self.run_case(config=True, fault="short_b")

    def test_config_valid_inputs(self):
        self.run_case(config=True)

    def _verify_trace(self, stdout, *, config, fault):
        trace = [line for line in stdout.splitlines() if line.startswith("ACL ")]
        expected_counts = (0, 0, 0) if fault else (4, 1, 2)
        for label, count in zip(("ACL H2D", "ACL launch", "ACL D2H"), expected_counts):
            self.assertEqual(trace.count(label), count, stdout)
        allocations = 3 if fault == "missing_a" and not config else 4
        for kind in ("host", "device"):
            self.assertEqual(trace.count(f"ACL alloc {kind}"), allocations, stdout)
            self.assertEqual(trace.count(f"ACL free {kind}"), allocations, stdout)
        tail = ["ACL destroy stream", "ACL reset device", "ACL finalize"]
        self.assertEqual(trace[-3:], tail, stdout)

    def _verify_result(self, result, written, inputs_name, fault):
        if fault:
            self.assertGreater(result.returncode, 0, result.stdout)
            filename = "input_a_1.bin" if fault == "missing_a" else "input_b_1.bin"
            self.assertIn(f"ReadFile failed: {inputs_name}/{filename}", result.stdout)
            self.assertEqual(written, [])
            return
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(written, [b"\x00\x00\x00\x40"] * 2)


if __name__ == "__main__":
    unittest.main()

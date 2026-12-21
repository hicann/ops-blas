# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host C++ regression tests for DeviceBuffer::copyToHost byte count handling (issue #1818)."""

from pathlib import Path

from cpp_driver import compile_cpp, run_binary

ROOT = Path(__file__).resolve().parents[2]

ACL_STUB = """\
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

typedef int aclError;
constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_INVALID_PARAM = 100000;
constexpr aclError ACL_ERROR_BAD_ALLOC = 200000;

typedef enum {
    ACL_MEM_MALLOC_HUGE_FIRST = 0
} aclrtMemMallocPolicy;

typedef enum {
    ACL_MEMCPY_HOST_TO_DEVICE = 1,
    ACL_MEMCPY_DEVICE_TO_HOST = 2
} aclrtMemcpyKind;

inline size_t g_lastDestMax = 0;
inline size_t g_lastCount = 0;

inline aclError aclrtMalloc(void** devPtr, size_t size, aclrtMemMallocPolicy)
{
    if (devPtr == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *devPtr = std::malloc(size == 0 ? 1 : size);
    return (*devPtr != nullptr) ? ACL_SUCCESS : ACL_ERROR_BAD_ALLOC;
}

inline aclError aclrtFree(void* devPtr)
{
    std::free(devPtr);
    return ACL_SUCCESS;
}

inline aclError aclrtMemcpy(void* dst, size_t destMax, const void* src, size_t count, aclrtMemcpyKind)
{
    g_lastDestMax = destMax;
    g_lastCount = count;
    if (dst == nullptr || src == nullptr || count > destMax) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (count > 0) {
        std::memcpy(dst, src, count);
    }
    return ACL_SUCCESS;
}
"""

DRIVER = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "device.h"

int main()
{
    DeviceBuffer buf(64);
    std::array<uint8_t, 64> src{};
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>(0x10u + i);
    }
    buf.copyFromHost(src.data(), src.size());

    // 1. Partial D2H copy: bytes < size_ must copy exactly `bytes` without failing count > destMax.
    std::array<uint8_t, 32> partial{};
    partial.fill(0xAAu);
    try {
        buf.copyToHost(partial.data(), 16);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "partial copyToHost threw unexpectedly: %s\n", e.what());
        return 1;
    }
    if (g_lastDestMax != 16 || g_lastCount != 16) {
        std::fprintf(stderr, "partial copyToHost passed destMax=%zu count=%zu (expected 16/16)\n",
                     g_lastDestMax, g_lastCount);
        return 2;
    }
    for (size_t i = 0; i < 16; ++i) {
        if (partial[i] != src[i]) {
            std::fprintf(stderr, "partial copyToHost byte %zu mismatch\n", i);
            return 3;
        }
    }
    for (size_t i = 16; i < partial.size(); ++i) {
        if (partial[i] != 0xAAu) {
            std::fprintf(stderr, "partial copyToHost overwrote byte %zu\n", i);
            return 4;
        }
    }

    // 2. Full D2H copy: bytes == size_.
    std::array<uint8_t, 64> full{};
    buf.copyToHost(full.data(), full.size());
    if (full != src) {
        std::fprintf(stderr, "full copyToHost mismatch\n");
        return 5;
    }

    // 3. Zero-byte D2H copy: bytes == 0.
    std::array<uint8_t, 8> zeroDst{};
    zeroDst.fill(0x55u);
    buf.copyToHost(zeroDst.data(), 0);
    if (g_lastCount != 0 || zeroDst[0] != 0x55u) {
        std::fprintf(stderr, "zero-byte copyToHost mismatch\n");
        return 6;
    }

    // 4. Out-of-bounds D2H copy: bytes > size_ must throw std::out_of_range.
    std::array<uint8_t, 128> oversized{};
    bool threwOutOfRange = false;
    try {
        buf.copyToHost(oversized.data(), oversized.size());
    } catch (const std::out_of_range&) {
        threwOutOfRange = true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "oversized copyToHost threw wrong exception: %s\n", e.what());
        return 7;
    }
    if (!threwOutOfRange) {
        std::fprintf(stderr, "oversized copyToHost did not throw std::out_of_range\n");
        return 8;
    }

    return 0;
}
"""


def test_device_buffer_copy_to_host_respects_bytes_argument(tmp_path):
    shim_dir = tmp_path / "shim"
    (shim_dir / "acl").mkdir(parents=True)
    (shim_dir / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")

    cpp = tmp_path / "device_copy_test.cpp"
    cpp.write_text(DRIVER, encoding="utf-8")
    binary = compile_cpp(tmp_path, [cpp], "device_copy_test",
                         (ROOT / "test/frame", shim_dir), ("-O0", "-Wall", "-Wextra"))
    run = run_binary(binary)
    assert run.returncode == 0, run.stdout + run.stderr

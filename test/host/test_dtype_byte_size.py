# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host dtypeByteSize 对拍回归（issue #1955），直测共享测试框架 test/frame/dtype_utils.h。

核心契约：dtypeByteSize 对 aclDataType 全枚举的返回值必须与 aclDataTypeSize（运行时
真值）完全一致；此前 default 分支统一返回 4，导致 BOOL/UINT8（应 1）、INT16/UINT16
（应 2）、INT64/UINT64/DOUBLE/COMPLEX64（应 8）、COMPLEX128（应 16）全错，字节步长
与缓冲分配随之错误。未列举类型（ACL_DT_UNDEFINED/ACL_STRING）返回 0 以暴露缺漏。

同时回归（!2207 检视）：
- 高版本枚举 ACL_HIFLOAT4/ACL_HIFLOAT4_SCALE 的 SDK 形态兼容（独立枚举/宏别名/缺失
  三态均可编译，对拍口径随运行时真值）；
- 本次改口径的 1/2/8/16 字节 dtype 的量化往返语义（整型钳位取整、DOUBLE 无损、
  BOOL 非零判定、COMPLEX/宽槽低 4 字节位型直通恒等）。

需要 CANN 头文件（acl/acl.h）、libascendcl（aclDataTypeSize 运行时真值）与
libc_sec（memcpy_s），缺失时跳过。
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def cann_include():
    candidates = []
    if os.environ.get("ASCEND_HOME_PATH"):
        candidates.append(Path(os.environ["ASCEND_HOME_PATH"]) / "include")
    candidates.extend(Path(p) for p in os.environ.get("CANN_HOST_HEADER_INCLUDE", "").split(os.pathsep) if p)
    return next((p for p in candidates if (p / "acl" / "acl.h").is_file()), None)


def cann_libs():
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        return None, None
    libdir = Path(home) / "lib64"
    if not libdir.is_dir():
        return None, None
    libs = []
    if (libdir / "libascendcl.so").is_file():
        libs.append("-lascendcl")
    libc = libdir / "libc_sec.a"
    if libc.is_file():
        libs.append(str(libc))
    return libdir, libs


DRIVER = r"""
#include "test/frame/dtype_utils.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int CheckFullEnumAgainstRuntime()
{
    // 全枚举对拍：aclDataTypeSize 为运行时真值，dtypeByteSize 必须逐值一致。
    // ACL_DT_UNDEFINED/ACL_STRING 无固定字节数，运行时返回 0，对拍同样要求 0。
    // ACL_HIFLOAT4/ACL_HIFLOAT4_SCALE 为高版本枚举，各 SDK 暴露形态不一（独立枚举/
    // 宏别名/缺失），与 dtype_utils.h 的探测口径一致地按形态追加，旧 SDK 可编译。
    std::vector<std::pair<const char*, aclDataType>> cases = {
        {"ACL_DT_UNDEFINED", ACL_DT_UNDEFINED}, {"ACL_FLOAT", ACL_FLOAT},
        {"ACL_FLOAT16", ACL_FLOAT16}, {"ACL_INT8", ACL_INT8}, {"ACL_INT32", ACL_INT32},
        {"ACL_UINT8", ACL_UINT8}, {"ACL_INT16", ACL_INT16}, {"ACL_UINT16", ACL_UINT16},
        {"ACL_UINT32", ACL_UINT32}, {"ACL_INT64", ACL_INT64}, {"ACL_UINT64", ACL_UINT64},
        {"ACL_DOUBLE", ACL_DOUBLE}, {"ACL_BOOL", ACL_BOOL}, {"ACL_STRING", ACL_STRING},
        {"ACL_COMPLEX64", ACL_COMPLEX64}, {"ACL_COMPLEX128", ACL_COMPLEX128},
        {"ACL_BF16", ACL_BF16}, {"ACL_INT4", ACL_INT4}, {"ACL_UINT1", ACL_UINT1},
        {"ACL_COMPLEX32", ACL_COMPLEX32}, {"ACL_HIFLOAT8", ACL_HIFLOAT8},
        {"ACL_FLOAT8_E5M2", ACL_FLOAT8_E5M2}, {"ACL_FLOAT8_E4M3FN", ACL_FLOAT8_E4M3FN},
        {"ACL_FLOAT8_E8M0", ACL_FLOAT8_E8M0}, {"ACL_FLOAT6_E3M2", ACL_FLOAT6_E3M2},
        {"ACL_FLOAT6_E2M3", ACL_FLOAT6_E2M3}, {"ACL_FLOAT4_E2M1", ACL_FLOAT4_E2M1},
        {"ACL_FLOAT4_E1M2", ACL_FLOAT4_E1M2},
    };
#ifdef ACL_HIFLOAT4
    // 宏别名形态：值即别名目标（如 ACL_FLOAT4_E1M2），dtypeByteSize 经静态 switch
    // 分支兜底，对拍口径与运行时一致
    cases.push_back({"ACL_HIFLOAT4(macro-alias)", ACL_HIFLOAT4});
#else
    const aclDataType hifloat4 = dtype_size_detail::DistinctHifloat4Value<aclDataType>(0);
    if (hifloat4 != ACL_DT_UNDEFINED) {
        cases.push_back({"ACL_HIFLOAT4", hifloat4});
    }
#endif
#ifndef ACL_HIFLOAT4_SCALE
    const aclDataType hifloat4Scale = dtype_size_detail::DistinctHifloat4ScaleValue<aclDataType>(0);
    if (hifloat4Scale != ACL_DT_UNDEFINED) {
        cases.push_back({"ACL_HIFLOAT4_SCALE", hifloat4Scale});
    }
#endif
    int mismatches = 0;
    for (const auto& item : cases) {
        const size_t expected = aclDataTypeSize(item.second);
        const size_t actual = dtypeByteSize(item.second);
        if (actual != expected) {
            ++mismatches;
            std::printf("MISMATCH enum %s expected=%zu actual=%zu\n", item.first, expected, actual);
        }
    }
    return mismatches;
}

int CheckIssueNamedDtypes()
{
    // issue #1955 点名的 8 类 dtype 显式口径（此前全部错报为 4）
    struct Case { const char* name; aclDataType dt; size_t expected; };
    const Case cases[] = {
        {"ACL_BOOL", ACL_BOOL, 1},
        {"ACL_UINT8", ACL_UINT8, 1},
        {"ACL_INT16", ACL_INT16, 2},
        {"ACL_UINT16", ACL_UINT16, 2},
        {"ACL_INT64", ACL_INT64, 8},
        {"ACL_UINT64", ACL_UINT64, 8},
        {"ACL_DOUBLE", ACL_DOUBLE, 8},
        {"ACL_COMPLEX64", ACL_COMPLEX64, 8},
        {"ACL_COMPLEX128", ACL_COMPLEX128, 16},
    };
    int mismatches = 0;
    for (const Case& item : cases) {
        const size_t actual = dtypeByteSize(item.dt);
        if (actual != item.expected) {
            ++mismatches;
            std::printf("MISMATCH named %s expected=%zu actual=%zu\n", item.name, item.expected, actual);
        }
    }
    return mismatches;
}

int CheckUnlistedReturnsZero()
{
    // 未列举类型返回 0：缺漏 dtype 立即暴露，不再伪造 4 字节布局
    int mismatches = 0;
    if (dtypeByteSize(ACL_DT_UNDEFINED) != 0) {
        ++mismatches;
        std::printf("MISMATCH undefined expected=0 actual=%zu\n", dtypeByteSize(ACL_DT_UNDEFINED));
    }
    if (dtypeByteSize(ACL_STRING) != 0) {
        ++mismatches;
        std::printf("MISMATCH string expected=0 actual=%zu\n", dtypeByteSize(ACL_STRING));
    }
    return mismatches;
}

// 改口径 dtype 的量化往返已知对：整型 = 就近取整并钳位，DOUBLE = float 精度无损，
// BOOL = 非零置 1，COMPLEX/宽槽 = 低 4 字节 float 位型直通（恒等）。
int CheckRoundTripChangedDtypes()
{
    struct RtCase { aclDataType dt; float in; float want; };
    const RtCase cases[] = {
        {ACL_BOOL, 0.0f, 0.0f}, {ACL_BOOL, 0.25f, 1.0f}, {ACL_BOOL, -3.0f, 1.0f},
        {ACL_UINT8, 127.0f, 127.0f}, {ACL_UINT8, -1.0f, 0.0f}, {ACL_UINT8, 300.0f, 255.0f},
        {ACL_INT8, 127.0f, 127.0f}, {ACL_INT8, -128.0f, -128.0f},
        {ACL_INT16, 32767.0f, 32767.0f}, {ACL_INT16, -40000.0f, -32768.0f}, {ACL_INT16, 1.5f, 2.0f},
        {ACL_UINT16, 65535.0f, 65535.0f}, {ACL_UINT16, -1.0f, 0.0f},
        {ACL_INT32, 1.5f, 2.0f}, {ACL_INT32, 16777216.0f, 16777216.0f},
        {ACL_UINT32, 16777216.0f, 16777216.0f}, {ACL_UINT32, -1.0f, 0.0f},
        {ACL_INT64, 1.5f, 2.0f}, {ACL_INT64, -4.0e18f, -4.0e18f},
        {ACL_UINT64, 1.5f, 2.0f}, {ACL_UINT64, -1.0f, 0.0f},
        {ACL_DOUBLE, 0.1f, 0.1f}, {ACL_DOUBLE, -128.0f, -128.0f},
        {ACL_COMPLEX32, 0.5f, 0.5f}, {ACL_COMPLEX64, 0.5f, 0.5f}, {ACL_COMPLEX128, 0.5f, 0.5f},
    };
    int mismatches = 0;
    for (const RtCase& item : cases) {
        const std::vector<float> src = {item.in};
        const auto bytes = quantizeToBytes(src, item.dt);
        const size_t elem = dtypeByteSize(item.dt);
        if (bytes.size() != elem) {
            ++mismatches;
            std::printf("MISMATCH round-trip dtype=%d packed=%zu elem=%zu\n",
                        static_cast<int>(item.dt), bytes.size(), elem);
            continue;
        }
        const auto back = dequantizeFromBytes(bytes, item.dt, 1);
        if (back.size() != 1 || back[0] != item.want) {
            ++mismatches;
            std::printf("MISMATCH round-trip dtype=%d got=%.9g want=%.9g\n",
                        static_cast<int>(item.dt), back.empty() ? 0.0f : back[0], item.want);
        }
    }
    return mismatches;
}

int CheckPackingPathsUnaffected()
{
    // 显式映射不得改变既有专用分支行为：INT8/FLOAT16/FLOAT 的打包-解包仍逐值一致
    int mismatches = 0;
    const std::vector<float> src = {1.0f, -2.5f, 0.25f, 127.0f, -128.0f};
    const auto int8Bytes = quantizeToBytes(src, ACL_INT8);
    if (int8Bytes.size() != src.size()) {
        ++mismatches;
        std::printf("MISMATCH int8 packed size=%zu\n", int8Bytes.size());
    } else {
        const auto back = dequantizeFromBytes(int8Bytes, ACL_INT8, src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            if (back[i] != static_cast<float>(static_cast<int8_t>(std::nearbyint(src[i])))) {
                ++mismatches;
                std::printf("MISMATCH int8 round-trip idx=%zu got %.9g\n", i, back[i]);
            }
        }
    }
    const auto f16Bytes = quantizeToBytes(src, ACL_FLOAT16);
    if (f16Bytes.size() != src.size() * dtypeByteSize(ACL_FLOAT16)) {
        ++mismatches;
        std::printf("MISMATCH fp16 packed size=%zu\n", f16Bytes.size());
    } else {
        const auto back = dequantizeFromBytes(f16Bytes, ACL_FLOAT16, src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            if (std::fabs(back[i] - src[i]) > 1e-3f) {
                ++mismatches;
                std::printf("MISMATCH fp16 round-trip idx=%zu got %.9g\n", i, back[i]);
            }
        }
    }
    // FLOAT 走 default 分支（4 字节 memcpy），缓冲尺寸与值域必须不变
    const auto f32Bytes = quantizeToBytes(src, ACL_FLOAT);
    if (f32Bytes.size() != src.size() * 4U) {
        ++mismatches;
        std::printf("MISMATCH fp32 packed size=%zu\n", f32Bytes.size());
    } else {
        const auto back = dequantizeFromBytes(f32Bytes, ACL_FLOAT, src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            if (back[i] != src[i]) {
                ++mismatches;
                std::printf("MISMATCH fp32 round-trip idx=%zu got %.9g\n", i, back[i]);
            }
        }
    }
    return mismatches;
}

} // namespace

int main()
{
    const int total = CheckFullEnumAgainstRuntime() + CheckIssueNamedDtypes() + CheckUnlistedReturnsZero() +
                      CheckRoundTripChangedDtypes() + CheckPackingPathsUnaffected();
    std::printf("dtypeByteSize mismatches=%d\n", total);
    return total == 0 ? 0 : 1;
}
"""


def test_dtype_byte_size_matches_runtime(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A real Host C++ compiler is required.")
    include = cann_include()
    if include is None:
        pytest.skip("Real CANN ACL headers are required.")
    libdir, libs = cann_libs()
    cpp = tmp_path / "real_dtype_utils.cpp"
    cpp.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "real_dtype_utils"
    command = [compiler, "-std=c++17", "-O2",
               "-I" + str(ROOT), "-I" + str(ROOT / "blas" / "common" / "helper"),
               "-I" + str(include), str(cpp)]
    if libdir is not None:
        command.append("-L" + str(libdir))
    command += libs or []
    command += ["-o", str(binary)]
    built = subprocess.run(command, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    env = os.environ.copy()
    if libdir is not None:
        env["LD_LIBRARY_PATH"] = str(libdir) + (
            os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False, env=env)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "dtypeByteSize mismatches=0" in run.stdout

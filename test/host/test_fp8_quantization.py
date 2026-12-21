# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host FP8 量化回归（issue #1202），直测生产头 test/frame/dtype_utils.h。

核心契约：E4M3FN/E5M2 次正规舍入允许尾数进位到最小正规数
（E4M3FN ±0.015 -> 0x08/0x88，E5M2 ±0.000055 -> 0x04/0x84），
不得钳为最大次正规；全 256 个编码的解码-再编码一致性（NaN 归一除外）；
输入打包与 golden 量化路径（quantizeToBytes/dequantizeFromBytes/
quantizeRoundTrip）与单向转换同编码。

需要 CANN 头文件（acl/acl.h）与 libc_sec（memcpy_s），缺失时跳过。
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


def cann_libc_sec():
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        return None
    lib = Path(home) / "lib64" / "libc_sec.a"
    return lib if lib.is_file() else None


DRIVER = r"""
#include "test/frame/dtype_utils.h"
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

float FromBits(uint32_t bits)
{
    float value = 0.0f;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

int CheckBandE4m3()
{
    // 值域 (0, 2^-5) 内 E4M3 网格恰为 k*2^-9（k=0..15 次正规+首段正规连续，
    // k=16 即 2^-5 最小可表示进位目标），逐位穷举指数域 0x74..0x79 与 0x7A
    // 的低段尾数（x*512 <= 16.5 以下，覆盖进位 tie），oracle 为
    // k = floor(x*512 + 0.5)（与生产 int(x*step+0.5) 同约定的就进取整），
    // 编码 = (sign<<7)|k。次正规到正规的进位不再被钳为最大次正规。
    int mismatches = 0;
    uint64_t checked = 0;
    // 进位边界邻域全穷举：k=7->8（钳位缺陷原命中点）与 k=15->16（正规区
    // 上取整进位）两侧；其余尾数跨步抽样覆盖一般舍入一致性
    for (uint32_t exponent = 0x74U; exponent <= 0x7AU; ++exponent) {
        std::vector<std::pair<uint32_t, uint32_t>> windows;
        if (exponent == 0x78U) {
            // k=7->8 进位 tie 邻域全穷举 + 其余跨步
            windows = {{0x1E000U, 0x22000U}, {0U, 0x800000U}};
        } else if (exponent == 0x7AU) {
            // 指数 0x7A（2^-5 起正规区网格步进加倍），线性 oracle 仅在
            // x*512 < 16.5 内有效（k=16 恒定），只抽样该段
            windows = {{0U, 0x40000U}};
        } else {
            windows = {{0U, 0x800000U}};
        }
        for (const auto& window : windows) {
        const uint32_t mantBegin = window.first;
        const uint32_t mantLimit = window.second;
        const uint32_t mantStep = (mantLimit - mantBegin > 0x80000U) ? 97U : 1U;
        (void)mantBegin;
        for (uint32_t mant = mantBegin; mant < mantLimit; mant += mantStep) {
            for (uint32_t sign : {0U, 0x80000000U}) {
                const uint32_t bits = sign | (exponent << 23) | mant;
                const float x = FromBits(bits);
                const double scaled = static_cast<double>(fabs(x)) * 512.0;
                const int k = static_cast<int>(floor(scaled + 0.5));
                if (k < 0 || k > 16) {
                    ++mismatches;
                    continue;
                }
                const uint8_t expected = static_cast<uint8_t>((sign >> 24) | static_cast<uint32_t>(k));
                const uint8_t actual = floatToFp8E4m3(x);
                ++checked;
                if (actual != expected) {
                    ++mismatches;
                    if (mismatches <= 8) {
                        std::printf("MISMATCH band bits=%08x x=%.9g expected=0x%02x actual=0x%02x\n",
                                    bits, x, expected, actual);
                    }
                }
            }
        }
        }
    }
    std::printf("band_e4m3_checked=%llu ", static_cast<unsigned long long>(checked));
    return mismatches;
}

int CheckE4m3Ties()
{
    // 精确 tie/边界样本：k=7.5（进位 tie）、k=8.5、k=15.5（正规区上取整进位）、
    // k=16.5（网格步进加倍后的最近值仍为 16）
    struct Case { float input; uint8_t expected; };
    const Case cases[] = {
        {0.0146484375f, 0x08}, {0.0166015625f, 0x09},
        {0.0302734375f, 0x10}, {0.0322265625f, 0x10},
        {0.015f, 0x08}, {-0.015f, 0x88},
        {0.015625f, 0x08}, {0.013671875f, 0x07},
    };
    int mismatches = 0;
    for (const Case& item : cases) {
        const uint8_t actual = floatToFp8E4m3(item.input);
        if (actual != item.expected) {
            ++mismatches;
            std::printf("MISMATCH e4m3 tie input=%.9g expected=0x%02x actual=0x%02x\n",
                        item.input, item.expected, actual);
        }
    }
    return mismatches;
}

int CheckIdentityE4m3()
{
    // 全 256 编码：解码-再编码必须逐位一致；例外：NaN（0x7F/0xFF）归一为 0x7F，
    // 负零（0x80）归一为 +0（生产约定 val == 0.0f 分支返回 0x00）
    int mismatches = 0;
    for (uint32_t b = 0U; b <= 0xffU; ++b) {
        const uint8_t encoded = static_cast<uint8_t>(b);
        const float decoded = fp8E4m3ToFloat(encoded);
        const uint8_t reencoded = floatToFp8E4m3(decoded);
        const bool isNan = std::isnan(decoded);
        uint8_t expected = encoded;
        if (isNan) {
            expected = 0x7F;
        } else if (b == 0x80) {
            expected = 0x00;
        }
        if (reencoded != expected) {
            ++mismatches;
            std::printf("MISMATCH identity e4m3 code=0x%02x re=0x%02x\n", b, reencoded);
        }
    }
    return mismatches;
}

int CheckE5m2Targets()
{
    // E5M2 次正规进位：±0.000055 -> 0x04/0x84（最小正规 2^-14），不钳为 0x03；
    // 网格半点（k=x/2^-16 恰为 x.5 的就进取整）与控制样本
    struct Case { float input; uint8_t expected; };
    const Case cases[] = {
        {0.000055f, 0x04}, {-0.000055f, 0x84},
        {6.103515625e-05f, 0x04}, {4.57763671875e-05f, 0x03},
        {2.5f * 1.52587890625e-05f, 0x03}, {3.5f * 1.52587890625e-05f, 0x04},
        {4.5f * 1.52587890625e-05f, 0x05}, {6.5f * 1.52587890625e-05f, 0x07},
        {7.5f * 1.52587890625e-05f, 0x08}, {1.5f * 1.52587890625e-05f, 0x02},
        {0.5f * 1.52587890625e-05f, 0x01}, {0.0f, 0x00},
    };
    int mismatches = 0;
    for (const Case& item : cases) {
        const uint8_t actual = floatToFp8E5m2(item.input);
        if (actual != item.expected) {
            ++mismatches;
            std::printf("MISMATCH e5m2 input=%.9g expected=0x%02x actual=0x%02x\n",
                        item.input, item.expected, actual);
        }
    }
    return mismatches;
}

int CheckIdentityE5m2()
{
    // 全 256 编码一致性；例外：NaN 归一为 0x7F，+Inf（0x7C）再编码为 0x7F
    int mismatches = 0;
    for (uint32_t b = 0U; b <= 0xffU; ++b) {
        const uint8_t encoded = static_cast<uint8_t>(b);
        const float decoded = fp8E5m2ToFloat(encoded);
        const uint8_t reencoded = floatToFp8E5m2(decoded);
        const bool isNan = std::isnan(decoded);
        const bool isPosInf = std::isinf(decoded) && decoded > 0.0f;
        uint8_t expected = encoded;
        if (isNan) {
            expected = 0x7F;
        } else if (isPosInf) {
            expected = 0x7F;
        } else if (b == 0x80) {
            expected = 0x00;
        }
        if (reencoded != expected) {
            ++mismatches;
            std::printf("MISMATCH identity e5m2 code=0x%02x re=0x%02x\n", b, reencoded);
        }
    }
    return mismatches;
}

int CheckPacking()
{
    // 输入打包与 golden 量化路径必须与单向转换同编码
    int mismatches = 0;
    const auto e4Pos = quantizeToBytes({0.015f}, ACL_FLOAT8_E4M3FN);
    const auto e4Neg = quantizeToBytes({-0.015f}, ACL_FLOAT8_E4M3FN);
    const auto e5Pos = quantizeToBytes({0.000055f}, ACL_FLOAT8_E5M2);
    const auto e5Neg = quantizeToBytes({-0.000055f}, ACL_FLOAT8_E5M2);
    if (e4Pos.size() != 1 || e4Pos[0] != 0x08 || e4Neg.size() != 1 || e4Neg[0] != 0x88 ||
        e5Pos.size() != 1 || e5Pos[0] != 0x04 || e5Neg.size() != 1 || e5Neg[0] != 0x84) {
        ++mismatches;
        std::printf("MISMATCH quantizeToBytes %02x/%02x/%02x/%02x\n",
                    e4Pos.empty() ? 0 : e4Pos[0], e4Neg.empty() ? 0 : e4Neg[0],
                    e5Pos.empty() ? 0 : e5Pos[0], e5Neg.empty() ? 0 : e5Neg[0]);
    }
    const auto decoded = dequantizeFromBytes({0x08}, ACL_FLOAT8_E4M3FN, 1);
    if (decoded.size() != 1 || decoded[0] != 0.015625f) {
        ++mismatches;
        std::printf("MISMATCH dequantize min normal got %.9g\n", decoded.empty() ? 0.0f : decoded[0]);
    }
    std::vector<float> roundTrip = {0.015f, -0.000055f};
    quantizeRoundTrip(roundTrip, ACL_FLOAT8_E4M3FN);
    if (roundTrip[0] != 0.015625f) {
        ++mismatches;
        std::printf("MISMATCH roundTrip got %.9g\n", roundTrip[0]);
    }
    // FP16 打包路径同样受 FloatToHalf 修复影响（issue #1377）：
    // 仅低 13 位负载非零的 NaN 打包后必须保持 NaN 编码（0x7c01）
    const auto nanPacked = quantizeToBytes({FromBits(0x7f800001U)}, ACL_FLOAT16);
    if (nanPacked.size() != 2) {
        ++mismatches;
        std::printf("MISMATCH fp16 packed size=%zu\n", nanPacked.size());
    } else {
        const uint16_t packed = static_cast<uint16_t>(nanPacked[0] | (nanPacked[1] << 8));
        const bool isNaN = (packed & 0x7c00U) == 0x7c00U && (packed & 0x03ffU) != 0U;
        if (!isNaN) {
            ++mismatches;
            std::printf("MISMATCH fp16 nan packed=%04x\n", packed);
        }
    }
    return mismatches;
}

} // namespace

int main()
{
    const int total = CheckBandE4m3() + CheckE4m3Ties() + CheckIdentityE4m3() + CheckE5m2Targets() +
                      CheckIdentityE5m2() + CheckPacking();
    std::printf("fp8 mismatches=%d\n", total);
    return total == 0 ? 0 : 1;
}
"""


def test_fp8_subnormal_carry_and_identity(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A real Host C++ compiler is required.")
    include = cann_include()
    if include is None:
        pytest.skip("Real CANN ACL headers are required.")
    cpp = tmp_path / "real_fp8_header.cpp"
    cpp.write_text(DRIVER, encoding="utf-8")
    binary = tmp_path / "real_fp8_header"
    command = [compiler, "-std=c++17", "-O2", "-fno-fast-math",
               "-I" + str(ROOT), "-I" + str(ROOT / "blas" / "common" / "helper"),
               "-I" + str(include), str(cpp)]
    libc = cann_libc_sec()
    if libc is not None:
        command.append(str(libc))
    command += ["-o", str(binary)]
    built = subprocess.run(command, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "fp8 mismatches=0" in run.stdout

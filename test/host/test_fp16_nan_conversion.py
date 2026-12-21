# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host FloatToHalf 特殊值契约回归（issue #1377），直测生产头 blas_common::FloatToHalf。

核心契约：全部 16777214 个正负 FP32 NaN 负载（含仅低 13 位尾数非零的形态）
窄化后必须保持 NaN 且符号不变；正负无穷保持无穷；有符号零与既有有限值路径
不变。生产头自包含（仅 cstdint/cstddef），无需 CANN 头文件。
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

DRIVER = r"""
#include "dtype_cast.h"
#include <cstdint>
#include <cstdio>

namespace {

int CheckNanPayloads()
{
    // 每个 FP32 指数域全 1 且尾数非零的位型都是 NaN。穷举全部
    // 16777214 个正负负载（含仅低 13 位尾数非零、窄化后负载全零的形态），
    // 窄化结果必须仍是 NaN 且符号一致。
    uint32_t mismatch = 0U;
    uint32_t nanCount = 0U;
    for (uint32_t sign : {0x00000000U, 0x80000000U}) {
        for (uint32_t payload = 1U; payload <= 0x7fffffU; ++payload) {
            const uint32_t bits = sign | 0x7f800000U | payload;
            float value;
            memcpy(&value, &bits, sizeof(value));
            const uint16_t half = blas_common::FloatToHalf(value);
            ++nanCount;
            const uint16_t absHalf = static_cast<uint16_t>(half & 0x7fffU);
            const bool isNaN = (absHalf & 0x7c00U) == 0x7c00U && (half & 0x03ffU) != 0U;
            const uint16_t halfSign = static_cast<uint16_t>(half & 0x8000U);
            if (!isNaN || halfSign != static_cast<uint16_t>(sign >> 16U)) {
                ++mismatch;
                if (mismatch <= 8U) {
                    std::printf("MISMATCH nan bits=%08x half=%04x\n", bits, half);
                }
            }
        }
    }
    return static_cast<int>(mismatch);
}

int CheckSpecialValues()
{
    struct Case { uint32_t bits; uint16_t expected; };
    // 有符号零、正负无穷、低 13 位负载 NaN、高负载 NaN、半精度最大有限值、
    // 溢出进位（65520 恰为 65504 与 65536 的中点，RNE 进位到 Inf）、
    // 半精度最小正规、最大次正规、最小次正规与舍入为零边界
    const Case cases[] = {
        {0x00000000U, 0x0000U}, {0x80000000U, 0x8000U},
        {0x7f800000U, 0x7c00U}, {0xff800000U, 0xfc00U},
        {0x7f800001U, 0x7c01U}, {0xff800001U, 0xfc01U},
        {0x7fc00000U, 0x7e01U}, {0x7fffffffU, 0x7fffU},
        {0x477fe000U, 0x7bffU}, {0x477ff800U, 0x7c00U},
        {0x38800000U, 0x0400U}, {0x387fc000U, 0x03ffU},
        {0x33800000U, 0x0001U}, {0x33000000U, 0x0000U},
    };
    int mismatch = 0;
    for (const Case& item : cases) {
        float value;
        memcpy(&value, &item.bits, sizeof(value));
        const uint16_t half = blas_common::FloatToHalf(value);
        if (half != item.expected) {
            ++mismatch;
            std::printf("MISMATCH bits=%08x expected=%04x got=%04x\n", item.bits, item.expected, half);
        }
    }
    return mismatch;
}

int CheckFiniteRoundTrip()
{
    // 全部 65536 个半精度位型（含次正规与零）经 fp16 解码回 float 再窄化，
    // 必须逐位还原（NaN 编码除外：0x7c01 等负载位型解码后仍为 NaN，
    // 再窄化统一为 quiet 形态，仅要求保持 NaN 与符号）。
    uint32_t mismatch = 0U;
    for (uint32_t h = 0U; h <= 0xffffU; ++h) {
        const uint16_t half = static_cast<uint16_t>(h);
        const uint32_t sign = (half & 0x8000U) << 16;
        const uint32_t exp = (half >> 10) & 0x1fU;
        const uint32_t mant = half & 0x3ffU;
        uint32_t bits;
        if (exp == 0U && mant == 0U) {
            bits = sign;
        } else if (exp == 0x1fU) {
            bits = sign | 0x7f800000U | (mant << 13);
        } else if (exp == 0U) {
            uint32_t m = mant;
            int e = -1;
            do {
                m <<= 1;
                ++e;
            } while ((m & 0x400U) == 0U);
            m &= 0x3ffU;
            bits = sign | ((127U - 15U - static_cast<uint32_t>(e)) << 23) | (m << 13);
        } else {
            bits = sign | ((exp - 15U + 127U) << 23) | (mant << 13);
        }
        float value;
        memcpy(&value, &bits, sizeof(value));
        const uint16_t narrowed = blas_common::FloatToHalf(value);
        const bool isNaN = ((half & 0x7c00U) == 0x7c00U) && (mant != 0U);
        if (isNaN) {
            if (((narrowed & 0x7c00U) != 0x7c00U) || ((narrowed & 0x03ffU) == 0U) ||
                ((narrowed & 0x8000U) != (half & 0x8000U))) {
                ++mismatch;
            }
        } else if (narrowed != half) {
            ++mismatch;
            if (mismatch <= 8U) {
                std::printf("MISMATCH roundtrip half=%04x bits=%08x got=%04x\n", half, bits, narrowed);
            }
        }
    }
    return static_cast<int>(mismatch);
}

} // namespace

int main()
{
    const int nanMismatch = CheckNanPayloads();
    const int specialMismatch = CheckSpecialValues();
    const int roundTripMismatch = CheckFiniteRoundTrip();
    std::printf("nan_payloads=16777214 special=14 roundtrip=65536 mismatches=%d\n",
                nanMismatch + specialMismatch + roundTripMismatch);
    return (nanMismatch + specialMismatch + roundTripMismatch) == 0 ? 0 : 1;
}
"""


def test_fp16_preserves_all_nan_payloads_and_special_values(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("A real Host C++ compiler is required.")
    cpp = tmp_path / "real_fp16_header.cpp"
    cpp.write_text("#include <cstddef>\n#include <cstring>\n#include <initializer_list>\n" + DRIVER, encoding="utf-8")
    binary = tmp_path / "real_fp16_header"
    command = [compiler, "-std=c++17", "-O2", "-fno-fast-math",
               "-I" + str(ROOT / "blas" / "common" / "helper"), str(cpp), "-o", str(binary)]
    built = subprocess.run(command, capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "mismatches=0" in run.stdout

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host C++ regression tests for FP8 E4M3FN and E5M2 infinity encoding (issue #1817)."""

from pathlib import Path

import pytest

from cpp_driver import compile_cpp, run_binary

ROOT = Path(__file__).resolve().parents[2]

ACL_STUB = """\
#pragma once

typedef enum {
    ACL_FLOAT = 0,
    ACL_FLOAT16 = 1,
    ACL_INT8 = 2,
    ACL_INT32 = 3,
    ACL_BF16 = 27,
    ACL_FLOAT8_E5M2 = 35,
    ACL_FLOAT8_E4M3FN = 36
} aclDataType;
"""

SECUREC_STUB = """\
#pragma once

#include <cstddef>
#include <cstring>

static inline int memcpy_s(void* dest, size_t destMax, const void* src, size_t count)
{
    if (dest == nullptr || src == nullptr || count > destMax) {
        return -1;
    }
    if (count > 0) {
        std::memcpy(dest, src, count);
    }
    return 0;
}
"""

DRIVER = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "dtype_utils.h"

int main()
{
    const float posInf = std::numeric_limits<float>::infinity();
    const float negInf = -posInf;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    int failures = 0;

    // E5M2: +Inf -> 0x7C, -Inf -> 0xFC, round-tripping to +/-Inf.
    const uint8_t e5m2PosInf = floatToFp8E5m2(posInf);
    const uint8_t e5m2NegInf = floatToFp8E5m2(negInf);
    const float e5m2PosDec = fp8E5m2ToFloat(e5m2PosInf);
    const float e5m2NegDec = fp8E5m2ToFloat(e5m2NegInf);
    if (e5m2PosInf != 0x7Cu || !std::isinf(e5m2PosDec) || std::signbit(e5m2PosDec)) {
        std::fprintf(stderr, "E5M2 +Inf mismatch: encoded=0x%02X decoded=%f\n", e5m2PosInf, e5m2PosDec);
        ++failures;
    }
    if (e5m2NegInf != 0xFCu || !std::isinf(e5m2NegDec) || !std::signbit(e5m2NegDec)) {
        std::fprintf(stderr, "E5M2 -Inf mismatch: encoded=0x%02X decoded=%f\n", e5m2NegInf, e5m2NegDec);
        ++failures;
    }

    // E4M3FN: no Inf encoding; +Inf -> 0x7F (+NaN), -Inf -> 0xFF (-NaN), NOT 0xF8 (-256.0f).
    const uint8_t e4m3PosInf = floatToFp8E4m3(posInf);
    const uint8_t e4m3NegInf = floatToFp8E4m3(negInf);
    const float e4m3PosDec = fp8E4m3ToFloat(e4m3PosInf);
    const float e4m3NegDec = fp8E4m3ToFloat(e4m3NegInf);
    if (e4m3PosInf != 0x7Fu || !std::isnan(e4m3PosDec)) {
        std::fprintf(stderr, "E4M3FN +Inf mismatch: encoded=0x%02X decoded=%f\n", e4m3PosInf, e4m3PosDec);
        ++failures;
    }
    if (e4m3NegInf != 0xFFu || !std::isnan(e4m3NegDec)) {
        std::fprintf(stderr, "E4M3FN -Inf mismatch: encoded=0x%02X decoded=%f\n", e4m3NegInf, e4m3NegDec);
        ++failures;
    }

    // Sanity controls: NaN and finite boundary values remain intact.
    if (floatToFp8E4m3(qnan) != 0x7Fu || floatToFp8E5m2(qnan) != 0x7Fu) {
        std::fprintf(stderr, "FP8 NaN control mismatch\n");
        ++failures;
    }
    if (fp8E4m3ToFloat(0xF8u) != -256.0f || floatToFp8E4m3(-256.0f) != 0xF8u) {
        std::fprintf(stderr, "E4M3FN -256.0f control mismatch\n");
        ++failures;
    }
    if (floatToFp8E4m3(448.0f) != 0x7Eu || floatToFp8E4m3(-448.0f) != 0xFEu) {
        std::fprintf(stderr, "E4M3FN max finite control mismatch\n");
        ++failures;
    }

    // Round-trip through quantizeToBytes / dequantizeFromBytes.
    const std::vector<float> values = {posInf, negInf, 1.0f, -1.0f};
    const auto e5m2Bytes = quantizeToBytes(values, ACL_FLOAT8_E5M2);
    const auto e5m2Decoded = dequantizeFromBytes(e5m2Bytes, ACL_FLOAT8_E5M2, values.size());
    if (e5m2Bytes[0] != 0x7Cu || e5m2Bytes[1] != 0xFCu ||
        !std::isinf(e5m2Decoded[0]) || std::signbit(e5m2Decoded[0]) ||
        !std::isinf(e5m2Decoded[1]) || !std::signbit(e5m2Decoded[1])) {
        std::fprintf(stderr, "E5M2 quantizeToBytes/dequantizeFromBytes Inf mismatch\n");
        ++failures;
    }

    const auto e4m3Bytes = quantizeToBytes(values, ACL_FLOAT8_E4M3FN);
    const auto e4m3Decoded = dequantizeFromBytes(e4m3Bytes, ACL_FLOAT8_E4M3FN, values.size());
    if (e4m3Bytes[0] != 0x7Fu || e4m3Bytes[1] != 0xFFu ||
        !std::isnan(e4m3Decoded[0]) || !std::isnan(e4m3Decoded[1])) {
        std::fprintf(stderr, "E4M3FN quantizeToBytes/dequantizeFromBytes Inf mismatch\n");
        ++failures;
    }

    std::printf("failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_fp8_inf_encoding_and_roundtrip(optimization, tmp_path):
    shim_dir = tmp_path / "shim"
    (shim_dir / "acl").mkdir(parents=True)
    (shim_dir / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    (shim_dir / "securec.h").write_text(SECUREC_STUB, encoding="utf-8")

    cpp = tmp_path / "fp8_inf_test.cpp"
    cpp.write_text(DRIVER, encoding="utf-8")
    binary = compile_cpp(
        tmp_path,
        [cpp],
        "fp8_inf_test",
        (ROOT / "test/frame", ROOT / "blas/common/helper", shim_dir),
        (optimization, "-fno-fast-math", "-Wall", "-Wextra"),
    )
    run = run_binary(binary)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "failures=0" in run.stdout

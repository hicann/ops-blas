# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check arch22 Ctpsv scaled complex division against FP64 reference arithmetic on the host."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_PATH = ROOT / "blas/tpsv/arch22/ctpsv_kernel.cpp"

SOURCE = r"""
#define __aicore__
#include "ctpsv_kernel_utils.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <random>

namespace {

bool CloseEnoughComplex(float outR, float outI, float expR, float expI, float rtol, float atol)
{
    if (std::isnan(expR) || std::isnan(expI)) {
        return std::isnan(outR) || std::isnan(outI);
    }
    if (std::isinf(expR) || std::isinf(expI)) {
        const bool okR = std::isinf(expR) ? (std::isinf(outR) && std::signbit(outR) == std::signbit(expR))
                                          : std::isfinite(outR);
        const bool okI = std::isinf(expI) ? (std::isinf(outI) && std::signbit(outI) == std::signbit(expI))
                                          : std::isfinite(outI);
        return okR && okI;
    }
    if (!std::isfinite(outR) || !std::isfinite(outI)) {
        return false;
    }
    const double err = std::hypot(static_cast<double>(outR) - static_cast<double>(expR),
                                  static_cast<double>(outI) - static_cast<double>(expI));
    const double mag = std::hypot(static_cast<double>(expR), static_cast<double>(expI));
    return err <= static_cast<double>(atol) + static_cast<double>(rtol) * mag;
}

template <bool CONJ_DIAG>
int CheckCase(const char* name, float pR, float pI, float dr, float di, float rtol = 1e-5f, float atol = 1e-37f)
{
    float outR = pR;
    float outI = pI;
    // Exercise aliasing (pR, pI) -> (xRe, xIm) used by ComplexDivide in ctpsv_kernel.cpp.
    CtpsvArch22ComplexDivide<CONJ_DIAG>(outR, outI, dr, di, outR, outI);

    const std::complex<double> num(static_cast<double>(pR), static_cast<double>(pI));
    const std::complex<double> den(static_cast<double>(dr), CONJ_DIAG ? -static_cast<double>(di) : static_cast<double>(di));
    const std::complex<double> ref = num / den;
    const float expR = static_cast<float>(ref.real());
    const float expI = static_cast<float>(ref.imag());

    if (!CloseEnoughComplex(outR, outI, expR, expI, rtol, atol)) {
        std::cerr << "FAIL " << name << " conj=" << CONJ_DIAG << " got=(" << outR << "," << outI << ") expected=("
                  << expR << "," << expI << ")\n";
        return 1;
    }
    return 0;
}

template <bool CONJ_DIAG>
int CheckZeroDiag()
{
    float xR = 1.0f;
    float xI = 2.0f;
    CtpsvArch22ComplexDivide<CONJ_DIAG>(3.0f, -4.0f, 0.0f, 0.0f, xR, xI);
    if (xR != 0.0f || xI != 0.0f) {
        std::cerr << "FAIL zero_diag conj=" << CONJ_DIAG << " got=(" << xR << "," << xI << ")\n";
        return 1;
    }
    return 0;
}

int CheckFixedCases()
{
    const float fmax = std::numeric_limits<float>::max();
    const float dmin = std::numeric_limits<float>::denorm_min();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    struct Case {
        const char* name;
        float pR;
        float pI;
        float dr;
        float di;
    };
    const Case cases[] = {
        {"normal", 3.5f, -2.25f, 1.5f, -4.0f},
        {"pure_real_diag", 3.5f, -2.25f, -2.0f, 0.0f},
        {"pure_imag_diag", 3.5f, -2.25f, 0.0f, -2.0f},
        {"large_1e25_diag", 1.0e25f, 2.0e25f, 3.0e25f, 4.0e25f},
        {"large_1e30_diag", -5.0e30f, 1.2e31f, 3.0e30f, -4.0e30f},
        {"near_flt_max_same_scale", fmax, -0.75f * fmax, 0.9f * fmax, 0.8f * fmax},
        {"flt_max_both_components", fmax, fmax, fmax, fmax},
        {"flt_max_rhs_unit_diag", fmax, -fmax, 1.0f, 1.0f},
        {"unit_rhs_flt_max_diag", 1.0f, 1.0f, fmax, fmax},
        {"small_1e-25_diag", 1.0e-25f, -2.0e-25f, 3.0e-25f, 4.0e-25f},
        {"small_1e-35_diag", -6.0e-35f, 8.0e-35f, 3.0e-35f, -4.0e-35f},
        {"subnormal_1e-40_diag", 1.0e-40f, 2.0e-40f, 3.0e-40f, 4.0e-40f},
        {"denorm_min_diag", dmin, 0.0f, dmin, dmin},
        {"nan_diag_real", 1.0f, 2.0f, nan, 1.0f},
        {"nan_diag_imag", 1.0f, 2.0f, 1.0f, nan},
    };
    int failures = 0;
    for (const auto& c : cases) {
        failures += CheckCase<false>(c.name, c.pR, c.pI, c.dr, c.di);
        failures += CheckCase<true>(c.name, c.pR, c.pI, c.dr, c.di);
    }
    failures += CheckZeroDiag<false>();
    failures += CheckZeroDiag<true>();
    return failures;
}

int CheckRandom()
{
    std::mt19937 rng(20261221U);
    std::uniform_int_distribution<int> expDist(-120, 120);
    std::uniform_real_distribution<float> mantDist(-2.0f, 2.0f);
    for (int i = 0; i < 50000; ++i) {
        const int e = expDist(rng);
        const float scale = std::ldexp(1.0f, e);
        const float dr = mantDist(rng) * scale;
        const float di = mantDist(rng) * scale;
        if (dr == 0.0f && di == 0.0f) {
            continue;
        }
        const float pR = mantDist(rng) * scale;
        const float pI = mantDist(rng) * scale;
        if (CheckCase<false>("rand", pR, pI, dr, di, 1e-5f, 1e-37f) != 0) {
            return 1;
        }
        if (CheckCase<true>("rand", pR, pI, dr, di, 1e-5f, 1e-37f) != 0) {
            return 1;
        }
    }
    return 0;
}

} // namespace

int main()
{
    if (CheckFixedCases() != 0) {
        return 1;
    }
    return CheckRandom();
}
"""


def test_ctpsv_arch22_kernel_uses_scaled_complex_divide():
    source = KERNEL_PATH.read_text(encoding="utf-8")
    assert "dr * dr + di * di" not in source
    assert source.count("CtpsvArch22ComplexDivide<TRANS == CtpsvTrans::OP_C>") == 2


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_ctpsv_arch22_complex_divide_host(optimization, tmp_path):
    compiler = shutil.which("c++")
    assert compiler is not None, "a C++17 host compiler is required"
    source = tmp_path / "ctpsv_arch22_complex_div_test.cpp"
    binary = tmp_path / "ctpsv_arch22_complex_div_test"
    source.write_text(SOURCE, encoding="utf-8")
    command = [
        compiler,
        "-std=c++17",
        optimization,
        "-fsanitize=undefined",
        "-fno-sanitize-recover=undefined",
        "-ffp-contract=off",
        "-I",
        str(ROOT / "blas/tpsv/arch22"),
        str(source),
        "-o",
        str(binary),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)

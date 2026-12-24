# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check arch22 and arch35 CtbsvComplexDiv operand prescaling on extreme finite and special values."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]

SOURCE = r"""
#define CTBSV_ARITH_ATTR inline
#define CTBSV_REF_ARITH_ATTR inline
#include "ctbsv_complex_arith.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>

namespace {

bool CloseEnoughComplex(float outR, float outI, float expR, float expI, double rtol, double atol)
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
    return err <= atol + rtol * mag;
}

int CheckFiniteCase(const char* name, float sR, float sI, float dR, float dI, bool conjDiag)
{
    float outR = 0.0f;
    float outI = 0.0f;
    if (conjDiag) {
        CtbsvComplexDivByConj(sR, sI, dR, dI, outR, outI);
    } else {
        CtbsvComplexDiv(sR, sI, dR, dI, outR, outI);
    }
    const std::complex<double> ref =
        std::complex<double>(sR, sI) / std::complex<double>(dR, conjDiag ? -static_cast<double>(dI) : dI);
    const float expR = static_cast<float>(ref.real());
    const float expI = static_cast<float>(ref.imag());
    if (!CloseEnoughComplex(outR, outI, expR, expI, 1e-5, 1e-37)) {
        std::cerr << "FAIL " << name << " conj=" << conjDiag << " got=(" << outR << "," << outI << ") expected=("
                  << expR << "," << expI << ")\n";
        return 1;
    }
    return 0;
}

int CheckSpecialCases()
{
    const float inf = std::numeric_limits<float>::infinity();
    float outR = 0.0f;
    float outI = 0.0f;
    CtbsvComplexDiv(inf, 0.0f, 1.0f, 1.0f, outR, outI);
    if (!std::isinf(outR) || outR < 0.0f || !std::isinf(outI) || outI > 0.0f) {
        std::cerr << "FAIL inf_num got=(" << outR << "," << outI << ")\n";
        return 1;
    }
    CtbsvComplexDiv(1.0f, 2.0f, inf, 1.0f, outR, outI);
    if (outR != 0.0f || outI != 0.0f) {
        std::cerr << "FAIL inf_den got=(" << outR << "," << outI << ")\n";
        return 1;
    }
    CtbsvComplexDiv(1.0f, 0.0f, 0.0f, 0.0f, outR, outI);
    if (!std::isinf(outR) || !std::isnan(outI)) {
        std::cerr << "FAIL zero_den got=(" << outR << "," << outI << ")\n";
        return 1;
    }
    return 0;
}

} // namespace

int main()
{
    const float fmax = std::numeric_limits<float>::max();
    const float dmin = std::numeric_limits<float>::denorm_min();
    struct Case {
        const char* name;
        float sR;
        float sI;
        float dR;
        float dI;
    };
    const Case cases[] = {
        {"normal", 3.5f, -2.25f, 1.5f, -4.0f},
        {"above_half_max_both", 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f},
        {"flt_max_both", fmax, fmax, fmax, fmax},
        {"unit_over_large_diag", 1.0f, 0.0f, 3.0e38f, 3.0e38f},
        {"large_rhs_over_unit", fmax, -fmax, 1.0f, 1.0f},
        {"subnormal_1e-40", 1.0e-40f, 2.0e-40f, 3.0e-40f, 4.0e-40f},
        {"denorm_min", dmin, 0.0f, dmin, dmin},
    };
    int failures = 0;
    for (const auto& c : cases) {
        failures += CheckFiniteCase(c.name, c.sR, c.sI, c.dR, c.dI, false);
        failures += CheckFiniteCase(c.name, c.sR, c.sI, c.dR, c.dI, true);
    }
    failures += CheckSpecialCases();
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("arch", ("arch22", "arch35"))
@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_ctbsv_complex_div_extreme_scaling(arch, optimization, tmp_path):
    compiler = shutil.which("c++")
    assert compiler is not None, "a C++17 host compiler is required"
    source = tmp_path / f"ctbsv_{arch}_div_test.cpp"
    binary = tmp_path / f"ctbsv_{arch}_div_test"
    source.write_text(SOURCE, encoding="utf-8")
    command = [
        compiler,
        "-std=c++17",
        optimization,
        "-fsanitize=undefined",
        "-fno-sanitize-recover=undefined",
        "-ffp-contract=off",
        "-I",
        str(ROOT / "blas/tbsv" / arch),
        str(source),
        "-o",
        str(binary),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)

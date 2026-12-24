# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check blas/common/helper/complex.h complex division scaling on extreme FP32/FP64 values."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]

SOURCE = r"""
#include "blas/common/helper/complex.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <random>

namespace {

template <typename ScalarT>
bool CloseEnoughComplex(ScalarT outR, ScalarT outI, ScalarT expR, ScalarT expI, double rtol, double atol)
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

int CheckFloatCase(const char* name, float ar, float ai, float br, float bi)
{
    const aclblasComplex a{ar, ai};
    const aclblasComplex b{br, bi};
    const aclblasComplex q = a / b;
    aclblasComplex qEq = a;
    qEq /= b;
    if ((std::isnan(q.real) != std::isnan(qEq.real)) || (!std::isnan(q.real) && q.real != qEq.real) ||
        (std::isnan(q.imag) != std::isnan(qEq.imag)) || (!std::isnan(q.imag) && q.imag != qEq.imag)) {
        std::cerr << "FAIL /= mismatch " << name << "\n";
        return 1;
    }
    const std::complex<long double> ref =
        std::complex<long double>(ar, ai) / std::complex<long double>(br, bi);
    const float expR = static_cast<float>(ref.real());
    const float expI = static_cast<float>(ref.imag());
    if (!CloseEnoughComplex<float>(q.real, q.imag, expR, expI, 1e-5, 1e-44)) {
        std::cerr << "FAIL fp32 " << name << " got=(" << q.real << "," << q.imag << ") expected=(" << expR << ","
                  << expI << ")\n";
        return 1;
    }
    return 0;
}

int CheckDoubleCase(const char* name, double ar, double ai, double br, double bi)
{
    const aclblasDoubleComplex a{ar, ai};
    const aclblasDoubleComplex b{br, bi};
    const aclblasDoubleComplex q = a / b;
    aclblasDoubleComplex qEq = a;
    qEq /= b;
    if ((std::isnan(q.real) != std::isnan(qEq.real)) || (!std::isnan(q.real) && q.real != qEq.real) ||
        (std::isnan(q.imag) != std::isnan(qEq.imag)) || (!std::isnan(q.imag) && q.imag != qEq.imag)) {
        std::cerr << "FAIL fp64 /= mismatch " << name << "\n";
        return 1;
    }
    const std::complex<long double> ref =
        std::complex<long double>(ar, ai) / std::complex<long double>(br, bi);
    const double expR = static_cast<double>(ref.real());
    const double expI = static_cast<double>(ref.imag());
    if (!CloseEnoughComplex<double>(q.real, q.imag, expR, expI, 1e-13, 1e-307)) {
        std::cerr << "FAIL fp64 " << name << " got=(" << q.real << "," << q.imag << ") expected=(" << expR << ","
                  << expI << ")\n";
        return 1;
    }
    return 0;
}

int CheckFloatCases()
{
    const float fmax = std::numeric_limits<float>::max();
    const float dmin = std::numeric_limits<float>::denorm_min();
    int failures = 0;
    failures += CheckFloatCase("normal", 3.5f, -2.25f, 1.5f, -4.0f);
    failures += CheckFloatCase("above_half_max_both", 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f);
    failures += CheckFloatCase("flt_max_both", fmax, fmax, fmax, fmax);
    failures += CheckFloatCase("unit_over_large_denom", 1.0f, 0.0f, 3.0e38f, 3.0e38f);
    failures += CheckFloatCase("large_num_over_unit", fmax, -fmax, 1.0f, 1.0f);
    failures += CheckFloatCase("large_imag_dominant", 2.0e38f, 3.0e38f, 2.5e38f, 3.0e38f);
    failures += CheckFloatCase("subnormal_1e-40", 1.0e-40f, 2.0e-40f, 3.0e-40f, 4.0e-40f);
    failures += CheckFloatCase("denorm_min", dmin, 0.0f, dmin, dmin);
    const aclblasComplex z = aclblasComplex{1.0f, 2.0f} / aclblasComplex{0.0f, 0.0f};
    if (!std::isnan(z.real) || !std::isnan(z.imag)) {
        std::cerr << "FAIL fp32 zero_denom\n";
        failures += 1;
    }
    return failures;
}

int CheckDoubleCases()
{
    const double dmax = std::numeric_limits<double>::max();
    const double dmin = std::numeric_limits<double>::denorm_min();
    int failures = 0;
    failures += CheckDoubleCase("normal", 3.5, -2.25, 1.5, -4.0);
    failures += CheckDoubleCase("above_half_max_both", 1.0e308, 1.0e308, 1.0e308, 1.0e308);
    failures += CheckDoubleCase("dbl_max_both", dmax, dmax, dmax, dmax);
    failures += CheckDoubleCase("unit_over_large_denom", 1.0, 0.0, 1.0e308, 1.0e308);
    failures += CheckDoubleCase("large_num_over_unit", dmax, -dmax, 1.0, 1.0);
    failures += CheckDoubleCase("subnormal_1e-315", 1.0e-315, 2.0e-315, 3.0e-315, 4.0e-315);
    failures += CheckDoubleCase("denorm_min", dmin, 0.0, dmin, dmin);
    const aclblasDoubleComplex z = aclblasDoubleComplex{1.0, 2.0} / aclblasDoubleComplex{0.0, 0.0};
    if (!std::isnan(z.real) || !std::isnan(z.imag)) {
        std::cerr << "FAIL fp64 zero_denom\n";
        failures += 1;
    }
    return failures;
}

} // namespace

int main()
{
    return (CheckFloatCases() == 0 && CheckDoubleCases() == 0) ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_common_complex_div_extreme_scaling(optimization, tmp_path):
    compiler = shutil.which("c++")
    assert compiler is not None, "a C++17 host compiler is required"
    source = tmp_path / "complex_div_test.cpp"
    binary = tmp_path / "complex_div_test"
    source.write_text(SOURCE, encoding="utf-8")
    command = [
        compiler,
        "-std=c++17",
        optimization,
        "-fsanitize=undefined",
        "-fno-sanitize-recover=undefined",
        "-ffp-contract=off",
        "-I",
        str(ROOT),
        "-I",
        str(ROOT / "include"),
        str(source),
        "-o",
        str(binary),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)

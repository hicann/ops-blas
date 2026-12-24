# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check arch35 CgetriBatched::ComplexDiv prescaling on extreme finite and subnormal operands."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]

SOURCE = r"""
#define CGETRI_DIV_ATTR inline
#include "blas/getri_batched/arch35/cgetri_batched_complex_div.h"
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
    if (!std::isfinite(outR) || !std::isfinite(outI)) {
        return false;
    }
    const double err = std::hypot(static_cast<double>(outR) - static_cast<double>(expR),
                                  static_cast<double>(outI) - static_cast<double>(expI));
    const double mag = std::hypot(static_cast<double>(expR), static_cast<double>(expI));
    return err <= atol + rtol * mag;
}

int CheckCase(const char* name, float ar, float ai, float br, float bi)
{
    const aclblasComplex q = CgetriBatched::ComplexDiv({ar, ai}, {br, bi});
    const std::complex<double> ref = std::complex<double>(ar, ai) / std::complex<double>(br, bi);
    const float expR = static_cast<float>(ref.real());
    const float expI = static_cast<float>(ref.imag());
    if (!CloseEnoughComplex(q.real, q.imag, expR, expI, 1e-5, 1e-37)) {
        std::cerr << "FAIL " << name << " got=(" << q.real << "," << q.imag << ") expected=(" << expR << "," << expI
                  << ")\n";
        return 1;
    }
    return 0;
}

} // namespace

int main()
{
    const float fmax = std::numeric_limits<float>::max();
    const float dmin = std::numeric_limits<float>::denorm_min();
    int failures = 0;
    failures += CheckCase("normal", 3.5f, -2.25f, 1.5f, -4.0f);
    failures += CheckCase("above_half_max_self", 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f);
    failures += CheckCase("flt_max_self", fmax, fmax, fmax, fmax);
    failures += CheckCase("reciprocal_large_diag", 1.0f, 0.0f, 3.0e38f, 3.0e38f);
    failures += CheckCase("large_num_unit_diag", fmax, -fmax, 1.0f, 1.0f);
    failures += CheckCase("subnormal_1e-40", 1.0e-40f, 2.0e-40f, 3.0e-40f, 4.0e-40f);
    failures += CheckCase("denorm_min", dmin, 0.0f, dmin, dmin);
    const aclblasComplex z = CgetriBatched::ComplexDiv({1.0f, 0.0f}, {0.0f, 0.0f});
    if (!std::isnan(z.real) || !std::isnan(z.imag)) {
        std::cerr << "FAIL zero_denom\n";
        failures += 1;
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ("-O0", "-O2"))
def test_cgetri_batched_complex_div_scaling(optimization, tmp_path):
    compiler = shutil.which("c++")
    assert compiler is not None, "a C++17 host compiler is required"
    source = tmp_path / "cgetri_div_test.cpp"
    binary = tmp_path / "cgetri_div_test"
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

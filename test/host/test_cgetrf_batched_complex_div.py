# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIV_HEADER = ROOT / "blas/getrf_batched/arch35/cgetrf_batched_complex_div.h"
KERNEL_HEADER = ROOT / "blas/getrf_batched/arch35/cgetrf_batched_kernel.h"
KERNEL_CPP = ROOT / "blas/getrf_batched/arch35/cgetrf_batched_kernel.cpp"
GOLDEN_HEADER = ROOT / "test/getrf_batched/cgetrf_batched/cgetrf_batched_golden.h"

DRIVER = r"""
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace AscendC {
enum class CMPMODE { EQ, NE, GT, GE, LT, LE };
namespace Reg {

constexpr int LANES = 64;

enum class MaskMergeMode { MERGING };

template <typename T>
struct RegTensor {
    std::array<T, LANES> v{};
};

struct MaskReg {
    std::array<bool, LANES> m{};
};

inline void Duplicate(RegTensor<float>& dst, float val)
{
    for (int i = 0; i < LANES; ++i) {
        dst.v[i] = val;
    }
}

inline void Abs(RegTensor<float>& dst, const RegTensor<float>& src, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = std::fabs(src.v[i]);
        }
    }
}

inline void Add(
    RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = a.v[i] + b.v[i];
        }
    }
}

template <typename T, MaskMergeMode Mode>
inline void Add(RegTensor<T>& dst, const RegTensor<T>& a, const RegTensor<T>& b, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = a.v[i] + b.v[i];
        }
    }
}

inline void Mul(
    RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = a.v[i] * b.v[i];
        }
    }
}

inline void Muls(RegTensor<float>& dst, const RegTensor<float>& a, float s, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = a.v[i] * s;
        }
    }
}

inline void Div(
    RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = a.v[i] / b.v[i];
        }
    }
}

inline void MulAddDst(
    RegTensor<float>& dst, const RegTensor<float>& a, const RegTensor<float>& b, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (mask.m[i]) {
            dst.v[i] = std::fma(a.v[i], b.v[i], dst.v[i]);
        }
    }
}

template <typename T, CMPMODE Mode>
inline void Compare(MaskReg& out, const RegTensor<T>& a, const RegTensor<T>& b, const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        if (!mask.m[i]) {
            out.m[i] = false;
            continue;
        }
        if constexpr (Mode == CMPMODE::EQ) {
            out.m[i] = (a.v[i] == b.v[i]);
        } else if constexpr (Mode == CMPMODE::GE) {
            out.m[i] = (a.v[i] >= b.v[i]);
        } else if constexpr (Mode == CMPMODE::GT) {
            out.m[i] = (a.v[i] > b.v[i]);
        } else if constexpr (Mode == CMPMODE::LT) {
            out.m[i] = (a.v[i] < b.v[i]);
        } else if constexpr (Mode == CMPMODE::LE) {
            out.m[i] = (a.v[i] <= b.v[i]);
        } else {
            out.m[i] = (a.v[i] != b.v[i]);
        }
    }
}

template <typename T, CMPMODE Mode>
inline void Compares(MaskReg& out, const RegTensor<T>& a, T s, const MaskReg& mask)
{
    RegTensor<T> b;
    for (int i = 0; i < LANES; ++i) {
        b.v[i] = s;
    }
    Compare<T, Mode>(out, a, b, mask);
}

inline void Select(
    RegTensor<float>& dst, const RegTensor<float>& srcTrue, const RegTensor<float>& srcFalse,
    const MaskReg& mask)
{
    for (int i = 0; i < LANES; ++i) {
        dst.v[i] = mask.m[i] ? srcTrue.v[i] : srcFalse.v[i];
    }
}

} // namespace Reg
} // namespace AscendC

#define CGETRF_ENABLE_SIMD_COMPLEX_DIV 1
#include "cgetrf_batched_complex_div.h"

struct TestCase {
    const char* name;
    float ar;
    float ai;
    float br;
    float bi;
};

static bool CloseEnough(float outR, float outI, float expR, float expI, double rtol, double atol)
{
    if (!std::isfinite(outR) || !std::isfinite(outI)) {
        return false;
    }
    const double err = std::hypot(static_cast<double>(outR) - expR, static_cast<double>(outI) - expI);
    const double mag = std::hypot(static_cast<double>(expR), static_cast<double>(expI));
    return err <= atol + rtol * mag;
}

static int CheckScalarAndSimd(const std::vector<TestCase>& cases)
{
    int failures = 0;
    for (size_t base = 0; base < cases.size(); base += AscendC::Reg::LANES) {
        AscendC::Reg::RegTensor<float> ar{}, ai{}, br{}, bi{}, lr{}, li{};
        AscendC::Reg::MaskReg full{}, active{};
        for (int lane = 0; lane < AscendC::Reg::LANES; ++lane) {
            full.m[lane] = true;
            const size_t idx = base + static_cast<size_t>(lane);
            if (idx < cases.size()) {
                ar.v[lane] = cases[idx].ar;
                ai.v[lane] = cases[idx].ai;
                br.v[lane] = cases[idx].br;
                bi.v[lane] = cases[idx].bi;
                active.m[lane] = true;
            } else {
                // Simulate inactive zero-pivot lane in PackedStep
                ar.v[lane] = 7.5f;
                ai.v[lane] = -3.25f;
                br.v[lane] = 0.0f;
                bi.v[lane] = 0.0f;
                active.m[lane] = false;
            }
        }
        CgetrfDetail::CgetrfComplexDivisor divisor;
        CgetrfDetail::PrepareComplexDivisor(divisor, br, bi, full);
        CgetrfDetail::ScaleComplexColumn(lr, li, ar, ai, divisor, active);

        for (int lane = 0; lane < AscendC::Reg::LANES; ++lane) {
            const size_t idx = base + static_cast<size_t>(lane);
            if (idx >= cases.size()) {
                if (lr.v[lane] != 7.5f || li.v[lane] != -3.25f) {
                    std::fprintf(stderr, "FAIL inactive lane %d modified\n", lane);
                    ++failures;
                }
                continue;
            }
            const auto& c = cases[idx];
            float sr = 0.0f;
            float si = 0.0f;
            CgetrfDetail::CgetrfComplexDivScalar(c.ar, c.ai, c.br, c.bi, sr, si);
            const std::complex<double> ref =
                std::complex<double>(c.ar, c.ai) / std::complex<double>(c.br, c.bi);
            const float expR = static_cast<float>(ref.real());
            const float expI = static_cast<float>(ref.imag());
            if (!CloseEnough(sr, si, expR, expI, 1e-6, 1e-44)) {
                std::fprintf(
                    stderr, "FAIL scalar %s: got=(%g,%g) exp=(%g,%g)\n", c.name, sr, si, expR, expI);
                ++failures;
            }
            if (!CloseEnough(lr.v[lane], li.v[lane], expR, expI, 1e-6, 1e-44)) {
                std::fprintf(
                    stderr, "FAIL simd %s: got=(%g,%g) exp=(%g,%g)\n", c.name, lr.v[lane], li.v[lane],
                    expR, expI);
                ++failures;
            }
        }
    }
    return failures;
}

int main()
{
    std::vector<TestCase> cases = {
        {"basic", 3.0f, -4.0f, 1.0f, 2.0f},
        {"large_pivot_1e25", 5e24f, 1e24f, 1e25f, 2e25f},
        {"large_pivot_imag_dom", 5e24f, -1e24f, 1e25f, -3e25f},
        {"huge_pivot_3e38", 1.5e38f, 1.5e38f, 3e38f, 3e38f},
        {"huge_pivot_imag", 2e38f, -1e38f, 1e38f, 3e38f},
        {"unit_over_1e25", 1.0f, 0.0f, 1e25f, 1e25f},
        {"unit_over_3e38", 1.0f, 0.0f, 3e38f, 3e38f},
        {"small_pivot_1e-25", 5e-26f, 1e-26f, 1e-25f, 2e-25f},
        {"small_pivot_1e-35", 1e-35f, -2e-35f, 2e-35f, 1e-35f},
        {"subnorm_sq_1e-20", 5e-21f, 1e-21f, 1e-20f, 2e-20f},
        {"subnormal_1e-40", 1e-40f, 2e-40f, 2e-40f, 1e-40f},
        {"subnormal_imag_dom", 3e-40f, -1e-40f, 1e-40f, -3e-40f},
        {"zero_num_large_den", 0.0f, 0.0f, 3e38f, 3e38f},
        {"zero_num_subnormal_den", 0.0f, 0.0f, 1e-40f, 2e-40f},
        {"pure_real_huge", 3e38f, 0.0f, 3e38f, 0.0f},
        {"pure_imag_huge", 0.0f, 3e38f, 0.0f, 3e38f},
        {"subnormal_over_normal", 1e-40f, 2e-40f, 2.0f, 1.0f},
        {"tiny_over_subnormal", 1e-10f, -2e-10f, 1e-40f, 2e-40f},
    };

    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> mant(-2.0f, 2.0f);
    std::uniform_int_distribution<int> expDist(-135, 126);
    for (int i = 0; i < 1024; ++i) {
        const int eb = expDist(rng);
        const int ea = std::max(-135, std::min(126, eb + (i % 7) - 3));
        const float ar = std::ldexp(mant(rng), ea);
        const float ai = std::ldexp(mant(rng), ea);
        float br = std::ldexp(mant(rng), eb);
        float bi = std::ldexp(mant(rng), eb);
        if (br == 0.0f && bi == 0.0f) {
            br = std::ldexp(1.0f, eb);
        }
        cases.push_back({"random", ar, ai, br, bi});
    }

    int failures = CheckScalarAndSimd(cases);

    // Check zero-denominator NaN semantics on scalar path
    float zr = 0.0f;
    float zi = 0.0f;
    CgetrfDetail::CgetrfComplexDivScalar(1.0f, 2.0f, 0.0f, 0.0f, zr, zi);
    if (!std::isnan(zr) || !std::isnan(zi)) {
        std::fprintf(stderr, "FAIL zero_den: got=(%g,%g)\n", zr, zi);
        ++failures;
    }

    // Check NaN propagation on both scalar and SIMD
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    CgetrfDetail::CgetrfComplexDivScalar(qnan, 1.0f, 1.0f, 2.0f, zr, zi);
    if (!std::isnan(zr) || !std::isnan(zi)) {
        std::fprintf(stderr, "FAIL nan_num scalar: got=(%g,%g)\n", zr, zi);
        ++failures;
    }
    CgetrfDetail::CgetrfComplexDivScalar(1.0f, 2.0f, qnan, 1.0f, zr, zi);
    if (!std::isnan(zr) || !std::isnan(zi)) {
        std::fprintf(stderr, "FAIL nan_den scalar: got=(%g,%g)\n", zr, zi);
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
"""


@pytest.mark.parametrize("optimization", ["-O0", "-O2"])
def test_cgetrf_batched_scaled_complex_div_host(optimization, tmp_path):
    src = tmp_path / "driver.cpp"
    exe = tmp_path / "driver"
    src.write_text(DRIVER, encoding="utf-8")
    compile_cmd = [
        "g++",
        "-std=c++17",
        optimization,
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{DIV_HEADER.parent}",
        str(src),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, comp.stdout + comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr


def test_cgetrf_batched_sources_use_scaled_complex_div():
    kernel_h = KERNEL_HEADER.read_text(encoding="utf-8")
    kernel_cpp = KERNEL_CPP.read_text(encoding="utf-8")
    golden_h = GOLDEN_HEADER.read_text(encoding="utf-8")
    assert "cgetrf_batched_complex_div.h" in kernel_h
    assert "PrepareComplexDivisor" in kernel_h
    assert "PrepareComplexDivisor" in kernel_cpp
    assert "CgetrfComplexDivScalar" in kernel_cpp
    assert "CgetrfComplexDivScalar" in golden_h
    assert "diagonalReal * diagonalReal + diagonalImag * diagonalImag" not in kernel_cpp
    assert (
        "denominator.real * denominator.real + denominator.imag * denominator.imag"
        not in golden_h
    )

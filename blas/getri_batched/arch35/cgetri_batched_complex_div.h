/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cgetri_batched_complex_div.h
 * \brief Scaled Smith complex division helper shared by CgetriBatched kernels and host tests.
 */

#pragma once

#include "cann_ops_blas_common.h"

#ifndef CGETRI_DIV_ATTR
#define CGETRI_DIV_ATTR __simt_callee__ __aicore__ inline
#endif

namespace CgetriBatched {

CGETRI_DIV_ATTR float AbsFloat(float value) { return value < 0.0f ? -value : value; }

CGETRI_DIV_ATTR float ComplexDivOperandScale(float real, float imag)
{
    constexpr float maxFinite = 3.402823466e+38f;
    constexpr float halfMax = 0x1.fffffep126f;
    constexpr float subnormalGuard = 0x1p-125f;
    const float absReal = AbsFloat(real);
    const float absImag = AbsFloat(imag);
    const float maxAbs = (absReal > absImag) ? absReal : absImag;
    if (maxAbs <= maxFinite && maxAbs > halfMax) {
        return 0.5f;
    }
    if (maxAbs > 0.0f && maxAbs < subnormalGuard) {
        return 0x1p24f;
    }
    return 1.0f;
}

// Prescaled Smith complex division: halves finite operands above FLT_MAX/2 to
// avoid two-term sum overflow and lifts subnormal operands by 2^24.
CGETRI_DIV_ATTR aclblasComplex ComplexDiv(aclblasComplex numerator, aclblasComplex denominator)
{
    if (denominator.real == 0.0f && denominator.imag == 0.0f) {
        const float nanVal = 0.0f / 0.0f;
        return {nanVal, nanVal};
    }
    const float numScale = ComplexDivOperandScale(numerator.real, numerator.imag);
    const float denScale = ComplexDivOperandScale(denominator.real, denominator.imag);
    const float ar = numerator.real * numScale;
    const float ai = numerator.imag * numScale;
    const float br = denominator.real * denScale;
    const float bi = denominator.imag * denScale;
    float outReal;
    float outImag;
    if (AbsFloat(br) >= AbsFloat(bi)) {
        const float ratio = bi / br;
        const float scale = br + bi * ratio;
        outReal = (ar + ai * ratio) / scale;
        outImag = (ai - ar * ratio) / scale;
    } else {
        const float ratio = br / bi;
        const float scale = bi + br * ratio;
        outReal = (ar * ratio + ai) / scale;
        outImag = (ai * ratio - ar) / scale;
    }
    if (numScale != denScale && numScale != 0.0f) {
        const float factor = denScale / numScale;
        outReal *= factor;
        outImag *= factor;
    }
    return {outReal, outImag};
}

} // namespace CgetriBatched

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#ifndef CGETRF_SCALAR_DIV_ATTR
#define CGETRF_SCALAR_DIV_ATTR inline
#endif

#ifndef CGETRF_SIMD_DIV_ATTR
#define CGETRF_SIMD_DIV_ATTR inline
#endif

namespace CgetrfDetail {

struct CgetrfScalePair {
    float scale;
    float invScale;
};

CGETRF_SCALAR_DIV_ATTR float CgetrfAbsFloat(float x) { return x < 0.0f ? -x : x; }

CGETRF_SCALAR_DIV_ATTR float CgetrfQuietNaN()
{
    union {
        uint32_t bits;
        float value;
    } qnan{0x7fc00000U};
    return qnan.value;
}

CGETRF_SCALAR_DIV_ATTR CgetrfScalePair CgetrfOperandScale(float re, float im)
{
    constexpr float largeGuard = 0x1p125f;
    constexpr float subnormalGuard = 0x1p-125f;
    const float absRe = CgetrfAbsFloat(re);
    const float absIm = CgetrfAbsFloat(im);
    const float maxAbs = absRe >= absIm ? absRe : absIm;
    if (maxAbs > largeGuard) {
        return {0.25f, 4.0f};
    }
    if (maxAbs > 0.0f && maxAbs < subnormalGuard) {
        return {0x1p24f, 0x1p-24f};
    }
    return {1.0f, 1.0f};
}

CGETRF_SCALAR_DIV_ATTR void CgetrfComplexDivScalar(
    float numReal, float numImag, float denReal, float denImag, float& outReal, float& outImag)
{
    if (denReal == 0.0f && denImag == 0.0f) {
        const float nanVal = CgetrfQuietNaN();
        outReal = nanVal;
        outImag = nanVal;
        return;
    }
    const CgetrfScalePair numScale = CgetrfOperandScale(numReal, numImag);
    const CgetrfScalePair denScale = CgetrfOperandScale(denReal, denImag);
    const float ar = numReal * numScale.scale;
    const float ai = numImag * numScale.scale;
    const float br = denReal * denScale.scale;
    const float bi = denImag * denScale.scale;
    float qRe;
    float qIm;
    if (CgetrfAbsFloat(br) >= CgetrfAbsFloat(bi)) {
        const float r = (br != 0.0f) ? (bi / br) : 0.0f;
        const float denom = br + bi * r;
        qRe = (denom != 0.0f) ? ((ar + ai * r) / denom) : CgetrfQuietNaN();
        qIm = (denom != 0.0f) ? ((ai - ar * r) / denom) : CgetrfQuietNaN();
    } else {
        const float r = (bi != 0.0f) ? (br / bi) : 0.0f;
        const float denom = bi + br * r;
        qRe = (denom != 0.0f) ? ((ar * r + ai) / denom) : CgetrfQuietNaN();
        qIm = (denom != 0.0f) ? ((ai * r - ar) / denom) : CgetrfQuietNaN();
    }
    if (numScale.scale != denScale.scale) {
        const float factor = denScale.scale * numScale.invScale;
        qRe *= factor;
        qIm *= factor;
    }
    outReal = qRe;
    outImag = qIm;
}

#ifdef CGETRF_ENABLE_SIMD_COMPLEX_DIV

struct CgetrfComplexDivisor {
    AscendC::Reg::RegTensor<float> ratio;
    AscendC::Reg::RegTensor<float> den;
    AscendC::Reg::RegTensor<float> scale;
    AscendC::Reg::MaskReg useReal;
};

CGETRF_SIMD_DIV_ATTR void RefinedDivide(
    AscendC::Reg::RegTensor<float>& result, AscendC::Reg::RegTensor<float>& numerator,
    AscendC::Reg::RegTensor<float>& denominator, AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> negativeDen;
    AscendC::Reg::RegTensor<float> residual;
    AscendC::Reg::RegTensor<float> correction;
    AscendC::Reg::MaskReg usable;
    residual = numerator;
    AscendC::Reg::Div(result, numerator, denominator, mask);
    AscendC::Reg::Muls(negativeDen, denominator, -1.0f, mask);
    AscendC::Reg::MulAddDst(residual, result, negativeDen, mask);
    AscendC::Reg::Div(correction, residual, denominator, mask);
    // An undefined residual (for example Inf-Inf) must not destroy the
    // original quotient. Finite inputs keep the same refinement arithmetic.
    AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(usable, correction, correction, mask);
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(result, result, correction, usable);
}

CGETRF_SIMD_DIV_ATTR void ComputeOperandScaleSimd(
    AscendC::Reg::RegTensor<float>& scale, AscendC::Reg::RegTensor<float>& invScale, AscendC::Reg::RegTensor<float>& re,
    AscendC::Reg::RegTensor<float>& im, AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> absRe;
    AscendC::Reg::RegTensor<float> absIm;
    AscendC::Reg::RegTensor<float> maxAbs;
    AscendC::Reg::RegTensor<float> factor;
    AscendC::Reg::MaskReg useRe;
    AscendC::Reg::MaskReg large;
    AscendC::Reg::MaskReg tiny;
    AscendC::Reg::Abs(absRe, re, mask);
    AscendC::Reg::Abs(absIm, im, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::GE>(useRe, absRe, absIm, mask);
    AscendC::Reg::Select(maxAbs, absRe, absIm, useRe);
    AscendC::Reg::Duplicate(scale, 1.0f);
    AscendC::Reg::Duplicate(invScale, 1.0f);
    AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(large, maxAbs, 0x1p125f, mask);
    AscendC::Reg::Duplicate(factor, 0.25f);
    AscendC::Reg::Select(scale, factor, scale, large);
    AscendC::Reg::Duplicate(factor, 4.0f);
    AscendC::Reg::Select(invScale, factor, invScale, large);
    AscendC::Reg::Compares<float, AscendC::CMPMODE::LT>(tiny, maxAbs, 0x1p-125f, mask);
    AscendC::Reg::Duplicate(factor, 0x1p24f);
    AscendC::Reg::Select(scale, factor, scale, tiny);
    AscendC::Reg::Duplicate(factor, 0x1p-24f);
    AscendC::Reg::Select(invScale, factor, invScale, tiny);
}

CGETRF_SIMD_DIV_ATTR void PrepareComplexDivisor(
    CgetrfComplexDivisor& divisor, AscendC::Reg::RegTensor<float>& dr, AscendC::Reg::RegTensor<float>& di,
    AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> invScale;
    AscendC::Reg::RegTensor<float> sdr;
    AscendC::Reg::RegTensor<float> sdi;
    AscendC::Reg::RegTensor<float> absR;
    AscendC::Reg::RegTensor<float> absI;
    AscendC::Reg::RegTensor<float> major;
    AscendC::Reg::RegTensor<float> minor;
    ComputeOperandScaleSimd(divisor.scale, invScale, dr, di, mask);
    AscendC::Reg::Mul(sdr, dr, divisor.scale, mask);
    AscendC::Reg::Mul(sdi, di, divisor.scale, mask);
    AscendC::Reg::Abs(absR, sdr, mask);
    AscendC::Reg::Abs(absI, sdi, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::GE>(divisor.useReal, absR, absI, mask);
    AscendC::Reg::Select(major, sdr, sdi, divisor.useReal);
    AscendC::Reg::Select(minor, sdi, sdr, divisor.useReal);
    AscendC::Reg::Div(divisor.ratio, minor, major, mask);
    divisor.den = major;
    AscendC::Reg::MulAddDst(divisor.den, minor, divisor.ratio, mask);
}

CGETRF_SIMD_DIV_ATTR void ScaleComplexColumn(
    AscendC::Reg::RegTensor<float>& lr, AscendC::Reg::RegTensor<float>& li, AscendC::Reg::RegTensor<float>& ar,
    AscendC::Reg::RegTensor<float>& ai, CgetrfComplexDivisor& divisor, AscendC::Reg::MaskReg& active)
{
    AscendC::Reg::RegTensor<float> aScale;
    AscendC::Reg::RegTensor<float> aInvScale;
    AscendC::Reg::RegTensor<float> sar;
    AscendC::Reg::RegTensor<float> sai;
    AscendC::Reg::RegTensor<float> negSar;
    AscendC::Reg::RegTensor<float> term;
    AscendC::Reg::RegTensor<float> rescale;
    ComputeOperandScaleSimd(aScale, aInvScale, ar, ai, active);
    AscendC::Reg::Mul(sar, ar, aScale, active);
    AscendC::Reg::Mul(sai, ai, aScale, active);
    AscendC::Reg::Select(lr, sar, sai, divisor.useReal);
    AscendC::Reg::Select(term, sai, sar, divisor.useReal);
    AscendC::Reg::MulAddDst(lr, term, divisor.ratio, active);
    RefinedDivide(lr, lr, divisor.den, active);
    AscendC::Reg::Muls(negSar, sar, -1.0f, active);
    AscendC::Reg::Select(li, sai, negSar, divisor.useReal);
    AscendC::Reg::Select(term, negSar, sai, divisor.useReal);
    AscendC::Reg::MulAddDst(li, term, divisor.ratio, active);
    RefinedDivide(li, li, divisor.den, active);
    AscendC::Reg::Mul(rescale, divisor.scale, aInvScale, active);
    AscendC::Reg::Mul(lr, lr, rescale, active);
    AscendC::Reg::Mul(li, li, rescale, active);
    AscendC::Reg::Select(lr, lr, ar, active);
    AscendC::Reg::Select(li, li, ai, active);
}

#endif // CGETRF_ENABLE_SIMD_COMPLEX_DIV

} // namespace CgetrfDetail

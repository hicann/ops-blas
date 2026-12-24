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

#ifndef CTBSV_ARITH_ATTR
#define CTBSV_ARITH_ATTR __aicore__ inline
#endif

constexpr float CTBSV_MAX_FINITE_F32 = 3.402823466e+38f;
constexpr float CTBSV_OVERFLOW_RECOVERY_SCALE_F32 = 5.421010862427522e-20f; // 2^-64

CTBSV_ARITH_ATTR float CtbsvAbsf(float x) { return (x >= 0.0f) ? x : -x; }

CTBSV_ARITH_ATTR bool CtbsvIsNan(float x) { return x != x; }

CTBSV_ARITH_ATTR bool CtbsvIsInf(float x) { return CtbsvAbsf(x) > CTBSV_MAX_FINITE_F32; }

CTBSV_ARITH_ATTR bool CtbsvIsFinite(float x) { return (!CtbsvIsNan(x)) && (!CtbsvIsInf(x)); }

CTBSV_ARITH_ATTR float CtbsvCopysign(float mag, float signSrc)
{
    float absMag = CtbsvAbsf(mag);
    return (signSrc < 0.0f) ? -absMag : absMag;
}

CTBSV_ARITH_ATTR float CtbsvInf() { return CTBSV_MAX_FINITE_F32 * CTBSV_MAX_FINITE_F32; }

CTBSV_ARITH_ATTR bool CtbsvIsCzero(float re, float im) { return (re == 0.0f) && (im == 0.0f); }

CTBSV_ARITH_ATTR void CtbsvRecenterInfOperand(float& xRe, float& xIm, float& yRe, float& yIm, bool& recalc)
{
    if (!(CtbsvIsInf(xRe) || CtbsvIsInf(xIm))) {
        return;
    }
    xRe = CtbsvCopysign(CtbsvIsInf(xRe) ? 1.0f : 0.0f, xRe);
    xIm = CtbsvCopysign(CtbsvIsInf(xIm) ? 1.0f : 0.0f, xIm);
    if (CtbsvIsNan(yRe)) {
        yRe = CtbsvCopysign(0.0f, yRe);
    }
    if (CtbsvIsNan(yIm)) {
        yIm = CtbsvCopysign(0.0f, yIm);
    }
    recalc = true;
}

CTBSV_ARITH_ATTR void CtbsvCmulRecover(
    float aRe, float aIm, float bRe, float bIm, float ac, float bd, float ad, float bc, float& pRe, float& pIm)
{
    bool recalc = false;
    CtbsvRecenterInfOperand(aRe, aIm, bRe, bIm, recalc);
    CtbsvRecenterInfOperand(bRe, bIm, aRe, aIm, recalc);
    if (!recalc && (CtbsvIsInf(ac) || CtbsvIsInf(bd) || CtbsvIsInf(ad) || CtbsvIsInf(bc))) {
        const float tiny = CTBSV_OVERFLOW_RECOVERY_SCALE_F32;
        aRe *= tiny;
        aIm *= tiny;
        bRe *= tiny;
        bIm *= tiny;
        recalc = true;
    }
    if (recalc) {
        const float inf = CtbsvInf();
        pRe = inf * (aRe * bRe - aIm * bIm);
        pIm = inf * (aRe * bIm + aIm * bRe);
    }
}

// libgcc __mulsc3: recover Inf-Inf NaN so overflow matches OpenBLAS/compiler complex mul.
CTBSV_ARITH_ATTR void CtbsvCmul(float aRe, float aIm, float bRe, float bIm, float& pRe, float& pIm)
{
    float ac = aRe * bRe;
    float bd = aIm * bIm;
    float ad = aRe * bIm;
    float bc = aIm * bRe;
    pRe = ac - bd;
    pIm = ad + bc;
    if (CtbsvIsNan(pRe) && CtbsvIsNan(pIm)) {
        CtbsvCmulRecover(aRe, aIm, bRe, bIm, ac, bd, ad, bc, pRe, pIm);
    }
}

CTBSV_ARITH_ATTR void CtbsvDivZeroDiag(float sumRe, float sumIm, float diagRe, float& outRe, float& outIm)
{
    float signedInf = CtbsvCopysign(CtbsvInf(), diagRe);
    outRe = signedInf * sumRe;
    outIm = signedInf * sumIm;
}

// Exact power-of-two prescaling for Smith complex division: halves finite
// operands above FLT_MAX/2 so two-term sums cannot overflow to Inf/NaN, and
// lifts subnormal operands by 2^24 to preserve full binary32 mantissa width.
CTBSV_ARITH_ATTR float CtbsvDivOperandScale(float re, float im)
{
    constexpr float halfMax = 0x1.fffffep126f;
    constexpr float subnormalGuard = 0x1p-125f;
    const float absRe = CtbsvAbsf(re);
    const float absIm = CtbsvAbsf(im);
    const float maxAbs = (absRe > absIm) ? absRe : absIm;
    if (maxAbs <= CTBSV_MAX_FINITE_F32 && maxAbs > halfMax) {
        return 0.5f;
    }
    if (maxAbs > 0.0f && maxAbs < subnormalGuard) {
        return 0x1p24f;
    }
    return 1.0f;
}

CTBSV_ARITH_ATTR bool CtbsvScaledSmithDivCore(
    float sumRe, float sumIm, float diagRe, float diagIm, float& outRe, float& outIm, float& denom)
{
    denom = 0.0f;
    const float rhsScale = CtbsvDivOperandScale(sumRe, sumIm);
    const float diagScale = CtbsvDivOperandScale(diagRe, diagIm);
    const float sRe = sumRe * rhsScale;
    const float sIm = sumIm * rhsScale;
    const float dRe = diagRe * diagScale;
    const float dIm = diagIm * diagScale;
    if (CtbsvAbsf(dRe) < CtbsvAbsf(dIm)) {
        if (dIm == 0.0f) {
            return false;
        }
        const float ratio = dRe / dIm;
        denom = (dRe * ratio) + dIm;
        if (denom == 0.0f) {
            return false;
        }
        outRe = (sRe * ratio + sIm) / denom;
        outIm = (sIm * ratio - sRe) / denom;
    } else {
        if (dRe == 0.0f) {
            return false;
        }
        const float ratio = dIm / dRe;
        denom = (dIm * ratio) + dRe;
        if (denom == 0.0f) {
            return false;
        }
        outRe = (sRe + sIm * ratio) / denom;
        outIm = (sIm - sRe * ratio) / denom;
    }
    if (rhsScale != diagScale && rhsScale != 0.0f) {
        const float factor = diagScale / rhsScale;
        outRe *= factor;
        outIm *= factor;
    }
    return true;
}

CTBSV_ARITH_ATTR bool CtbsvSmithDiv(
    float sumRe, float sumIm, float diagRe, float diagIm, float& outRe, float& outIm, float& denom)
{
    if (!CtbsvScaledSmithDivCore(sumRe, sumIm, diagRe, diagIm, outRe, outIm, denom)) {
        CtbsvDivZeroDiag(sumRe, sumIm, diagRe, outRe, outIm);
        return false;
    }
    return true;
}

CTBSV_ARITH_ATTR void CtbsvComplexDivRecover(
    float sumRe, float sumIm, float diagRe, float diagIm, float denom, float& outRe, float& outIm)
{
    if (denom == 0.0f && (!CtbsvIsNan(sumRe) || !CtbsvIsNan(sumIm))) {
        CtbsvDivZeroDiag(sumRe, sumIm, diagRe, outRe, outIm);
        return;
    }
    if ((CtbsvIsInf(sumRe) || CtbsvIsInf(sumIm)) && CtbsvIsFinite(diagRe) && CtbsvIsFinite(diagIm)) {
        float a = CtbsvCopysign(CtbsvIsInf(sumRe) ? 1.0f : 0.0f, sumRe);
        float b = CtbsvCopysign(CtbsvIsInf(sumIm) ? 1.0f : 0.0f, sumIm);
        const float inf = CtbsvInf();
        outRe = inf * (a * diagRe + b * diagIm);
        outIm = inf * (b * diagRe - a * diagIm);
        return;
    }
    if ((CtbsvIsInf(diagRe) || CtbsvIsInf(diagIm)) && CtbsvIsFinite(sumRe) && CtbsvIsFinite(sumIm)) {
        float c = CtbsvCopysign(CtbsvIsInf(diagRe) ? 1.0f : 0.0f, diagRe);
        float d = CtbsvCopysign(CtbsvIsInf(diagIm) ? 1.0f : 0.0f, diagIm);
        outRe = 0.0f * (sumRe * c + sumIm * d);
        outIm = 0.0f * (sumIm * c - sumRe * d);
    }
}

// libgcc __divsc3 / Smith cdiv, then recover 0-diag and overflow.
CTBSV_ARITH_ATTR void CtbsvComplexDiv(float sumRe, float sumIm, float diagRe, float diagIm, float& outRe, float& outIm)
{
    float denom = 0.0f;
    if (!CtbsvSmithDiv(sumRe, sumIm, diagRe, diagIm, outRe, outIm, denom)) {
        return;
    }
    if (CtbsvIsNan(outRe) && CtbsvIsNan(outIm)) {
        CtbsvComplexDivRecover(sumRe, sumIm, diagRe, diagIm, denom, outRe, outIm);
    }
}

CTBSV_ARITH_ATTR void CtbsvComplexDivByConj(
    float sumRe, float sumIm, float diagRe, float diagIm, float& outRe, float& outIm)
{
    CtbsvComplexDiv(sumRe, sumIm, diagRe, -diagIm, outRe, outIm);
}

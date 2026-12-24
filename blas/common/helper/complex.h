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

#include <cmath>
#include <math.h>
#include "cann_ops_blas_common.h"

#ifdef __cplusplus

namespace blas_complex_detail {

template <typename ScalarT>
struct ScalePair {
    ScalarT scale;
    ScalarT invScale;
};

inline ScalePair<float> OperandScale(float re, float im)
{
    constexpr float halfMax = 0x1.fffffep126f;
    constexpr float subnormalGuard = 0x1p-125f;
    const float absRe = std::fabs(re);
    const float absIm = std::fabs(im);
    const float maxAbs = (absRe > absIm) ? absRe : absIm;
    if (maxAbs > halfMax) {
        return {0.5f, 2.0f};
    }
    if (maxAbs > 0.0f && maxAbs < subnormalGuard) {
        return {0x1p24f, 0x1p-24f};
    }
    return {1.0f, 1.0f};
}

inline ScalePair<double> OperandScale(double re, double im)
{
    constexpr double halfMax = 0x1.fffffffffffffp1022;
    constexpr double subnormalGuard = 0x1p-1021;
    const double absRe = std::fabs(re);
    const double absIm = std::fabs(im);
    const double maxAbs = (absRe > absIm) ? absRe : absIm;
    if (maxAbs > halfMax) {
        return {0.5, 2.0};
    }
    if (maxAbs > 0.0 && maxAbs < subnormalGuard) {
        return {0x1p53, 0x1p-53};
    }
    return {1.0, 1.0};
}

template <typename ComplexT, typename ScalarT>
inline ComplexT ScaledSmithDiv(ComplexT a, ComplexT b)
{
    if (b.real == ScalarT(0) && b.imag == ScalarT(0)) {
        const ScalarT nanVal = ScalarT(0) / ScalarT(0);
        return {nanVal, nanVal};
    }
    const ScalePair<ScalarT> numScale = OperandScale(a.real, a.imag);
    const ScalePair<ScalarT> denScale = OperandScale(b.real, b.imag);
    const ScalarT ar = a.real * numScale.scale;
    const ScalarT ai = a.imag * numScale.scale;
    const ScalarT br = b.real * denScale.scale;
    const ScalarT bi = b.imag * denScale.scale;
    ScalarT qRe;
    ScalarT qIm;
    if (std::fabs(br) >= std::fabs(bi)) {
        const ScalarT r = bi / br;
        const ScalarT denom = br + bi * r;
        qRe = (ar + ai * r) / denom;
        qIm = (ai - ar * r) / denom;
    } else {
        const ScalarT r = br / bi;
        const ScalarT denom = bi + br * r;
        qRe = (ar * r + ai) / denom;
        qIm = (ai * r - ar) / denom;
    }
    if (numScale.scale != denScale.scale) {
        const ScalarT factor = denScale.scale * numScale.invScale;
        qRe *= factor;
        qIm *= factor;
    }
    return {qRe, qIm};
}

} // namespace blas_complex_detail

/* ── aclblasComplex ── */

inline aclblasComplex operator+(aclblasComplex a, aclblasComplex b) { return {a.real + b.real, a.imag + b.imag}; }
inline aclblasComplex operator-(aclblasComplex a, aclblasComplex b) { return {a.real - b.real, a.imag - b.imag}; }
inline aclblasComplex operator*(aclblasComplex a, aclblasComplex b)
{
    return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}
inline aclblasComplex operator/(aclblasComplex a, aclblasComplex b)
{
    return blas_complex_detail::ScaledSmithDiv<aclblasComplex, float>(a, b);
}
inline bool operator==(aclblasComplex a, aclblasComplex b) { return a.real == b.real && a.imag == b.imag; }
inline bool operator!=(aclblasComplex a, aclblasComplex b) { return !(a == b); }

inline aclblasComplex& operator+=(aclblasComplex& a, aclblasComplex b)
{
    a.real += b.real;
    a.imag += b.imag;
    return a;
}
inline aclblasComplex& operator-=(aclblasComplex& a, aclblasComplex b)
{
    a.real -= b.real;
    a.imag -= b.imag;
    return a;
}
inline aclblasComplex& operator*=(aclblasComplex& a, aclblasComplex b)
{
    a = a * b;
    return a;
}
inline aclblasComplex& operator/=(aclblasComplex& a, aclblasComplex b)
{
    // issue #828: 复用 Smith 缩放版 operator/，与单目除法保持同一实现
    a = a / b;
    return a;
}

inline aclblasComplex operator*(aclblasComplex a, float s) { return {a.real * s, a.imag * s}; }
inline aclblasComplex operator*(float s, aclblasComplex a) { return {s * a.real, s * a.imag}; }

inline float blasComplexAbs(aclblasComplex z) { return hypotf(z.real, z.imag); }

/* ── aclblasDoubleComplex ── */

inline aclblasDoubleComplex operator+(aclblasDoubleComplex a, aclblasDoubleComplex b)
{
    return {a.real + b.real, a.imag + b.imag};
}
inline aclblasDoubleComplex operator-(aclblasDoubleComplex a, aclblasDoubleComplex b)
{
    return {a.real - b.real, a.imag - b.imag};
}
inline aclblasDoubleComplex operator*(aclblasDoubleComplex a, aclblasDoubleComplex b)
{
    return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}
inline aclblasDoubleComplex operator/(aclblasDoubleComplex a, aclblasDoubleComplex b)
{
    return blas_complex_detail::ScaledSmithDiv<aclblasDoubleComplex, double>(a, b);
}
inline bool operator==(aclblasDoubleComplex a, aclblasDoubleComplex b) { return a.real == b.real && a.imag == b.imag; }
inline bool operator!=(aclblasDoubleComplex a, aclblasDoubleComplex b) { return !(a == b); }

inline aclblasDoubleComplex& operator+=(aclblasDoubleComplex& a, aclblasDoubleComplex b)
{
    a.real += b.real;
    a.imag += b.imag;
    return a;
}
inline aclblasDoubleComplex& operator-=(aclblasDoubleComplex& a, aclblasDoubleComplex b)
{
    a.real -= b.real;
    a.imag -= b.imag;
    return a;
}
inline aclblasDoubleComplex& operator*=(aclblasDoubleComplex& a, aclblasDoubleComplex b)
{
    a = a * b;
    return a;
}
inline aclblasDoubleComplex& operator/=(aclblasDoubleComplex& a, aclblasDoubleComplex b)
{
    // issue #828: 复用 Smith 缩放版 operator/，与单目除法保持同一实现
    a = a / b;
    return a;
}

inline aclblasDoubleComplex operator*(aclblasDoubleComplex a, double s) { return {a.real * s, a.imag * s}; }
inline aclblasDoubleComplex operator*(double s, aclblasDoubleComplex a) { return {s * a.real, s * a.imag}; }

inline double blasComplexAbs(aclblasDoubleComplex z) { return hypot(z.real, z.imag); }

#endif

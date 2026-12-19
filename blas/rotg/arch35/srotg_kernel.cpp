/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cmath>
#include "acl/acl.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "common/helper/kernel_constant.h"
#include "srotg_kernel.h"

using namespace AscendC;

constexpr uint32_t SROTG_SIMT_THREAD_NUM = SIMT_MIN_THREAD_NUM;

// Keep both operands of SIMT division normal even when one component is subnormal.
__simt_callee__ inline float SrotgRatio(float x, float y, int normExponent = 0)
{
    int ex = 0;
    int ey = 0;
    float mx = frexpf(x, &ex);
    float my = frexpf(y, &ey);
    // A zero denominator is outside the finite rotation path. Preserve IEEE results defensively.
    if (my == 0.0f) {
        if (mx == 0.0f) {
            return NAN;
        }
        return copysignf(INFINITY, mx) * copysignf(1.0f, my);
    }
    return scalbnf(mx / my, ex - ey - normExponent);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(SROTG_SIMT_THREAD_NUM) inline void srotg_simt_compute(
    __gm__ float* aGm, __gm__ float* bGm, __gm__ float* cGm, __gm__ float* sGm)
{
    if (threadIdx.x != 0) {
        return;
    }

    float a = *aGm;
    float b = *bGm;

    float absA = a >= 0.0f ? a : -a;
    float absB = b >= 0.0f ? b : -b;

    if (absA == 0.0f && absB == 0.0f) {
        *aGm = 0.0f;
        *bGm = 0.0f;
        *cGm = 1.0f;
        *sGm = 0.0f;
        return;
    }

    const float roe = (absA > absB) ? a : b;
    float r = 0.0f;
    float c = 0.0f;
    float s = 0.0f;
    if (isfinite(a) && isfinite(b)) {
        // r itself can overflow or round to a subnormal. Compute the rotation
        // from a power-of-two scaled pair before restoring the norm's exponent.
        int exponent = 0;
        (void)frexpf(fmaxf(absA, absB), &exponent);
        float x = scalbnf(a, -exponent);
        float y = scalbnf(b, -exponent);
        float norm = copysignf(hypotf(x, y), roe);
        r = scalbnf(norm, exponent);
        // Use the original components: scaling the smaller one may have rounded it to zero.
        c = SrotgRatio(a, norm, exponent);
        s = SrotgRatio(b, norm, exponent);
    } else {
        r = (roe >= 0.0f ? 1.0f : -1.0f) * hypotf(a, b);
        c = a / r;
        s = b / r;
    }
    float z = 1.0f;
    if (absA > absB) {
        z = s;
    } else if (c != 0.0f) {
        z = isfinite(c) ? SrotgRatio(1.0f, c) : 1.0f / c;
    }

    *aGm = r;
    *bGm = z;
    *cGm = c;
    *sGm = s;
}

extern "C" __global__ __aicore__ void srotg_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR s)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    asc_vf_call<srotg_simt_compute>(
        dim3{SROTG_SIMT_THREAD_NUM, 1, 1}, reinterpret_cast<__gm__ float*>(a), reinterpret_cast<__gm__ float*>(b),
        reinterpret_cast<__gm__ float*>(c), reinterpret_cast<__gm__ float*>(s));
}

void srotg_kernel_do(uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* s, void* stream)
{
    auto aclStream = static_cast<aclrtStream>(stream);
    srotg_kernel<<<1, nullptr, aclStream>>>(a, b, c, s);
}

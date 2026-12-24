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

#include "../ctbsv_div_scale.h"

// Finite hot path: 4 muls, no NaN recover. Perf cases stay in range; overflow EX still
// has special-value align + residual fallback.
CTBSV_ARITH_ATTR void CtbsvCmulFast(float aRe, float aIm, float bRe, float bIm, float& pRe, float& pIm)
{
    pRe = aRe * bRe - aIm * bIm;
    pIm = aRe * bIm + aIm * bRe;
}

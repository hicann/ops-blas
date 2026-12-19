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

struct Csyrk3mExDirectTilingData {
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldc;
    uint32_t transposed;
    uint32_t upper;
    uint32_t isInt8;
    uint32_t skipProduct;
    uint32_t zeroBeta;
    float alphaReal;
    float alphaImag;
    float betaReal;
    float betaImag;
};

struct Csyrk3mExPrepareTilingData {
    uint32_t rows;
    uint32_t cols;
    uint32_t lda;
    uint32_t outLdc;
    uint32_t itemsPerCore;
};

struct Csyrk3mExCombineTilingData {
    uint32_t n;
    uint32_t ldc;
    uint32_t upper;
    uint32_t skipProduct;
    uint32_t zeroBeta;
    float betaReal;
    float betaImag;
};

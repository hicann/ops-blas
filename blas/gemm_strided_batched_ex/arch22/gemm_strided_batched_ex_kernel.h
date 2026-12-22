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
 * \file gemm_strided_batched_ex_kernel.h
 * \brief Host-declared entry point for the arch22 aclbasGemmStridedBatchedEx kernel.
 *
 * The tiling record and the kernel entry declaration live in
 * gemm_strided_batched_ex_tiling_data.h so that the host translation unit and the
 * device kernel share one contract.
 */

#pragma once

#include <cstdint>

#include "gemm_strided_batched_ex_tiling_data.h"

// Launches the arch22 kernel on `numBlocks` (AIV) cores on `stream`.
// Batch bases are derived inside the device kernel from base + i*stride (elements).
void gemm_strided_batched_ex_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);

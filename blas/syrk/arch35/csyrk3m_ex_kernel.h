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
#include "acl/acl.h"
#include "csyrk3m_ex_tiling_data.h"

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

// issue #1906: launchers return the launch status (the stale thread error is pre-cleared
// before the launch); host callers report ACLBLAS_STATUS_EXECUTION_FAILED when it is not ACL_SUCCESS.
aclError csyrk3m_ex_prepare_kernel_do(
    GM_ADDR packedA, GM_ADDR complexA, const Csyrk3mExPrepareTilingData& tiling, uint32_t numBlocks, void* stream);

aclError csyrk3m_ex_direct_kernel_do(
    GM_ADDR a, GM_ADDR c, const Csyrk3mExDirectTilingData& tiling, uint32_t numBlocks, void* stream);

aclError csyrk3m_ex_fast_direct_kernel_do(
    GM_ADDR a, GM_ADDR c, const Csyrk3mExDirectTilingData& tiling, uint32_t numBlocks, void* stream);

aclError csyrk3m_ex_combine_kernel_do(
    GM_ADDR product, GM_ADDR c, const Csyrk3mExCombineTilingData& tiling, uint32_t numBlocks, void* stream);

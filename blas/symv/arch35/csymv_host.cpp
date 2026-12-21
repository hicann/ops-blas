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
 * \file csymv_host.cpp
 * \brief CSYMV Host implementation for ascend950 (DAV_3510)
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/complex_scalar_source.h"
#include "common/helper/host_utils.h"
#include "common/helper/kernel_constant.h"
#include "csymv_tiling_data.h"

// Returns the launch-stage status of this invocation (parameter validation and
// task submission errors only; kernel execution errors are asynchronous and
// surface at stream synchronization). Stale thread-local runtime errors are
// pre-cleared before the launch so the return value reflects only this launch;
// see csymv_kernel.cpp.
aclError csymv_kernel_do(
    uint8_t* alpha, uint8_t* a, uint8_t* x, uint8_t* beta, uint8_t* y, uint8_t* workSpace, uint32_t numBlocks,
    const CsymvTilingData& tiling, void* stream);

namespace {

struct CsymvLaunchPlan {
    CsymvTilingData tiling{};
    aclrtStream stream = nullptr;
    uint8_t* workspace = nullptr;
    uint32_t numBlocks = 0U;
};

inline bool IsZero(const aclblasComplex& value) { return value.real == 0.0f && value.imag == 0.0f; }

inline bool IsOne(const aclblasComplex& value) { return value.real == 1.0f && value.imag == 0.0f; }

CsymvTilingData MakeTilingData(
    uint32_t numBlocks, int n, int lda, aclblasFillMode_t uplo, const ComplexScalarSource& alpha,
    const ComplexScalarSource& beta, int incx, int incy)
{
    CsymvTilingData tiling{};
    tiling.nthreads = std::min(
        CeilAlign<uint32_t>(CeilDiv<uint32_t>(static_cast<uint32_t>(n), numBlocks), SIMT_MIN_THREAD_NUM),
        SIMT_MAX_THREAD_NUM);
    tiling.n = static_cast<uint32_t>(n);
    tiling.lda = static_cast<uint32_t>(lda);
    tiling.uplo = static_cast<uint32_t>(uplo);
    tiling.alphaReal = alpha.value.real;
    tiling.alphaImag = alpha.value.imag;
    tiling.betaReal = beta.value.real;
    tiling.betaImag = beta.value.imag;
    tiling.incx = static_cast<int64_t>(incx);
    tiling.incy = static_cast<int64_t>(incy);
    tiling.alphaIsDevice = alpha.isDevice ? 1U : 0U;
    tiling.betaIsDevice = beta.isDevice ? 1U : 0U;
    tiling.useCoreNum = numBlocks;
    tiling.fastPath = 0U;
    return tiling;
}


aclblasStatus_t BuildLaunchPlan(
    const CsymvArguments& args, const ComplexScalarSource& alphaSource, const ComplexScalarSource& betaSource,
    CsymvLaunchPlan& plan)
{
    const uint32_t aivCoreNum = GetAivCoreCount();
    if (aivCoreNum == 0U) {
        OP_LOGE("aclblasCsymv", "GetAivCoreCount failed");
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    const bool fastPathCandidate = !alphaSource.isDevice && !betaSource.isDevice && args.incx == 1 && args.incy == 1 &&
                                   IsZero(betaSource.value) && !IsZero(alphaSource.value) && aivCoreNum >= 40U;
    constexpr size_t regTileSize = 64U;
    const size_t tileCount = CeilDiv<size_t>(static_cast<size_t>(args.n), regTileSize);
    const size_t regWorkspaceBytes = tileCount * tileCount * regTileSize * sizeof(aclblasComplex);
    const bool hasRegWorkspace = regWorkspaceBytes <= GetEffectiveWorkspaceSize(args.handle);
    // The reduce kernel holds one partial vector per tile and one output vector in UB.
    constexpr size_t regReduceOutputBytes = regTileSize * 2U * sizeof(float);
    static_assert(UB_SIZE > regReduceOutputBytes);
    const bool hasRegReduceUb = tileCount <= (UB_SIZE - regReduceOutputBytes) / regReduceOutputBytes;
    constexpr uint32_t regPathMinN = 384U;
    const bool useRegPath =
        fastPathCandidate && static_cast<uint32_t>(args.n) >= regPathMinN && hasRegWorkspace && hasRegReduceUb;
    if (useRegPath) {
        constexpr uint32_t rowTilesPerTask = 4U;
        const uint32_t tileCount32 = static_cast<uint32_t>(tileCount);
        const uint32_t rowBlockCount = CeilDiv<uint32_t>(tileCount32, rowTilesPerTask);
        uint32_t taskCount = 0U;
        for (uint32_t colTile = 0U; colTile < tileCount32; ++colTile) {
            const uint32_t diagonalBlock = colTile / rowTilesPerTask;
            taskCount += args.uplo == ACLBLAS_UPPER ? diagonalBlock + 1U : rowBlockCount - diagonalBlock;
        }
        plan.numBlocks = std::min(taskCount, aivCoreNum);
    } else if (fastPathCandidate) {
        constexpr uint32_t cooperativeWarpsPerBlock = SIMT_MIN_THREAD_NUM / 32U;
        plan.numBlocks =
            std::min(CeilDiv<uint32_t>(static_cast<uint32_t>(args.n), cooperativeWarpsPerBlock), aivCoreNum);
    } else {
        plan.numBlocks = std::min(CeilDiv<uint32_t>(static_cast<uint32_t>(args.n), SIMT_MIN_THREAD_NUM), aivCoreNum);
    }
    plan.tiling =
        MakeTilingData(plan.numBlocks, args.n, args.lda, args.uplo, alphaSource, betaSource, args.incx, args.incy);
    plan.tiling.fastPath = useRegPath ? 1U : (fastPathCandidate ? 2U : 0U);
    plan.stream = args.handle->stream;
    plan.workspace =
        plan.tiling.fastPath == 1U ? reinterpret_cast<uint8_t*>(GetEffectiveWorkspace(args.handle)) : nullptr;
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchCsymv(
    const CsymvArguments& args, const ComplexScalarSource& alphaSource, const ComplexScalarSource& betaSource,
    const CsymvLaunchPlan& plan)
{
    OP_LOGD(
        "aclblasCsymv", "tiling: n=%u lda=%u uplo=%u nthreads=%u numBlocks=%u fastPath=%u", plan.tiling.n,
        plan.tiling.lda, plan.tiling.uplo, plan.tiling.nthreads, plan.numBlocks, plan.tiling.fastPath);
    const aclError launchErr = csymv_kernel_do(
        alphaSource.isDevice ? reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(args.alpha)) : nullptr,
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(args.a)),
        reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(args.x)),
        betaSource.isDevice ? reinterpret_cast<uint8_t*>(const_cast<aclblasComplex*>(args.beta)) : nullptr,
        reinterpret_cast<uint8_t*>(args.y), plan.workspace, plan.numBlocks, plan.tiling, plan.stream);
    if (launchErr != ACL_SUCCESS) {
        OP_LOGE("aclblasCsymv", "csymv_kernel_do launch failed: %d", static_cast<int>(launchErr));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ExecuteCsymv(const CsymvArguments& args)
{
    return ExecuteCsymvFlow<CsymvLaunchPlan>(args, true, BuildLaunchPlan, LaunchCsymv);
}

} // namespace

aclblasStatus_t aclblasCsymv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
{
    const CsymvArguments args{handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy};
    return ExecuteCsymv(args);
}

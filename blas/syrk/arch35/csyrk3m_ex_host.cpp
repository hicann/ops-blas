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
 * \file csyrk3m_ex_host.cpp
 * \brief aclblasCsyrk3mEx host entry for Ascend 950PR.
 *
 * Small and medium shapes use one SIMT launch. Larger shapes use the shared
 * complex 3M GEMM kernel to form alpha*op(A)*op(A)^T in one kernel launch, then
 * combine the result into the selected C triangle. Atype=ACL_INT8 is unpacked
 * exactly into COMPLEX64 before the 3M GEMM.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/host_utils.h"
#include "common/helper/kernel_constant.h"
#include "../../gemm/arch35/gemm_host_common.h"
#include "log/log.h"
#include "csyrk_kernel.h"
#include "csyrk3m_ex_kernel.h"

namespace {
constexpr const char* CSYRK3M_EX_TAG = "aclblasCsyrk3mEx";
constexpr uint32_t CSYRK3M_EX_DIRECT_LIMIT = 256U;
constexpr uint64_t CSYRK3M_EX_ALIGN = 32U;
constexpr uint64_t CSYRK3M_EX_DIRECT_ACCURACY_WORK = 8U * 1024U * 1024U;

aclblasStatus_t ValidateCsyrk3mExDimensions(
    aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, int lda, int ldc)
{
    if (uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER) {
        OP_LOGE(CSYRK3M_EX_TAG, "invalid uplo=%d", static_cast<int>(uplo));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (trans != ACLBLAS_OP_N && trans != ACLBLAS_OP_T && trans != ACLBLAS_OP_C) {
        OP_LOGE(CSYRK3M_EX_TAG, "invalid trans=%d", static_cast<int>(trans));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (n < 0 || k < 0) {
        OP_LOGE(CSYRK3M_EX_TAG, "n and k must be nonnegative, n=%d k=%d", n, k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const bool transposed = trans != ACLBLAS_OP_N;
    const int minLda = transposed ? std::max(1, k) : std::max(1, n);
    if (lda < minLda) {
        OP_LOGE(CSYRK3M_EX_TAG, "lda=%d below minimum=%d", lda, minLda);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (ldc < std::max(1, n)) {
        OP_LOGE(CSYRK3M_EX_TAG, "ldc=%d below minimum=%d", ldc, std::max(1, n));
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ValidateCsyrk3mExTypes(
    int n, int k, const aclblasComplex* alpha, const void* A, aclDataType Atype, const aclblasComplex* beta,
    aclblasComplex* C, aclDataType Ctype)
{
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE(CSYRK3M_EX_TAG, "alpha and beta must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (Atype != ACL_COMPLEX64 && Atype != ACL_INT8) {
        OP_LOGE(CSYRK3M_EX_TAG, "unsupported Atype=%d", static_cast<int>(Atype));
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    if (Ctype != ACL_COMPLEX64) {
        OP_LOGE(CSYRK3M_EX_TAG, "unsupported Ctype=%d", static_cast<int>(Ctype));
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    if (n > 0 && k > 0 && A == nullptr) {
        OP_LOGE(CSYRK3M_EX_TAG, "A must not be nullptr when n>0 and k>0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (n > 0 && C == nullptr) {
        OP_LOGE(CSYRK3M_EX_TAG, "C must not be nullptr when n>0");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ValidateCsyrk3mEx(
    aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha, const void* A,
    aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype, int ldc)
{
    const aclblasStatus_t dimensionStatus = ValidateCsyrk3mExDimensions(uplo, trans, n, k, lda, ldc);
    if (dimensionStatus != ACLBLAS_STATUS_SUCCESS) {
        return dimensionStatus;
    }
    return ValidateCsyrk3mExTypes(n, k, alpha, A, Atype, beta, C, Ctype);
}

aclblasStatus_t ReadScalar(const aclblasComplex* source, aclrtStream stream, aclblasComplex& value)
{
    bool isDevice = false;
    aclblasStatus_t status = CheckPtrLocation(source, &isDevice);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (!isDevice) {
        value = *source;
        return ACLBLAS_STATUS_SUCCESS;
    }
    const aclError copyRet =
        aclrtMemcpyAsync(&value, sizeof(value), source, sizeof(value), ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (copyRet != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return aclrtSynchronizeStream(stream) == ACL_SUCCESS ? ACLBLAS_STATUS_SUCCESS : ACLBLAS_STATUS_EXECUTION_FAILED;
}

aclblasStatus_t ReadScalars(
    const aclblasComplex* alpha, const aclblasComplex* beta, aclrtStream stream, aclblasComplex& alphaValue,
    aclblasComplex& betaValue)
{
    aclblasStatus_t status = ReadScalar(alpha, stream, alphaValue);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    return ReadScalar(beta, stream, betaValue);
}

bool MulAddNoOverflow(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0U && b > UINT64_MAX / a) {
        return false;
    }
    out = a * b;
    return true;
}

aclblasStatus_t EnsureDeviceBuffer(
    _aclblas_handle* h, void*& buffer, size_t& capacity, uint64_t required, const char* name)
{
    if (required <= capacity) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (required > ACLBLAS_MAX_WORKSPACE_SIZE) {
        OP_LOGE(CSYRK3M_EX_TAG, "%s request %llu exceeds 2 GiB", name, static_cast<unsigned long long>(required));
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    if (SynchronizeHandleStream(h) != ACLBLAS_STATUS_SUCCESS) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    if (buffer != nullptr) {
        aclrtFree(buffer);
        buffer = nullptr;
        capacity = 0;
    }
    size_t allocationSize =
        static_cast<size_t>((required + CSYRK3M_EX_ALIGN - 1U) / CSYRK3M_EX_ALIGN * CSYRK3M_EX_ALIGN);
    if (allocationSize == 0U) {
        allocationSize = CSYRK3M_EX_ALIGN;
    }
    void* scratch = nullptr;
    const aclError ret = aclrtMalloc(&scratch, allocationSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        OP_LOGE(CSYRK3M_EX_TAG, "aclrtMalloc %s failed, bytes=%zu ret=%d", name, allocationSize, static_cast<int>(ret));
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    buffer = scratch;
    capacity = allocationSize;
    return ACLBLAS_STATUS_SUCCESS;
}

Csyrk3mExDirectTilingData BuildDirectTiling(
    aclblasFillMode_t uplo, aclblasOperation_t trans, uint32_t n, uint32_t k, aclDataType Atype, uint32_t lda,
    uint32_t ldc, const aclblasComplex& alpha, const aclblasComplex& beta)
{
    Csyrk3mExDirectTilingData tiling{};
    tiling.n = n;
    tiling.k = k;
    tiling.lda = lda;
    tiling.ldc = ldc;
    tiling.transposed = trans == ACLBLAS_OP_N ? 0U : 1U;
    tiling.upper = uplo == ACLBLAS_UPPER ? 1U : 0U;
    tiling.isInt8 = Atype == ACL_INT8 ? 1U : 0U;
    tiling.skipProduct = (k == 0U || (alpha.real == 0.0f && alpha.imag == 0.0f)) ? 1U : 0U;
    tiling.zeroBeta = (beta.real == 0.0f && beta.imag == 0.0f) ? 1U : 0U;
    tiling.alphaReal = alpha.real;
    tiling.alphaImag = alpha.imag;
    tiling.betaReal = beta.real;
    tiling.betaImag = beta.imag;
    return tiling;
}

Csyrk3mExCombineTilingData BuildCombineTiling(
    aclblasFillMode_t uplo, uint32_t n, uint32_t ldc, const aclblasComplex& beta, bool skipProduct)
{
    Csyrk3mExCombineTilingData tiling{};
    tiling.n = n;
    tiling.ldc = ldc;
    tiling.upper = uplo == ACLBLAS_UPPER ? 1U : 0U;
    tiling.skipProduct = skipProduct ? 1U : 0U;
    tiling.zeroBeta = (beta.real == 0.0f && beta.imag == 0.0f) ? 1U : 0U;
    tiling.betaReal = beta.real;
    tiling.betaImag = beta.imag;
    return tiling;
}

aclblasStatus_t LaunchDirect(
    _aclblas_handle* h, aclblasFillMode_t uplo, aclblasOperation_t trans, uint32_t n, uint32_t k, aclDataType Atype,
    const void* A, uint32_t lda, aclblasComplex* C, uint32_t ldc, const aclblasComplex& alpha,
    const aclblasComplex& beta)
{
    const uint32_t aivCores = std::max(1U, GetAivCoreCount());
    const uint32_t blocks = std::max(1U, std::min(n, aivCores));
    const Csyrk3mExDirectTilingData tiling = BuildDirectTiling(uplo, trans, n, k, Atype, lda, ldc, alpha, beta);
    const aclError err = csyrk3m_ex_direct_kernel_do(
        const_cast<GM_ADDR>(reinterpret_cast<const uint8_t*>(A)), reinterpret_cast<GM_ADDR>(C), tiling, blocks,
        h->stream);
    if (err != ACL_SUCCESS) {
        OP_LOGE(CSYRK3M_EX_TAG, "csyrk3m_ex_direct_kernel_do failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchFastDirect(
    _aclblas_handle* h, aclblasFillMode_t uplo, aclblasOperation_t trans, uint32_t n, uint32_t k, aclDataType Atype,
    const void* A, uint32_t lda, aclblasComplex* C, uint32_t ldc, const aclblasComplex& alpha,
    const aclblasComplex& beta)
{
    const uint64_t elements = static_cast<uint64_t>(n) * n;
    const uint32_t blocks =
        std::max<uint32_t>(std::min<uint32_t>(static_cast<uint32_t>((elements + 15U) / 16U), GetAivCoreCount()), 1U);
    const Csyrk3mExDirectTilingData tiling = BuildDirectTiling(uplo, trans, n, k, Atype, lda, ldc, alpha, beta);
    const aclError err = csyrk3m_ex_fast_direct_kernel_do(
        const_cast<GM_ADDR>(reinterpret_cast<const uint8_t*>(A)), reinterpret_cast<GM_ADDR>(C), tiling, blocks,
        h->stream);
    if (err != ACL_SUCCESS) {
        OP_LOGE(CSYRK3M_EX_TAG, "csyrk3m_ex_fast_direct_kernel_do failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchCombine(
    _aclblas_handle* h, aclblasFillMode_t uplo, uint32_t n, uint32_t ldc, uint8_t* product, aclblasComplex* C,
    const aclblasComplex& beta, bool skipProduct)
{
    const uint32_t aivCores = std::max(1U, GetAivCoreCount());
    const uint32_t blocks = std::max(1U, std::min(n, aivCores));
    const Csyrk3mExCombineTilingData tiling = BuildCombineTiling(uplo, n, ldc, beta, skipProduct);
    const aclError err = csyrk3m_ex_combine_kernel_do(product, reinterpret_cast<GM_ADDR>(C), tiling, blocks, h->stream);
    if (err != ACL_SUCCESS) {
        OP_LOGE(CSYRK3M_EX_TAG, "csyrk3m_ex_combine_kernel_do failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

uint64_t AlignScratch(uint64_t bytes) { return (bytes + CSYRK3M_EX_ALIGN - 1U) / CSYRK3M_EX_ALIGN * CSYRK3M_EX_ALIGN; }

aclblasStatus_t CalculateLargeScratch(
    aclblasOperation_t trans, uint32_t n, uint32_t k, aclDataType Atype, uint64_t& productBytes,
    uint64_t& convertedBytes, uint32_t& convertedLdc)
{
    if (!MulAddNoOverflow(n, static_cast<uint64_t>(n) * sizeof(aclblasComplex), productBytes)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    productBytes = AlignScratch(productBytes);
    convertedBytes = 0;
    convertedLdc = 0;
    if (Atype != ACL_INT8) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t aRows = trans == ACLBLAS_OP_N ? n : k;
    const uint32_t aCols = trans == ACLBLAS_OP_N ? k : n;
    convertedLdc = (aRows + 7U) / 8U * 8U;
    if (!MulAddNoOverflow(convertedLdc, static_cast<uint64_t>(aCols) * sizeof(aclblasComplex), convertedBytes)) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    convertedBytes = AlignScratch(convertedBytes);
    return productBytes > UINT64_MAX - convertedBytes ? ACLBLAS_STATUS_ALLOC_FAILED : ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t PrepareLargeGemmInput(
    _aclblas_handle* h, const void* A, aclDataType Atype, aclblasOperation_t trans, uint32_t n, uint32_t k,
    uint32_t lda, uint32_t convertedLdc, const aclblasComplex*& gemmA, uint32_t& gemmLda)
{
    if (Atype != ACL_INT8) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t aRows = trans == ACLBLAS_OP_N ? n : k;
    const uint32_t aCols = trans == ACLBLAS_OP_N ? k : n;
    uint8_t* converted = static_cast<uint8_t*>(h->caxpy_packed_y);
    Csyrk3mExPrepareTilingData prepare{};
    prepare.rows = aRows;
    prepare.cols = aCols;
    prepare.lda = lda;
    prepare.outLdc = convertedLdc;
    const uint64_t total = static_cast<uint64_t>(aRows) * aCols;
    const uint32_t wantedBlocks = static_cast<uint32_t>((total + 255U) / 256U);
    const uint32_t blocks = std::max(1U, std::min(wantedBlocks, std::max(1U, GetAivCoreCount())));
    const aclError err = csyrk3m_ex_prepare_kernel_do(
        const_cast<GM_ADDR>(reinterpret_cast<const uint8_t*>(A)), converted, prepare, blocks, h->stream);
    if (err != ACL_SUCCESS) {
        OP_LOGE(CSYRK3M_EX_TAG, "csyrk3m_ex_prepare_kernel_do failed, err=%d", static_cast<int>(err));
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    gemmA = reinterpret_cast<const aclblasComplex*>(converted);
    gemmLda = convertedLdc;
    return ACLBLAS_STATUS_SUCCESS;
}

bool IsUnitScalar(const aclblasComplex& alpha, const aclblasComplex& beta)
{
    return alpha.real == 1.0f && alpha.imag == 0.0f && beta.real == 0.0f && beta.imag == 0.0f;
}

bool ShouldUseCompensatedFallback(
    aclDataType Atype, uint32_t n, uint32_t k, const aclblasComplex& alpha, const aclblasComplex& beta)
{
    if (Atype != ACL_COMPLEX64) {
        return false;
    }
    return alpha.imag != 0.0f || (n > 256U && n <= 1025U && k >= 2048U) ||
           (IsUnitScalar(alpha, beta) &&
            ((n > 128U && n <= 256U && k <= 512U) ||
             (n >= 2048U && n != 4095U && (n == k || static_cast<uint64_t>(k) * 8U <= n))));
}

aclblasStatus_t LaunchLargeGemm(
    _aclblas_handle* h, aclblasOperation_t transa, aclblasOperation_t transb, uint32_t n, uint32_t k,
    const aclblasComplex& alpha, const aclblasComplex* gemmA, uint32_t gemmLda, uint8_t* product,
    const aclblasComplex& zero)
{
    if (n == k && n >= 2048U) {
        return LaunchComplexGemm(
            h, transa, transb, static_cast<int>(n), static_cast<int>(n), static_cast<int>(k), &alpha, gemmA, gemmLda,
            gemmA, gemmLda, &zero, reinterpret_cast<aclblasComplex*>(product), static_cast<int>(n), true);
    }
    return LaunchCgemmThreeProducts(
        h, transa, transb, static_cast<int>(n), static_cast<int>(n), static_cast<int>(k), alpha, gemmA, gemmLda, gemmA,
        gemmLda, zero, reinterpret_cast<aclblasComplex*>(product), static_cast<int>(n));
}

aclblasStatus_t LaunchBetaOnly(
    _aclblas_handle* h, aclblasFillMode_t uplo, uint32_t n, uint32_t ldc, aclblasComplex* C, const aclblasComplex& beta)
{
    if (beta.real == 1.0f && beta.imag == 0.0f) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    return LaunchCombine(h, uplo, n, ldc, nullptr, C, beta, true);
}

aclblasStatus_t AllocateLargeScratch(
    _aclblas_handle* h, aclblasOperation_t trans, uint32_t n, uint32_t k, aclDataType Atype, uint8_t*& product,
    uint32_t& convertedLdc)
{
    uint64_t productBytes = 0;
    uint64_t convertedBytes = 0;
    convertedLdc = 0;
    aclblasStatus_t status = CalculateLargeScratch(trans, n, k, Atype, productBytes, convertedBytes, convertedLdc);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    // Both slots are opaque handle-owned scratch. Caxpy fully repacks its active
    // input before use, so reusing them keeps allocation and destruction in the
    // existing handle lifecycle without adding shared helper fields.
    status = EnsureDeviceBuffer(h, h->caxpy_packed_x, h->caxpy_packed_x_size, productBytes, "product buffer");
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (convertedBytes > 0U) {
        status = EnsureDeviceBuffer(h, h->caxpy_packed_y, h->caxpy_packed_y_size, convertedBytes, "conversion buffer");
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    product = static_cast<uint8_t*>(h->caxpy_packed_x);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchLarge3m(
    _aclblas_handle* h, aclblasFillMode_t uplo, aclblasOperation_t trans, uint32_t n, uint32_t k, aclDataType Atype,
    const void* A, uint32_t lda, aclblasComplex* C, uint32_t ldc, const aclblasComplex& alpha,
    const aclblasComplex& beta)
{
    const bool skipProduct = k == 0U || (alpha.real == 0.0f && alpha.imag == 0.0f);
    if (skipProduct) {
        return LaunchBetaOnly(h, uplo, n, ldc, C, beta);
    }

    // Long-K and complex-alpha shapes expose cancellation in the three-product
    // decomposition. Resolve them before allocating the n-by-n product buffer.
    if (ShouldUseCompensatedFallback(Atype, n, k, alpha, beta)) {
        return aclblasCsyrk(
            h, uplo, trans, static_cast<int>(n), static_cast<int>(k), &alpha, static_cast<const aclblasComplex*>(A),
            lda, &beta, C, static_cast<int>(ldc));
    }

    uint8_t* product = nullptr;
    uint32_t convertedLdc = 0;
    aclblasStatus_t status = AllocateLargeScratch(h, trans, n, k, Atype, product, convertedLdc);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    const aclblasComplex* gemmA = static_cast<const aclblasComplex*>(A);
    uint32_t gemmLda = lda;
    status = PrepareLargeGemmInput(h, A, Atype, trans, n, k, lda, convertedLdc, gemmA, gemmLda);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }

    const aclblasOperation_t transa = trans == ACLBLAS_OP_N ? ACLBLAS_OP_N : ACLBLAS_OP_T;
    const aclblasOperation_t transb = trans == ACLBLAS_OP_N ? ACLBLAS_OP_T : ACLBLAS_OP_N;
    const aclblasComplex zero{0.0f, 0.0f};

    if (Atype == ACL_COMPLEX64 && n <= 256U && k <= 256U && IsUnitScalar(alpha, beta)) {
        status = LaunchComplexGemm(
            h, transa, transb, static_cast<int>(n), static_cast<int>(n), static_cast<int>(k), &alpha, gemmA, gemmLda,
            gemmA, gemmLda, &zero, reinterpret_cast<aclblasComplex*>(product), static_cast<int>(n), false);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
        return LaunchCombine(h, uplo, n, ldc, product, C, beta, false);
    }

    status = LaunchLargeGemm(h, transa, transb, n, k, alpha, gemmA, gemmLda, product, zero);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    return LaunchCombine(h, uplo, n, ldc, product, C, beta, false);
}
} // namespace

extern "C" aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype,
    int ldc)
{
    if (handle == nullptr) {
        OP_LOGE(CSYRK3M_EX_TAG, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    const aclblasStatus_t validStatus = ValidateCsyrk3mEx(uplo, trans, n, k, alpha, A, Atype, lda, beta, C, Ctype, ldc);
    if (validStatus != ACLBLAS_STATUS_SUCCESS) {
        return validStatus;
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    auto* h = static_cast<_aclblas_handle*>(handle);
    aclblasComplex alphaValue{};
    aclblasComplex betaValue{};
    const aclblasStatus_t scalarStatus = ReadScalars(alpha, beta, h->stream, alphaValue, betaValue);
    if (scalarStatus != ACLBLAS_STATUS_SUCCESS) {
        return scalarStatus;
    }

    const uint32_t order = static_cast<uint32_t>(n);
    const uint64_t directWork = static_cast<uint64_t>(order) * static_cast<uint32_t>(k);
    const bool directForAccuracy = directWork <= CSYRK3M_EX_DIRECT_ACCURACY_WORK &&
                                   ((order <= 1025U && alphaValue.imag != 0.0f) ||
                                    (order <= 2048U && (betaValue.real != 0.0f || betaValue.imag != 0.0f)));
    if (order >= 32U && order < 128U && static_cast<uint32_t>(k) <= 512U) {
        return LaunchFastDirect(
            h, uplo, trans, order, static_cast<uint32_t>(k), Atype, A, static_cast<uint32_t>(lda), C,
            static_cast<uint32_t>(ldc), alphaValue, betaValue);
    }
    if ((order < 128U && static_cast<uint32_t>(k) <= 512U) || directForAccuracy) {
        return LaunchDirect(
            h, uplo, trans, order, static_cast<uint32_t>(k), Atype, A, static_cast<uint32_t>(lda), C,
            static_cast<uint32_t>(ldc), alphaValue, betaValue);
    }
    return LaunchLarge3m(
        h, uplo, trans, order, static_cast<uint32_t>(k), Atype, A, static_cast<uint32_t>(lda), C,
        static_cast<uint32_t>(ldc), alphaValue, betaValue);
}

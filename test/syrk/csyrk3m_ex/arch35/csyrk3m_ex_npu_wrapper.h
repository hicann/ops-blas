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

#include <algorithm>
#include <cstddef>
#include "acl/acl.h"
#include "cann_ops_blas.h"

struct Csyrk3mExDeviceBuffers {
    void* alpha = nullptr;
    void* A = nullptr;
    void* beta = nullptr;
    void* C = nullptr;

    ~Csyrk3mExDeviceBuffers()
    {
        if (alpha != nullptr) {
            aclrtFree(alpha);
        }
        if (A != nullptr) {
            aclrtFree(A);
        }
        if (beta != nullptr) {
            aclrtFree(beta);
        }
        if (C != nullptr) {
            aclrtFree(C);
        }
    }
};

inline aclblasStatus_t Csyrk3mExAllocCopy(void*& device, const void* host, size_t bytes)
{
    if (host == nullptr || bytes == 0U) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        device = nullptr;
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    if (aclrtMemcpy(device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

inline size_t Csyrk3mExAElementBytes(aclDataType type) { return type == ACL_INT8 ? 2U : sizeof(aclblasComplex); }

inline aclblasStatus_t aclblasCsyrk3mEx_npu(
    aclblasHandle handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype,
    int ldc, bool nullAlpha = false, bool nullBeta = false)
{
    const aclblasComplex* effectiveAlpha = nullAlpha ? nullptr : alpha;
    const aclblasComplex* effectiveBeta = nullBeta ? nullptr : beta;
    const int minLda = trans == ACLBLAS_OP_N ? std::max(1, n) : std::max(1, k);
    const bool requiresDevicePath = handle != nullptr && n > 0 && k >= 0 && lda >= minLda && ldc >= std::max(1, n) &&
                                    (Atype == ACL_COMPLEX64 || Atype == ACL_INT8) && Ctype == ACL_COMPLEX64 &&
                                    effectiveAlpha != nullptr && effectiveBeta != nullptr && C != nullptr &&
                                    (A != nullptr || k == 0);
    if (!requiresDevicePath) {
        return aclblasCsyrk3mEx(handle, uplo, trans, n, k, effectiveAlpha, A, Atype, lda, effectiveBeta, C, Ctype, ldc);
    }

    const int aCols = trans == ACLBLAS_OP_N ? k : n;
    const size_t aBytes = static_cast<size_t>(lda) * static_cast<size_t>(aCols) * Csyrk3mExAElementBytes(Atype);
    const size_t cBytes = static_cast<size_t>(ldc) * static_cast<size_t>(n) * sizeof(aclblasComplex);
    Csyrk3mExDeviceBuffers buffers;
    aclblasStatus_t status = Csyrk3mExAllocCopy(buffers.alpha, effectiveAlpha, sizeof(aclblasComplex));
    if (status == ACLBLAS_STATUS_SUCCESS) {
        status = Csyrk3mExAllocCopy(buffers.A, A, aBytes);
    }
    if (status == ACLBLAS_STATUS_SUCCESS) {
        status = Csyrk3mExAllocCopy(buffers.beta, effectiveBeta, sizeof(aclblasComplex));
    }
    if (status == ACLBLAS_STATUS_SUCCESS) {
        status = Csyrk3mExAllocCopy(buffers.C, C, cBytes);
    }
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }

    status = aclblasCsyrk3mEx(
        handle, uplo, trans, n, k, static_cast<const aclblasComplex*>(buffers.alpha),
        buffers.A != nullptr ? buffers.A : A, Atype, lda, static_cast<const aclblasComplex*>(buffers.beta),
        static_cast<aclblasComplex*>(buffers.C), Ctype, ldc);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    if (aclrtMemcpy(C, cBytes, buffers.C, cBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

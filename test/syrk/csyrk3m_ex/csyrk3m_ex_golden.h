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
#include "cann_ops_blas.h"
#include "csyrk_reference.h"

constexpr int CSYRK3M_EX_CPU_VALID_OK = 0x7FFFFFFF;

inline bool Csyrk3mExValidUplo(aclblasFillMode_t uplo) { return uplo == ACLBLAS_UPPER || uplo == ACLBLAS_LOWER; }

inline bool Csyrk3mExValidTrans(aclblasOperation_t trans)
{
    return trans == ACLBLAS_OP_N || trans == ACLBLAS_OP_T || trans == ACLBLAS_OP_C;
}

inline int ValidateCsyrk3mExCpuParams(
    aclblasHandle handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    aclDataType Atype, int lda, const aclblasComplex* beta, aclDataType Ctype, const aclblasComplex* A,
    const aclblasComplex* C, int ldc)
{
    if (handle == nullptr) {
        return static_cast<int>(ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
    }
    if (!Csyrk3mExValidUplo(uplo) || !Csyrk3mExValidTrans(trans)) {
        return static_cast<int>(ACLBLAS_STATUS_INVALID_ENUM);
    }
    if (n < 0 || k < 0) {
        return static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE);
    }
    const int minLda = trans == ACLBLAS_OP_N ? std::max(1, n) : std::max(1, k);
    if (lda < minLda || ldc < std::max(1, n)) {
        return static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE);
    }
    if (alpha == nullptr || beta == nullptr) {
        return static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE);
    }
    if ((Atype != ACL_COMPLEX64 && Atype != ACL_INT8) || Ctype != ACL_COMPLEX64) {
        return static_cast<int>(ACLBLAS_STATUS_NOT_SUPPORTED);
    }
    if (n > 0 && k > 0 && A == nullptr) {
        return static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE);
    }
    if (n > 0 && C == nullptr) {
        return static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE);
    }
    return CSYRK3M_EX_CPU_VALID_OK;
}

inline aclblasStatus_t aclblasCsyrk3mEx_cpu(
    aclblasHandle handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, aclDataType Atype, int lda, const aclblasComplex* beta, aclblasComplex* C,
    aclDataType Ctype, int ldc)
{
    const int status = ValidateCsyrk3mExCpuParams(handle, uplo, trans, n, k, alpha, Atype, lda, beta, Ctype, A, C, ldc);
    if (status != CSYRK3M_EX_CPU_VALID_OK) {
        return static_cast<aclblasStatus_t>(status);
    }
    if (n == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (k == 0 || (alpha->real == 0.0f && alpha->imag == 0.0f)) {
        if (beta->real == 1.0f && beta->imag == 0.0f) {
            return ACLBLAS_STATUS_SUCCESS;
        }
        for (int col = 0; col < n; ++col) {
            const int begin = uplo == ACLBLAS_UPPER ? 0 : col;
            const int end = uplo == ACLBLAS_UPPER ? col + 1 : n;
            for (int row = begin; row < end; ++row) {
                aclblasComplex& value = C[static_cast<size_t>(col) * ldc + row];
                const float oldReal = value.real;
                const float oldImag = value.imag;
                value.real = beta->real * oldReal - beta->imag * oldImag;
                value.imag = beta->real * oldImag + beta->imag * oldReal;
            }
        }
        return ACLBLAS_STATUS_SUCCESS;
    }
    CsyrkNetlibReference(uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
    return ACLBLAS_STATUS_SUCCESS;
}

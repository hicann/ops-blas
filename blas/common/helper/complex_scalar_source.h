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
 * ile complex_scalar_source.h
 * rief Shared scalar-source helpers for complex SYMV host implementations.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include "acl/acl.h"
#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/host_utils.h"

struct CsymvArguments {
    aclblasHandle_t handle;
    aclblasFillMode_t uplo;
    int n;
    const aclblasComplex* alpha;
    const aclblasComplex* a;
    int lda;
    const aclblasComplex* x;
    int incx;
    const aclblasComplex* beta;
    aclblasComplex* y;
    int incy;
};

struct ComplexScalarSource {
    aclblasComplex value{0.0f, 0.0f};
    bool isDevice = false;
};

inline aclblasStatus_t PrepareScalarSource(const aclblasComplex* ptr, const char* name, ComplexScalarSource& source)
{
    aclrtPtrAttributes attributes{};
    aclError ret = aclrtPointerGetAttributes(ptr, &attributes);
    if (ret != ACL_SUCCESS) {
        OP_LOGE("aclblasCsymv", "aclrtPointerGetAttributes failed for %s, ret=%d", name, ret);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    source.isDevice = attributes.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
    if (!source.isDevice) {
        source.value = *ptr;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

inline aclblasStatus_t ResolveDeviceScalars(
    const aclblasComplex* alpha, const aclblasComplex* beta, aclrtStream stream, ComplexScalarSource& alphaSource,
    ComplexScalarSource& betaSource)
{
    bool copied = false;
    if (alphaSource.isDevice) {
        aclError ret = aclrtMemcpyAsync(
            &alphaSource.value, sizeof(alphaSource.value), alpha, sizeof(*alpha), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (ret != ACL_SUCCESS) {
            OP_LOGE("aclblasCsymv", "copying alpha from device failed, ret=%d", ret);
            return ACLBLAS_STATUS_INTERNAL_ERROR;
        }
        copied = true;
    }
    if (betaSource.isDevice) {
        aclError ret = aclrtMemcpyAsync(
            &betaSource.value, sizeof(betaSource.value), beta, sizeof(*beta), ACL_MEMCPY_DEVICE_TO_HOST, stream);
        if (ret != ACL_SUCCESS) {
            OP_LOGE("aclblasCsymv", "copying beta from device failed, ret=%d", ret);
            if (copied) {
                (void)aclrtSynchronizeStream(stream);
            }
            return ACLBLAS_STATUS_INTERNAL_ERROR;
        }
        copied = true;
    }
    if (copied) {
        aclError ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            OP_LOGE("aclblasCsymv", "synchronizing scalar copies failed, ret=%d", ret);
            return ACLBLAS_STATUS_INTERNAL_ERROR;
        }
    }
    return ACLBLAS_STATUS_SUCCESS;
}

inline aclblasStatus_t ValidateCsymvFixedParams(
    aclblasFillMode_t uplo, int n, int lda, int incx, int incy, const aclblasComplex* alpha,
    const aclblasComplex* beta, bool rejectIntMin)
{
    if (uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER) {
        OP_LOGE("aclblasCsymv", "invalid uplo=%d", static_cast<int>(uplo));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (lda < std::max(1, n)) {
        OP_LOGE("aclblasCsymv", "invalid lda=%d, n=%d", lda, n);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (incx == 0 || incy == 0) {
        OP_LOGE("aclblasCsymv", "incx and incy must not be zero");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (rejectIntMin && (incx == INT32_MIN || incy == INT32_MIN)) {
        OP_LOGE("aclblasCsymv", "incx and incy must not be zero or INT32_MIN");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE("aclblasCsymv", "alpha and beta must not be nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

inline aclblasStatus_t ValidateCsymvCall(const CsymvArguments& args, bool& complete, bool rejectIntMin)
{
    complete = false;
    if (args.handle == nullptr) {
        OP_LOGE("aclblasCsymv", "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (args.n < 0) {
        OP_LOGE("aclblasCsymv", "invalid n=%d", args.n);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (args.n == 0) {
        complete = true;
        return ACLBLAS_STATUS_SUCCESS;
    }
    return ValidateCsymvFixedParams(args.uplo, args.n, args.lda, args.incx, args.incy, args.alpha, args.beta,
                                    rejectIntMin);
}

inline aclblasStatus_t PrepareCsymvExecution(
    const CsymvArguments& args, ComplexScalarSource& alphaSource, ComplexScalarSource& betaSource, bool& complete)
{
    aclblasStatus_t status = PrepareScalarSource(args.alpha, "alpha", alphaSource);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    status = PrepareScalarSource(args.beta, "beta", betaSource);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }

    const bool hasMissingDataPointer = args.a == nullptr || args.x == nullptr || args.y == nullptr;
    if (hasMissingDataPointer) {
        status = ResolveDeviceScalars(args.alpha, args.beta, args.handle->stream, alphaSource, betaSource);
        if (status != ACLBLAS_STATUS_SUCCESS) {
            return status;
        }
    }
    const bool scalarValuesKnown = (!alphaSource.isDevice && !betaSource.isDevice) || hasMissingDataPointer;
    if (!scalarValuesKnown) {
        return ACLBLAS_STATUS_SUCCESS;
    }

    const bool alphaIsZero = alphaSource.value.real == 0.0f && alphaSource.value.imag == 0.0f;
    const bool betaIsOne = betaSource.value.real == 1.0f && betaSource.value.imag == 0.0f;
    complete = alphaIsZero && betaIsOne;
    if (!alphaIsZero && (args.a == nullptr || args.x == nullptr)) {
        OP_LOGE("aclblasCsymv", "A and x must not be nullptr when alpha is nonzero");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (!complete && args.y == nullptr) {
        OP_LOGE("aclblasCsymv", "y must not be nullptr when the result is written");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

template <typename PlanT, typename BuildFn, typename LaunchFn>
inline aclblasStatus_t ExecuteCsymvFlow(
    const CsymvArguments& args, bool rejectIntMin, BuildFn build, LaunchFn launch)
{
    bool complete = false;
    aclblasStatus_t status = ValidateCsymvCall(args, complete, rejectIntMin);
    if (status != ACLBLAS_STATUS_SUCCESS || complete) {
        return status;
    }
    ComplexScalarSource alphaSource;
    ComplexScalarSource betaSource;
    status = PrepareCsymvExecution(args, alphaSource, betaSource, complete);
    if (status != ACLBLAS_STATUS_SUCCESS || complete) {
        return status;
    }
    PlanT plan;
    status = build(args, alphaSource, betaSource, plan);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    return launch(args, alphaSource, betaSource, plan);
}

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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"
#include "device.h"
#include "fill.h"
#include "sgbmv_golden.h"
#include "verify.h"

// issue #1897：alpha/beta 位于 Device 内存时经 handle stream 读回解析，计算结果与
// Host 标量路径一致（与 cgbmv 的 #1810 口径对齐）。arch22 与 arch35 测试二进制共用
// 本用例逻辑：标量缓冲按 Device 分配并上传，A/x/y 常规下发，同步后与 cblas 参考比对。
struct SgbmvDeviceScalarsTest {
    static void Run(aclblasHandle_t handle)
    {
        const int m = 16;
        const int n = 12;
        const int kl = 2;
        const int ku = 3;
        const int lda = kl + ku + 1;
        const float alphaVal = 1.5f;
        const float betaVal = -0.5f;
        auto aHost = makeBlasBanded(m, n, kl, ku, lda, "RANDOM_NORM_5_5", 20260501);
        auto xHost = makeBlasStrided(n, 1, "RANDOM_NORM_5_5", 20260502);
        auto yHost = makeBlasStrided(m, 1, "RANDOM_NORM_5_5", 20260503);
        std::vector<float> expected = yHost;
        ASSERT_EQ(
            aclblasSgbmv_cpu(
                handle, ACLBLAS_OP_N, m, n, kl, ku, &alphaVal, aHost.data(), lda, xHost.data(), 1, &betaVal,
                expected.data(), 1),
            ACLBLAS_STATUS_SUCCESS);

        const size_t aBytes = static_cast<size_t>(lda) * n * sizeof(float);
        DeviceBuffer aDev(aBytes);
        aDev.copyFromHost(aHost.data(), aBytes);
        DeviceBuffer xDev(static_cast<size_t>(n) * sizeof(float));
        xDev.copyFromHost(xHost.data(), static_cast<size_t>(n) * sizeof(float));
        DeviceBuffer yDev(static_cast<size_t>(m) * sizeof(float));
        yDev.copyFromHost(yHost.data(), static_cast<size_t>(m) * sizeof(float));
        DeviceBuffer alphaDev(sizeof(float));
        alphaDev.copyFromHost(&alphaVal, sizeof(float));
        DeviceBuffer betaDev(sizeof(float));
        betaDev.copyFromHost(&betaVal, sizeof(float));

        const aclblasStatus_t ret = aclblasSgbmv(
            handle, ACLBLAS_OP_N, m, n, kl, ku, static_cast<const float*>(alphaDev.ptr()), aDev.floatPtr(), lda,
            xDev.floatPtr(), 1, static_cast<const float*>(betaDev.ptr()), yDev.floatPtr(), 1);
        ASSERT_EQ(ret, ACLBLAS_STATUS_SUCCESS);

        aclrtStream stream = nullptr;
        ASSERT_EQ(aclblasGetStream(handle, &stream), ACLBLAS_STATUS_SUCCESS);
        ASSERT_NE(stream, nullptr);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

        std::vector<float> result(m);
        yDev.copyToHost(result.data(), static_cast<size_t>(m) * sizeof(float));

        VerifyConfig cfg;
        applyMixedTolerance(cfg, ACL_FLOAT, expected.data(), static_cast<size_t>(m));
        EXPECT_TRUE(
            Verifier::verifyVector(result.data(), expected.data(), static_cast<size_t>(m), 1, cfg, "DeviceScalars"));
    }
};

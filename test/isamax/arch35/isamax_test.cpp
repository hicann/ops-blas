/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "fill.h"
#include "isamax_param.h"
#include "isamax_golden.h"
#include "isamax_npu_wrapper.h"

class IsamaxArch35Test : public BlasTest<IsamaxParam> {};

TEST_F(IsamaxArch35Test, NullHandle)
{
    int result = 0;
    aclblasStatus_t ret = aclblasIsamax_npu(nullptr, 5, nullptr, 1, &result);
    EXPECT_EQ(ret, ACLBLAS_STATUS_NOT_INITIALIZED);
}

TEST_F(IsamaxArch35Test, NaNDoesNotHideMaximumInSameTile)
{
    for (int n : {127, 8192, 4194304}) {
        SCOPED_TRACE(n);
        std::vector<float> input(n, 1.0f);
        input[n - 2] = std::numeric_limits<float>::quiet_NaN();
        input.back() = -2.0f;
        int expected = 0;
        int actual = 0;
        ASSERT_EQ(aclblasIsamax_cpu(handle_, n, input.data(), 1, &expected), ACLBLAS_STATUS_SUCCESS);
        ASSERT_EQ(expected, n);
        ASSERT_EQ(aclblasIsamax_npu(handle_, n, input.data(), 1, &actual), ACLBLAS_STATUS_SUCCESS);
        EXPECT_EQ(actual, expected);

        input[n - 3] = 2.0f;
        ASSERT_EQ(aclblasIsamax_npu(handle_, n, input.data(), 1, &actual), ACLBLAS_STATUS_SUCCESS);
        EXPECT_EQ(actual, n - 2);
    }
}

TEST_F(IsamaxArch35Test, RecoverFirstFullTileWithNaN)
{
    constexpr int length = 4194304;
    std::vector<float> input(length, 1.0f);
    // Keep lane zero finite and put the NaN and winners inside the first full tile.
    input[7] = std::numeric_limits<float>::quiet_NaN();
    input[8] = -5.0f;
    int result = 0;
    ASSERT_EQ(aclblasIsamax_npu(handle_, length, input.data(), 1, &result), ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(result, 9);

    input[9] = 5.0f;
    ASSERT_EQ(aclblasIsamax_npu(handle_, length, input.data(), 1, &result), ACLBLAS_STATUS_SUCCESS);
    EXPECT_EQ(result, 9);
}

INSTANTIATE_TEST_SUITE_P(
    Isamax, IsamaxArch35Test, ::testing::ValuesIn(GetCasesFromCsv<IsamaxParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<IsamaxParam>);

TEST_P(IsamaxArch35Test, CsvDriven)
{
    const auto& p = GetParam();
    std::cout << "\n=== RUN  [" << p.caseName << "] n=" << p.n << " incx=" << p.incx
              << " x_method=" << static_cast<int>(p.x.method) << " desc=" << p.description << " ===" << std::endl;

    const int absIncx = std::abs(p.incx);
    const int64_t xLen =
        (p.n > 0 && absIncx > 0) ? static_cast<int64_t>(1) + static_cast<int64_t>(p.n - 1) * absIncx : 0;
    std::vector<float> xHost = makeBlasArray(xLen, p.x, p.randomSeed);

    const float* xPtr = xHost.empty() ? nullptr : xHost.data();

    int result = 0;
    aclblasStatus_t ret = aclblasIsamax_npu(IsamaxArch35Test::handle_, p.n, xPtr, p.incx, &result);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult))
        << "[" << p.caseName << "] unexpected return code: got " << static_cast<int>(ret) << " expect "
        << static_cast<int>(p.expectResult);
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS)
        return;

    int golden = 0;
    aclblasIsamax_cpu(IsamaxArch35Test::handle_, p.n, xHost.data(), p.incx, &golden);

    EXPECT_EQ(result, golden) << "[" << p.caseName << "] index mismatch: NPU=" << result << " golden=" << golden;
}

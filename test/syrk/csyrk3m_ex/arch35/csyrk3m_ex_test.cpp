/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include "blas_test.h"
#include "csv_loader.h"
#include "fill.h"
#include "verify.h"
#include "csyrk3m_ex_golden.h"
#include "csyrk3m_ex_npu_wrapper.h"
#include "csyrk3m_ex_param.h"

namespace {
struct Csyrk3mExHostData {
    std::vector<aclblasComplex> aComplex;
    std::vector<int8_t> aInt8;
    std::vector<aclblasComplex> cHost;
    std::vector<aclblasComplex> cGolden;
    const void* aPtr = nullptr;
    aclblasComplex* cPtr = nullptr;
    aclblasComplex* cGoldenPtr = nullptr;
};

struct Csyrk3mExPerfBuffers {
    void* a = nullptr;
    void* c = nullptr;
    void* alpha = nullptr;
    void* beta = nullptr;

    ~Csyrk3mExPerfBuffers()
    {
        if (a != nullptr) {
            aclrtFree(a);
        }
        if (c != nullptr) {
            aclrtFree(c);
        }
        if (alpha != nullptr) {
            aclrtFree(alpha);
        }
        if (beta != nullptr) {
            aclrtFree(beta);
        }
    }
};

void CollectTriangle(
    const Csyrk3mExParam& p, const aclblasComplex* actual, const aclblasComplex* expected,
    std::vector<float>& actualReal, std::vector<float>& actualImag, std::vector<float>& expectedReal,
    std::vector<float>& expectedImag)
{
    for (int col = 0; col < p.n; ++col) {
        for (int row = 0; row < p.n; ++row) {
            const bool selected = p.uplo == ACLBLAS_UPPER ? row <= col : row >= col;
            if (!selected) {
                continue;
            }
            const size_t index = static_cast<size_t>(col) * p.ldc + row;
            actualReal.push_back(actual[index].real);
            actualImag.push_back(actual[index].imag);
            expectedReal.push_back(expected[index].real);
            expectedImag.push_back(expected[index].imag);
        }
    }
}

bool SpecialValueMatches(float actual, float golden)
{
    if (std::isnan(actual) || std::isnan(golden)) {
        return std::isnan(actual) && std::isnan(golden);
    }
    if (std::isinf(actual) || std::isinf(golden)) {
        return std::isinf(actual) && std::isinf(golden) && std::signbit(actual) == std::signbit(golden);
    }
    return true;
}

bool VerifyComponent(const std::string& caseName, const std::vector<float>& actual, const std::vector<float>& golden)
{
    constexpr double rtol = 1.220703125e-4;
    constexpr double atol = 1.220703125e-4;
    size_t matched = 0;
    double maxAbsError = 0.0;
    double maxGolden = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!SpecialValueMatches(actual[i], golden[i])) {
            continue;
        }
        if (!std::isfinite(actual[i])) {
            ++matched;
            continue;
        }
        const double actualValue = actual[i];
        const double goldenValue = golden[i];
        const double difference = std::abs(actualValue - goldenValue);
        maxAbsError = std::max(maxAbsError, difference);
        maxGolden = std::max(maxGolden, std::abs(goldenValue));
        if (difference <= atol + rtol * std::abs(goldenValue)) {
            ++matched;
        }
    }
    const double matchedRatio = actual.empty() ? 1.0 : static_cast<double>(matched) / actual.size();
    const double maxAbsLimit = std::max(1.0e-2, 32.0 * getUlpsAt(maxGolden, 23, -126));
    const bool pass = matchedRatio >= 0.99 && maxAbsError <= maxAbsLimit;
    std::cout << "[" << caseName << "] " << (pass ? "PASSED" : "FAILED") << " matched_ratio=" << matchedRatio
              << " max_abs_error=" << maxAbsError << " max_abs_limit=" << maxAbsLimit << " count=" << actual.size()
              << std::endl;
    return pass;
}

void VerifyTriangle(
    const Csyrk3mExParam& p, const aclblasComplex* actual, const aclblasComplex* expected, const aclblasComplex* oldC)
{
    for (int col = 0; col < p.n; ++col) {
        for (int row = 0; row < p.n; ++row) {
            const bool selected = p.uplo == ACLBLAS_UPPER ? row <= col : row >= col;
            const size_t index = static_cast<size_t>(col) * p.ldc + row;
            if (!selected) {
                union FloatBits {
                    float value;
                    uint32_t bits;
                };
                const uint32_t actualRealBits = FloatBits{actual[index].real}.bits;
                const uint32_t oldRealBits = FloatBits{oldC[index].real}.bits;
                const uint32_t actualImagBits = FloatBits{actual[index].imag}.bits;
                const uint32_t oldImagBits = FloatBits{oldC[index].imag}.bits;
                EXPECT_EQ(actualRealBits, oldRealBits) << p.caseName << " untouched real";
                EXPECT_EQ(actualImagBits, oldImagBits) << p.caseName << " untouched imag";
            }
        }
    }

    std::vector<float> actualReal;
    std::vector<float> actualImag;
    std::vector<float> expectedReal;
    std::vector<float> expectedImag;
    CollectTriangle(p, actual, expected, actualReal, actualImag, expectedReal, expectedImag);
    if (actualReal.empty()) {
        return;
    }

    EXPECT_TRUE(VerifyComponent(p.caseName + "_real", actualReal, expectedReal));
    EXPECT_TRUE(VerifyComponent(p.caseName + "_imag", actualImag, expectedImag));
}

std::vector<int8_t> MakeCsyrk3mExInt8Matrix(
    int rows, int cols, int lda, const std::string& token, const BlasFillMode& fill, uint32_t seed)
{
    if (fill.method == BlasFillMode::M_NULLPTR || rows <= 0 || cols <= 0) {
        return {};
    }
    const size_t count = static_cast<size_t>(lda) * cols;
    std::vector<int8_t> result(2U * count, 0);
    std::vector<float> realPart;
    std::vector<float> imagPart;
    if (token == "RANDOM_INT8") {
        realPart = makeBlasIntArray(count, -128, 127, seed);
        imagPart = makeBlasIntArray(count, -128, 127, seed + 1000U);
    } else if (token == "VALUE_INT8_EXTREME") {
        realPart = makeBlasIntExtreme(count, -128, 127);
        imagPart = makeBlasIntExtreme(count, -128, 127);
    } else if (token == "VALUE_NORM_0") {
        realPart.assign(count, 0.0f);
        imagPart.assign(count, 0.0f);
    } else {
        std::vector<aclblasComplex> fallback = makeBlasComplexMatrix(lda, cols, lda, fill, seed);
        realPart.resize(count);
        imagPart.resize(count);
        for (size_t i = 0; i < count; ++i) {
            realPart[i] = fallback[i].real;
            imagPart[i] = fallback[i].imag;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        int real = static_cast<int>(std::nearbyint(realPart[i]));
        int imag = static_cast<int>(std::nearbyint(imagPart[i]));
        real = std::max(-128, std::min(127, real));
        imag = std::max(-128, std::min(127, imag));
        result[2U * i] = static_cast<int8_t>(real);
        result[2U * i + 1U] = static_cast<int8_t>(imag);
    }
    return result;
}

std::vector<aclblasComplex> MakeCsyrk3mExComplexMatrix(
    int rows, int cols, int lda, const std::string& token, const BlasFillMode& fill, uint32_t seed)
{
    if (token == "NULLPTR" || rows <= 0 || cols <= 0 || lda <= 0) {
        return {};
    }
    const size_t count = static_cast<size_t>(lda) * cols;
    std::vector<aclblasComplex> result(count);
    if (token == "RANDOM_GAUSS_0_1") {
        std::mt19937 realRng(seed ? seed : 42U);
        std::mt19937 imagRng(seed + 1000U);
        std::normal_distribution<float> distribution(0.0f, 1.0f);
        for (size_t i = 0; i < count; ++i) {
            result[i] = {distribution(realRng), distribution(imagRng)};
        }
        return result;
    }
    if (token.find("ALTER") != std::string::npos || fill.pattern == BlasFillMode::P_ALTER) {
        for (size_t i = 0; i < count; ++i) {
            const float value = (i % 2U == 0U) ? static_cast<float>(i + 1U) : -static_cast<float>(i + 1U);
            result[i] = {value, value};
        }
        return result;
    }
    if (token.find("EXTREME") != std::string::npos || fill.pattern == BlasFillMode::P_EXTREME) {
        // The task README permits replacing generated special-value patterns
        // when they make the CPU reference meaningless through 0*Inf/Inf-Inf.
        // Keep this pattern extreme while bounding each product below FLT_MAX.
        static const float values[] = {1.0e18f, 0.0f, -1.0e18f, 1.0e17f, -1.0e17f, 1.0e16f, -1.0e16f};
        for (size_t i = 0; i < count; ++i) {
            const float value = values[i % 7U];
            result[i] = {value, value};
        }
        return result;
    }
    if (token == "RANDOM_DIAG_IMAG") {
        result = makeBlasComplexMatrix(rows, cols, lda, BlasFillMode("RANDOM_NORM_5_5"), seed);
        std::mt19937 rng(seed + 2000U);
        std::uniform_real_distribution<float> distribution(0.25f, 5.0f);
        const int diagonal = std::min(rows, cols);
        for (int i = 0; i < diagonal; ++i) {
            result[static_cast<size_t>(i) * lda + i].imag = distribution(rng);
        }
        return result;
    }
    return makeBlasComplexMatrix(lda, cols, lda, fill, seed);
}

std::vector<aclblasComplex> Int8ToComplex(const std::vector<int8_t>& packed, size_t count)
{
    std::vector<aclblasComplex> result(count);
    for (size_t i = 0; i < count; ++i) {
        result[i] = {static_cast<float>(packed[2U * i]), static_cast<float>(packed[2U * i + 1U])};
    }
    return result;
}

bool PrepareHostData(const Csyrk3mExParam& p, Csyrk3mExHostData& d)
{
    if (p.n < 0 || p.k < 0 || p.lda <= 0 || p.ldc <= 0) {
        return true;
    }
    const int aCols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t aCount = static_cast<size_t>(p.lda) * static_cast<size_t>(aCols);
    const size_t cCount = static_cast<size_t>(p.ldc) * static_cast<size_t>(p.n);
    try {
        if (p.Atype == ACL_INT8) {
            d.aInt8 = MakeCsyrk3mExInt8Matrix(p.lda, aCols, p.lda, p.aFillToken, p.aFill, p.randomSeed);
            d.aComplex = Int8ToComplex(d.aInt8, aCount);
            d.aPtr = d.aInt8.empty() || p.nullA ? nullptr : d.aInt8.data();
        } else {
            d.aComplex = MakeCsyrk3mExComplexMatrix(p.lda, aCols, p.lda, p.aFillToken, p.aFill, p.randomSeed);
            d.aPtr = d.aComplex.empty() || p.nullA ? nullptr : d.aComplex.data();
        }
        d.cHost = MakeCsyrk3mExComplexMatrix(p.n, p.n, p.ldc, p.cFillToken, p.cFill, p.randomSeed + 1U);
    } catch (const std::bad_alloc&) {
        return false;
    }
    d.cPtr = d.cHost.empty() || p.nullC ? nullptr : d.cHost.data();
    if (d.cPtr != nullptr) {
        d.cGolden = d.cHost;
        d.cGoldenPtr = d.cGolden.data();
    }
    return true;
}

bool AllocatePerfBuffers(const Csyrk3mExParam& p, const Csyrk3mExHostData& d, Csyrk3mExPerfBuffers& buffers)
{
    const int aCols = p.trans == ACLBLAS_OP_N ? p.k : p.n;
    const size_t aBytes = static_cast<size_t>(p.lda) * aCols * (p.Atype == ACL_INT8 ? 2U : sizeof(aclblasComplex));
    const size_t cBytes = static_cast<size_t>(p.ldc) * p.n * sizeof(aclblasComplex);
    auto allocateCopy = [](void*& device, const void* host, size_t bytes) {
        if (host == nullptr || bytes == 0U) {
            return true;
        }
        return aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
               aclrtMemcpy(device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    };
    return allocateCopy(buffers.a, d.aPtr, aBytes) && allocateCopy(buffers.c, d.cPtr, cBytes) &&
           allocateCopy(buffers.alpha, &p.alpha, sizeof(aclblasComplex)) &&
           allocateCopy(buffers.beta, &p.beta, sizeof(aclblasComplex));
}

aclblasStatus_t ExecuteNpu(
    aclblasHandle_t handle, const Csyrk3mExParam& p, const void* a, aclblasComplex* c, bool nullAlpha = false,
    bool nullBeta = false)
{
    return aclblasCsyrk3mEx_npu(
        handle, p.uplo, p.trans, p.n, p.k, &p.alpha, a, p.Atype, p.lda, &p.beta, c, p.Ctype, p.ldc, nullAlpha,
        nullBeta);
}

void RunPerformanceCase(aclblasHandle_t handle, aclrtStream stream, const Csyrk3mExParam& p, const Csyrk3mExHostData& d)
{
    Csyrk3mExPerfBuffers buffers;
    if (!AllocatePerfBuffers(p, d, buffers)) {
        GTEST_SKIP() << "device allocation failed";
    }
    for (int iteration = 0; iteration < 5; ++iteration) {
        ASSERT_EQ(
            aclblasCsyrk3mEx(
                handle, p.uplo, p.trans, p.n, p.k, static_cast<const aclblasComplex*>(buffers.alpha), buffers.a,
                p.Atype, p.lda, static_cast<const aclblasComplex*>(buffers.beta),
                static_cast<aclblasComplex*>(buffers.c), p.Ctype, p.ldc),
            ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);

    aclrtEvent start = nullptr;
    aclrtEvent stop = nullptr;
    ASSERT_EQ(aclrtCreateEvent(&start), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&stop), ACL_SUCCESS);
    const int64_t win0 =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count();
    ASSERT_EQ(aclrtRecordEvent(start, stream), ACL_SUCCESS);
    for (int iteration = 0; iteration < 10; ++iteration) {
        const aclblasStatus_t status = aclblasCsyrk3mEx(
            handle, p.uplo, p.trans, p.n, p.k, static_cast<const aclblasComplex*>(buffers.alpha), buffers.a, p.Atype,
            p.lda, static_cast<const aclblasComplex*>(buffers.beta), static_cast<aclblasComplex*>(buffers.c), p.Ctype,
            p.ldc);
        ASSERT_EQ(status, ACLBLAS_STATUS_SUCCESS);
    }
    ASSERT_EQ(aclrtRecordEvent(stop, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeEvent(stop), ACL_SUCCESS);
    const int64_t win1 =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count();
    float elapsedMs = 0.0f;
    ASSERT_EQ(aclrtEventElapsedTime(&elapsedMs, start, stop), ACL_SUCCESS);
    aclrtDestroyEvent(start);
    aclrtDestroyEvent(stop);
    const double averageUs = static_cast<double>(elapsedMs) * 100.0;
    std::cout << "[PERF] case=" << p.caseName << " n=" << p.n << " k=" << p.k << " avg_us=" << averageUs
              << " samples=10 win_us=" << win0 << "-" << win1 << std::endl;
}

bool RunHostScalarCase(aclblasHandle_t handle, aclrtStream stream, int n, int k)
{
    const int lda = n;
    const int ldc = n;
    const aclblasComplex alpha{2.0f, 0.5f};
    const aclblasComplex beta{1.5f, -0.25f};
    std::vector<aclblasComplex> a(static_cast<size_t>(lda) * k);
    std::vector<aclblasComplex> c(static_cast<size_t>(ldc) * n);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = {0.5f + static_cast<float>(i), 0.25f - static_cast<float>(i)};
    }
    for (size_t i = 0; i < c.size(); ++i) {
        c[i] = {1.0f + static_cast<float>(i), 2.0f + static_cast<float>(i)};
    }
    std::vector<aclblasComplex> golden = c;
    CsyrkNetlibReference(ACLBLAS_UPPER, ACLBLAS_OP_N, n, k, &alpha, a.data(), lda, &beta, golden.data(), ldc);

    void* deviceA = nullptr;
    void* deviceC = nullptr;
    const size_t aBytes = a.size() * sizeof(aclblasComplex);
    const size_t cBytes = c.size() * sizeof(aclblasComplex);
    bool ok = aclrtMalloc(&deviceA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&deviceC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMemcpy(deviceA, aBytes, a.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
              aclrtMemcpy(deviceC, cBytes, c.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    if (ok) {
        const aclblasStatus_t callStatus = aclblasCsyrk3mEx(
            handle, ACLBLAS_UPPER, ACLBLAS_OP_N, n, k, &alpha, deviceA, ACL_COMPLEX64, lda, &beta,
            static_cast<aclblasComplex*>(deviceC), ACL_COMPLEX64, ldc);
        ok = callStatus == ACLBLAS_STATUS_SUCCESS && aclrtSynchronizeStream(stream) == ACL_SUCCESS &&
             aclrtMemcpy(c.data(), cBytes, deviceC, cBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    if (deviceA != nullptr) {
        aclrtFree(deviceA);
    }
    if (deviceC != nullptr) {
        aclrtFree(deviceC);
    }
    if (!ok) {
        return false;
    }
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row <= col; ++row) {
            const size_t index = static_cast<size_t>(col) * ldc + row;
            EXPECT_NEAR(c[index].real, golden[index].real, 2e-3f * (1.0f + std::abs(golden[index].real)));
            EXPECT_NEAR(c[index].imag, golden[index].imag, 2e-3f * (1.0f + std::abs(golden[index].imag)));
        }
    }
    return true;
}
} // namespace

class Csyrk3mExTest : public BlasTest<Csyrk3mExParam> {};

TEST_F(Csyrk3mExTest, NullHandle)
{
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};
    EXPECT_EQ(
        aclblasCsyrk3mEx(
            nullptr, ACLBLAS_UPPER, ACLBLAS_OP_N, 4, 4, &alpha, nullptr, ACL_COMPLEX64, 4, &beta, nullptr,
            ACL_COMPLEX64, 4),
        ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(Csyrk3mExTest, HostScalarAlphaBeta)
{
    ASSERT_TRUE(RunHostScalarCase(handle_, stream_, 4, 3));
    ASSERT_TRUE(RunHostScalarCase(handle_, stream_, 300, 5));
}

INSTANTIATE_TEST_SUITE_P(
    Csyrk3mEx, Csyrk3mExTest, ::testing::ValuesIn(GetCasesFromCsv<Csyrk3mExParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<Csyrk3mExParam>);

TEST_P(Csyrk3mExTest, CsvDriven)
{
    const Csyrk3mExParam& p = GetParam();
    Csyrk3mExHostData data;
    if (!PrepareHostData(p, data)) {
        GTEST_SKIP() << "host allocation failed";
    }

    const aclblasStatus_t status = ExecuteNpu(handle_, p, data.aPtr, data.cPtr, p.nullAlpha, p.nullBeta);
    EXPECT_EQ(status, p.expectResult);
    if (status != ACLBLAS_STATUS_SUCCESS || p.expectResult != ACLBLAS_STATUS_SUCCESS || p.n == 0 ||
        data.cPtr == nullptr) {
        return;
    }
    if (p.caseName.rfind("TC_PF_", 0) == 0) {
        RunPerformanceCase(handle_, stream_, p, data);
        return;
    }

    const aclblasStatus_t goldenStatus = aclblasCsyrk3mEx_cpu(
        handle_, p.uplo, p.trans, p.n, p.k, &p.alpha, data.aComplex.data(), p.Atype, p.lda, &p.beta, data.cGoldenPtr,
        p.Ctype, p.ldc);
    ASSERT_EQ(goldenStatus, ACLBLAS_STATUS_SUCCESS);
    VerifyTriangle(p, data.cPtr, data.cGoldenPtr, data.cHost.data());
}

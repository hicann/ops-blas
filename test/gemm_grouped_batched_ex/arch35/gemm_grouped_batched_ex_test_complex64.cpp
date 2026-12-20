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
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <vector>

#include "blas_test.h"
#include "device.h"
#include "gemm_grouped_batched_ex_param.h"

class GemmGroupedBatchedExTestComplex64 : public BlasTest<GemmGroupedBatchedExParam> {};

namespace {

struct ComplexGroup {
    aclblasOperation_t transa = ACLBLAS_OP_N;
    aclblasOperation_t transb = ACLBLAS_OP_N;
    int m = 3;
    int n = 5;
    int k = 7;
    int lda = 3;
    int ldb = 7;
    int ldc = 3;
    int batch = 1;
    aclblasComplex alpha{0.75f, -0.5f};
    aclblasComplex beta{-0.25f, 0.5f};
    bool nanC = false;
};

ComplexGroup MakeComplexGroup(
    aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, int batch = 1, int padding = 0)
{
    ComplexGroup g;
    g.transa = transa;
    g.transb = transb;
    g.m = m;
    g.n = n;
    g.k = k;
    g.lda = std::max(1, transa == ACLBLAS_OP_N ? m : k) + padding;
    g.ldb = std::max(1, transb == ACLBLAS_OP_N ? k : n) + padding;
    g.ldc = std::max(1, m) + padding;
    g.batch = batch;
    return g;
}

bool IsComplexZero(const aclblasComplex& value) { return value.real == 0.0f && value.imag == 0.0f; }

std::complex<double> ToDouble(const aclblasComplex& value) { return {value.real, value.imag}; }

std::complex<double> ReadComplexOp(
    const std::vector<aclblasComplex>& a, int ld, aclblasOperation_t op, int row, int col)
{
    auto value =
        ToDouble(op == ACLBLAS_OP_N ? a[static_cast<size_t>(col) * ld + row] : a[static_cast<size_t>(row) * ld + col]);
    return op == ACLBLAS_OP_C ? std::conj(value) : value;
}

// Independent scalar CPU reference. Accumulate in double to expose layout,
// conjugation and scale errors without copying the device's reduction order.
std::vector<aclblasComplex> ComplexGolden(
    const ComplexGroup& g, const std::vector<aclblasComplex>& a, const std::vector<aclblasComplex>& b,
    const std::vector<aclblasComplex>& c)
{
    auto result = c;
    for (int col = 0; col < g.n; ++col) {
        for (int row = 0; row < g.m; ++row) {
            std::complex<double> value{0.0, 0.0};
            if (g.k != 0 && !IsComplexZero(g.alpha)) {
                for (int inner = 0; inner < g.k; ++inner) {
                    value +=
                        ReadComplexOp(a, g.lda, g.transa, row, inner) * ReadComplexOp(b, g.ldb, g.transb, inner, col);
                }
                value *= ToDouble(g.alpha);
            }
            const size_t index = static_cast<size_t>(col) * g.ldc + row;
            if (!IsComplexZero(g.beta)) {
                value += ToDouble(g.beta) * ToDouble(c[index]);
            }
            result[index] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
        }
    }
    return result;
}

std::vector<aclblasComplex> MakeComplexMatrix(int rows, int cols, int ld, int seed, bool nan = false)
{
    std::vector<aclblasComplex> data(static_cast<size_t>(ld) * std::max(1, cols), {-17.0f, 23.0f});
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            // Signed dyadic values with different real/imaginary patterns.
            data[static_cast<size_t>(col) * ld + row] =
                nan ? aclblasComplex{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()} :
                      aclblasComplex{
                          ((row * 7 + col * 11 + seed) % 31 - 15) / 32.0f,
                          ((row * 13 + col * 3 + seed * 5) % 29 - 14) / 32.0f};
        }
    }
    return data;
}

std::unique_ptr<DeviceBuffer> UploadComplex(const std::vector<aclblasComplex>& values)
{
    auto buffer = std::make_unique<DeviceBuffer>(values.size() * sizeof(aclblasComplex));
    buffer->copyFromHost(values.data(), buffer->size());
    return buffer;
}

struct ComplexGroupArrays {
    std::vector<aclblasOperation_t> transa;
    std::vector<aclblasOperation_t> transb;
    std::vector<int> m;
    std::vector<int> n;
    std::vector<int> k;
    std::vector<int> lda;
    std::vector<int> ldb;
    std::vector<int> ldc;
    std::vector<int> batch;
    std::vector<aclblasComplex> alpha;
    std::vector<aclblasComplex> beta;

    explicit ComplexGroupArrays(const std::vector<ComplexGroup>& groups)
    {
        for (const auto& g : groups) {
            transa.push_back(g.transa);
            transb.push_back(g.transb);
            m.push_back(g.m);
            n.push_back(g.n);
            k.push_back(g.k);
            lda.push_back(g.lda);
            ldb.push_back(g.ldb);
            ldc.push_back(g.ldc);
            batch.push_back(g.batch);
            alpha.push_back(g.alpha);
            beta.push_back(g.beta);
        }
    }

    aclblasStatus_t Invoke(
        aclblasHandle_t handle, const void* const a[], const void* const b[], void* const c[],
        aclDataType aType = ACL_COMPLEX64, aclDataType bType = ACL_COMPLEX64, aclDataType cType = ACL_COMPLEX64,
        aclblasComputeType_t compute = ACLBLAS_COMPUTE_32F) const
    {
        return aclblasGemmGroupedBatchedEx(
            handle, transa.data(), transb.data(), m.data(), n.data(), k.data(), alpha.data(), a, aType, lda.data(), b,
            bType, ldb.data(), beta.data(), c, cType, ldc.data(), static_cast<int>(m.size()), batch.data(), compute);
    }
};

struct ComplexInstance {
    std::unique_ptr<DeviceBuffer> aDevice;
    std::unique_ptr<DeviceBuffer> bDevice;
    std::unique_ptr<DeviceBuffer> cDevice;
    std::vector<aclblasComplex> golden;

    ComplexInstance(const ComplexGroup& g, int& seed, bool completed)
    {
        const auto a = MakeComplexMatrix(
            g.transa == ACLBLAS_OP_N ? g.m : g.k, g.transa == ACLBLAS_OP_N ? g.k : g.m, g.lda, seed++);
        const auto b = MakeComplexMatrix(
            g.transb == ACLBLAS_OP_N ? g.k : g.n, g.transb == ACLBLAS_OP_N ? g.n : g.k, g.ldb, seed++);
        const auto c = MakeComplexMatrix(g.m, g.n, g.ldc, seed++, g.nanC);
        golden = completed ? ComplexGolden(g, a, b, c) : c;
        const bool hasProduct = g.m > 0 && g.n > 0 && g.k > 0 && !IsComplexZero(g.alpha);
        aDevice = hasProduct ? UploadComplex(a) : nullptr;
        bDevice = hasProduct ? UploadComplex(b) : nullptr;
        cDevice = UploadComplex(c);
    }
};

void VerifyComplexOutput(const ComplexGroup& g, const ComplexInstance& data, size_t instance)
{
    auto actual = data.golden;
    data.cDevice->copyToHost(actual.data(), actual.size() * sizeof(aclblasComplex));
    for (size_t index = 0; index < actual.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "instance=" << instance << " element=" << index);
        const bool logical = index / g.ldc < static_cast<size_t>(g.n) && index % g.ldc < static_cast<size_t>(g.m);
        if (logical) {
            EXPECT_NEAR(
                actual[index].real, data.golden[index].real, 2e-4f * (1.0f + std::abs(data.golden[index].real)));
            EXPECT_NEAR(
                actual[index].imag, data.golden[index].imag, 2e-4f * (1.0f + std::abs(data.golden[index].imag)));
        } else {
            EXPECT_EQ(actual[index].real, data.golden[index].real);
            EXPECT_EQ(actual[index].imag, data.golden[index].imag);
        }
    }
}

void RunComplexGroups(
    aclblasHandle_t handle, const std::vector<ComplexGroup>& groups,
    aclblasStatus_t expectedStatus = ACLBLAS_STATUS_SUCCESS,
    size_t completedGroups = std::numeric_limits<size_t>::max())
{
    ComplexGroupArrays args(groups);
    std::vector<ComplexInstance> data;
    std::vector<const void*> aPointers;
    std::vector<const void*> bPointers;
    std::vector<void*> cPointers;
    int seed = 1;
    for (size_t group = 0; group < groups.size(); ++group) {
        const auto& g = groups[group];
        for (int instance = 0; instance < g.batch; ++instance) {
            data.emplace_back(g, seed, group < completedGroups);
            aPointers.push_back(data.back().aDevice ? data.back().aDevice->ptr() : nullptr);
            bPointers.push_back(data.back().bDevice ? data.back().bDevice->ptr() : nullptr);
            cPointers.push_back(data.back().cDevice->ptr());
        }
    }
    // Pointer tables, including unused/null entries, reside on Device.
    const size_t bytes = cPointers.size() * sizeof(void*);
    DeviceBuffer aTable(bytes);
    DeviceBuffer bTable(bytes);
    DeviceBuffer cTable(bytes);
    aTable.copyFromHost(aPointers.data(), bytes);
    bTable.copyFromHost(bPointers.data(), bytes);
    cTable.copyFromHost(cPointers.data(), bytes);
    ASSERT_EQ(
        args.Invoke(
            handle, reinterpret_cast<const void* const*>(aTable.ptr()),
            reinterpret_cast<const void* const*>(bTable.ptr()), reinterpret_cast<void* const*>(cTable.ptr())),
        expectedStatus);
    // The grouped arch35 API completes its bound stream before returning.
    size_t offset = 0;
    for (const auto& g : groups) {
        for (int instance = 0; instance < g.batch; ++instance) {
            VerifyComplexOutput(g, data[offset], offset);
            ++offset;
        }
    }
}

} // namespace

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64CpuConjugationAnchor)
{
    auto g = MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_T, 1, 1, 1);
    g.alpha = {0.5f, -0.25f};
    g.beta = {-0.5f, 0.75f};
    const auto conjugated = ComplexGolden(g, {{1.0f, 2.0f}}, {{3.0f, -4.0f}}, {{2.0f, 1.0f}});
    EXPECT_EQ(conjugated[0].real, -6.75f);
    EXPECT_EQ(conjugated[0].imag, -2.75f);
    g.transa = ACLBLAS_OP_T;
    const auto transposed = ComplexGolden(g, {{1.0f, 2.0f}}, {{3.0f, -4.0f}}, {{2.0f, 1.0f}});
    EXPECT_EQ(transposed[0].real, 4.25f);
    EXPECT_EQ(transposed[0].imag, -0.75f);
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64AllOperationsPaddedMixedGroups)
{
    std::vector<ComplexGroup> groups;
    const aclblasOperation_t operations[] = {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C};
    for (auto transa : operations) {
        for (auto transb : operations) {
            const int index = static_cast<int>(groups.size());
            auto g = MakeComplexGroup(transa, transb, 3 + index % 3, 5 + index % 2, 7 + index, 1 + index % 2, 2);
            g.alpha = {0.25f * (index + 1), -0.5f};
            g.beta = {-0.25f, 0.125f * index};
            groups.push_back(g);
        }
    }
    RunComplexGroups(handle_, groups);
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64BackendPathsAndRepeatedCalls)
{
    // Direct groups between scratch users must not hide outstanding workspace.
    auto realified = MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_N, 17, 19, 33, 2);
    realified.alpha = {1.0f, 0.0f};
    realified.beta = {0.0f, 0.0f};
    const auto direct = MakeComplexGroup(ACLBLAS_OP_T, ACLBLAS_OP_C, 2, 3, 5, 2);
    const auto scaled = MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_T, 19, 21, 35, 2, 3);
    const std::vector<ComplexGroup> groups = {direct, realified, direct, scaled, direct, realified, direct};
    RunComplexGroups(handle_, groups);
    RunComplexGroups(handle_, groups);
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64ZeroWorkOffsetsAndNoProduct)
{
    auto alphaZero = MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_N, 3, 4, 7, 2, 2);
    alphaZero.alpha = {0.0f, -0.0f};
    auto kZero = MakeComplexGroup(ACLBLAS_OP_T, ACLBLAS_OP_C, 5, 3, 0, 2, 1);
    kZero.alpha = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    auto unchanged = alphaZero;
    unchanged.beta = {1.0f, 0.0f};
    auto clear = kZero;
    clear.beta = {0.0f, 0.0f};
    clear.nanC = true;
    RunComplexGroups(
        handle_, {MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_N, 3, 4, 5, 0),
                  MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_N, 0, 4, 5, 2, 1), alphaZero,
                  MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_C, 3, 0, 5, 1, 2), kZero, unchanged, clear,
                  MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_C, 5, 3, 7, 2, 1)});
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64BetaZeroDoesNotReadOldC)
{
    auto direct = MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_C, 3, 5, 7, 2, 2);
    direct.beta = {0.0f, -0.0f};
    direct.nanC = true;
    auto general = MakeComplexGroup(ACLBLAS_OP_T, ACLBLAS_OP_C, 17, 19, 33, 2, 1);
    general.beta = {0.0f, 0.0f};
    general.nanC = true;
    RunComplexGroups(handle_, {direct, general});
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64UserWorkspaceFailurePreservesCompletedGroups)
{
    DeviceBuffer workspace(64);
    struct OwnedHandle {
        aclblasHandle_t value = nullptr;
        ~OwnedHandle()
        {
            if (value != nullptr) {
                (void)aclblasDestroy(value);
            }
        }
    } owned;
    ASSERT_EQ(aclblasCreate(&owned.value), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclblasSetStream(owned.value, stream_), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(aclblasSetWorkspace(owned.value, workspace.ptr(), workspace.size()), ACLBLAS_STATUS_SUCCESS);
    auto direct = MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_N, 3, 5, 7, 2, 1);
    auto general = MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_T, 17, 19, 33, 2, 1);
    // The direct first group needs no scratch. The later general group cannot
    // fit its planar matrices/products into 64 bytes. Its C stays untouched;
    // the first group must be completed once, without replay on failure.
    RunComplexGroups(owned.value, {direct, general, direct}, ACLBLAS_STATUS_ALLOC_FAILED, 1);
    RunComplexGroups(owned.value, {direct});
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64EmptyCallsAndOffsetOverflow)
{
    EXPECT_EQ(
        aclblasGemmGroupedBatchedEx(
            handle_, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ACL_COMPLEX64, nullptr, nullptr,
            ACL_COMPLEX64, nullptr, nullptr, nullptr, ACL_COMPLEX64, nullptr, 0, nullptr, ACLBLAS_COMPUTE_32F),
        ACLBLAS_STATUS_SUCCESS);
    ComplexGroupArrays empty({MakeComplexGroup(ACLBLAS_OP_C, ACLBLAS_OP_T, 3, 5, 7, 0)});
    EXPECT_EQ(empty.Invoke(handle_, nullptr, nullptr, nullptr), ACLBLAS_STATUS_SUCCESS);
    auto g = MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_N, 0, 0, 0, std::numeric_limits<int>::max());
    ComplexGroupArrays overflow({g, g, g});
    // No table is dereferenced: the total offset is rejected before dispatch.
    const void* unused = nullptr;
    void* unusedC = nullptr;
    EXPECT_EQ(overflow.Invoke(handle_, &unused, &unused, &unusedC), ACLBLAS_STATUS_INVALID_VALUE);
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64RejectsMixedTypesAndCompute)
{
    ComplexGroupArrays args({MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_N, 3, 5, 7)});
    for (auto compute : {ACLBLAS_COMPUTE_16F, ACLBLAS_COMPUTE_64F}) {
        EXPECT_EQ(
            args.Invoke(handle_, nullptr, nullptr, nullptr, ACL_COMPLEX64, ACL_COMPLEX64, ACL_COMPLEX64, compute),
            ACLBLAS_STATUS_NOT_SUPPORTED);
    }
    EXPECT_EQ(
        args.Invoke(handle_, nullptr, nullptr, nullptr, ACL_FLOAT, ACL_COMPLEX64, ACL_COMPLEX64),
        ACLBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(
        args.Invoke(handle_, nullptr, nullptr, nullptr, ACL_COMPLEX64, ACL_FLOAT, ACL_COMPLEX64),
        ACLBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(
        args.Invoke(handle_, nullptr, nullptr, nullptr, ACL_COMPLEX64, ACL_COMPLEX64, ACL_FLOAT),
        ACLBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(args.Invoke(nullptr, nullptr, nullptr, nullptr), ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(GemmGroupedBatchedExTestComplex64, Complex64ValidatesEveryGroupBeforeDispatch)
{
    const auto first = MakeComplexGroup(ACLBLAS_OP_N, ACLBLAS_OP_N, 3, 5, 7);
    const void* unused = nullptr;
    void* unusedC = nullptr;
    // If group 0 were dispatched before validating group 1, these Host tables
    // would be invalid device inputs. Every error must be found on Host first.
    ComplexGroupArrays args({first, first});
    for (auto* operation : {&args.transa[1], &args.transb[1]}) {
        const auto valid = *operation;
        *operation = static_cast<aclblasOperation_t>(-1);
        EXPECT_EQ(args.Invoke(handle_, &unused, &unused, &unusedC), ACLBLAS_STATUS_INVALID_ENUM);
        *operation = valid;
    }
    for (auto* dimension : {&args.m[1], &args.n[1], &args.k[1], &args.batch[1]}) {
        const int valid = *dimension;
        *dimension = -1;
        EXPECT_EQ(args.Invoke(handle_, &unused, &unused, &unusedC), ACLBLAS_STATUS_INVALID_VALUE);
        *dimension = valid;
    }
    for (auto* ld : {&args.lda[1], &args.ldb[1], &args.ldc[1]}) {
        const int valid = *ld;
        *ld = 1;
        EXPECT_EQ(args.Invoke(handle_, &unused, &unused, &unusedC), ACLBLAS_STATUS_INVALID_VALUE);
        *ld = valid;
    }
    args = ComplexGroupArrays({first});
    EXPECT_EQ(args.Invoke(handle_, nullptr, &unused, &unusedC), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(args.Invoke(handle_, &unused, nullptr, &unusedC), ACLBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(args.Invoke(handle_, &unused, &unused, nullptr), ACLBLAS_STATUS_INVALID_VALUE);
}

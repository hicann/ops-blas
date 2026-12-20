/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "csyrk3m_ex_kernel.h"

using namespace AscendC;

namespace {
constexpr uint32_t CSYRK3M_EX_THREADS = 256;
constexpr uint32_t CSYRK3M_EX_FAST_THREADS = 512;

struct Csyrk3mExValue {
    float real;
    float imag;
};

__simt_callee__ __aicore__ inline Csyrk3mExValue Csyrk3mExLoadLogical(
    __gm__ uint8_t* a, uint32_t logicalRow, uint32_t inner, uint32_t lda, bool transposed, bool isInt8)
{
    const uint64_t phys = transposed ? static_cast<uint64_t>(inner) + static_cast<uint64_t>(logicalRow) * lda :
                                       static_cast<uint64_t>(inner) * lda + logicalRow;
    if (isInt8) {
        const int8_t real = static_cast<int8_t>(a[2U * phys]);
        const int8_t imag = static_cast<int8_t>(a[2U * phys + 1U]);
        return {static_cast<float>(real), static_cast<float>(imag)};
    }
    const __gm__ float* values = reinterpret_cast<__gm__ float*>(a);
    return {values[2U * phys], values[2U * phys + 1U]};
}

__simt_callee__ __aicore__ inline bool Csyrk3mExUnsafe(float value)
{
    union {
        float value;
        uint32_t bits;
    } representation{value};
    const uint32_t absolute = representation.bits & 0x7fffffffu;
    return absolute >= 0x7f800000u || (absolute != 0U && absolute < 0x00800000u) || absolute > 0x5f800000u;
}

__simt_callee__ __aicore__ inline bool Csyrk3mExLargeScalar(float value)
{
    const float magnitude = value < 0.0f ? -value : value;
    return magnitude >= 1000.0f;
}

__simt_callee__ __aicore__ inline bool Csyrk3mExHasLargeScalar(const Csyrk3mExDirectTilingData& t)
{
    return Csyrk3mExLargeScalar(t.alphaReal) || Csyrk3mExLargeScalar(t.alphaImag) || Csyrk3mExLargeScalar(t.betaReal) ||
           Csyrk3mExLargeScalar(t.betaImag);
}

__simt_callee__ __aicore__ inline uint32_t Csyrk3mExScalarUnsafe(const Csyrk3mExDirectTilingData& t)
{
    return Csyrk3mExUnsafe(t.alphaReal) | Csyrk3mExUnsafe(t.alphaImag) | Csyrk3mExUnsafe(t.betaReal) |
           Csyrk3mExUnsafe(t.betaImag);
}

__simt_callee__ __aicore__ inline void Csyrk3mExReference(
    __gm__ uint8_t* a, __gm__ float* c, uint32_t row, uint32_t col, uint32_t k, uint32_t lda, uint32_t ldc,
    bool transposed, bool isInt8, const Csyrk3mExDirectTilingData& t)
{
    float sumReal = 0.0f;
    float sumImag = 0.0f;
    if (!t.skipProduct) {
        for (uint32_t inner = 0; inner < k; ++inner) {
            const Csyrk3mExValue x = Csyrk3mExLoadLogical(a, row, inner, lda, transposed, isInt8);
            const Csyrk3mExValue y = Csyrk3mExLoadLogical(a, col, inner, lda, transposed, isInt8);
            volatile float realProduct1 = x.real * y.real;
            volatile float realProduct2 = x.imag * y.imag;
            volatile float imagProduct1 = x.real * y.imag;
            volatile float imagProduct2 = x.imag * y.real;
            volatile float realTerm = realProduct1 - realProduct2;
            volatile float imagTerm = imagProduct1 + imagProduct2;
            sumReal = sumReal + realTerm;
            sumImag = sumImag + imagTerm;
        }
    }
    volatile float alphaProduct1 = t.alphaReal * sumReal;
    volatile float alphaProduct2 = t.alphaImag * sumImag;
    volatile float alphaImagProduct1 = t.alphaReal * sumImag;
    volatile float alphaImagProduct2 = t.alphaImag * sumReal;
    float real = t.skipProduct ? 0.0f : static_cast<float>(alphaProduct1 - alphaProduct2);
    float imag = t.skipProduct ? 0.0f : static_cast<float>(alphaImagProduct1 + alphaImagProduct2);
    const uint64_t offset = (static_cast<uint64_t>(col) * ldc + row) * 2U;
    if (!t.zeroBeta) {
        const float oldReal = c[offset];
        const float oldImag = c[offset + 1U];
        if (t.betaReal == 1.0f && t.betaImag == 0.0f) {
            real += oldReal;
            imag += oldImag;
        } else {
            volatile float betaProduct1 = t.betaReal * oldReal;
            volatile float betaProduct2 = t.betaImag * oldImag;
            volatile float betaImagProduct1 = t.betaReal * oldImag;
            volatile float betaImagProduct2 = t.betaImag * oldReal;
            real += betaProduct1 - betaProduct2;
            imag += betaImagProduct1 + betaImagProduct2;
        }
    }
    c[offset] = real;
    c[offset + 1U] = imag;
}

__simt_callee__ __aicore__ inline void Csyrk3mExAccumulate(
    __gm__ uint8_t* a, uint32_t row, uint32_t col, uint32_t inner, const Csyrk3mExDirectTilingData& t, bool transposed,
    bool isInt8, uint32_t& unsafe, float& sumReal, float& sumImag, float& correctionReal, float& correctionImag)
{
    const Csyrk3mExValue x = Csyrk3mExLoadLogical(a, row, inner, t.lda, transposed, isInt8);
    const Csyrk3mExValue y = Csyrk3mExLoadLogical(a, col, inner, t.lda, transposed, isInt8);
    unsafe |= Csyrk3mExUnsafe(x.real) | Csyrk3mExUnsafe(x.imag) | Csyrk3mExUnsafe(y.real) | Csyrk3mExUnsafe(y.imag);
    const bool cancellation = x.real == x.imag && y.real == y.imag;
    const float valueReal = (cancellation ? 0.0f : x.real * y.real - x.imag * y.imag) - correctionReal;
    const float valueImag =
        (cancellation ? 2.0f * x.real * y.real : x.real * y.imag + x.imag * y.real) - correctionImag;
    const float nextReal = sumReal + valueReal;
    const float nextImag = sumImag + valueImag;
    correctionReal = (nextReal - sumReal) - valueReal;
    correctionImag = (nextImag - sumImag) - valueImag;
    sumReal = nextReal;
    sumImag = nextImag;
}

__simt_callee__ __aicore__ inline void Csyrk3mExFinish(
    __gm__ uint8_t* a, __gm__ float* c, uint32_t row, uint32_t col, const Csyrk3mExDirectTilingData& t,
    bool needsReference, float sumReal, float sumImag)
{
    if (needsReference) {
        Csyrk3mExReference(a, c, row, col, t.k, t.lda, t.ldc, t.transposed != 0U, t.isInt8 != 0U, t);
        return;
    }
    float real = t.skipProduct ? 0.0f : t.alphaReal * sumReal - t.alphaImag * sumImag;
    float imag = t.skipProduct ? 0.0f : t.alphaReal * sumImag + t.alphaImag * sumReal;
    const uint64_t offset = (static_cast<uint64_t>(col) * t.ldc + row) * 2U;
    if (!t.zeroBeta) {
        const float oldReal = c[offset];
        const float oldImag = c[offset + 1U];
        if (t.betaReal == 1.0f && t.betaImag == 0.0f) {
            real += oldReal;
            imag += oldImag;
        } else {
            real += t.betaReal * oldReal - t.betaImag * oldImag;
            imag += t.betaReal * oldImag + t.betaImag * oldReal;
        }
    }
    if (!__builtin_isfinite(real) || !__builtin_isfinite(imag)) {
        Csyrk3mExReference(a, c, row, col, t.k, t.lda, t.ldc, t.transposed != 0U, t.isInt8 != 0U, t);
        return;
    }
    c[offset] = real;
    c[offset + 1U] = imag;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(CSYRK3M_EX_THREADS) inline void Csyrk3mExDirectVf(
    __gm__ uint8_t* a, __gm__ float* c, Csyrk3mExDirectTilingData t, uint32_t core, uint32_t cores)
{
    const bool upper = t.upper != 0U;
    const bool transposed = t.transposed != 0U;
    const bool isInt8 = t.isInt8 != 0U;
    for (uint32_t col = core; col < t.n; col += cores) {
        const uint32_t begin = upper ? 0U : col;
        const uint32_t end = upper ? col + 1U : t.n;
        for (uint32_t row = begin + threadIdx.x; row < end; row += blockDim.x) {
            uint32_t unsafe = Csyrk3mExScalarUnsafe(t);
            if (Csyrk3mExHasLargeScalar(t) || (t.betaReal == 1.0f && t.betaImag == 0.0f)) {
                Csyrk3mExReference(a, c, row, col, t.k, t.lda, t.ldc, transposed, isInt8, t);
                continue;
            }
            float sumReal = 0.0f;
            float sumImag = 0.0f;
            float correctionReal = 0.0f;
            float correctionImag = 0.0f;
            if (!t.skipProduct) {
                for (uint32_t inner = 0; inner < t.k; ++inner) {
                    Csyrk3mExAccumulate(
                        a, row, col, inner, t, transposed, isInt8, unsafe, sumReal, sumImag, correctionReal,
                        correctionImag);
                }
            }
            Csyrk3mExFinish(a, c, row, col, t, unsafe != 0U, sumReal, sumImag);
        }
    }
}

__simt_callee__ __aicore__ inline void Csyrk3mExFastProduct(
    __gm__ uint8_t* a, uint32_t row, uint32_t col, const Csyrk3mExDirectTilingData& t, uint32_t rowLanes,
    uint32_t& unsafe, float& sumReal, float& sumImag)
{
    const bool transposed = t.transposed != 0U;
    const bool isInt8 = t.isInt8 != 0U;
    const uint32_t lane = threadIdx.x % 32U;
    const uint32_t kLanes = 32U / rowLanes;
    float correctionReal = 0.0f;
    float correctionImag = 0.0f;
    if (!t.skipProduct) {
        for (uint32_t inner = lane / rowLanes; inner < t.k; inner += kLanes) {
            Csyrk3mExAccumulate(
                a, row, col, inner, t, transposed, isInt8, unsafe, sumReal, sumImag, correctionReal, correctionImag);
        }
    }
    for (uint32_t step = 16U; step >= rowLanes; step >>= 1U) {
        unsafe |= asc_shfl_down(unsafe, step, 32U);
        sumReal += asc_shfl_down(sumReal, step, 32U);
        sumImag += asc_shfl_down(sumImag, step, 32U);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(CSYRK3M_EX_FAST_THREADS) inline void Csyrk3mExFastDirectVf(
    __gm__ uint8_t* a, __gm__ float* c, Csyrk3mExDirectTilingData t, uint32_t core, uint32_t cores)
{
    const uint32_t lane = threadIdx.x % 32U;
    const uint32_t warps = blockDim.x / 32U;
    const uint32_t rowLanes = t.transposed == 0U && t.n >= 64U ? 4U : 1U;
    const uint32_t rowGroups = (t.n + rowLanes - 1U) / rowLanes;
    for (uint32_t index = core * warps + threadIdx.x / 32U; index < rowGroups * t.n; index += cores * warps) {
        const uint32_t row = index % rowGroups * rowLanes + lane % rowLanes;
        const uint32_t col = index / rowGroups;
        if (row >= t.n || (t.upper != 0U && row > col) || (t.upper == 0U && row < col)) {
            continue;
        }
        uint32_t unsafe = Csyrk3mExScalarUnsafe(t);
        float sumReal = 0.0f;
        float sumImag = 0.0f;
        Csyrk3mExFastProduct(a, row, col, t, rowLanes, unsafe, sumReal, sumImag);
        if (lane >= rowLanes) {
            continue;
        }
        Csyrk3mExFinish(a, c, row, col, t, unsafe != 0U || Csyrk3mExHasLargeScalar(t), sumReal, sumImag);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(CSYRK3M_EX_THREADS) inline void Csyrk3mExPrepareVf(
    __gm__ uint8_t* packedA, __gm__ float* complexA, uint32_t rows, uint32_t cols, uint32_t lda, uint32_t outLdc,
    uint32_t core, uint32_t cores)
{
    const uint64_t total = static_cast<uint64_t>(rows) * cols;
    for (uint64_t index = static_cast<uint64_t>(core) * blockDim.x + threadIdx.x; index < total;
         index += static_cast<uint64_t>(cores) * blockDim.x) {
        const uint32_t col = static_cast<uint32_t>(index / rows);
        const uint32_t row = static_cast<uint32_t>(index - static_cast<uint64_t>(col) * rows);
        const uint64_t source = static_cast<uint64_t>(col) * lda + row;
        const int8_t real = static_cast<int8_t>(packedA[2U * source]);
        const int8_t imag = static_cast<int8_t>(packedA[2U * source + 1U]);
        const uint64_t destination = (static_cast<uint64_t>(col) * outLdc + row) * 2U;
        complexA[destination] = static_cast<float>(real);
        complexA[destination + 1U] = static_cast<float>(imag);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(CSYRK3M_EX_THREADS) inline void Csyrk3mExCombineVf(
    __gm__ float* product, __gm__ float* c, Csyrk3mExCombineTilingData t, uint32_t core, uint32_t cores)
{
    const bool upper = t.upper != 0U;
    for (uint32_t col = core; col < t.n; col += cores) {
        const uint32_t begin = upper ? 0U : col;
        const uint32_t end = upper ? col + 1U : t.n;
        for (uint32_t row = begin + threadIdx.x; row < end; row += blockDim.x) {
            const uint64_t destination = (static_cast<uint64_t>(col) * t.ldc + row) * 2U;
            const uint64_t source = (static_cast<uint64_t>(col) * t.n + row) * 2U;
            float real = t.skipProduct ? 0.0f : product[source];
            float imag = t.skipProduct ? 0.0f : product[source + 1U];
            if (!t.zeroBeta) {
                const float oldReal = c[destination];
                const float oldImag = c[destination + 1U];
                if (t.betaReal == 1.0f && t.betaImag == 0.0f) {
                    real += oldReal;
                    imag += oldImag;
                } else {
                    real += t.betaReal * oldReal - t.betaImag * oldImag;
                    imag += t.betaReal * oldImag + t.betaImag * oldReal;
                }
            }
            c[destination] = real;
            c[destination + 1U] = imag;
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void csyrk3m_ex_prepare_kernel(
    GM_ADDR packedA, GM_ADDR complexA, Csyrk3mExPrepareTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Csyrk3mExPrepareVf>(
        dim3{CSYRK3M_EX_THREADS, 1, 1}, packedA, reinterpret_cast<__gm__ float*>(complexA), tiling.rows, tiling.cols,
        tiling.lda, tiling.outLdc, GetBlockIdx(), GetBlockNum());
}

aclError csyrk3m_ex_prepare_kernel_do(
    GM_ADDR packedA, GM_ADDR complexA, const Csyrk3mExPrepareTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk3m_ex_prepare_kernel<<<numBlocks, nullptr, stream>>>(packedA, complexA, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void csyrk3m_ex_direct_kernel(GM_ADDR a, GM_ADDR c, Csyrk3mExDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Csyrk3mExDirectVf>(
        dim3{CSYRK3M_EX_THREADS, 1, 1}, a, reinterpret_cast<__gm__ float*>(c), tiling, GetBlockIdx(), GetBlockNum());
}

aclError csyrk3m_ex_direct_kernel_do(
    GM_ADDR a, GM_ADDR c, const Csyrk3mExDirectTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk3m_ex_direct_kernel<<<numBlocks, nullptr, stream>>>(a, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void csyrk3m_ex_fast_direct_kernel(
    GM_ADDR a, GM_ADDR c, Csyrk3mExDirectTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Csyrk3mExFastDirectVf>(
        dim3{CSYRK3M_EX_FAST_THREADS, 1, 1}, a, reinterpret_cast<__gm__ float*>(c), tiling, GetBlockIdx(),
        GetBlockNum());
}

aclError csyrk3m_ex_fast_direct_kernel_do(
    GM_ADDR a, GM_ADDR c, const Csyrk3mExDirectTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk3m_ex_fast_direct_kernel<<<numBlocks, nullptr, stream>>>(a, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" __global__ __aicore__ void csyrk3m_ex_combine_kernel(
    GM_ADDR product, GM_ADDR c, Csyrk3mExCombineTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    asc_vf_call<Csyrk3mExCombineVf>(
        dim3{CSYRK3M_EX_THREADS, 1, 1}, reinterpret_cast<__gm__ float*>(product), reinterpret_cast<__gm__ float*>(c),
        tiling, GetBlockIdx(), GetBlockNum());
}

aclError csyrk3m_ex_combine_kernel_do(
    GM_ADDR product, GM_ADDR c, const Csyrk3mExCombineTilingData& tiling, uint32_t numBlocks, void* stream)
{
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    csyrk3m_ex_combine_kernel<<<numBlocks, nullptr, stream>>>(product, c, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

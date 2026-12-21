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
 * \file gemv_batched_n_tiny_raw_kernel.cpp
 * \brief Zero-TPipe raw CCE Trans=N kernels (N1TinyRaw and NSmallTight1DRaw) for arch22 aclblasGemvBatched.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

GEMV_INLINE void ComputeCoreBatchRange(
    uint32_t blockIdx, uint32_t batchCount, uint32_t usedCoreNum, uint32_t& bBegin, uint32_t& bEnd)
{
    const uint64_t coreNum = static_cast<uint64_t>(usedCoreNum);
    bBegin = static_cast<uint32_t>(SafeDivU64Common(static_cast<uint64_t>(blockIdx) * batchCount, coreNum));
    bEnd = static_cast<uint32_t>(SafeDivU64Common(static_cast<uint64_t>(blockIdx + 1U) * batchCount, coreNum));
}

// ============================================================================
// Ultra-Lean Zero-TPipe 2-Half Overlapped Kernel for Tiny n==1 Strided-Y (m<=32, cntB<=8, beta==0)
// - Eliminates TPipe scalar init (~1.5 us) and overlaps MTE2(half 1) with MTE3(half 0)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedN1TinyRawKernel {
public:
    GEMV_INLINE static void Process(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCoreNum = tiling.usedCoreNum;
            const uint32_t m = tiling.m;
            if (bid >= usedCoreNum || usedCoreNum == 0U || m == 0U || m > kMaxM || tiling.batchCount == 0U) {
                return;
            }
            uint32_t bBegin = 0U;
            uint32_t bEnd = 0U;
            ComputeCoreBatchRange(bid, tiling.batchCount, usedCoreNum, bBegin, bEnd);
            if (bBegin >= bEnd || (bEnd - bBegin) > kMaxB) {
                return;
            }
            // Invalidate scalar L1 DCache once so direct L2-cached scalar loads fetch fresh pointers and x[0] values.
            dcci(reinterpret_cast<__gm__ void*>(aArray), ENTIRE_DATA_CACHE, CACHELINE_OUT);
            RunTwoHalves(aArray, xArray, yArray, tiling, bBegin, bEnd - bBegin);
        }
    }

private:
    static constexpr uint32_t kMaxB = 8U;
    static constexpr uint32_t kMaxM = 32U;
    static constexpr uint32_t kRowStride = 64U;
    static constexpr uint8_t kVecRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
    static constexpr uint8_t kHalfRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE / PAIR_FACTOR);
    static constexpr uint64_t kMaskAll = 0xFFFFFFFFFFFFFFFFULL;

    static constexpr uintptr_t kUbXIn = 0U;
    static constexpr uintptr_t kUbX32 = kUbXIn + PING_PONG_SLOTS * ALIGN_BYTES;
    static constexpr uintptr_t kUbBrcb = kUbX32 + PING_PONG_SLOTS * ALIGN_BYTES;
    static constexpr uintptr_t kUbAIn = kUbBrcb + static_cast<uintptr_t>(kMaxB) * ALIGN_BYTES;
    static constexpr uintptr_t kUbA32 = kUbAIn + static_cast<uintptr_t>(kMaxB) * kRowStride * F32_BYTES;
    static constexpr uintptr_t kUbYUb = kUbA32 + static_cast<uintptr_t>(kMaxB) * kRowStride * F32_BYTES;
    static constexpr uintptr_t kUbYScr = kUbYUb + static_cast<uintptr_t>(kMaxB) * kRowStride * F32_BYTES;

    template <typename T>
    GEMV_INLINE static __ubuf__ T* UbPtr(uintptr_t byteOff)
    {
        return reinterpret_cast<__ubuf__ T*>(byteOff);
    }

    GEMV_INLINE static void RunTwoHalves(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, uint32_t bBegin,
        uint32_t cntB)
    {
        if ASCEND_IS_AIV {
            const uint32_t m = tiling.m;
            const uint32_t c0 = (cntB > 1U) ? (cntB / PAIR_FACTOR) : 1U;
            const uint32_t c1 = cntB - c0;
            const uint32_t aBytes = m * static_cast<uint32_t>(sizeof(TIn));
            const uint64_t yGap64 = (static_cast<uint64_t>(tiling.incy) - 1ULL) * static_cast<uint64_t>(sizeof(TOut));
            const uint32_t yGapBytes = static_cast<uint32_t>(yGap64);
            const uint64_t mMask = (1ULL << m) - 1ULL;
            const uint8_t brcbYReps = static_cast<uint8_t>((m + BLK_F32_MASK) / BLK_F32_ELEMS);
            const float alpha = tiling.alpha;

            __gm__ const uint64_t* aArrGm = reinterpret_cast<__gm__ const uint64_t*>(aArray) + bBegin;
            __gm__ const uint64_t* xArrGm = reinterpret_cast<__gm__ const uint64_t*>(xArray) + bBegin;
            __gm__ const uint64_t* yArrGm = reinterpret_cast<__gm__ const uint64_t*>(yArray) + bBegin;

            IssueHalfAMte(0U, c0, aBytes, aArrGm);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (c1 > 0U) {
                IssueHalfAMte(c0, c1, aBytes, aArrGm);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }

            // Overlap single-element scalar x loads with in-flight A MTE2 bursts (eliminates tiny X DMAs and vgather).
            LoadScalarXHalf(0U, 0U, c0, xArrGm);
            if (c1 > 0U) {
                LoadScalarXHalf(1U, c0, c1, xArrGm);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);

            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ComputeAndStoreHalf(0U, 0U, c0, m, mMask, brcbYReps, alpha, yArrGm, yGapBytes, EVENT_ID0);
            if (c1 > 0U) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                ComputeAndStoreHalf(1U, c0, c1, m, mMask, brcbYReps, alpha, yArrGm, yGapBytes, EVENT_ID1);
            }
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        }
    }

    GEMV_INLINE static void IssueHalfAMte(uint32_t bOff, uint32_t cnt, uint32_t aBytes, __gm__ const uint64_t* aArrGm)
    {
        if ASCEND_IS_AIV {
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uint32_t idx = bOff + i;
                const uintptr_t aUb =
                    kUbAIn + static_cast<uintptr_t>(idx) * kRowStride * static_cast<uintptr_t>(sizeof(TIn));
                copy_gm_to_ubuf_align_b16(
                    UbPtr<void>(aUb), reinterpret_cast<__gm__ void*>(aArrGm[idx]), 0, 1, aBytes, 0, 0, 0, 0);
            }
        }
    }

    GEMV_INLINE static void LoadScalarXHalf(
        uint32_t halfIdx, uint32_t bOff, uint32_t cnt, __gm__ const uint64_t* xArrGm)
    {
        if ASCEND_IS_AIV {
            if constexpr (std::is_same<TIn, float>::value) {
                __ubuf__ uint32_t* xDst = UbPtr<uint32_t>(kUbX32 + static_cast<uintptr_t>(halfIdx) * ALIGN_BYTES);
                for (uint32_t i = 0U; i < cnt; ++i) {
                    xDst[i] = *reinterpret_cast<__gm__ const uint32_t*>(xArrGm[bOff + i]);
                }
            } else {
                __ubuf__ uint16_t* xDst = UbPtr<uint16_t>(kUbXIn + static_cast<uintptr_t>(halfIdx) * ALIGN_BYTES);
                for (uint32_t i = 0U; i < cnt; ++i) {
                    xDst[i] = *reinterpret_cast<__gm__ const uint16_t*>(xArrGm[bOff + i]);
                }
            }
        }
    }

    GEMV_INLINE static __ubuf__ float* ScaleHalfRows(
        uint32_t halfIdx, uint32_t bOff, uint32_t cnt, uint64_t mMask, float alpha)
    {
        __ubuf__ float* aSrc = nullptr;
        if ASCEND_IS_AIV {
            const uint64_t cMask = (1ULL << cnt) - 1ULL;
            __ubuf__ float* x32 = UbPtr<float>(kUbX32 + static_cast<uintptr_t>(halfIdx) * ALIGN_BYTES);

            set_mask_norm();
            if constexpr (std::is_same<TIn, float>::value) {
                aSrc = UbPtr<float>(kUbAIn + static_cast<uintptr_t>(bOff) * kRowStride * F32_BYTES);
            } else {
                set_vector_mask(0ULL, cMask);
                __ubuf__ TIn* xIn = UbPtr<TIn>(kUbXIn + static_cast<uintptr_t>(halfIdx) * ALIGN_BYTES);
                if constexpr (std::is_same<TIn, half>::value) {
                    vconv_f162f32(x32, xIn, 1, 1, 1, kVecRepBlks, kHalfRepBlks);
                } else {
                    vconv_bf162f32(x32, xIn, 1, 1, 1, kVecRepBlks, kHalfRepBlks);
                }
                set_vector_mask(0ULL, mMask);
                aSrc = UbPtr<float>(kUbA32 + static_cast<uintptr_t>(bOff) * kRowStride * F32_BYTES);
                __ubuf__ TIn* aIn = UbPtr<TIn>(kUbAIn + static_cast<uintptr_t>(bOff) * kRowStride * F16_BYTES);
                if constexpr (std::is_same<TIn, half>::value) {
                    vconv_f162f32(aSrc, aIn, static_cast<uint8_t>(cnt), 1, 1, kVecRepBlks, kHalfRepBlks);
                } else {
                    vconv_bf162f32(aSrc, aIn, static_cast<uint8_t>(cnt), 1, 1, kVecRepBlks, kHalfRepBlks);
                }
                pipe_barrier(PIPE_V);
            }
            set_vector_mask(kMaskAll, kMaskAll);
            vbrcb(UbPtr<uint32_t>(kUbBrcb), reinterpret_cast<__ubuf__ uint32_t*>(x32), 1, kVecRepBlks, 1);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, mMask);
            vmul(aSrc, aSrc, UbPtr<float>(kUbBrcb), static_cast<uint8_t>(cnt), 1, 1, 0, kVecRepBlks, kVecRepBlks, 1);
            pipe_barrier(PIPE_V);
            if (alpha != 1.0F) {
                vmuls(aSrc, aSrc, alpha, static_cast<uint8_t>(cnt), 1, 1, kVecRepBlks, kVecRepBlks);
                pipe_barrier(PIPE_V);
            }
        }
        return aSrc;
    }

    GEMV_INLINE static void StoreHalfYF32(
        __ubuf__ float* aSrc, uint32_t bOff, uint32_t cnt, uint32_t m, uint8_t brcbYReps, __gm__ const uint64_t* yArrGm,
        uint32_t yGapBytes, event_t evMte3)
    {
        if ASCEND_IS_AIV {
            set_vector_mask(kMaskAll, kMaskAll);
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uintptr_t yScr = kUbYScr + static_cast<uintptr_t>(bOff + i) * kRowStride * ALIGN_BYTES;
                vbrcb(
                    UbPtr<uint32_t>(yScr), reinterpret_cast<__ubuf__ uint32_t*>(aSrc + i * kRowStride), 1, kVecRepBlks,
                    brcbYReps);
            }
            set_flag(PIPE_V, PIPE_MTE3, evMte3);
            wait_flag(PIPE_V, PIPE_MTE3, evMte3);
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uintptr_t yScr = kUbYScr + static_cast<uintptr_t>(bOff + i) * kRowStride * ALIGN_BYTES;
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yArrGm[bOff + i]), UbPtr<void>(yScr), 0, static_cast<uint16_t>(m),
                    F32_BYTES, 0, 0, 0, yGapBytes);
            }
        }
    }

    GEMV_INLINE static void StoreHalfY16(
        __ubuf__ float* aSrc, uint32_t bOff, uint32_t cnt, uint32_t m, uint8_t brcbYReps, __gm__ const uint64_t* yArrGm,
        uint32_t yGapBytes, event_t evMte3)
    {
        if ASCEND_IS_AIV {
            __ubuf__ TOut* yUb = UbPtr<TOut>(kUbYUb + static_cast<uintptr_t>(bOff) * kRowStride * F16_BYTES);
            if constexpr (std::is_same<TOut, half>::value) {
                vconv_f322f16(yUb, aSrc, static_cast<uint8_t>(cnt), 1, 1, kHalfRepBlks, kVecRepBlks);
            } else {
                vconv_f322bf16r(yUb, aSrc, static_cast<uint8_t>(cnt), 1, 1, kHalfRepBlks, kVecRepBlks);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(kMaskAll, kMaskAll);
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uintptr_t yScr = kUbYScr + static_cast<uintptr_t>(bOff + i) * kRowStride * ALIGN_BYTES;
                vbrcb(
                    UbPtr<uint16_t>(yScr), reinterpret_cast<__ubuf__ uint16_t*>(yUb + i * kRowStride), 1, kVecRepBlks,
                    brcbYReps);
            }
            set_flag(PIPE_V, PIPE_MTE3, evMte3);
            wait_flag(PIPE_V, PIPE_MTE3, evMte3);
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uintptr_t yScr = kUbYScr + static_cast<uintptr_t>(bOff + i) * kRowStride * ALIGN_BYTES;
                copy_ubuf_to_gm_align_b16(
                    reinterpret_cast<__gm__ void*>(yArrGm[bOff + i]), UbPtr<void>(yScr), 0, static_cast<uint16_t>(m),
                    F16_BYTES, 0, 0, 0, yGapBytes);
            }
        }
    }

    GEMV_INLINE static void ComputeAndStoreHalf(
        uint32_t halfIdx, uint32_t bOff, uint32_t cnt, uint32_t m, uint64_t mMask, uint8_t brcbYReps, float alpha,
        __gm__ const uint64_t* yArrGm, uint32_t yGapBytes, event_t evMte3)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* aSrc = ScaleHalfRows(halfIdx, bOff, cnt, mMask, alpha);
            if constexpr (std::is_same<TOut, float>::value) {
                StoreHalfYF32(aSrc, bOff, cnt, m, brcbYReps, yArrGm, yGapBytes, evMte3);
            } else {
                StoreHalfY16(aSrc, bOff, cnt, m, brcbYReps, yArrGm, yGapBytes, evMte3);
            }
        }
    }
};

inline bool CanUseN1TinyRawHost(const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kMaxM = 32U;
    constexpr uint32_t kMaxB = 8U;
    if (tiling.usedCoreNum == 0U || tiling.batchCount == 0U || tiling.tilesPerBatch != 1U || tiling.n != 1U ||
        tiling.m == 0U || tiling.m > kMaxM || tiling.beta != 0.0F ||
        tiling.incy <= static_cast<int32_t>(SMALL_STRIDE_MAX_I64)) {
        return false;
    }
    const uint32_t maxB = (tiling.batchCount + tiling.usedCoreNum - 1U) / tiling.usedCoreNum;
    const uint64_t outBytes = (tiling.dtype == GEMV_BATCHED_DTYPE_HSH || tiling.dtype == GEMV_BATCHED_DTYPE_TST) ?
                                  static_cast<uint64_t>(F16_BYTES) :
                                  static_cast<uint64_t>(F32_BYTES);
    const uint64_t yGapBytes = (static_cast<uint64_t>(tiling.incy) - 1ULL) * outBytes;
    return (maxB <= kMaxB) && (yGapBytes <= UINT32_MAX_U64);
}

// ============================================================================
// Zero-TPipe 1D-Aligned 8-Phase Raw CCE Kernel for Small Odd-Tight OP_N
// (lda == m, m <= 256, n <= 256, bc <= 4, |incx| <= 16, |incy| <= 16, all 5 dtypes)
// - Eliminates fragmented 2D DataCopyPad transfers and cross-core cold-L2 contention
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSmallTight1DRawKernel {
public:
    GEMV_INLINE static void Process(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            const uint32_t m = tiling.m;
            const uint32_t n = tiling.n;
            if (bid >= tiling.batchCount || m == 0U || m > kMaxM || n == 0U || n > kMaxN) {
                return;
            }
            IssuePtrLoadsAndInitAcc(aArray, xArray, yArray, bid, m);
            SmallTightCfg cfg;
            BuildSmallTightCfg(tiling, cfg);
            IssueInitialLoadsAndGatherX(cfg);
            RunAChunkLoop(cfg);
            ReducePhasesAndScaleAlpha(cfg);
            bool yWinWaited = false;
            if (!cfg.betaZero) {
                AddBetaY(cfg);
                yWinWaited = true;
            }
            CastAndStoreY(cfg, yWinWaited);
        }
    }

private:
    static constexpr uint32_t kMaxM = 256U;
    static constexpr uint32_t kMaxN = 256U;
    static constexpr uint32_t kPhaseStride = 264U;
    static constexpr uintptr_t kPhaseStrideBytes = static_cast<uintptr_t>(kPhaseStride) * F32_BYTES;
    static constexpr uint32_t kChunkElemsF32 = 35840U;
    static constexpr uint32_t kChunkElemsF16 = 16320U;
    static constexpr uint32_t kChunkElems = std::is_same<TIn, float>::value ? kChunkElemsF32 : kChunkElemsF16;
    static constexpr uint32_t kEvenPeriod4 = 4U;
    static constexpr uint32_t kUnrollStep = 4U;
    static constexpr uint32_t kLane2 = 2U;
    static constexpr uint32_t kLane3 = 3U;
    static constexpr int64_t kStep2Factor = 2LL;
    static constexpr int64_t kStep3Factor = 3LL;
    static constexpr int64_t kStep4Factor = 4LL;
    static constexpr uint32_t kPtrBytes = static_cast<uint32_t>(sizeof(uint64_t));
    static constexpr uint8_t kVecRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
    static constexpr uint8_t kHalfRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE / PAIR_FACTOR);
    static constexpr uint64_t kMaskAll = 0xFFFFFFFFFFFFFFFFULL;

    static constexpr uintptr_t kMaxUbBytes = 196608U;
    static constexpr uintptr_t kWinBufBytes = 16384U;
    static constexpr uintptr_t kVecBufBytes = 1024U;
    static constexpr uintptr_t kPtrBufBytes = 128U;
    static constexpr uintptr_t kAInBufBytes = 32768U;
    static constexpr uintptr_t kA32BufBytes = 65536U;

    static constexpr uintptr_t kUbAccP = 0U;
    static constexpr uintptr_t kUbXWin = kUbAccP + static_cast<uintptr_t>(BLK_F32_ELEMS) * kPhaseStrideBytes;
    static constexpr uintptr_t kUbXIn = kUbXWin + kWinBufBytes;
    static constexpr uintptr_t kUbX32 = kUbXIn + kVecBufBytes;
    static constexpr uintptr_t kUbYWin = kUbX32 + kVecBufBytes;
    static constexpr uintptr_t kUbYIn = kUbYWin + kWinBufBytes;
    static constexpr uintptr_t kUbY32 = kUbYIn + kVecBufBytes;
    static constexpr uintptr_t kUbYOut = kUbY32 + kVecBufBytes;
    static constexpr uintptr_t kUbOff = kUbYOut + kVecBufBytes;
    static constexpr uintptr_t kUbTmp = kUbOff + kVecBufBytes;
    static constexpr uintptr_t kUbPtrs = kUbTmp + kVecBufBytes;
    static constexpr uintptr_t kUbAIn = kUbPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbA32 = kUbAIn + kAInBufBytes;
    static_assert(kUbA32 + kA32BufBytes <= kMaxUbBytes, "SmallTight1D 16-bit exceeds 192 KiB UB");
    static_assert(
        kUbAIn + static_cast<uintptr_t>(kChunkElemsF32) * F32_BYTES <= kMaxUbBytes,
        "SmallTight1D FP32 exceeds 192 KiB UB");

    struct SmallTightCfg {
        uint32_t m = 0U;
        uint32_t n = 0U;
        uint64_t aPtr = 0ULL;
        uint64_t xPtr = 0ULL;
        uint64_t yPtr = 0ULL;
        int64_t incx64 = 1LL;
        int64_t incy64 = 1LL;
        uint64_t absIncx = 1ULL;
        uint64_t absIncy = 1ULL;
        uint32_t spanX = 0U;
        uint32_t spanY = 0U;
        uint32_t colTile = 1U;
        uint32_t phasePeriod = 1U;
        uint32_t full64 = 0U;
        uint32_t rem64 = 0U;
        uint32_t last64 = 0U;
        uint64_t remMask = 0ULL;
        bool betaZero = false;
        bool needYLoad = false;
        float alpha = 1.0F;
        float beta = 0.0F;
    };

    template <typename T>
    GEMV_INLINE static __ubuf__ T* UbPtr(uintptr_t byteOff)
    {
        return reinterpret_cast<__ubuf__ T*>(byteOff);
    }

    template <typename TScalar>
    GEMV_INLINE static void GatherStridedScalar4x(
        __ubuf__ TScalar* dst, __ubuf__ TScalar* src, int64_t physInit, int64_t inc64, uint32_t count)
    {
        const int64_t step2 = inc64 * kStep2Factor;
        const int64_t step3 = inc64 * kStep3Factor;
        const int64_t step4 = inc64 * kStep4Factor;
        int64_t phys = physInit;
        uint32_t i = 0U;
#pragma clang loop unroll(disable)
        for (; i + kUnrollStep <= count; i += kUnrollStep) {
            const TScalar v0 = src[phys];
            const TScalar v1 = src[phys + inc64];
            const TScalar v2 = src[phys + step2];
            const TScalar v3 = src[phys + step3];
            dst[i] = v0;
            dst[i + 1U] = v1;
            dst[i + kLane2] = v2;
            dst[i + kLane3] = v3;
            phys += step4;
        }
        for (; i < count; ++i) {
            dst[i] = src[phys];
            phys += inc64;
        }
    }

    template <typename TScalar>
    GEMV_INLINE static void ScatterStridedScalar4x(
        __ubuf__ TScalar* dst, __ubuf__ TScalar* src, int64_t physInit, int64_t inc64, uint32_t count)
    {
        const int64_t step2 = inc64 * kStep2Factor;
        const int64_t step3 = inc64 * kStep3Factor;
        const int64_t step4 = inc64 * kStep4Factor;
        int64_t phys = physInit;
        uint32_t i = 0U;
#pragma clang loop unroll(disable)
        for (; i + kUnrollStep <= count; i += kUnrollStep) {
            const TScalar v0 = src[i];
            const TScalar v1 = src[i + 1U];
            const TScalar v2 = src[i + kLane2];
            const TScalar v3 = src[i + kLane3];
            dst[phys] = v0;
            dst[phys + inc64] = v1;
            dst[phys + step2] = v2;
            dst[phys + step3] = v3;
            phys += step4;
        }
        for (; i < count; ++i) {
            dst[phys] = src[i];
            phys += inc64;
        }
    }

    GEMV_INLINE static void IssuePtrLoadsAndInitAcc(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t bid, uint32_t m)
    {
        copy_gm_to_ubuf_align_b32(
            UbPtr<void>(kUbPtrs), reinterpret_cast<__gm__ uint64_t*>(aArray) + bid, 0, 1, kPtrBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(
            UbPtr<void>(kUbPtrs + ALIGN_BYTES), reinterpret_cast<__gm__ uint64_t*>(xArray) + bid, 0, 1, kPtrBytes, 0, 0,
            0, 0);
        copy_gm_to_ubuf_align_b32(
            UbPtr<void>(kUbPtrs + PAIR_FACTOR * ALIGN_BYTES), reinterpret_cast<__gm__ uint64_t*>(yArray) + bid, 0, 1,
            kPtrBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

        __ubuf__ uint32_t* offU = UbPtr<uint32_t>(kUbOff);
#pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < VEC_F32_ELEMS; ++i) {
            offU[i] = i * F32_BYTES;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);

        const uint8_t accZeroReps = static_cast<uint8_t>((m + BLK_F32_MASK + VEC_F32_MASK) / VEC_F32_ELEMS);
        set_mask_norm();
        set_vector_mask(0ULL, kMaskAll);
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < BLK_F32_ELEMS; ++p) {
            vector_dup(UbPtr<float>(kUbAccP + p * kPhaseStrideBytes), 0.0F, accZeroReps, 1, 1, kVecRepBlks, 0);
        }
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        __ubuf__ int32_t* offI = reinterpret_cast<__ubuf__ int32_t*>(offU);
        for (uint32_t built = VEC_F32_ELEMS; built < m; built <<= 1U) {
            int32_t stepBytes = static_cast<int32_t>(built * F32_BYTES);
            vadds(
                offI + built, offI, stepBytes, static_cast<uint8_t>(built / VEC_F32_ELEMS), 1, 1, kVecRepBlks,
                kVecRepBlks);
            pipe_barrier(PIPE_V);
        }
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    }

    GEMV_INLINE static void BuildSmallTightCfg(const GemvBatchedTilingData& tiling, SmallTightCfg& cfg)
    {
        cfg.m = tiling.m;
        cfg.n = tiling.n;
        cfg.aPtr = *UbPtr<uint64_t>(kUbPtrs);
        cfg.xPtr = *UbPtr<uint64_t>(kUbPtrs + ALIGN_BYTES);
        cfg.yPtr = *UbPtr<uint64_t>(kUbPtrs + PAIR_FACTOR * ALIGN_BYTES);
        cfg.incx64 = static_cast<int64_t>(tiling.incx);
        cfg.incy64 = static_cast<int64_t>(tiling.incy);
        cfg.absIncx = static_cast<uint64_t>(cfg.incx64 > 0LL ? cfg.incx64 : -cfg.incx64);
        cfg.absIncy = static_cast<uint64_t>(cfg.incy64 > 0LL ? cfg.incy64 : -cfg.incy64);
        cfg.spanX = static_cast<uint32_t>(1ULL + static_cast<uint64_t>(cfg.n - 1U) * cfg.absIncx);
        cfg.spanY = static_cast<uint32_t>(1ULL + static_cast<uint64_t>(cfg.m - 1U) * cfg.absIncy);
        cfg.betaZero = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        cfg.needYLoad = (!cfg.betaZero) || (cfg.absIncy > 1ULL);
        const uint32_t rawColCap = SafeDivU32(kChunkElems, cfg.m);
        cfg.colTile = (rawColCap > 0U) ? ((rawColCap < cfg.n) ? rawColCap : cfg.n) : 1U;
        cfg.phasePeriod =
            ((cfg.m & 1U) != 0U) ?
                BLK_F32_ELEMS :
                (((cfg.m & PAIR_FACTOR) != 0U) ? kEvenPeriod4 : (((cfg.m & kEvenPeriod4) != 0U) ? PAIR_FACTOR : 1U));
        cfg.full64 = cfg.m / VEC_F32_ELEMS;
        cfg.rem64 = cfg.m & VEC_F32_MASK;
        cfg.last64 = cfg.full64 * VEC_F32_ELEMS;
        cfg.remMask = (cfg.rem64 > 0U) ? ((1ULL << cfg.rem64) - 1ULL) : 0ULL;
        cfg.alpha = tiling.alpha;
        cfg.beta = tiling.beta;
    }

    GEMV_INLINE static void IssueInitialLoadsAndGatherX(const SmallTightCfg& cfg)
    {
        const uint32_t firstCols = (cfg.n < cfg.colTile) ? cfg.n : cfg.colTile;
        // Issue xWin, optional yWin, and first A chunk back-to-back on PIPE_MTE2 to overlap cold-L2 latency.
        Load1D<TIn>(kUbXWin, cfg.xPtr, cfg.spanX);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        if (cfg.needYLoad) {
            Load1D<TOut>(kUbYWin, cfg.yPtr, cfg.spanY);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        }
        Load1D<TIn>(kUbAIn, cfg.aPtr, firstCols * cfg.m);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        __ubuf__ float* x32 = UbPtr<float>(kUbX32);
        const int64_t xPhysInit =
            (cfg.incx64 >= 0LL) ? 0LL : static_cast<int64_t>(cfg.n - 1U) * static_cast<int64_t>(cfg.absIncx);
        if constexpr (std::is_same<TIn, float>::value) {
            GatherStridedScalar4x<float>(x32, UbPtr<float>(kUbXWin), xPhysInit, cfg.incx64, cfg.n);
        } else {
            GatherStridedScalar4x<uint16_t>(
                UbPtr<uint16_t>(kUbXIn), UbPtr<uint16_t>(kUbXWin), xPhysInit, cfg.incx64, cfg.n);
            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            const uint8_t xReps = static_cast<uint8_t>((cfg.n + VEC_F32_MASK) / VEC_F32_ELEMS);
            set_vector_mask(0ULL, kMaskAll);
            if constexpr (std::is_same<TIn, half>::value) {
                vconv_f162f32(x32, UbPtr<half>(kUbXIn), xReps, 1, 1, kVecRepBlks, kHalfRepBlks);
            } else {
                vconv_bf162f32(x32, UbPtr<bfloat16_t>(kUbXIn), xReps, 1, 1, kVecRepBlks, kHalfRepBlks);
            }
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
        }
    }

    GEMV_INLINE static void PrefetchNextAChunk(const SmallTightCfg& cfg, uint32_t nextOff)
    {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        const uint32_t nextCols = (cfg.n - nextOff < cfg.colTile) ? (cfg.n - nextOff) : cfg.colTile;
        const uint64_t nextByteOff = static_cast<uint64_t>(nextOff) * cfg.m * sizeof(TIn);
        Load1D<TIn>(kUbAIn, cfg.aPtr + nextByteOff, nextCols * cfg.m);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    GEMV_INLINE static void AccumulateChunkSmallM(
        const SmallTightCfg& cfg, __ubuf__ float* a32, __ubuf__ float* x32, uint32_t cOff, uint32_t cCnt)
    {
        const uint64_t baseMask = (1ULL << cfg.m) - 1ULL;
#pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < cCnt; ++c) {
            float xv = x32[cOff + c];
            const uint32_t off = c * cfg.m;
            const uint32_t base32 = off & ~BLK_F32_MASK;
            const uint32_t ph = off & BLK_F32_MASK;
            __ubuf__ float* dst = UbPtr<float>(kUbAccP + static_cast<uintptr_t>(ph) * kPhaseStrideBytes);
            set_vector_mask(0ULL, baseMask << ph);
            vaxpy(dst, a32 + base32, xv, 1, 1, 1, kVecRepBlks, kVecRepBlks);
            if (((c + 1U) % cfg.phasePeriod) == 0U) {
                pipe_barrier(PIPE_V);
            }
        }
    }

    GEMV_INLINE static void AccumulateChunkLargeM(
        const SmallTightCfg& cfg, __ubuf__ float* a32, __ubuf__ float* x32, uint32_t cOff, uint32_t cCnt)
    {
#pragma clang loop unroll(disable)
        for (uint32_t c = 0U; c < cCnt; ++c) {
            float xv = x32[cOff + c];
            const uint32_t off = c * cfg.m;
            const uint32_t base32 = off & ~BLK_F32_MASK;
            const uint32_t ph = off & BLK_F32_MASK;
            __ubuf__ float* dst = UbPtr<float>(kUbAccP + static_cast<uintptr_t>(ph) * kPhaseStrideBytes);
            __ubuf__ float* src = a32 + base32;
            VaxpyPhaseAlignedF32Raw(dst, src, xv, ph, cfg.m);
            if (((c + 1U) % cfg.phasePeriod) == 0U) {
                pipe_barrier(PIPE_V);
            }
        }
    }

    GEMV_INLINE static void RunAChunkLoop(const SmallTightCfg& cfg)
    {
        __ubuf__ float* a32 = UbPtr<float>(std::is_same<TIn, float>::value ? kUbAIn : kUbA32);
        __ubuf__ float* x32 = UbPtr<float>(kUbX32);

#pragma clang loop unroll(disable)
        for (uint32_t cOff = 0U; cOff < cfg.n; cOff += cfg.colTile) {
            const uint32_t cCnt = (cfg.n - cOff < cfg.colTile) ? (cfg.n - cOff) : cfg.colTile;
            const uint32_t chunkElems = cCnt * cfg.m;
            const uint32_t nextOff = cOff + cfg.colTile;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            if constexpr (!std::is_same<TIn, float>::value) {
                const uint8_t aReps = static_cast<uint8_t>((chunkElems + VEC_F32_MASK) / VEC_F32_ELEMS);
                set_vector_mask(0ULL, kMaskAll);
                if constexpr (std::is_same<TIn, half>::value) {
                    vconv_f162f32(a32, UbPtr<half>(kUbAIn), aReps, 1, 1, kVecRepBlks, kHalfRepBlks);
                } else {
                    vconv_bf162f32(a32, UbPtr<bfloat16_t>(kUbAIn), aReps, 1, 1, kVecRepBlks, kHalfRepBlks);
                }
                pipe_barrier(PIPE_V);
                if (nextOff < cfg.n) {
                    // kUbAIn is now free while vaxpy reads kUbA32: prefetch next chunk in parallel.
                    PrefetchNextAChunk(cfg, nextOff);
                }
            }

            if (cfg.m <= VEC_F32_ELEMS - BLK_F32_ELEMS) {
                AccumulateChunkSmallM(cfg, a32, x32, cOff, cCnt);
            } else {
                AccumulateChunkLargeM(cfg, a32, x32, cOff, cCnt);
            }
            if ((cCnt % cfg.phasePeriod) != 0U) {
                pipe_barrier(PIPE_V);
            }
            if constexpr (std::is_same<TIn, float>::value) {
                if (nextOff < cfg.n) {
                    PrefetchNextAChunk(cfg, nextOff);
                }
            }
        }
    }

    GEMV_INLINE static void ScaleAccByAlpha(const SmallTightCfg& cfg, __ubuf__ float* acc0)
    {
        if (cfg.alpha != 1.0F) {
            float alphaVal = cfg.alpha;
            if (cfg.full64 > 0U) {
                set_vector_mask(0ULL, kMaskAll);
                vmuls(acc0, acc0, alphaVal, static_cast<uint8_t>(cfg.full64), 1, 1, kVecRepBlks, kVecRepBlks);
            }
            if (cfg.rem64 > 0U) {
                set_vector_mask(0ULL, cfg.remMask);
                vmuls(acc0 + cfg.last64, acc0 + cfg.last64, alphaVal, 1, 1, 1, kVecRepBlks, kVecRepBlks);
            }
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void ReducePhasesAndScaleAlpha(const SmallTightCfg& cfg)
    {
        __ubuf__ uint32_t* offU = UbPtr<uint32_t>(kUbOff);
        __ubuf__ float* acc0 = UbPtr<float>(kUbAccP);
        __ubuf__ float* tmp = UbPtr<float>(kUbTmp);

#pragma clang loop unroll(disable)
        for (uint32_t p = 1U; p < BLK_F32_ELEMS; ++p) {
            const uint32_t srcBase = static_cast<uint32_t>(kUbAccP + p * kPhaseStrideBytes + p * F32_BYTES);
            if (cfg.full64 > 0U) {
                set_vector_mask(0ULL, kMaskAll);
                vgather(
                    reinterpret_cast<__ubuf__ uint32_t*>(tmp), offU, srcBase, kVecRepBlks,
                    static_cast<uint8_t>(cfg.full64));
            }
            if (cfg.rem64 > 0U) {
                set_vector_mask(0ULL, cfg.remMask);
                vgather(
                    reinterpret_cast<__ubuf__ uint32_t*>(tmp + cfg.last64), offU + cfg.last64, srcBase, kVecRepBlks, 1);
            }
            pipe_barrier(PIPE_V);
            if (cfg.full64 > 0U) {
                set_vector_mask(0ULL, kMaskAll);
                vadd(acc0, acc0, tmp, static_cast<uint8_t>(cfg.full64), 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
            }
            if (cfg.rem64 > 0U) {
                set_vector_mask(0ULL, cfg.remMask);
                vadd(
                    acc0 + cfg.last64, acc0 + cfg.last64, tmp + cfg.last64, 1, 1, 1, 1, kVecRepBlks, kVecRepBlks,
                    kVecRepBlks);
            }
            pipe_barrier(PIPE_V);
        }

        ScaleAccByAlpha(cfg, acc0);
    }

    GEMV_INLINE static void LoadBetaYToF32(const SmallTightCfg& cfg)
    {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        int64_t yPhys =
            (cfg.incy64 >= 0LL) ? 0LL : static_cast<int64_t>(cfg.m - 1U) * static_cast<int64_t>(cfg.absIncy);
        __ubuf__ float* y32 = UbPtr<float>(kUbY32);
        if constexpr (std::is_same<TOut, float>::value) {
            __ubuf__ uint32_t* yWinU = UbPtr<uint32_t>(kUbYWin);
            __ubuf__ uint32_t* y32U = reinterpret_cast<__ubuf__ uint32_t*>(y32);
#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < cfg.m; ++i) {
                y32U[i] = yWinU[yPhys];
                yPhys += cfg.incy64;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
        } else {
            __ubuf__ uint16_t* yWinU = UbPtr<uint16_t>(kUbYWin);
            __ubuf__ uint16_t* yInU = UbPtr<uint16_t>(kUbYIn);
#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < cfg.m; ++i) {
                yInU[i] = yWinU[yPhys];
                yPhys += cfg.incy64;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            const uint8_t yReps = static_cast<uint8_t>((cfg.m + VEC_F32_MASK) / VEC_F32_ELEMS);
            set_vector_mask(0ULL, kMaskAll);
            if constexpr (std::is_same<TOut, half>::value) {
                vconv_f162f32(y32, UbPtr<half>(kUbYIn), yReps, 1, 1, kVecRepBlks, kHalfRepBlks);
            } else {
                vconv_bf162f32(y32, UbPtr<bfloat16_t>(kUbYIn), yReps, 1, 1, kVecRepBlks, kHalfRepBlks);
            }
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void AddBetaY(const SmallTightCfg& cfg)
    {
        LoadBetaYToF32(cfg);
        __ubuf__ float* y32 = UbPtr<float>(kUbY32);
        __ubuf__ float* acc0 = UbPtr<float>(kUbAccP);
        float betaVal = cfg.beta;
        if (cfg.full64 > 0U) {
            set_vector_mask(0ULL, kMaskAll);
            vaxpy(acc0, y32, betaVal, static_cast<uint8_t>(cfg.full64), 1, 1, kVecRepBlks, kVecRepBlks);
        }
        if (cfg.rem64 > 0U) {
            set_vector_mask(0ULL, cfg.remMask);
            vaxpy(acc0 + cfg.last64, y32 + cfg.last64, betaVal, 1, 1, 1, kVecRepBlks, kVecRepBlks);
        }
        pipe_barrier(PIPE_V);
    }

    GEMV_INLINE static void CastAndStoreY(const SmallTightCfg& cfg, bool yWinWaited)
    {
        __ubuf__ float* acc0 = UbPtr<float>(kUbAccP);
        if constexpr (!std::is_same<TOut, float>::value) {
            const uint8_t yReps = static_cast<uint8_t>((cfg.m + VEC_F32_MASK) / VEC_F32_ELEMS);
            set_vector_mask(0ULL, kMaskAll);
            if constexpr (std::is_same<TOut, half>::value) {
                vconv_f322f16(UbPtr<half>(kUbYOut), acc0, yReps, 1, 1, kHalfRepBlks, kVecRepBlks);
            } else {
                vconv_f322bf16r(UbPtr<bfloat16_t>(kUbYOut), acc0, yReps, 1, 1, kHalfRepBlks, kVecRepBlks);
            }
            pipe_barrier(PIPE_V);
        }

        if (cfg.incy64 == 1LL) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            const uintptr_t srcOff = std::is_same<TOut, float>::value ? kUbAccP : kUbYOut;
            Store1D<TOut>(cfg.yPtr, srcOff, cfg.m);
        } else {
            if (cfg.needYLoad && !yWinWaited) {
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
            const int64_t yPhysInit =
                (cfg.incy64 >= 0LL) ? 0LL : static_cast<int64_t>(cfg.m - 1U) * static_cast<int64_t>(cfg.absIncy);
            if constexpr (std::is_same<TOut, float>::value) {
                ScatterStridedScalar4x<uint32_t>(
                    UbPtr<uint32_t>(kUbYWin), UbPtr<uint32_t>(kUbAccP), yPhysInit, cfg.incy64, cfg.m);
            } else {
                ScatterStridedScalar4x<uint16_t>(
                    UbPtr<uint16_t>(kUbYWin), UbPtr<uint16_t>(kUbYOut), yPhysInit, cfg.incy64, cfg.m);
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
            Store1D<TOut>(cfg.yPtr, kUbYWin, cfg.spanY);
        }
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4);
    }

    template <typename T>
    GEMV_INLINE static void Load1D(uintptr_t dstOff, uint64_t gmAddr, uint32_t elems)
    {
        const uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
        if (__builtin_expect(((gmAddr & ALIGN_MASK_U64) == 0ULL) && (bytes >= ALIGN_BYTES), 1)) {
            const uint16_t nBlks = static_cast<uint16_t>(bytes / ALIGN_BYTES);
            copy_gm_to_ubuf(UbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(gmAddr), 0, 1, nBlks, 0, 0);
            const uint32_t mainBytes = static_cast<uint32_t>(nBlks) * ALIGN_BYTES;
            if (bytes > mainBytes) {
                const uint32_t remBytes = bytes - mainBytes;
                if constexpr (sizeof(T) == F32_BYTES) {
                    copy_gm_to_ubuf_align_b32(
                        UbPtr<void>(dstOff + mainBytes), reinterpret_cast<__gm__ void*>(gmAddr + mainBytes), 0, 1,
                        remBytes, 0, 0, 0, 0);
                } else {
                    copy_gm_to_ubuf_align_b16(
                        UbPtr<void>(dstOff + mainBytes), reinterpret_cast<__gm__ void*>(gmAddr + mainBytes), 0, 1,
                        remBytes, 0, 0, 0, 0);
                }
            }
            return;
        }
        if constexpr (sizeof(T) == F32_BYTES) {
            copy_gm_to_ubuf_align_b32(
                UbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(gmAddr), 0, 1, bytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(
                UbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(gmAddr), 0, 1, bytes, 0, 0, 0, 0);
        }
    }

    template <typename T>
    GEMV_INLINE static void Store1D(uint64_t gmAddr, uintptr_t srcOff, uint32_t elems)
    {
        const uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
        if (__builtin_expect(((gmAddr & ALIGN_MASK_U64) == 0ULL) && (bytes >= ALIGN_BYTES), 1)) {
            const uint16_t nBlks = static_cast<uint16_t>(bytes / ALIGN_BYTES);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmAddr), UbPtr<void>(srcOff), 0, 1, nBlks, 0, 0);
            const uint32_t mainBytes = static_cast<uint32_t>(nBlks) * ALIGN_BYTES;
            if (bytes > mainBytes) {
                const uint32_t remBytes = bytes - mainBytes;
                if constexpr (sizeof(T) == F32_BYTES) {
                    copy_ubuf_to_gm_align_b32(
                        reinterpret_cast<__gm__ void*>(gmAddr + mainBytes), UbPtr<void>(srcOff + mainBytes), 0, 1,
                        remBytes, 0, 0, 0, 0);
                } else {
                    copy_ubuf_to_gm_align_b16(
                        reinterpret_cast<__gm__ void*>(gmAddr + mainBytes), UbPtr<void>(srcOff + mainBytes), 0, 1,
                        remBytes, 0, 0, 0, 0);
                }
            }
            return;
        }
        if constexpr (sizeof(T) == F32_BYTES) {
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void*>(gmAddr), UbPtr<void>(srcOff), 0, 1, bytes, 0, 0, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b16(
                reinterpret_cast<__gm__ void*>(gmAddr), UbPtr<void>(srcOff), 0, 1, bytes, 0, 0, 0, 0);
        }
    }
};

} // namespace

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n1_tiny_raw_s_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN1TinyRawKernel<float, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n1_tiny_raw_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN1TinyRawKernel<half, half>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n1_tiny_raw_hss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN1TinyRawKernel<half, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n1_tiny_raw_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN1TinyRawKernel<bfloat16_t, bfloat16_t>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n1_tiny_raw_tss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN1TinyRawKernel<bfloat16_t, float>::Process(aArray, xArray, yArray, tiling);
}

aclError gemv_batched_n1_tiny_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    if (CanUseN1TinyRawHost(tiling)) {
        switch (tiling.dtype) {
            case GEMV_BATCHED_DTYPE_S:
                gemv_batched_n1_tiny_raw_s_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSH:
                gemv_batched_n1_tiny_raw_hsh_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSS:
                gemv_batched_n1_tiny_raw_hss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TST:
                gemv_batched_n1_tiny_raw_tst_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TSS:
                gemv_batched_n1_tiny_raw_tss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            default:
                break;
        }
    }
    return gemv_batched_n_kernel_do(aArray, xArray, yArray, tiling, numBlocks, stream);
}

extern "C" __global__ __aicore__ void gemv_batched_n_small_tight_1d_s_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNSmallTight1DRawKernel<float, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_small_tight_1d_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNSmallTight1DRawKernel<half, half>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_small_tight_1d_hss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNSmallTight1DRawKernel<half, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_small_tight_1d_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNSmallTight1DRawKernel<bfloat16_t, bfloat16_t>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_small_tight_1d_tss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNSmallTight1DRawKernel<bfloat16_t, float>::Process(aArray, xArray, yArray, tiling);
}

aclError gemv_batched_n_small_tight_1d_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    switch (tiling.dtype) {
        case GEMV_BATCHED_DTYPE_S:
            gemv_batched_n_small_tight_1d_s_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_HSH:
            gemv_batched_n_small_tight_1d_hsh_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_HSS:
            gemv_batched_n_small_tight_1d_hss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_TST:
            gemv_batched_n_small_tight_1d_tst_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_TSS:
            gemv_batched_n_small_tight_1d_tss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        default:
            return ACL_ERROR_INVALID_PARAM;
    }
}

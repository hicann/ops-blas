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
 * \file gemv_batched_t_kernel.cpp
 * \brief Trans=T/C kernels for aclblasGemvBatched on arch22 (general, big-M, and large-M).
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

constexpr uint32_t T_BIGM_SLOT_ELEMS_F32 = 16384U;
constexpr uint64_t BIGM_L2_BYPASS_THRESHOLD = 100663296ULL;

GEMV_INLINE uint64_t SafeDivU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num / den); }

GEMV_INLINE uint32_t SafeModU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

GEMV_INLINE void CopyDotsScalar(
    LocalTensor<float> dstUb, uint32_t dstOff, LocalTensor<float> srcUb, uint32_t srcOff, uint32_t count, event_t evtVS,
    event_t evtSV)
{
    SyncHard<HardEvent::V_S>(evtVS);
    for (uint32_t k = 0U; k < count; ++k) {
        dstUb.SetValue(dstOff + k, srcUb.GetValue(srcOff + k));
    }
    SyncHard<HardEvent::S_V>(evtSV);
}

GEMV_INLINE void ZeroX32Tail(LocalTensor<float> x32, uint32_t rCnt)
{
    const uint32_t xRem = rCnt & VEC_F32_MASK;
    if (xRem != 0U) {
        uint64_t xMask[VEC_MASK_WORDS] = {(~0ULL) << xRem, 0ULL};
        Duplicate(
            x32[(rCnt / VEC_F32_ELEMS) * VEC_F32_ELEMS], 0.0F, xMask, 1U, 1U,
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
    }
}

GEMV_INLINE void ReduceContig512Block(
    LocalTensor<float> dotDst, LocalTensor<float> aCur, LocalTensor<float> sumsUb, uint32_t cols, uint32_t rowStride)
{
    BlockReduceSumContig(sumsUb, aCur, cols * rowStride);
    BlockReduceSumContig(aCur, sumsUb, cols * (rowStride / BLK_F32_ELEMS));
    WholeReduceSum(
        dotDst, aCur, static_cast<int32_t>(rowStride / VEC_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
        static_cast<int32_t>(rowStride / REDUCE_CONTIG_BLOCK_ELEMS));
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void ReduceDotBlockMultiSlice(
    LocalTensor<float> aCur, LocalTensor<float> sumsUb, LocalTensor<float> dotsUb, uint32_t cols, uint32_t rowStride)
{
    if ((rowStride % REDUCE_CONTIG_BLOCK_ELEMS) == 0U &&
        (cols * (rowStride / BLK_F32_ELEMS)) <= REDUCE_SUMS_BUF_ELEMS) {
        ReduceContig512Block(dotsUb, aCur, sumsUb, cols, rowStride);
        return;
    }

    const uint8_t repStride = static_cast<uint8_t>(rowStride / BLK_F32_ELEMS);
    const uint8_t colReps = static_cast<uint8_t>(cols);
    const BinaryRepeatParams addParams(1U, 1U, 1U, repStride, repStride, repStride);
    uint32_t curSlices = rowStride / VEC_F32_ELEMS;
    while (curSlices > PAIR_FACTOR) {
        const uint32_t halfSlices = (curSlices + 1U) >> 1U;
        const uint32_t foldSlices = curSlices - halfSlices;
        for (uint32_t sl = 0U; sl < foldSlices; ++sl) {
            const uint32_t dstOff = sl * VEC_F32_ELEMS;
            const uint32_t srcOff = (halfSlices + sl) * VEC_F32_ELEMS;
            Add(aCur[dstOff], aCur[dstOff], aCur[srcOff], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, addParams);
        }
        PipeBarrier<PIPE_V>();
        curSlices = halfSlices;
    }
    const BinaryRepeatParams finalAddParams(
        1U, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), repStride, repStride);
    Add(sumsUb, aCur[0U], aCur[VEC_F32_ELEMS], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, finalAddParams);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(
        dotsUb, sumsUb, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
        static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    PipeBarrier<PIPE_V>();
}

GEMV_INLINE void ComputeDotBlock(
    LocalTensor<float> aCur, LocalTensor<float> x32, LocalTensor<float> sumsUb, LocalTensor<float> dotsUb,
    uint32_t cols, uint32_t rCnt, uint32_t rowStride)
{
    const uint32_t lastBlk = (rCnt / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t rem = rCnt & VEC_F32_MASK;
    const uint8_t repStride = static_cast<uint8_t>(rowStride / BLK_F32_ELEMS);
    const uint8_t colReps = static_cast<uint8_t>(cols);
    const uint32_t numSlices = rowStride / VEC_F32_ELEMS;
    const BinaryRepeatParams mulParams(1U, 1U, 1U, repStride, repStride, 0U);

    if (rem != 0U) {
        uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem, 0ULL};
        Duplicate(aCur[lastBlk], 0.0F, tailMask, colReps, 1U, repStride);
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t sl = 0U; sl < numSlices; ++sl) {
        const uint32_t sOff = sl * VEC_F32_ELEMS;
        Mul(aCur[sOff], aCur[sOff], x32[sOff], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, mulParams);
    }
    PipeBarrier<PIPE_V>();

    if (rowStride == VEC_F32_ELEMS) {
        WholeReduceSum(
            dotsUb, aCur, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        return;
    }
    ReduceDotBlockMultiSlice(aCur, sumsUb, dotsUb, cols, rowStride);
}

template <typename TIn, typename TOut>
struct TransTBuffers {
    LocalTensor<TIn> aIn;
    LocalTensor<float> a32;
    LocalTensor<TIn> xIn;
    LocalTensor<float> x32;
    LocalTensor<float> sums;
    LocalTensor<float> dots;
    LocalTensor<float> dotsOut;
    LocalTensor<TOut> y;
    LocalTensor<float> y32;
    LocalTensor<TIn> winIn;
    LocalTensor<TOut> winOut;
    LocalTensor<uint32_t> off;
    LocalTensor<uint32_t> storeOff;
    LocalTensor<uint64_t> ptr;

    template <uint32_t kSlotElems>
    GEMV_INLINE void InitMatrix(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bXIn,
        TBuf<TPosition::VECCALC>& bX32)
    {
        constexpr uint32_t aInBytes = PING_PONG_SLOTS * kSlotElems * static_cast<uint32_t>(sizeof(TIn));
        pipe->InitBuffer(bAIn, aInBytes);
        pipe->InitBuffer(bXIn, T_R_TILE * sizeof(TIn));
        aIn = bAIn.Get<TIn>();
        xIn = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, kSlotElems * sizeof(float));
            pipe->InitBuffer(bX32, T_R_TILE * sizeof(float));
            a32 = bA32.Get<float>();
            x32 = bX32.Get<float>();
        } else {
            x32 = xIn.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitOut(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bDots,
        TBuf<TPosition::VECCALC>& bDotsOut, TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bY32)
    {
        pipe->InitBuffer(bSums, T_SUMS_COLS * VEC_F32_ELEMS * sizeof(float));
        pipe->InitBuffer(bDots, T_OUT_BUF * sizeof(float));
        pipe->InitBuffer(bDotsOut, T_OUT_BUF * sizeof(float));
        pipe->InitBuffer(bY, T_OUT_BUF * sizeof(float));
        sums = bSums.Get<float>();
        dots = bDots.Get<float>();
        dotsOut = bDotsOut.Get<float>();
        y = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, T_OUT_BUF * sizeof(float));
            y32 = bY32.Get<float>();
        } else {
            y32 = y.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitAux(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        InitAuxIoBufs<TIn, TOut>(pipe, bWin, bOff, bStoreOff, bPtr, winIn, winOut, off, storeOff, ptr);
    }
};

#define INIT_TRANS_T_TBUFS(pipePtr, slotElemsVal)                                     \
    TBuf<TPosition::VECCALC> bAIn;                                                    \
    TBuf<TPosition::VECCALC> bA32;                                                    \
    TBuf<TPosition::VECCALC> bXIn;                                                    \
    TBuf<TPosition::VECCALC> bX32;                                                    \
    TBuf<TPosition::VECCALC> bSums;                                                   \
    TBuf<TPosition::VECCALC> bDots;                                                   \
    TBuf<TPosition::VECCALC> bDotsOut;                                                \
    TBuf<TPosition::VECCALC> bY;                                                      \
    TBuf<TPosition::VECCALC> bY32;                                                    \
    TBuf<TPosition::VECCALC> bWin;                                                    \
    TBuf<TPosition::VECCALC> bOff;                                                    \
    TBuf<TPosition::VECCALC> bStoreOff;                                               \
    TBuf<TPosition::VECCALC> bPtr;                                                    \
    this->ub_.template InitMatrix<(slotElemsVal)>((pipePtr), bAIn, bA32, bXIn, bX32); \
    this->ub_.InitOut((pipePtr), bSums, bDots, bDotsOut, bY, bY32);                   \
    this->ub_.InitAux((pipePtr), bWin, bOff, bStoreOff, bPtr);                        \
    InitStoreMergeOffsets<TOut>(this->ub_.storeOff, this->geom_.incy64, this->tiling_.n, this->ev_.vS, this->ev_.sV)

template <typename TIn, typename TOut, uint32_t kSlotElems>
class TransTCommon {
protected:
    GEMV_INLINE bool InitCommon(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx_ >= tiling.usedCoreNum || tiling.batchCount == 0U ||
            tiling.tilesPerBatch == 0U) {
            return false;
        }
        tiling_ = tiling;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling_, false);

        aArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);

        ev_.InitPingPong(pipe);

        batchContigMode_ = (tiling_.tilesPerBatch == 1U);
        bBegin_ = 0U;
        bEnd_ = 0U;
        if (batchContigMode_) {
            const uint64_t b0 = static_cast<uint64_t>(blockIdx_) * tiling_.batchCount;
            const uint64_t b1 = static_cast<uint64_t>(blockIdx_ + 1U) * tiling_.batchCount;
            bBegin_ = static_cast<uint32_t>(SafeDivU64(b0, tiling_.usedCoreNum));
            bEnd_ = static_cast<uint32_t>(SafeDivU64(b1, tiling_.usedCoreNum));
        }
        return true;
    }

    GEMV_INLINE void FlushTransTOutput(GlobalTensor<TOut> yGm, uint32_t yStart, uint32_t count)
    {
        ScaleAddBetaAndCast<TOut>(
            ub_.dotsOut, yGm, geom_.startOffY, geom_.incy64, yStart, count, tiling_.alpha, tiling_.beta, betaZero_,
            ub_.y, ub_.y32, ub_.winOut, ub_.off, ev_.mte2V2, ev_.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? ub_.dotsOut.template ReinterpretCast<TOut>() : ub_.y;
        StoreVecFast<TOut>(
            yGm, geom_.startOffY, geom_.incy64, yStart, count, storeSrc, ub_.winOut, ub_.off, ub_.storeOff, ev_.mte2V2,
            ev_.vMte22, ev_.vMte30, ev_.mte3V0);
    }

    GEMV_INLINE bool PreparePermutedTile(
        uint64_t tid, uint64_t xL2Off, GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm,
        uint32_t& colBegin, uint32_t& colEnd, bool& batchChanged)
    {
        uint32_t b = 0U;
        if (batchContigMode_) {
            b = static_cast<uint32_t>(tid);
            colBegin = 0U;
            colEnd = tiling_.n;
        } else {
            b = static_cast<uint32_t>(SafeDivU64(tid, tiling_.tilesPerBatch));
            const uint32_t remTid = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * tiling_.tilesPerBatch);
            const uint32_t t =
                (tiling_.tilesPerBatch == TILE_PERM_SPECIAL_TPB && tiling_.batchCount == TILE_PERM_SPECIAL_BATCH) ?
                    SafeModU32(remTid + TILE_PERM_SPECIAL_SHIFT, TILE_PERM_SPECIAL_TPB) :
                    SafeModU32(remTid + b * TILE_PERM_PRIME_STEP, tiling_.tilesPerBatch);
            const uint32_t tileAlign = (geom_.absIncy > SMALL_STRIDE_MAX_U64) ? BLK_F32_ELEMS : AlignElems<TOut>();
            ComputeGroupTileBounds(tiling_.n, tileAlign, tiling_.tilesPerBatch, t, colBegin, colEnd);
        }
        if (colBegin >= colEnd) {
            return false;
        }
        batchChanged = ptrCache_.FetchBatchPtrs(
            b, bEnd_, batchContigMode_, aArrayGm_, xArrayGm_, yArrayGm_, ub_.ptr, ev_.mte2S, ev_.sMte2);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.aPtr), geom_.spanA);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.xPtr + xL2Off), geom_.spanX);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrCache_.yPtr), geom_.spanY);
        return true;
    }

    GEMV_INLINE void PrefetchNextATile(
        GlobalTensor<TIn> aGm, uint32_t colBegin, uint32_t cOff, uint32_t totalC, uint32_t nextSlot, event_t nxtVMte2,
        event_t nxtMte2V)
    {
        const uint32_t nextOff = cOff + colTile_;
        if (nextOff >= totalC) {
            return;
        }
        const uint32_t nextCols = (totalC - nextOff < colTile_) ? (totalC - nextOff) : colTile_;
        if (cOff >= colTile_) {
            WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
        }
        CopyMatrixTile2D<TIn>(
            ub_.aIn[nextSlot * kSlotElems], aGm, static_cast<uint64_t>(colBegin + nextOff) * geom_.uLda, tiling_.m,
            nextCols, geom_.uLda, rowStride_);
        SetFlag<HardEvent::MTE2_V>(nxtMte2V);
    }

    GEMV_INLINE LocalTensor<float> WaitAndCastATile(
        uint32_t slot, uint32_t cCnt, uint32_t nextOff, uint32_t totalC, event_t curMte2V, event_t curVMte2)
    {
        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = ub_.aIn[slot * kSlotElems];
        LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : ub_.a32;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, cCnt * rowStride_);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile_ < totalC) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        return aCur;
    }

    template <typename Derived>
    GEMV_INLINE void FlushStepIfNeeded(
        Derived* self, GlobalTensor<TOut> yGm, bool isLast, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        const bool needFlush = isLast || (outBufCount >= T_FLUSH_THRESH && (outBufCount & (outAlign - 1U)) == 0U) ||
                               (outBufCount + colTile_ > T_OUT_BUF);
        if (!needFlush) {
            return;
        }
        const uint32_t flushCnt = isLast ? outBufCount : (outBufCount & ~(outAlign - 1U));
        if (flushCnt == 0U) {
            return;
        }
        self->FlushBlock(yGm, isLast, outBufStart, flushCnt);
        outBufStart += flushCnt;
        const uint32_t remOut = outBufCount - flushCnt;
        if (remOut > 0U) {
            CopyDotsScalar(ub_.dotsOut, 0U, ub_.dotsOut, flushCnt, remOut, ev_.vS, ev_.sV);
        }
        outBufCount = remOut;
    }

    template <typename Derived>
    GEMV_INLINE void RunColStep(
        Derived* self, GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, uint32_t colBegin, uint32_t cOff, uint32_t totalC,
        uint32_t slot, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        const uint32_t cCnt = (totalC - cOff < colTile_) ? (totalC - cOff) : colTile_;
        const uint32_t nextOff = cOff + colTile_;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        const event_t nxtMte2V = (nextSlot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;

        PrefetchNextATile(aGm, colBegin, cOff, totalC, nextSlot, nxtVMte2, nxtMte2V);
        LocalTensor<float> aCur = WaitAndCastATile(slot, cCnt, nextOff, totalC, curMte2V, curVMte2);

        const bool fastDot = ((outBufCount % BLK_F32_ELEMS) == 0U && (outBufCount + cCnt) <= T_OUT_BUF);
        self->ComputeTileDots(aCur, fastDot ? ub_.dotsOut[outBufCount] : ub_.dots, cCnt);
        if (!fastDot) {
            CopyDotsScalar(ub_.dotsOut, outBufCount, ub_.dots, 0U, cCnt, ev_.vS, ev_.sV);
        }
        outBufCount += cCnt;

        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile_ < totalC) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        FlushStepIfNeeded(self, yGm, nextOff >= totalC, outBufStart, outBufCount);
    }

    template <bool MayPrefetch = false, typename Derived>
    GEMV_INLINE void RunDoubleBufColLoop(
        Derived* self, GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, uint32_t colBegin, uint32_t colEnd,
        bool firstPrefetched = false)
    {
        const uint32_t totalC = colEnd - colBegin;
        bool needInitialLoad = true;
        if constexpr (MayPrefetch) {
            needInitialLoad = !firstPrefetched;
        } else {
            (void)firstPrefetched;
        }
        if (needInitialLoad) {
            const uint32_t firstCols = (totalC < colTile_) ? totalC : colTile_;
            CopyMatrixTile2D<TIn>(
                ub_.aIn[0U], aGm, static_cast<uint64_t>(colBegin) * geom_.uLda, tiling_.m, firstCols, geom_.uLda,
                rowStride_);
            SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        }

        uint32_t slot = 0U;
        uint32_t outBufStart = colBegin;
        uint32_t outBufCount = 0U;
        for (uint32_t cOff = 0U; cOff < totalC; cOff += colTile_) {
            RunColStep(self, aGm, yGm, colBegin, cOff, totalC, slot, outBufStart, outBufCount);
            slot = 1U - slot;
        }
        SyncHard<HardEvent::V_MTE2>(ev_.vMte22);
    }

    GemvBatchedTilingData tiling_;
    GemvBatchGeometry geom_;
    GemvCoreEvents ev_;
    GemvPtrCache ptrCache_;
    TransTBuffers<TIn, TOut> ub_;
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    uint32_t blockIdx_ = 0U;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t rowStride_ = 0U;
    uint32_t colTile_ = 1U;
    bool betaZero_ = false;
    bool batchContigMode_ = false;
};

template <typename TIn, typename TOut>
class GemvBatchedTKernel
    : private TransTCommon<TIn, TOut, std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16> {
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16;
    friend class TransTCommon<TIn, TOut, kSlotElems>;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!this->InitCommon(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_TRANS_T_TBUFS(pipe, kSlotElems);
        this->rowStride_ = AlignUpU32(this->tiling_.m, VEC_F32_ELEMS);
        const uint32_t maxBySums = (this->rowStride_ == VEC_F32_ELEMS) ? T_FLUSH_THRESH : T_SUMS_COLS;
        const uint32_t rawMaxC = SafeDivU32(kSlotElems, this->rowStride_);
        const uint32_t cappedC = (rawMaxC < maxBySums) ? rawMaxC : maxBySums;
        this->colTile_ = (cappedC >= BLK_F32_ELEMS) ? (cappedC & ~BLK_F32_MASK) : ((cappedC > 0U) ? cappedC : 1U);

        const uint64_t totalTiles = static_cast<uint64_t>(this->tiling_.batchCount) * this->tiling_.tilesPerBatch;
        const uint64_t loopStart =
            this->batchContigMode_ ? static_cast<uint64_t>(this->bBegin_) : static_cast<uint64_t>(this->blockIdx_);
        const uint64_t loopEnd = this->batchContigMode_ ? static_cast<uint64_t>(this->bEnd_) : totalTiles;
        const uint64_t loopStep = this->batchContigMode_ ? 1ULL : static_cast<uint64_t>(this->tiling_.usedCoreNum);

        for (uint64_t tid = loopStart; tid < loopEnd; tid += loopStep) {
            RunTile(tid);
        }
    }

private:
    GEMV_INLINE void LoadBatchX(GlobalTensor<TIn> xGm)
    {
        LoadVecFast<TIn>(
            xGm, this->geom_.startOffX, this->geom_.incx64, 0U, this->tiling_.m, this->ub_.xIn, this->ub_.winIn,
            this->ub_.off, this->ev_.mte2V2, this->ev_.vMte22);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(this->ub_.x32, this->ub_.xIn, this->tiling_.m);
        }
        ZeroX32Tail(this->ub_.x32, this->tiling_.m);
    }

    GEMV_INLINE void ComputeTileDots(LocalTensor<float> aCur, LocalTensor<float> dotDst, uint32_t cCnt)
    {
        ComputeDotBlock(aCur, this->ub_.x32, this->ub_.sums, dotDst, cCnt, this->tiling_.m, this->rowStride_);
    }

    GEMV_INLINE void FlushBlock(GlobalTensor<TOut> yGm, bool isLast, uint32_t outBufStart, uint32_t flushCnt)
    {
        (void)isLast;
        this->FlushTransTOutput(yGm, outBufStart, flushCnt);
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        if (!this->PreparePermutedTile(tid, 0ULL, aGm, xGm, yGm, colBegin, colEnd, batchChanged)) {
            return;
        }
        if (batchChanged) {
            LoadBatchX(xGm);
        }
        this->RunDoubleBufColLoop(this, aGm, yGm, colBegin, colEnd);
    }
};

template <typename TIn, typename TOut>
class GemvBatchedTBigMKernel
    : private TransTCommon<TIn, TOut, std::is_same<TIn, float>::value ? T_BIGM_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16> {
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? T_BIGM_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16;
    friend class TransTCommon<TIn, TOut, kSlotElems>;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!this->InitCommon(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_TRANS_T_TBUFS(pipe, kSlotElems);
        InitRowTiling();

        const uint64_t totalTiles = static_cast<uint64_t>(this->tiling_.batchCount) * this->tiling_.tilesPerBatch;
        const uint64_t loopStart =
            this->batchContigMode_ ?
                static_cast<uint64_t>(this->bBegin_) :
                SafeDivU64(static_cast<uint64_t>(this->blockIdx_) * totalTiles, this->tiling_.usedCoreNum);
        const uint64_t loopEnd =
            this->batchContigMode_ ?
                static_cast<uint64_t>(this->bEnd_) :
                SafeDivU64(static_cast<uint64_t>(this->blockIdx_ + 1U) * totalTiles, this->tiling_.usedCoreNum);

        for (uint64_t tid = loopStart; tid < loopEnd; ++tid) {
            RunTile(tid);
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
        }
    }

private:
    static constexpr int64_t kPrefetchXMinStride = 8LL;
    static constexpr int64_t kPrefetchXMaxStride = 64LL;

    GEMV_INLINE void InitRowTiling()
    {
        aInBytes_ = PING_PONG_SLOTS * kSlotElems * static_cast<uint32_t>(sizeof(TIn));
        rCnt_ = this->tiling_.m;
        this->rowStride_ = AlignUpU32(rCnt_, REDUCE_CONTIG_BLOCK_ELEMS);
        const uint32_t rawMaxC = SafeDivU32(kSlotElems, this->rowStride_);
        const uint32_t maxBySums = SafeDivU32(REDUCE_SUMS_BUF_ELEMS, this->rowStride_ / BLK_F32_ELEMS);
        const uint32_t cappedC = (rawMaxC < maxBySums) ? rawMaxC : maxBySums;
        this->colTile_ = (cappedC > 0U) ? ((cappedC < T_SUMS_COLS) ? cappedC : T_SUMS_COLS) : 1U;
        lastBlk_ = (rCnt_ / VEC_F32_ELEMS) * VEC_F32_ELEMS;
        rem_ = rCnt_ & VEC_F32_MASK;
        aligned64_ = AlignUpU32(rCnt_, VEC_F32_ELEMS);

        gapYBytes_ =
            (this->geom_.absIncy > 0ULL) ? ((this->geom_.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        canDefer2DY_ = this->betaZero_ && (this->geom_.absIncx >= SMALL_STRIDE_MAX_U64) &&
                       (rCnt_ > BIG_LOAD_MIN_COUNT) && (this->geom_.absIncy > SMALL_STRIDE_MAX_U64) &&
                       (gapYBytes_ <= UINT32_MAX_U64);
        const uint64_t totalXBytes =
            this->geom_.spanX * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(this->tiling_.batchCount);
        xL2Off_ =
            GetL2BypassOffset(this->geom_.absIncx > SMALL_STRIDE_MAX_U64 && totalXBytes >= BIGM_L2_BYPASS_THRESHOLD);
        mte3Pending_ = false;
    }

    GEMV_INLINE void LoadBatchXBig(GlobalTensor<TIn> xGm)
    {
        LoadVecFastBig<TIn>(
            xGm, this->geom_.startOffX, this->geom_.incx64, 0U, rCnt_, this->ub_.xIn, this->ub_.winIn, this->ub_.aIn,
            aInBytes_, this->ub_.off, this->ev_.mte2V0, this->ev_.mte2V1, this->ev_.vMte20, this->ev_.vMte21);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(this->ub_.x32, this->ub_.xIn, rCnt_);
        }
        if (rem_ != 0U) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
            Duplicate(this->ub_.x32[lastBlk_], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
        }
    }

    GEMV_INLINE bool TryPrefetchAWithX(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t colBegin, uint32_t colEnd)
    {
        if constexpr (!std::is_same<TIn, float>::value) {
            return false;
        }
        if (this->geom_.incx64 <= kPrefetchXMinStride || this->geom_.incx64 > kPrefetchXMaxStride) {
            return false;
        }
        const uint32_t incx = static_cast<uint32_t>(this->geom_.incx64);
        const uint32_t bySlot = (kSlotElems - 1U) / incx + 1U;
        const uint32_t firstCnt = ((bySlot < OFF_MAX_ELEMS) ? bySlot : OFF_MAX_ELEMS) & ~BLK_F32_MASK;
        if (rCnt_ <= firstCnt || rCnt_ > PAIR_FACTOR * firstCnt) {
            return false;
        }
        const uint32_t secondCnt = rCnt_ - firstCnt;
        CopyFlat1D<TIn>(this->ub_.aIn[0U], xGm, 0U, (firstCnt - 1U) * incx + 1U);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
        CopyFlat1D<TIn>(this->ub_.aIn[kSlotElems], xGm, firstCnt * incx, (secondCnt - 1U) * incx + 1U);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V1);
        BuildLinearByteOffsets(this->ub_.off, 0, static_cast<int32_t>(incx * sizeof(TIn)), firstCnt);
        WaitFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
        VecGather<TIn>(this->ub_.xIn, this->ub_.aIn[0U], this->ub_.off, firstCnt);
        SyncHard<HardEvent::V_MTE2>(this->ev_.vMte20);

        const uint32_t cols = colEnd - colBegin;
        const uint32_t firstCols = (cols < this->colTile_) ? cols : this->colTile_;
        CopyMatrixTile2D<TIn>(
            this->ub_.aIn[0U], aGm, static_cast<uint64_t>(colBegin) * this->geom_.uLda, rCnt_, firstCols,
            this->geom_.uLda, this->rowStride_);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);

        WaitFlag<HardEvent::MTE2_V>(this->ev_.mte2V1);
        VecGather<TIn>(this->ub_.xIn[firstCnt], this->ub_.aIn[kSlotElems], this->ub_.off, secondCnt);
        ZeroX32Tail(this->ub_.x32, rCnt_);
        SyncHard<HardEvent::V_MTE2>(this->ev_.vMte21);
        return true;
    }

    GEMV_INLINE void ComputeTileDots(LocalTensor<float> aCur, LocalTensor<float> dotDst, uint32_t cCnt)
    {
        const uint32_t rs = this->rowStride_;
        const uint32_t rem = rem_;
        const uint32_t aligned64 = aligned64_;
        const uint32_t lastBlk = lastBlk_;
        LocalTensor<float> x32 = this->ub_.x32;
        const uint8_t mulReps = static_cast<uint8_t>(aligned64 / VEC_F32_ELEMS);
        const BinaryRepeatParams mulP(
            1U, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE),
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        for (uint32_t c = 0U; c < cCnt; ++c) {
            Mul(aCur[c * rs], aCur[c * rs], x32, static_cast<uint64_t>(VEC_F32_ELEMS), mulReps, mulP);
        }
        if (rem != 0U || aligned64 < rs) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(rem != 0U) ? ((~0ULL) << rem) : 0ULL, 0ULL};
            PipeBarrier<PIPE_V>();
            for (uint32_t c = 0U; c < cCnt; ++c) {
                const uint32_t off = c * rs;
                if (rem != 0U) {
                    Duplicate(aCur[off + lastBlk], 0.0F, tailMask, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
                }
                if (aligned64 < rs) {
                    Duplicate(aCur[off + aligned64], 0.0F, static_cast<int32_t>(rs - aligned64));
                }
            }
        }
        PipeBarrier<PIPE_V>();
        ReduceContig512Block(dotDst, aCur, this->ub_.sums, cCnt, rs);
    }

    GEMV_INLINE void FlushDeferred2DY(
        GlobalTensor<TOut> yGm, LocalTensor<TOut> storeSrc, uint32_t outBufStart, uint32_t flushCnt)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
            mte3Pending_ = false;
        }
        LocalTensor<TOut> expSrc = storeSrc;
        if (this->geom_.incy64 < 0LL) {
            expSrc = this->ub_.winOut[NEG_LARGE_STRIDE_CHUNK * outAlign];
            ReverseCopyToUb<TOut>(expSrc, storeSrc, this->ub_.off, flushCnt);
        }
        VecExpandTo32BBlocks<TOut>(this->ub_.winOut, expSrc, flushCnt);
        SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
        const int64_t basePhys = CalcStridedBasePhys(this->geom_.startOffY, this->geom_.incy64, outBufStart, flushCnt);
        DataCopyExtParams cp{
            static_cast<uint16_t>(flushCnt), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes_),
            0U};
        DataCopyPad(yGm[static_cast<uint64_t>(basePhys)], this->ub_.winOut, cp);
        SetFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
        mte3Pending_ = true;
    }

    GEMV_INLINE void FlushBlock(GlobalTensor<TOut> yGm, bool isLast, uint32_t outBufStart, uint32_t flushCnt)
    {
        (void)isLast;
        ScaleAddBetaAndCast<TOut>(
            this->ub_.dotsOut, yGm, this->geom_.startOffY, this->geom_.incy64, outBufStart, flushCnt,
            this->tiling_.alpha, this->tiling_.beta, this->betaZero_, this->ub_.y, this->ub_.y32, this->ub_.winOut,
            this->ub_.off, this->ev_.mte2V2, this->ev_.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? this->ub_.dotsOut.template ReinterpretCast<TOut>() : this->ub_.y;
        if (canDefer2DY_ && flushCnt <= NEG_LARGE_STRIDE_CHUNK) {
            FlushDeferred2DY(yGm, storeSrc, outBufStart, flushCnt);
            return;
        }
        if (mte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(this->ev_.mte3V0);
            mte3Pending_ = false;
        }
        StoreVecFast<TOut>(
            yGm, this->geom_.startOffY, this->geom_.incy64, outBufStart, flushCnt, storeSrc, this->ub_.winOut,
            this->ub_.off, this->ub_.storeOff, this->ev_.mte2V2, this->ev_.vMte22, this->ev_.vMte30, this->ev_.mte3V0);
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        if (!this->PreparePermutedTile(tid, xL2Off_, aGm, xGm, yGm, colBegin, colEnd, batchChanged)) {
            return;
        }
        const bool firstPrefetched = batchChanged && TryPrefetchAWithX(aGm, xGm, colBegin, colEnd);
        if (batchChanged && !firstPrefetched) {
            LoadBatchXBig(xGm);
        }
        this->template RunDoubleBufColLoop<std::is_same<TIn, float>::value>(
            this, aGm, yGm, colBegin, colEnd, firstPrefetched);
    }

    uint32_t aInBytes_ = 0U;
    uint32_t rCnt_ = 0U;
    uint32_t lastBlk_ = 0U;
    uint32_t rem_ = 0U;
    uint32_t aligned64_ = 0U;
    uint64_t gapYBytes_ = 0ULL;
    uint64_t xL2Off_ = 0ULL;
    bool canDefer2DY_ = false;
    bool mte3Pending_ = false;
};

template <typename TIn, typename TOut>
class GemvBatchedTLargeMKernel
    : private TransTCommon<TIn, TOut, std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16> {
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32 : T_SLOT_ELEMS_F16;
    // Keep rowStride / 8 <= 192 (fits uint8_t repeat stride) and maxC * 192 <= 2048 (fits bSums).
    static constexpr uint32_t kLargeMRTile = 1536U;

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!this->InitCommon(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_TRANS_T_TBUFS(pipe, kSlotElems);
        const uint32_t maxC = SafeDivU32(kSlotElems, kLargeMRTile);
        this->colTile_ = (maxC < T_SUMS_COLS) ? ((maxC > 0U) ? maxC : 1U) : T_SUMS_COLS;

        const uint64_t totalTiles = static_cast<uint64_t>(this->tiling_.batchCount) * this->tiling_.tilesPerBatch;
        for (uint64_t tid = static_cast<uint64_t>(this->blockIdx_); tid < totalTiles;
             tid += static_cast<uint64_t>(this->tiling_.usedCoreNum)) {
            RunTile(tid);
        }
    }

private:
    GEMV_INLINE void LoadSingleBatchPtrs(
        uint32_t b, GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(this->ub_.ptr[0U], this->aArrayGm_[b], cpP, noPadP);
        DataCopyPad(this->ub_.ptr[PTR_CHUNK], this->xArrayGm_[b], cpP, noPadP);
        DataCopyPad(this->ub_.ptr[PTR_Y_SLOT * PTR_CHUNK], this->yArrayGm_[b], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(this->ev_.mte2S);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(this->ub_.ptr.GetValue(0U)), this->geom_.spanA);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(this->ub_.ptr.GetValue(PTR_CHUNK)), this->geom_.spanX);
        yGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ TOut*>(this->ub_.ptr.GetValue(PTR_Y_SLOT * PTR_CHUNK)), this->geom_.spanY);
        SyncHard<HardEvent::S_MTE2>(this->ev_.sMte2);
    }

    GEMV_INLINE void AccumulateColStrip(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t cStart, uint32_t cCnt)
    {
        Duplicate(this->ub_.dotsOut, 0.0F, static_cast<int32_t>(cCnt));
        PipeBarrier<PIPE_V>();
        for (uint32_t rStart = 0U; rStart < this->tiling_.m; rStart += kLargeMRTile) {
            const uint32_t rCnt = (this->tiling_.m - rStart < kLargeMRTile) ? (this->tiling_.m - rStart) : kLargeMRTile;
            const uint32_t rowStride = AlignUpU32(rCnt, VEC_F32_ELEMS);
            LoadVecFast<TIn>(
                xGm, this->geom_.startOffX, this->geom_.incx64, rStart, rCnt, this->ub_.xIn, this->ub_.winIn,
                this->ub_.off, this->ev_.mte2V2, this->ev_.vMte22);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(this->ub_.x32, this->ub_.xIn, rCnt);
            }
            ZeroX32Tail(this->ub_.x32, rCnt);
            CopyMatrixTile2D<TIn>(
                this->ub_.aIn[0U], aGm, static_cast<uint64_t>(cStart) * this->geom_.uLda + rStart, rCnt, cCnt,
                this->geom_.uLda, rowStride);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V0);
            LocalTensor<float> aCur =
                std::is_same<TIn, float>::value ? this->ub_.aIn[0U].template ReinterpretCast<float>() : this->ub_.a32;
            if constexpr (!std::is_same<TIn, float>::value) {
                Cast(aCur, this->ub_.aIn[0U], RoundMode::CAST_NONE, cCnt * rowStride);
                PipeBarrier<PIPE_V>();
            }
            ComputeDotBlock(aCur, this->ub_.x32, this->ub_.sums, this->ub_.dots, cCnt, rCnt, rowStride);
            Add(this->ub_.dotsOut, this->ub_.dotsOut, this->ub_.dots, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte20);
        }
    }

    GEMV_INLINE void RunTile(uint64_t tid)
    {
        const uint32_t b = static_cast<uint32_t>(SafeDivU64(tid, this->tiling_.tilesPerBatch));
        const uint32_t t = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * this->tiling_.tilesPerBatch);
        uint32_t colBegin = 0U;
        uint32_t colEnd = this->tiling_.n;
        ComputeGroupTileBounds(this->tiling_.n, AlignElems<TOut>(), this->tiling_.tilesPerBatch, t, colBegin, colEnd);
        if (colBegin >= colEnd) {
            return;
        }
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        LoadSingleBatchPtrs(b, aGm, xGm, yGm);

        for (uint32_t cStart = colBegin; cStart < colEnd; cStart += this->colTile_) {
            const uint32_t cCnt = (colEnd - cStart < this->colTile_) ? (colEnd - cStart) : this->colTile_;
            AccumulateColStrip(aGm, xGm, cStart, cCnt);
            this->FlushTransTOutput(yGm, cStart, cCnt);
        }
    }
};

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t, GemvBatchedTKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_bigm, GemvBatchedTBigMKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_largem, GemvBatchedTLargeMKernel)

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
 * \file gemv_batched_t_fast_kernel.cpp
 * \brief Ascend C Trans=T/C fast-path kernels (TFlat, TFlatMid, TFlatMidSmallY, T1Tiny)
 *        for aclblasGemvBatched on Atlas A2/A3 (arch22 / dav-2201).
 */

#include "gemv_batched_t_fast_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

template <typename TIn, typename TOut>
GEMV_INLINE void PrepareShiftBankAndPrefetchA(
    GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, const GemvBatchGeometry& geom, uint32_t m, uint32_t shiftStride,
    uint32_t colBegin, uint32_t firstCols, bool batchChanged, FastIoBufs<TIn, TOut>& io, LocalTensor<float> xShift,
    LocalTensor<uint32_t> shiftOff, const GemvCoreEvents& ev)
{
    LocalTensor<float> xPad = std::is_same<TIn, float>::value ? io.xIn.template ReinterpretCast<float>() : io.x32;
    if (batchChanged) {
        if constexpr (std::is_same<TIn, float>::value) {
            LoadVecFast<float>(
                xGm, geom.startOffX, geom.incx64, 0U, m, xPad[BLK_F32_ELEMS],
                io.winIn.template ReinterpretCast<float>(), io.off, ev.mte2V2, ev.vMte22);
        } else {
            LoadVecFast<TIn>(xGm, geom.startOffX, geom.incx64, 0U, m, io.xIn, io.winIn, io.off, ev.mte2V2, ev.vMte22);
        }
    }
    CopyFlat1D<TIn>(io.aInAll[0U], aGm, static_cast<uint64_t>(colBegin) * m, firstCols * m);
    SetFlag<HardEvent::MTE2_V>(ev.mte2V0);
    if (batchChanged) {
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(xPad[BLK_F32_ELEMS], io.xIn, m);
        }
        Duplicate(xPad[0U], 0.0F, static_cast<int32_t>(BLK_F32_ELEMS));
        ZeroTailFloats(xPad, BLK_F32_ELEMS + m, AlignUpU32(BLK_F32_ELEMS + shiftStride, VEC_F32_ELEMS));
        Adds(xShift[0U], xPad[BLK_F32_ELEMS], 0.0F, static_cast<int32_t>(shiftStride));
        for (uint32_t s = 1U; s < BLK_F32_ELEMS; ++s) {
            Gather(
                xShift[s * shiftStride], xPad, shiftOff, (BLK_F32_ELEMS - s) * static_cast<uint32_t>(sizeof(float)),
                shiftStride);
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename TIn>
GEMV_INLINE void PrefetchNextATile(
    GlobalTensor<TIn> aGm, LocalTensor<TIn> aInAll, uint32_t slotElems, uint32_t nextSlot, uint32_t colBegin,
    uint32_t cOff, uint32_t nextOff, uint32_t totalC, uint32_t colTile, uint32_t m, const GemvCoreEvents& ev)
{
    if (nextOff >= totalC) {
        return;
    }
    const uint32_t nextCols = (totalC - nextOff < colTile) ? (totalC - nextOff) : colTile;
    const event_t nxtMte2V = (nextSlot == 0U) ? ev.mte2V0 : ev.mte2V1;
    const event_t nxtVMte2 = (nextSlot == 0U) ? ev.vMte20 : ev.vMte21;
    if (cOff >= colTile) {
        WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
    }
    CopyFlat1D<TIn>(aInAll[nextSlot * slotElems], aGm, static_cast<uint64_t>(colBegin + nextOff) * m, nextCols * m);
    SetFlag<HardEvent::MTE2_V>(nxtMte2V);
}

template <typename Kernel, typename TIn, typename TOut, bool kAllowMerge = false, bool kAllowXL2 = false>
GEMV_INLINE void RunShiftBankTile(
    Kernel* self, FastTiledContext<TIn, TOut>& ctx, uint64_t tid, uint32_t outAlign, uint32_t slotElems,
    uint32_t shiftStride, uint32_t colTile, LocalTensor<float> xShift, LocalTensor<uint32_t> shiftOff,
    uint64_t xL2Off = 0ULL, bool mergeFullBatch = false)
{
    uint32_t colBegin = 0U;
    uint32_t colEnd = 0U;
    bool batchChanged = false;
    GlobalTensor<TIn> aGm;
    GlobalTensor<TIn> xGm;
    GlobalTensor<TOut> yGm;
    const bool tileReady = ctx.template PrepareTile<false, kAllowMerge>(
        tid, outAlign, 0ULL, colBegin, colEnd, batchChanged, aGm, xGm, yGm, mergeFullBatch);
    if (!tileReady) {
        return;
    }
    if constexpr (kAllowXL2) {
        if (xL2Off != 0ULL) {
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ctx.ptrCache.xPtr + xL2Off), ctx.geom.spanX);
        }
    } else {
        (void)xL2Off;
    }
    const uint32_t totalC = colEnd - colBegin;
    const uint32_t firstCols = (totalC < colTile) ? totalC : colTile;
    PrepareShiftBankAndPrefetchA<TIn, TOut>(
        aGm, xGm, ctx.geom, ctx.tiling.m, shiftStride, colBegin, firstCols, batchChanged, ctx.io, xShift, shiftOff,
        ctx.ev);
    uint32_t slot = 0U;
    uint32_t outBufStart = colBegin;
    uint32_t outBufCount = 0U;
    for (uint32_t cOff = 0U; cOff < totalC; cOff += colTile) {
        const uint32_t cCnt = (totalC - cOff < colTile) ? (totalC - cOff) : colTile;
        const uint32_t nextOff = cOff + colTile;
        const bool releaseEarly = (nextOff + colTile < totalC);
        PrefetchNextATile<TIn>(
            aGm, ctx.io.aInAll, slotElems, 1U - slot, colBegin, cOff, nextOff, totalC, colTile, ctx.tiling.m, ctx.ev);
        const uint32_t validElems = cCnt * ctx.tiling.m;
        LocalTensor<float> aCur =
            WaitAndCastATile<TIn, true>(ctx.io.aInAll, ctx.io.a32, slotElems, slot, validElems, releaseEarly, ctx.ev);
        self->ProcessColStep(
            aGm, yGm, aCur, cCnt, validElems, releaseEarly, nextOff >= totalC, slot, outBufStart, outBufCount);
        slot = 1U - slot;
    }
    SyncHard<HardEvent::V_MTE2>(ctx.ev.vMte22);
}

// ============================================================================
// Non-finite guard & exact per-column recompute for FlatPackT / FlatPackT-Mid
// ============================================================================
// In the shift-bank fast path, out-of-range neighbor lanes are multiplied by 0.0f.
// For all finite inputs, finite * 0.0f == 0.0f is exact; a cross-column leak can
// only occur when a neighbor element is NaN or +/-Inf, which produces NaN in the
// affected dot product and makes the reduced sum of dots non-finite. When any dot
// in a flush block is non-finite, recompute that range column-by-column with exact
// length m so neighboring columns never interact.
constexpr uint32_t RECOMPUTE_PROD_OFF = 576U;
constexpr uint32_t RECOMPUTE_SUM_OFF = PAIR_FACTOR * RECOMPUTE_PROD_OFF;

GEMV_INLINE void QueueDotSumCheck(LocalTensor<float> dots, LocalTensor<float> scratch, uint32_t cnt, event_t evtVS)
{
    LocalTensor<float> sumOut = scratch[VEC_F32_ELEMS];
    if (cnt <= VEC_F32_ELEMS) {
        WholeReduceSum(sumOut, dots, static_cast<int32_t>(cnt), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    } else {
        Adds(scratch, dots[0U], 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        PipeBarrier<PIPE_V>();
        for (uint32_t off = VEC_F32_ELEMS; off < cnt; off += VEC_F32_ELEMS) {
            const uint32_t chunk = (cnt - off < VEC_F32_ELEMS) ? (cnt - off) : VEC_F32_ELEMS;
            Add(scratch, scratch, dots[off], static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(
            sumOut, scratch, static_cast<int32_t>(VEC_F32_ELEMS), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(evtVS);
}

GEMV_INLINE bool ConsumeDotSumCheck(LocalTensor<float> scratch, const GemvCoreEvents& ev)
{
    LocalTensor<float> sumOut = scratch[VEC_F32_ELEMS];
    WaitFlag<HardEvent::V_S>(ev.vS);
    const uint32_t bits = sumOut.template ReinterpretCast<uint32_t>().GetValue(0U);
    SyncHard<HardEvent::S_V>(ev.sV);
    return (bits & F32_EXP_MASK) == F32_EXP_MASK;
}

template <typename TIn>
GEMV_INLINE void RecomputeFlatRangeExact(
    GlobalTensor<TIn> aGm, LocalTensor<float> xShift, LocalTensor<float> workUb, LocalTensor<TIn> winIn,
    LocalTensor<float> dotsOut, uint32_t colStart, uint32_t colCnt, uint32_t m, const GemvCoreEvents& ev)
{
    LocalTensor<float> a32 = std::is_same<TIn, float>::value ? winIn.template ReinterpretCast<float>() : workUb[0U];
    LocalTensor<float> prod = workUb[RECOMPUTE_PROD_OFF];
    LocalTensor<float> sumOut = workUb[RECOMPUTE_SUM_OFF];
    DataCopyExtParams cpA{1U, static_cast<uint32_t>(m * sizeof(TIn)), 0U, 0U, 0U};
    DataCopyPadExtParams<TIn> noPadA{false, 0U, 0U, static_cast<TIn>(0.0F)};
    for (uint32_t j = 0U; j < colCnt; ++j) {
        DataCopyPad(winIn, aGm[static_cast<uint64_t>(colStart + j) * m], cpA, noPadA);
        SyncHard<HardEvent::MTE2_V>(ev.mte2V2);
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(a32, winIn, RoundMode::CAST_NONE, m);
            PipeBarrier<PIPE_V>();
        }
        Mul(prod, a32, xShift[0U], static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        for (uint32_t off = VEC_F32_ELEMS; off < m; off += VEC_F32_ELEMS) {
            const uint32_t chunk = (m - off < VEC_F32_ELEMS) ? (m - off) : VEC_F32_ELEMS;
            Add(prod[0U], prod[0U], prod[off], static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(
            sumOut, prod[0U], static_cast<int32_t>((m < VEC_F32_ELEMS) ? m : VEC_F32_ELEMS), 1, 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        SyncHard<HardEvent::V_S>(ev.vS);
        dotsOut.SetValue(j, sumOut.GetValue(0U));
        SyncHard<HardEvent::S_V>(ev.sV);
        SyncHard<HardEvent::V_MTE2>(ev.vMte22);
    }
}

template <typename TIn, typename TOut, bool kBetaZeroOnly = false>
GEMV_INLINE void GuardAndScaleFlatDots(
    GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, const GemvBatchGeometry& geom, uint32_t yStart, uint32_t count,
    const GemvBatchedTilingData& tiling, bool betaZero, LocalTensor<float> xShift, LocalTensor<float> workUb,
    FastIoBufs<TIn, TOut>& io, const GemvCoreEvents& ev)
{
    QueueDotSumCheck(io.dotsOut, workUb, count, ev.vS);
    if constexpr (!kBetaZeroOnly) {
        if (!betaZero) {
            LoadVecFast<TOut>(
                yGm, geom.startOffY, geom.incy64, yStart, count, io.y, io.winOut, io.off, ev.mte2V2, ev.vMte22);
        }
    } else {
        (void)yGm;
        (void)geom;
        (void)betaZero;
    }
    if (__builtin_expect(ConsumeDotSumCheck(workUb, ev), 0)) {
        if constexpr (!kBetaZeroOnly) {
            if (!betaZero) {
                SyncHard<HardEvent::V_MTE2>(ev.vMte22);
            }
        }
        RecomputeFlatRangeExact<TIn>(aGm, xShift, workUb, io.winIn, io.dotsOut, yStart, count, tiling.m, ev);
    }
    if (tiling.alpha != 1.0F) {
        Muls(io.dotsOut, io.dotsOut, tiling.alpha, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
    }
    if constexpr (!kBetaZeroOnly) {
        if (!betaZero) {
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(io.dotsOut, io.y.template ReinterpretCast<float>(), tiling.beta, static_cast<int32_t>(count));
                PipeBarrier<PIPE_V>();
            } else {
                CastToF32<TOut>(io.y32, io.y, count);
                Axpy(io.dotsOut, io.y32, tiling.beta, static_cast<int32_t>(count));
                PipeBarrier<PIPE_V>();
            }
            SyncHard<HardEvent::V_MTE2>(ev.vMte22);
        }
    }
    if constexpr (!std::is_same<TOut, float>::value) {
        CastFromF32<TOut>(io.y, io.dotsOut, count);
    }
}

// ============================================================================
// Kernel 3A: Dedicated Lean Zero-Gather Shift-Bank FlatPackT Kernel (17 <= m <= 129)
// ============================================================================
template <typename TIn, typename TOut, bool singleTile = false>
class GemvBatchedTFlatKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!ctx_.Begin(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        if constexpr (!singleTile) {
            if (!ctx_.plan.batchContigMode && tiling.batchCount >= tiling.usedCoreNum) {
                ctx_.plan.RebalanceContig(tiling.usedCoreNum);
            }
        }
        INIT_FAST_IO_TBUFS(
            ctx_, pipe, (singleTile ? 1U : PING_PONG_SLOTS) * kSlotElems, kSlotElems, kXPadElems, T_FLAT_OUT_BUF);
        TBuf<TPosition::VECCALC> bXShift;
        TBuf<TPosition::VECCALC> bWork;
        TBuf<TPosition::VECCALC> bStoreScr;
        TBuf<TPosition::VECCALC> bShiftOff;
        InitFlatState(pipe, bXShift, bWork, bStoreScr, bShiftOff);
        if constexpr (singleTile) {
            RunSingleTile(ctx_.plan.loopStart);
            return;
        }
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd; tid += ctx_.plan.loopStep) {
            RunShiftBankTile(this, ctx_, tid, kOutAlign, kSlotElems, shiftStride_, colTile_, xShift_, shiftOffUb_);
        }
        mte3State_.Drain(ctx_.ev);
    }

    GEMV_INLINE void ProcessColStep(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, LocalTensor<float> aCur, uint32_t cCnt, uint32_t validElems,
        bool releaseEarly, bool isLast, uint32_t slot, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        const uint32_t curG = (cCnt + BLK_F32_MASK) / BLK_F32_ELEMS;
        ZeroTailFloats(
            aCur, validElems, AlignUpU32(curG * BLK_F32_ELEMS * ctx_.tiling.m + kFlatTailGuardElems, VEC_F32_ELEMS));
        ComputeFlatDots(aCur, curG, releaseEarly, slot);

        const uint32_t totalCols = curG * BLK_F32_ELEMS;
        if (__builtin_expect((outBufCount & BLK_F32_MASK) == 0U && totalCols <= MAX_VEC_REPEAT, 1)) {
            if ASCEND_IS_AIV {
                __ubuf__ float* prodPtr = reinterpret_cast<__ubuf__ float*>(workUb_.GetPhyAddr());
                __ubuf__ float* dotDstPtr =
                    reinterpret_cast<__ubuf__ float*>(ctx_.io.dotsOut.GetPhyAddr()) + outBufCount;
                set_mask_norm();
                set_vector_mask(0ULL, VEC_MASK_ALL_U64);
                vcadd(dotDstPtr, prodPtr, static_cast<uint8_t>(totalCols), 1, 1, VEC_REP_BLKS_U8, 0);
                pipe_barrier(PIPE_V);
            }
        } else {
            WholeReduceSum(
                ctx_.io.dotsOut[outBufCount], workUb_[0U], static_cast<int32_t>(VEC_F32_ELEMS),
                static_cast<int32_t>(totalCols), 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
        }
        outBufCount += cCnt;
        FlushIfNeeded(aGm, yGm, isLast, outBufStart, outBufCount);
    }

private:
    static constexpr uint32_t kOutAlign = AlignElems<TOut>();
    static constexpr uint32_t kSingleTileSlotElems = 14592U;
    static constexpr uint32_t kSlotElems =
        singleTile ? kSingleTileSlotElems :
                     (std::is_same<TIn, float>::value ? T_SLOT_ELEMS_F32_FLAT : T_SLOT_ELEMS_F16_FLAT);
    static constexpr uint32_t kXPadElems = 256U;
    static constexpr uint32_t kFlatScrSlotBlocks = 192U;
    static constexpr uint32_t kFlatScrSlotElems = kFlatScrSlotBlocks * kOutAlign;
    static constexpr uint32_t kFlatTailGuardElems = 72U;
    static constexpr uint32_t kSlotGuardElems = 128U;
    static constexpr uint32_t kSingleMaxGroups = 14U;
    static constexpr uint32_t kOneSliceMaxGroups = 24U;
    static constexpr uint32_t kMultiSliceMaxGroups = 12U;
    static constexpr uint32_t kFlatShiftMaxStride = 192U;
    static constexpr uint32_t kFlatWorkElems = 12288U;
    static constexpr uint32_t kFlatShiftOffElems = 256U;
    static constexpr uint32_t kFlatGroupRepStrideBlks = BLK_F32_ELEMS * VEC_REPEAT_BLK_STRIDE;

    FastTiledContext<TIn, TOut> ctx_;
    StreamMte3State mte3State_{};
    LocalTensor<float> xShift_;
    LocalTensor<float> workUb_;
    LocalTensor<TOut> storeScrUb_;
    LocalTensor<uint32_t> shiftOffUb_;
    bool useStreamMte3_ = false;
    uint32_t nSlices_ = 1U;
    uint32_t shiftStride_ = VEC_F32_ELEMS;
    uint32_t colTile_ = BLK_F32_ELEMS;
    uint64_t gapYBytes_ = 0ULL;
    uint32_t blkOffK_[BLK_F32_ELEMS];
    uint32_t shiftOffK_[BLK_F32_ELEMS];

    GEMV_INLINE void RunSingleTile(uint64_t tid)
    {
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        if (!ctx_.PrepareTile(tid, kOutAlign, 0ULL, colBegin, colEnd, batchChanged, aGm, xGm, yGm)) {
            return;
        }
        const uint32_t cols = colEnd - colBegin;
        PrepareShiftBankAndPrefetchA<TIn, TOut>(
            aGm, xGm, ctx_.geom, ctx_.tiling.m, shiftStride_, colBegin, cols, batchChanged, ctx_.io, xShift_,
            shiftOffUb_, ctx_.ev);
        const uint32_t validElems = cols * ctx_.tiling.m;
        LocalTensor<float> aCur =
            WaitAndCastATile<TIn, true>(ctx_.io.aInAll, ctx_.io.a32, kSlotElems, 0U, validElems, false, ctx_.ev);
        uint32_t outCount = 0U;
        ProcessColStep(aGm, yGm, aCur, cols, validElems, false, true, 0U, colBegin, outCount);
    }

    GEMV_INLINE void InitFlatStreamAndShiftIdx(TPipe* pipe, TBuf<TPosition::VECCALC>& bStoreScr)
    {
        gapYBytes_ =
            (ctx_.geom.absIncy > 0ULL) ? ((ctx_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        useStreamMte3_ = !singleTile && (ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64) && (gapYBytes_ <= UINT32_MAX_U64);
        if constexpr (!singleTile) {
            if (useStreamMte3_) {
                ctx_.ev.InitStreamMte3(pipe);
                pipe->InitBuffer(bStoreScr, PING_PONG_SLOTS * kFlatScrSlotBlocks * ALIGN_BYTES);
                storeScrUb_ = bStoreScr.Get<TOut>();
            }
        } else {
            (void)bStoreScr;
        }
        if (useStreamMte3_) {
            if (ctx_.geom.incy64 < 0LL) {
                BuildLinearByteOffsets(
                    ctx_.io.storeOff, static_cast<int32_t>((kFlatScrSlotBlocks - 1U) * sizeof(TOut)),
                    -static_cast<int32_t>(sizeof(TOut)), kFlatScrSlotBlocks);
            }
        } else {
            InitStoreMergeOffsets<TOut, singleTile>(
                ctx_.io.storeOff, ctx_.geom.incy64, ctx_.tiling.n, ctx_.ev.vS, ctx_.ev.sV);
        }
        BuildLinearByteOffsets(shiftOffUb_, 0, static_cast<int32_t>(sizeof(float)), shiftStride_);
        const uint32_t m = ctx_.tiling.m;
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            const uint32_t pos = k * m;
            blkOffK_[k] = pos & ~BLK_F32_MASK;
            shiftOffK_[k] = (pos & BLK_F32_MASK) * shiftStride_;
        }
    }

    GEMV_INLINE void InitFlatState(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bXShift, TBuf<TPosition::VECCALC>& bWork,
        TBuf<TPosition::VECCALC>& bStoreScr, TBuf<TPosition::VECCALC>& bShiftOff)
    {
        nSlices_ = (ctx_.tiling.m + BLK_F32_MASK + VEC_F32_MASK) / VEC_F32_ELEMS;
        shiftStride_ = nSlices_ * VEC_F32_ELEMS;
        const uint32_t maxGCap =
            singleTile ? kSingleMaxGroups : ((nSlices_ == 1U) ? kOneSliceMaxGroups : kMultiSliceMaxGroups);
        const uint32_t bySlot = SafeDivU32(kSlotElems - kSlotGuardElems, BLK_F32_ELEMS * ctx_.tiling.m);
        uint32_t maxG = (bySlot < maxGCap) ? ((bySlot > 0U) ? bySlot : 1U) : maxGCap;
        if constexpr (!singleTile && kOutAlign > BLK_F32_ELEMS) {
            maxG = (maxG >= PAIR_FACTOR) ? (maxG & ~1U) : PAIR_FACTOR;
        }
        colTile_ = maxG * BLK_F32_ELEMS;

        if constexpr (!singleTile) {
            ctx_.ev.InitPingPongExtra(pipe);
        }
        pipe->InitBuffer(bXShift, BLK_F32_ELEMS * kFlatShiftMaxStride * sizeof(float));
        pipe->InitBuffer(bWork, kFlatWorkElems * sizeof(float));
        pipe->InitBuffer(bShiftOff, kFlatShiftOffElems * sizeof(uint32_t));
        xShift_ = bXShift.Get<float>();
        workUb_ = bWork.Get<float>();
        shiftOffUb_ = bShiftOff.Get<uint32_t>();
        InitFlatStreamAndShiftIdx(pipe, bStoreScr);
    }

    GEMV_INLINE void ComputeFlatDots(LocalTensor<float> aCur, uint32_t curG, bool releaseEarly, uint32_t slot)
    {
        if ASCEND_IS_AIV {
            constexpr uint8_t kGroupRepBlks = static_cast<uint8_t>(kFlatGroupRepStrideBlks);
            const uint8_t gReps = static_cast<uint8_t>(curG);
            const uint8_t aRepBlks = static_cast<uint8_t>(ctx_.tiling.m);
            __ubuf__ float* prodPtr = reinterpret_cast<__ubuf__ float*>(workUb_.GetPhyAddr());
            __ubuf__ float* aPtr = reinterpret_cast<__ubuf__ float*>(aCur.GetPhyAddr());
            __ubuf__ float* xShPtr = reinterpret_cast<__ubuf__ float*>(xShift_.GetPhyAddr());
            set_mask_norm();
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                vmul(
                    prodPtr + k * VEC_F32_ELEMS, aPtr + blkOffK_[k], xShPtr + shiftOffK_[k], gReps, 1, 1, 1,
                    kGroupRepBlks, aRepBlks, 0);
            }
            pipe_barrier(PIPE_V);
            for (uint32_t sl = 1U; sl < nSlices_; ++sl) {
                const uint32_t sOff = sl * VEC_F32_ELEMS;
                for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                    vmla(
                        prodPtr + k * VEC_F32_ELEMS, aPtr + blkOffK_[k] + sOff, xShPtr + shiftOffK_[k] + sOff, gReps, 1,
                        1, 1, kGroupRepBlks, aRepBlks, 0);
                }
                pipe_barrier(PIPE_V);
            }
        }
        if constexpr (!singleTile && std::is_same<TIn, float>::value) {
            if (releaseEarly) {
                SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
            }
        }
    }

    GEMV_INLINE void FlushIfNeeded(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, bool isLast, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        if constexpr (!singleTile) {
            if (!isLast && outBufCount < T_FLAT_FLUSH_THRESH && (outBufCount + colTile_ <= T_FLAT_OUT_BUF)) {
                return;
            }
        }
        if (outBufCount == 0U) {
            return;
        }
        constexpr bool kBetaZeroOnly = singleTile || (sizeof(TIn) == F16_BYTES);
        GuardAndScaleFlatDots<TIn, TOut, kBetaZeroOnly>(
            aGm, yGm, ctx_.geom, outBufStart, outBufCount, ctx_.tiling, ctx_.betaZero, xShift_, workUb_, ctx_.io,
            ctx_.ev);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
        if constexpr (singleTile) {
            StoreVecSmallStride<TOut>(
                yGm, ctx_.geom.startOffY, ctx_.geom.incy64, ctx_.geom.absIncy, outBufStart, outBufCount, storeSrc,
                ctx_.io.winOut, ctx_.io.off, ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30,
                ctx_.ev.mte3V0);
        } else if (useStreamMte3_) {
            StreamMte3StoreBlocks<TOut, true>(
                yGm, ctx_.geom, gapYBytes_, outBufStart, outBufCount, kFlatScrSlotBlocks, kFlatScrSlotElems, storeSrc,
                storeScrUb_, ctx_.io.winOut, ctx_.io.off, ctx_.io.storeOff, ctx_.ev, mte3State_);
        } else {
            StoreVecUnitOrSmall<TOut>(
                yGm, ctx_.geom.startOffY, ctx_.geom.incy64, outBufStart, outBufCount, storeSrc, ctx_.io.winOut,
                ctx_.io.off, ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30, ctx_.ev.mte3V0);
        }
        outBufStart += outBufCount;
        outBufCount = 0U;
    }
};

// ============================================================================
// Kernel 3A2: Dedicated Lean Zero-Gather Shift-Bank FlatPackT-Mid Kernel (130 <= m <= 520)
// - kSmallYFast == true specializes beta==0, small-stride y (<= 512 cols) with
//   prefetched y GM windows + ping-pong async MTE3 + multi-tile batch merging (<13 KB)
// ============================================================================
template <typename TIn, typename TOut, bool kSmallYFast = false>
class GemvBatchedTFlatMidKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!ctx_.Begin(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        if (!ctx_.plan.batchContigMode && (kSmallYFast || ctx_.tiling.batchCount >= ctx_.tiling.usedCoreNum)) {
            // Keep column tiles of the same batch on the same core to reuse the shift bank and x load.
            ctx_.plan.RebalanceContig(tiling.usedCoreNum);
        }
        INIT_FAST_IO_TBUFS(ctx_, pipe, PING_PONG_SLOTS * kSlotElems, kSlotElems, kXPadElems, kMidOutBuf);
        TBuf<TPosition::VECCALC> bXShift;
        TBuf<TPosition::VECCALC> bWork;
        TBuf<TPosition::VECCALC> bSums;
        TBuf<TPosition::VECCALC> bShiftOff;
        TBuf<TPosition::VECCALC> bYPref;
        TBuf<TPosition::VECCALC> bYOut;
        InitMidState(pipe, bXShift, bWork, bSums, bShiftOff, bYPref, bYOut);
        if constexpr (kSmallYFast) {
            RunSmallYLoop();
        } else {
            RunStandardLoop();
        }
    }

    GEMV_INLINE void ProcessColStep(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, LocalTensor<float> aCur, uint32_t cCnt, uint32_t validElems,
        bool releaseEarly, bool isLast, uint32_t slot, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        ZeroMidTileTail(aCur, validElems);
        const bool willFlush = kSmallYFast ? isLast :
                                             (isLast || (outBufCount + cCnt >= kMidFlushThresh) ||
                                              (outBufCount + cCnt + colTile_ > kMidOutBuf));
        ComputeMidColDots(aCur, cCnt, releaseEarly, willFlush, slot, outBufCount);
        outBufCount += cCnt;
        FlushMidIfNeeded(aGm, yGm, isLast, outBufStart, outBufCount);
    }

private:
    static constexpr uint32_t kOutAlign = AlignElems<TOut>();
    static constexpr uint32_t kSlotElems = 8704U;
    static constexpr uint32_t kMaxCols = 16U;
    static constexpr uint32_t kXPadElems = 640U;
    static constexpr uint32_t kMidOutBuf = 512U;
    static constexpr uint32_t kMidFlushThresh = kMidOutBuf;
    static constexpr uint32_t kMidDefaultShiftStride = 192U;
    static constexpr uint32_t kMidSlotGuardElems = 128U;
    static constexpr uint32_t kMidMaxShiftStride = 576U;
    static constexpr uint32_t kMidSumsPerCol = kMidMaxShiftStride / BLK_F32_ELEMS;
    static constexpr uint32_t kMidSumsRepStrideBlks = kMidSumsPerCol / BLK_F32_ELEMS;
    static constexpr uint32_t kMidSmallYChunks = 2U;
    static constexpr uint32_t kMidSmallYChunkElems = GM_WIN_MAX_SPAN;
    static constexpr uint32_t kMidSmallYSlotElems = kMidSmallYChunks * kMidSmallYChunkElems;
    static constexpr uint64_t kMidL2BypassMinXBytes = 8388608ULL; // 8 MiB

    FastTiledContext<TIn, TOut> ctx_;
    LocalTensor<float> xShift_;
    LocalTensor<float> workUb_;
    LocalTensor<float> sumsUb_;
    LocalTensor<uint32_t> shiftOffUb_;
    LocalTensor<TOut> yPrefUb_;
    LocalTensor<TOut> yOutAllUb_;
    StreamMte3State mte3State_{};
    event_t yPrefMte2V_ = EVENT_ID0;
    uint32_t shiftStride_ = kMidDefaultShiftStride;
    uint32_t colTile_ = 1U;
    uint32_t smallYChunkCap_ = SMALL_STRIDE_MAX_CHUNK;
    uint32_t smallYPtrBEnd_ = 0U;
    bool smallYPtrContig_ = false;
    uint64_t xL2Off_ = 0ULL;
    uint32_t prefChunkCnt_[kMidSmallYChunks] = {0U, 0U};
    uint32_t prefChunkSpan_[kMidSmallYChunks] = {0U, 0U};
    int64_t prefBasePhys_[kMidSmallYChunks] = {0LL, 0LL};

    GEMV_INLINE void DecodeSmallYRun(
        uint64_t& tid, uint32_t tpb, uint32_t& b, uint32_t& colBegin, uint32_t& colEnd) const
    {
        if (ctx_.plan.batchContigMode || tpb <= 1U) {
            b = static_cast<uint32_t>(tid);
            tid += ctx_.plan.loopStep;
        } else if (ctx_.plan.loopStep == 1ULL) {
            b = static_cast<uint32_t>(SafeDivU64Common(tid, tpb));
            const uint32_t tStart = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * tpb);
            const uint64_t batchEndTid = static_cast<uint64_t>(b + 1U) * tpb;
            const uint64_t runEnd = (batchEndTid < ctx_.plan.loopEnd) ? batchEndTid : ctx_.plan.loopEnd;
            const uint32_t tEnd = static_cast<uint32_t>(runEnd - static_cast<uint64_t>(b) * tpb);
            uint32_t dummy = 0U;
            ComputeGroupTileBounds(ctx_.tiling.n, kOutAlign, tpb, tStart, colBegin, dummy);
            ComputeGroupTileBounds(ctx_.tiling.n, kOutAlign, tpb, tEnd - 1U, dummy, colEnd);
            tid = runEnd;
        } else {
            uint32_t t = 0U;
            ctx_.plan.DecodeTile(tid, tpb, b, t);
            ComputeGroupTileBounds(ctx_.tiling.n, kOutAlign, tpb, t, colBegin, colEnd);
            tid += ctx_.plan.loopStep;
        }
    }

    GEMV_INLINE void RunSmallYLoop()
    {
        const uint32_t tpb = ctx_.tiling.tilesPerBatch;
        if (!ctx_.plan.batchContigMode && ctx_.plan.loopStep == 1ULL && ctx_.plan.loopStart < ctx_.plan.loopEnd &&
            tpb > 0U) {
            const uint32_t lastB = static_cast<uint32_t>(SafeDivU64Common(ctx_.plan.loopEnd - 1ULL, tpb));
            smallYPtrContig_ = true;
            smallYPtrBEnd_ = lastB + 1U;
        } else {
            smallYPtrContig_ = ctx_.plan.batchContigMode;
            smallYPtrBEnd_ = ctx_.plan.bEnd;
        }
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd;) {
            uint32_t b = 0U;
            uint32_t colBegin = 0U;
            uint32_t colEnd = ctx_.tiling.n;
            DecodeSmallYRun(tid, tpb, b, colBegin, colEnd);
            if (colBegin < colEnd) {
                RunMidSmallYTile(b, colBegin, colEnd);
            }
        }
        mte3State_.Drain(ctx_.ev);
    }

    GEMV_INLINE void RunStandardLoop()
    {
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd; tid += ctx_.plan.loopStep) {
            const bool mergeFull = !ctx_.plan.batchContigMode && (ctx_.plan.loopStep == 1ULL) &&
                                   (ctx_.tiling.tilesPerBatch == PAIR_FACTOR) && ((tid & 1ULL) == 0ULL) &&
                                   (tid + 1ULL < ctx_.plan.loopEnd);
            RunShiftBankTile<GemvBatchedTFlatMidKernel, TIn, TOut, true, std::is_same<TIn, float>::value>(
                this, ctx_, tid, kOutAlign, kSlotElems, shiftStride_, colTile_, xShift_, shiftOffUb_, xL2Off_,
                mergeFull);
            if (mergeFull) {
                ++tid;
            }
        }
    }

    GEMV_INLINE void ZeroMidTileTail(LocalTensor<float> aCur, uint32_t validElems) const
    {
        if constexpr (kSmallYFast) {
            if ((validElems & BLK_F32_MASK) == 0U) {
                Duplicate(aCur[validElems], 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        ZeroTailFloats(aCur, validElems, AlignUpU32(validElems + VEC_F32_ELEMS, VEC_F32_ELEMS));
    }

    GEMV_INLINE void ComputeMidColDots(
        LocalTensor<float> aCur, uint32_t cCnt, bool releaseEarly, bool willFlush, uint32_t slot, uint32_t outBufCount)
    {
        const uint32_t m = ctx_.tiling.m;
        const uint32_t ss = shiftStride_;
        if (__builtin_expect((outBufCount & BLK_F32_MASK) == 0U, 1)) {
            const uint8_t ssReps = static_cast<uint8_t>(ss / VEC_F32_ELEMS);
            const uint8_t ssBlks = static_cast<uint8_t>(ss / BLK_F32_ELEMS);
            const uint8_t cReps = static_cast<uint8_t>(cCnt);
            ShiftBankMulColsRaw(workUb_, aCur, xShift_, cCnt, m, ss, ssReps);
            if constexpr (std::is_same<TIn, float>::value) {
                if (releaseEarly) {
                    SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
                }
            }
            FoldWorkSlicesAndVcaddRaw(ctx_.io.dotsOut, outBufCount, workUb_, ssReps, cReps, ssBlks, willFlush);
        } else {
            uint32_t pos = 0U;
            for (uint32_t c = 0U; c < cCnt; ++c) {
                Mul(workUb_[c * ss], aCur[pos & ~BLK_F32_MASK], xShift_[(pos & BLK_F32_MASK) * ss],
                    static_cast<int32_t>(ss));
                pos += m;
            }
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same<TIn, float>::value) {
                if (releaseEarly) {
                    SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
                }
            }
            ReduceMidDots(ctx_.io.dotsOut[outBufCount], cCnt, willFlush);
        }
    }

    GEMV_INLINE void FlushMidIfNeeded(
        GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, bool isLast, uint32_t& outBufStart, uint32_t& outBufCount)
    {
        if constexpr (kSmallYFast) {
            if (isLast && outBufCount > 0U) {
                GuardAndScaleFlatDots<TIn, TOut, true>(
                    aGm, yGm, ctx_.geom, outBufStart, outBufCount, ctx_.tiling, true, xShift_, workUb_, ctx_.io,
                    ctx_.ev);
                LocalTensor<TOut> storeSrc =
                    std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
                FlushPrefetchedSmallY(yGm, storeSrc);
                outBufStart += outBufCount;
                outBufCount = 0U;
            }
            return;
        }
        const bool alignedReady = (outBufCount >= kMidFlushThresh);
        if (isLast || alignedReady || (outBufCount + colTile_ > kMidOutBuf)) {
            const uint32_t flushCnt = outBufCount;
            if (flushCnt > 0U) {
                GuardAndScaleFlatDots<TIn, TOut>(
                    aGm, yGm, ctx_.geom, outBufStart, flushCnt, ctx_.tiling, ctx_.betaZero, xShift_, workUb_, ctx_.io,
                    ctx_.ev);
                LocalTensor<TOut> storeSrc =
                    std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
                StoreVecFast<TOut>(
                    yGm, ctx_.geom.startOffY, ctx_.geom.incy64, outBufStart, flushCnt, storeSrc, ctx_.io.winOut,
                    ctx_.io.off, ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30, ctx_.ev.mte3V0);
                outBufStart += flushCnt;
                outBufCount = 0U;
            }
        }
    }

    GEMV_INLINE void InitMidSmallYOrL2(TPipe* pipe, TBuf<TPosition::VECCALC>& bYPref, TBuf<TPosition::VECCALC>& bYOut)
    {
        if constexpr (kSmallYFast) {
            ctx_.ev.InitStreamMte3(pipe);
            yPrefMte2V_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
            const uint64_t absIncy = ctx_.geom.absIncy;
            const uint32_t rawChunk = static_cast<uint32_t>((GM_WIN_MAX_SPAN - 1U) / absIncy + 1ULL);
            const uint32_t clamped = (rawChunk > SMALL_STRIDE_MAX_CHUNK) ? SMALL_STRIDE_MAX_CHUNK : rawChunk;
            smallYChunkCap_ = (clamped >= kOutAlign) ? (clamped & ~(kOutAlign - 1U)) : clamped;
            pipe->InitBuffer(bYPref, kMidSmallYSlotElems * static_cast<uint32_t>(sizeof(TOut)));
            pipe->InitBuffer(bYOut, PING_PONG_SLOTS * kMidSmallYSlotElems * static_cast<uint32_t>(sizeof(TOut)));
            yPrefUb_ = bYPref.Get<TOut>();
            yOutAllUb_ = bYOut.Get<TOut>();
        } else {
            (void)bYPref;
            (void)bYOut;
            if constexpr (std::is_same<TIn, float>::value) {
                const uint64_t totalXBytes = ctx_.geom.spanX * static_cast<uint64_t>(sizeof(TIn)) *
                                             static_cast<uint64_t>(ctx_.tiling.batchCount);
                xL2Off_ = GetL2BypassOffset(
                    ctx_.geom.absIncx * static_cast<uint64_t>(sizeof(TIn)) > BIG_LOAD_1D_MAX_STEP_BYTES &&
                    totalXBytes >= kMidL2BypassMinXBytes);
            }
        }
    }

    GEMV_INLINE void InitMidState(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bXShift, TBuf<TPosition::VECCALC>& bWork,
        TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bShiftOff, TBuf<TPosition::VECCALC>& bYPref,
        TBuf<TPosition::VECCALC>& bYOut)
    {
        ctx_.ev.InitPingPongExtra(pipe);
        shiftStride_ = AlignUpU32(ctx_.tiling.m + BLK_F32_MASK, VEC_F32_ELEMS);
        const uint32_t bySlot = SafeDivU32(kSlotElems - kMidSlotGuardElems, ctx_.tiling.m);
        const uint32_t rawColTile = (bySlot < kMaxCols) ? ((bySlot > 0U) ? bySlot : 1U) : kMaxCols;
        colTile_ = (rawColTile >= BLK_F32_ELEMS) ? (rawColTile & ~BLK_F32_MASK) : rawColTile;

        pipe->InitBuffer(bXShift, BLK_F32_ELEMS * kMidMaxShiftStride * sizeof(float));
        pipe->InitBuffer(bWork, kMaxCols * kMidMaxShiftStride * sizeof(float));
        pipe->InitBuffer(bSums, kMaxCols * kMidSumsPerCol * sizeof(float));
        pipe->InitBuffer(bShiftOff, kXPadElems * sizeof(uint32_t));
        xShift_ = bXShift.Get<float>();
        workUb_ = bWork.Get<float>();
        sumsUb_ = bSums.Get<float>();
        shiftOffUb_ = bShiftOff.Get<uint32_t>();

        InitStoreMergeOffsets<TOut>(ctx_.io.storeOff, ctx_.geom.incy64, ctx_.tiling.n, ctx_.ev.vS, ctx_.ev.sV);
        BuildLinearByteOffsets(shiftOffUb_, 0, static_cast<int32_t>(sizeof(float)), shiftStride_);
        InitMidSmallYOrL2(pipe, bYPref, bYOut);
    }

    GEMV_INLINE void PrefetchSmallYWindows(GlobalTensor<TOut> yGm, uint32_t colBegin, uint32_t totalC)
    {
        // Prefetch small-stride y windows during the A loop so store-time MTE2 wait is hidden.
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        const uint32_t c0 = (totalC < smallYChunkCap_) ? totalC : smallYChunkCap_;
        const uint32_t c1 = totalC - c0;
        prefChunkCnt_[0U] = c0;
        prefChunkCnt_[1U] = c1;
        prefChunkSpan_[0U] = static_cast<uint32_t>(static_cast<uint64_t>(c0 - 1U) * ctx_.geom.absIncy + 1ULL);
        prefBasePhys_[0U] = CalcStridedBasePhys(ctx_.geom.startOffY, ctx_.geom.incy64, colBegin, c0);
        DataCopyExtParams cp0{1U, static_cast<uint32_t>(prefChunkSpan_[0U] * sizeof(TOut)), 0U, 0U, 0U};
        DataCopyPad(yPrefUb_[0U], yGm[static_cast<uint64_t>(prefBasePhys_[0U])], cp0, noPadY);
        if (c1 > 0U) {
            prefChunkSpan_[1U] = static_cast<uint32_t>(static_cast<uint64_t>(c1 - 1U) * ctx_.geom.absIncy + 1ULL);
            prefBasePhys_[1U] = CalcStridedBasePhys(ctx_.geom.startOffY, ctx_.geom.incy64, colBegin + c0, c1);
            DataCopyExtParams cp1{1U, static_cast<uint32_t>(prefChunkSpan_[1U] * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(yPrefUb_[kMidSmallYChunkElems], yGm[static_cast<uint64_t>(prefBasePhys_[1U])], cp1, noPadY);
        }
        SetFlag<HardEvent::MTE2_V>(yPrefMte2V_);
    }

    GEMV_INLINE void RunMidSmallYTile(uint32_t b, uint32_t colBegin, uint32_t colEnd)
    {
        const bool batchChanged = ctx_.ptrCache.FetchBatchPtrs(
            b, smallYPtrBEnd_, smallYPtrContig_, ctx_.aArrayGm, ctx_.xArrayGm, ctx_.yArrayGm, ctx_.io.ptr,
            ctx_.ev.mte2S, ctx_.ev.sMte2);
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        SetBatchGlobalTensors<TIn, TOut>(ctx_.ptrCache, ctx_.geom, 0ULL, aGm, xGm, yGm);

        const uint32_t totalC = colEnd - colBegin;
        const uint32_t firstCols = (totalC < colTile_) ? totalC : colTile_;
        PrepareShiftBankAndPrefetchA<TIn, TOut>(
            aGm, xGm, ctx_.geom, ctx_.tiling.m, shiftStride_, colBegin, firstCols, batchChanged, ctx_.io, xShift_,
            shiftOffUb_, ctx_.ev);
        PrefetchSmallYWindows(yGm, colBegin, totalC);

        uint32_t slot = 0U;
        uint32_t outBufStart = colBegin;
        uint32_t outBufCount = 0U;
        for (uint32_t cOff = 0U; cOff < totalC; cOff += colTile_) {
            const uint32_t cCnt = (totalC - cOff < colTile_) ? (totalC - cOff) : colTile_;
            const uint32_t nextOff = cOff + colTile_;
            const bool releaseEarly = (nextOff + colTile_ < totalC);
            PrefetchNextATile<TIn>(
                aGm, ctx_.io.aInAll, kSlotElems, 1U - slot, colBegin, cOff, nextOff, totalC, colTile_, ctx_.tiling.m,
                ctx_.ev);
            const uint32_t validElems = cCnt * ctx_.tiling.m;
            LocalTensor<float> aCur = WaitAndCastATile<TIn, true>(
                ctx_.io.aInAll, ctx_.io.a32, kSlotElems, slot, validElems, releaseEarly, ctx_.ev);
            ProcessColStep(
                aGm, yGm, aCur, cCnt, validElems, releaseEarly, nextOff >= totalC, slot, outBufStart, outBufCount);
            slot = 1U - slot;
        }
        SyncHard<HardEvent::V_MTE2>(ctx_.ev.vMte22);
    }

    GEMV_INLINE void FlushPrefetchedSmallY(GlobalTensor<TOut> yGm, LocalTensor<TOut> storeSrc)
    {
        WaitFlag<HardEvent::MTE2_V>(yPrefMte2V_);
        const uint32_t outSlot = mte3State_.slot;
        if (mte3State_.IsCurUsed()) {
            WaitFlag<HardEvent::MTE3_V>((outSlot == 0U) ? ctx_.ev.mte3V0 : ctx_.ev.mte3V1);
        }
        LocalTensor<TOut> outBase = yOutAllUb_[outSlot * kMidSmallYSlotElems];
        LocalTensor<TOut> gmWin = ctx_.io.winOut[GM_WIN_BASE];
        uint32_t srcOff = 0U;
        for (uint32_t ci = 0U; ci < kMidSmallYChunks; ++ci) {
            const uint32_t cCnt = prefChunkCnt_[ci];
            if (cCnt == 0U) {
                break;
            }
            const uint32_t span = prefChunkSpan_[ci];
            if (ctx_.geom.incy64 > 0LL) {
                BitExactCopyUb<TOut>(ctx_.io.winOut, storeSrc[srcOff], cCnt);
            } else {
                ReverseCopyToUb<TOut>(ctx_.io.winOut, storeSrc[srcOff], ctx_.io.off, cCnt);
            }
            BitExactCopyUb<TOut>(gmWin, yPrefUb_[ci * kMidSmallYChunkElems], span);
            VecGather<TOut>(outBase[ci * kMidSmallYChunkElems], ctx_.io.winOut, ctx_.io.storeOff, span);
            srcOff += cCnt;
        }
        SyncHard<HardEvent::V_MTE3>((outSlot == 0U) ? ctx_.ev.vMte30 : ctx_.ev.vMte31);
        for (uint32_t ci = 0U; ci < kMidSmallYChunks; ++ci) {
            if (prefChunkCnt_[ci] == 0U) {
                break;
            }
            DataCopyExtParams cpSpan{1U, static_cast<uint32_t>(prefChunkSpan_[ci] * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(yGm[static_cast<uint64_t>(prefBasePhys_[ci])], outBase[ci * kMidSmallYChunkElems], cpSpan);
        }
        SetFlag<HardEvent::MTE3_V>((outSlot == 0U) ? ctx_.ev.mte3V0 : ctx_.ev.mte3V1);
        mte3State_.MarkCurAndFlip();
    }

    GEMV_INLINE void ReduceMidDots(LocalTensor<float> dotDst, uint32_t cCnt, bool barrierAfter)
    {
        BlockReduceSumContig(sumsUb_, workUb_, cCnt * shiftStride_);
        if (shiftStride_ <= REDUCE_CONTIG_BLOCK_ELEMS) {
            WholeReduceSum(
                dotDst, sumsUb_, static_cast<int32_t>(shiftStride_ / BLK_F32_ELEMS), static_cast<int32_t>(cCnt), 1, 1,
                static_cast<int32_t>(shiftStride_ / VEC_F32_ELEMS));
        } else {
            const uint8_t repBlks = static_cast<uint8_t>(kMidSumsRepStrideBlks);
            Add(sumsUb_[0U], sumsUb_[0U], sumsUb_[VEC_F32_ELEMS], static_cast<uint64_t>(BLK_F32_ELEMS),
                static_cast<uint8_t>(cCnt), BinaryRepeatParams(1U, 1U, 1U, repBlks, repBlks, repBlks));
            PipeBarrier<PIPE_V>();
            WholeReduceSum(
                dotDst, sumsUb_, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(cCnt), 1, 1,
                static_cast<int32_t>(kMidSumsRepStrideBlks));
        }
        if (barrierAfter) {
            PipeBarrier<PIPE_V>();
        }
    }
};

template <typename TIn, typename TOut>
using GemvBatchedTFlatMidSmallYKernel = GemvBatchedTFlatMidKernel<TIn, TOut, true>;

// ============================================================================
// Kernel 3A3: Dedicated Ultra-Lean Tiny-M=1 Trans=T/C Kernel (m == 1, n <= 16, beta == 0)
// ============================================================================
struct T1TinyTBufs {
    TBuf<TPosition::VECCALC> bufAIn;
    TBuf<TPosition::VECCALC> bufA32;
    TBuf<TPosition::VECCALC> bufXIn;
    TBuf<TPosition::VECCALC> bufXPack;
    TBuf<TPosition::VECCALC> bufX32;
    TBuf<TPosition::VECCALC> bufXExp;
    TBuf<TPosition::VECCALC> bufBrcb;
    TBuf<TPosition::VECCALC> bufOut;
    TBuf<TPosition::VECCALC> bufY;
    TBuf<TPosition::VECCALC> bufYSlot;
    TBuf<TPosition::VECCALC> bufYMerged;
    TBuf<TPosition::VECCALC> bufMergeOff;
    TBuf<TPosition::VECCALC> bufOff;
    TBuf<TPosition::VECCALC> bufContigOff;
    TBuf<TPosition::VECCALC> bufPtr;
};

template <typename TIn, typename TOut>
class GemvBatchedT1TinyKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U) {
            return;
        }
        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        if (bBegin_ >= bEnd_) {
            return;
        }
        T1TinyTBufs tbufs;
        InitState(aArray, xArray, yArray, tiling, pipe, tbufs);
        for (uint32_t b0 = bBegin_; b0 < bEnd_; b0 += kChunk) {
            ProcessChunk(b0);
        }
    }

private:
    static constexpr uint32_t kAElems = AlignElems<TIn>();
    static constexpr uint32_t kChunk = 32U;
    static constexpr uint32_t kSub = 8U;
    static constexpr uint32_t kTinyMaxN = 16U;
    static constexpr uint32_t kTinyBrcbElems = 128U;
    static constexpr uint32_t kTinyF32RepBlks = kTinyMaxN / BLK_F32_ELEMS;
    static constexpr uint32_t kMergeWinOff = 32U;
    static constexpr uint32_t kMergeSlotStride = 288U;
    static constexpr uint32_t kMergedOutStride = 256U;
    static constexpr uint32_t kContigWinOff = 512U;
    static constexpr uint32_t kContigMergeMax = 2048U;
    static constexpr uint32_t kSubMergeOff = kChunk * kTinyMaxN;
    static constexpr uint32_t kSubRevOff = kSubMergeOff + kMergedOutStride;

    GemvBatchedTilingData tiling_{};
    GemvCoreEvents ev_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    LocalTensor<TIn> aInUb_;
    LocalTensor<float> a32Ub_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<TIn> xPackUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<float> xExpF_;
    LocalTensor<float> brcbUb_;
    LocalTensor<float> outF_;
    LocalTensor<TOut> yOutUb_;
    LocalTensor<TOut> ySlotUb_;
    LocalTensor<TOut> yMergedUb_;
    LocalTensor<uint32_t> mergeOffUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> contigOffUb_;
    LocalTensor<uint64_t> ptrUb_;

    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t n_ = 0U;
    uint32_t absIncy_ = 1U;
    uint32_t spanY_ = 1U;
    uint32_t contigElemBytes_ = F32_BYTES;
    uint64_t aStrideB_ = 0ULL;
    uint64_t xStrideB_ = 0ULL;
    uint64_t yStrideB_ = 0ULL;
    bool nonUnitAlpha_ = false;
    bool contigOffReady_ = false;
    bool contigMergeReady_ = false;
    bool subOffReady_ = false;
    uint64_t yAddrs_[kSub] = {};

    GEMV_INLINE void InitTinyBuffers(TPipe* pipe, T1TinyTBufs& tb)
    {
        pipe->InitBuffer(tb.bufAIn, kChunk * kTinyMaxN * sizeof(TIn));
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(tb.bufA32, kChunk * kTinyMaxN * sizeof(float));
            pipe->InitBuffer(tb.bufX32, kChunk * sizeof(float));
            a32Ub_ = tb.bufA32.Get<float>();
            x32Ub_ = tb.bufX32.Get<float>();
        }
        pipe->InitBuffer(tb.bufXIn, kSub * kAElems * sizeof(TIn));
        pipe->InitBuffer(tb.bufXPack, kChunk * sizeof(TIn));
        pipe->InitBuffer(tb.bufXExp, kChunk * kTinyMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufBrcb, kTinyBrcbElems * sizeof(float));
        pipe->InitBuffer(tb.bufOut, kChunk * kTinyMaxN * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(tb.bufY, kChunk * kTinyMaxN * sizeof(TOut));
            yOutUb_ = tb.bufY.Get<TOut>();
        }
        if (tiling_.incy != 1) {
            pipe->InitBuffer(tb.bufYSlot, (kContigWinOff + kContigMergeMax) * sizeof(TOut));
            pipe->InitBuffer(tb.bufYMerged, kContigMergeMax * sizeof(TOut));
            pipe->InitBuffer(tb.bufMergeOff, kContigMergeMax * sizeof(uint32_t));
            ySlotUb_ = tb.bufYSlot.Get<TOut>();
            yMergedUb_ = tb.bufYMerged.Get<TOut>();
            mergeOffUb_ = tb.bufMergeOff.Get<uint32_t>();
        }
        pipe->InitBuffer(tb.bufOff, kSub * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufContigOff, (kSubRevOff + kTinyMaxN) * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufPtr, PTR_ARRAY_COUNT * kChunk * sizeof(uint64_t));

        aInUb_ = tb.bufAIn.Get<TIn>();
        xInUb_ = tb.bufXIn.Get<TIn>();
        xPackUb_ = tb.bufXPack.Get<TIn>();
        xExpF_ = tb.bufXExp.Get<float>();
        brcbUb_ = tb.bufBrcb.Get<float>();
        outF_ = tb.bufOut.Get<float>();
        offUb_ = tb.bufOff.Get<uint32_t>();
        contigOffUb_ = tb.bufContigOff.Get<uint32_t>();
        ptrUb_ = tb.bufPtr.Get<uint64_t>();
    }

    GEMV_INLINE void InitState(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe,
        T1TinyTBufs& tb)
    {
        tiling_ = tiling;
        n_ = tiling_.n;
        absIncy_ = static_cast<uint32_t>(tiling_.incy > 0 ? tiling_.incy : -tiling_.incy);
        spanY_ = 1U + (n_ - 1U) * absIncy_;
        nonUnitAlpha_ = (tiling_.alpha != 1.0F);
        aStrideB_ = static_cast<uint64_t>(n_) * static_cast<uint64_t>(sizeof(TIn));
        xStrideB_ = static_cast<uint64_t>(sizeof(TIn));
        yStrideB_ = static_cast<uint64_t>(spanY_) * static_cast<uint64_t>(sizeof(TOut));
        const bool hshFast = (std::is_same<TIn, half>::value && std::is_same<TOut, half>::value && !nonUnitAlpha_);
        contigElemBytes_ = hshFast ? F16_BYTES : F32_BYTES;

        InitPtrArrays(aArray, xArray, yArray, tiling_.batchCount, aArrayGm_, xArrayGm_, yArrayGm_);
        InitTinyBuffers(pipe, tb);
        ev_.InitBasic(pipe);
    }

    GEMV_INLINE bool CheckChunkContig(uint32_t cnt, uint64_t a0, uint64_t x0, uint64_t y0) const
    {
        if (cnt < PAIR_FACTOR) {
            return false;
        }
        for (uint32_t i = 1U; i < cnt; ++i) {
            if (ptrUb_.GetValue(i) != a0 + static_cast<uint64_t>(i) * aStrideB_ ||
                ptrUb_.GetValue(kChunk + i) != x0 + static_cast<uint64_t>(i) * xStrideB_ ||
                ptrUb_.GetValue(PTR_Y_SLOT * kChunk + i) != y0 + static_cast<uint64_t>(i) * yStrideB_) {
                return false;
            }
        }
        return true;
    }

    GEMV_INLINE void EnsureContigOffsets()
    {
        if (contigOffReady_) {
            return;
        }
        const uint32_t maxB = (bEnd_ - bBegin_ < kChunk) ? (bEnd_ - bBegin_) : kChunk;
        for (uint32_t i = 0U; i < maxB; ++i) {
            const uint32_t offVal = i * contigElemBytes_;
            const uint32_t baseJ = i * n_;
            for (uint32_t j = 0U; j < n_; ++j) {
                contigOffUb_.SetValue(baseJ + j, offVal);
            }
        }
        SyncHard<HardEvent::S_V>(ev_.sV);
        contigOffReady_ = true;
    }

    GEMV_INLINE void EnsureContigMergeOffsets()
    {
        if (contigMergeReady_ || tiling_.incy == 1) {
            return;
        }
        const uint32_t maxB = (bEnd_ - bBegin_ < kChunk) ? (bEnd_ - bBegin_) : kChunk;
        constexpr uint32_t elemB = static_cast<uint32_t>(sizeof(TOut));
        const bool negY = (tiling_.incy < 0);
        for (uint32_t i = 0U; i < maxB; ++i) {
            const uint32_t yBase = i * spanY_;
            const uint32_t nBase = i * n_;
            uint32_t idx = 0U;
            uint32_t nextHit = 0U;
            for (uint32_t p = 0U; p < spanY_; ++p) {
                uint32_t offElem = kContigWinOff + yBase + p;
                if (p == nextHit) {
                    offElem = nBase + (negY ? (n_ - 1U - idx) : idx);
                    ++idx;
                    nextHit += absIncy_;
                }
                mergeOffUb_.SetValue(yBase + p, offElem * elemB);
            }
        }
        SyncHard<HardEvent::S_V>(ev_.sV);
        contigMergeReady_ = true;
    }

    GEMV_INLINE void ProcessContigChunk(uint32_t cnt, uint64_t a0, uint64_t x0, uint64_t y0, bool moreChunks)
    {
        const uint32_t totalElems = cnt * n_;
        const uint32_t totalY = cnt * spanY_;
        GlobalTensor<TIn> aGmC;
        GlobalTensor<TIn> xGmC;
        GlobalTensor<TOut> yGmC;
        aGmC.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(a0), totalElems);
        xGmC.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(x0), cnt);
        yGmC.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(y0), totalY);
        DataCopyPadExtParams<TIn> noPad1{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        DataCopyExtParams cpXC{1U, static_cast<uint32_t>(cnt * sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpAC{1U, static_cast<uint32_t>(totalElems * sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpYC{1U, static_cast<uint32_t>(totalY * sizeof(TOut)), 0U, 0U, 0U};
        DataCopyPad(xPackUb_, xGmC[0], cpXC, noPad1);
        DataCopyPad(aInUb_, aGmC[0], cpAC, noPad1);
        if (absIncy_ > 1U) {
            DataCopyPad(ySlotUb_[kContigWinOff], yGmC[0], cpYC, noPadY);
        }
        SetFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        EnsureContigOffsets();
        EnsureContigMergeOffsets();
        if (moreChunks) {
            SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        }
        WaitFlag<HardEvent::MTE2_V>(ev_.mte2V0);
        ComputeAndStoreContig(cnt, totalElems, totalY, yGmC, cpYC);
        if (moreChunks) {
            SyncHard<HardEvent::MTE3_V>(ev_.mte3V0);
            SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
        }
    }

    GEMV_INLINE void EmitContigY(
        LocalTensor<TOut> computedUb, uint32_t totalElems, uint32_t totalY, GlobalTensor<TOut> yGmC,
        const DataCopyExtParams& cpYC)
    {
        if (tiling_.incy == 1) {
            SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
            DataCopyPad(yGmC[0], computedUb, cpYC);
            return;
        }
        BitExactCopyUb<TOut>(ySlotUb_, computedUb, totalElems);
        VecGather<TOut>(yMergedUb_, ySlotUb_, mergeOffUb_, totalY);
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        DataCopyPad(yGmC[0], yMergedUb_, cpYC);
    }

    GEMV_INLINE void ComputeAndStoreContig(
        uint32_t cnt, uint32_t totalElems, uint32_t totalY, GlobalTensor<TOut> yGmC, const DataCopyExtParams& cpYC)
    {
        if constexpr (std::is_same<TIn, half>::value && std::is_same<TOut, half>::value) {
            if (!nonUnitAlpha_) {
                LocalTensor<half> xExpH = xExpF_.template ReinterpretCast<half>();
                VecGather<half>(xExpH, xPackUb_, contigOffUb_, totalElems);
                Mul(yOutUb_, aInUb_, xExpH, static_cast<int32_t>(totalElems));
                PipeBarrier<PIPE_V>();
                EmitContigY(yOutUb_, totalElems, totalY, yGmC, cpYC);
                return;
            }
        }
        LocalTensor<float> aSrc = std::is_same<TIn, float>::value ? aInUb_.template ReinterpretCast<float>() : a32Ub_;
        LocalTensor<float> xSrc = std::is_same<TIn, float>::value ? xPackUb_.template ReinterpretCast<float>() : x32Ub_;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(xSrc, xPackUb_, RoundMode::CAST_NONE, cnt);
            Cast(aSrc, aInUb_, RoundMode::CAST_NONE, totalElems);
            PipeBarrier<PIPE_V>();
        }
        VecGather<float>(xExpF_, xSrc, contigOffUb_, totalElems);
        Mul(outF_, aSrc, xExpF_, static_cast<int32_t>(totalElems));
        PipeBarrier<PIPE_V>();
        if (nonUnitAlpha_) {
            Muls(outF_, outF_, tiling_.alpha, static_cast<int32_t>(totalElems));
            PipeBarrier<PIPE_V>();
        }
        StoreContigY(totalElems, totalY, yGmC, cpYC);
    }

    GEMV_INLINE void StoreContigY(
        uint32_t totalElems, uint32_t totalY, GlobalTensor<TOut> yGmC, const DataCopyExtParams& cpYC)
    {
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yOutUb_, outF_, totalElems);
            EmitContigY(yOutUb_, totalElems, totalY, yGmC, cpYC);
        } else {
            EmitContigY(outF_.template ReinterpretCast<TOut>(), totalElems, totalY, yGmC, cpYC);
        }
    }

    GEMV_INLINE void ScatterStoreSub(LocalTensor<TOut> srcUb, uint32_t sc)
    {
        if (tiling_.incy == 1) {
            DataCopyExtParams cpY1{1U, static_cast<uint32_t>(n_ * sizeof(TOut)), 0U, 0U, 0U};
            SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
            for (uint32_t i = 0U; i < sc; ++i) {
                GlobalTensor<TOut> yGmI;
                yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddrs_[i]), n_);
                DataCopyPad(yGmI[0], srcUb[i * kTinyMaxN], cpY1);
            }
            return;
        }
        const bool isNegUnit = (absIncy_ == 1U);
        if (isNegUnit) {
            for (uint32_t i = 0U; i < sc; ++i) {
                VecGather<TOut>(yMergedUb_[i * kMergedOutStride], srcUb[i * kTinyMaxN], contigOffUb_[kSubRevOff], n_);
            }
        } else {
            for (uint32_t i = 0U; i < sc; ++i) {
                LocalTensor<TOut> slot = ySlotUb_[i * kMergeSlotStride];
                if (tiling_.incy < 0) {
                    VecGather<TOut>(slot, srcUb[i * kTinyMaxN], contigOffUb_[kSubRevOff], n_);
                } else {
                    BitExactCopyUb<TOut>(slot, srcUb[i * kTinyMaxN], n_);
                }
                VecGather<TOut>(yMergedUb_[i * kMergedOutStride], slot, contigOffUb_[kSubMergeOff], spanY_);
            }
        }
        DataCopyExtParams cpYSpan{1U, static_cast<uint32_t>(spanY_ * sizeof(TOut)), 0U, 0U, 0U};
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        for (uint32_t i = 0U; i < sc; ++i) {
            GlobalTensor<TOut> yGmI;
            yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddrs_[i]), spanY_);
            DataCopyPad(yGmI[0], yMergedUb_[i * kMergedOutStride], cpYSpan);
        }
    }

    GEMV_INLINE void ComputeAndStoreSub(uint32_t sc)
    {
        if constexpr (std::is_same<TIn, half>::value && std::is_same<TOut, half>::value) {
            if (!nonUnitAlpha_) {
                LocalTensor<uint16_t> brcb16 = brcbUb_.template ReinterpretCast<uint16_t>();
                VecGather<half>(xPackUb_, xInUb_, offUb_, sc);
                Brcb(
                    brcb16, xPackUb_.template ReinterpretCast<uint16_t>(), 1U,
                    BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
                PipeBarrier<PIPE_V>();
                Mul(yOutUb_, aInUb_, brcb16.template ReinterpretCast<half>(), static_cast<uint64_t>(n_),
                    static_cast<uint8_t>(sc), BinaryRepeatParams(1U, 1U, 0U, 1U, 1U, 1U));
                PipeBarrier<PIPE_V>();
                ScatterStoreSub(yOutUb_, sc);
                return;
            }
        }
        VecGather<TIn>(xPackUb_, xInUb_, offUb_, sc);
        LocalTensor<float> aSrc = std::is_same<TIn, float>::value ? aInUb_.template ReinterpretCast<float>() : a32Ub_;
        LocalTensor<float> xSrc = std::is_same<TIn, float>::value ? xPackUb_.template ReinterpretCast<float>() : x32Ub_;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(xSrc, xPackUb_, RoundMode::CAST_NONE, sc);
            Cast(aSrc, aInUb_, RoundMode::CAST_NONE, sc * kTinyMaxN);
            PipeBarrier<PIPE_V>();
        }
        Brcb(brcbUb_, xSrc, 1U, BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();
        const uint8_t repBlks = static_cast<uint8_t>(kTinyF32RepBlks);
        Mul(outF_, aSrc, brcbUb_, static_cast<uint64_t>(n_), static_cast<uint8_t>(sc),
            BinaryRepeatParams(1U, 1U, 0U, repBlks, repBlks, 1U));
        PipeBarrier<PIPE_V>();
        if (nonUnitAlpha_) {
            Muls(outF_, outF_, tiling_.alpha, static_cast<int32_t>(sc * kTinyMaxN));
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yOutUb_, outF_, sc * kTinyMaxN);
            ScatterStoreSub(yOutUb_, sc);
        } else {
            ScatterStoreSub(outF_.template ReinterpretCast<TOut>(), sc);
        }
    }

    GEMV_INLINE void EnsureSubOffsetsReady()
    {
        if (subOffReady_) {
            return;
        }
        BuildLinearByteOffsets(offUb_, 0, static_cast<int32_t>(ALIGN_BYTES), kSub);
        if (tiling_.incy < 0) {
            BuildLinearByteOffsets(
                contigOffUb_[kSubRevOff], static_cast<int32_t>((n_ - 1U) * sizeof(TOut)),
                -static_cast<int32_t>(sizeof(TOut)), n_);
        }
        if (absIncy_ > 1U) {
            uint32_t idx = 0U;
            uint32_t nextHit = 0U;
            for (uint32_t p = 0U; p < spanY_; ++p) {
                uint32_t offElem = kMergeWinOff + p;
                if (p == nextHit) {
                    offElem = idx;
                    ++idx;
                    nextHit += absIncy_;
                }
                contigOffUb_.SetValue(kSubMergeOff + p, offElem * static_cast<uint32_t>(sizeof(TOut)));
            }
            SyncHard<HardEvent::S_V>(ev_.sV);
        }
        subOffReady_ = true;
    }

    GEMV_INLINE void ProcessScatteredChunk(uint32_t cnt, bool moreChunks)
    {
        EnsureSubOffsetsReady();
        DataCopyPadExtParams<TIn> noPad1{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        DataCopyExtParams cpX1{1U, static_cast<uint32_t>(sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpA1{1U, static_cast<uint32_t>(n_ * sizeof(TIn)), 0U, 0U, 0U};
        DataCopyExtParams cpYSpan{1U, static_cast<uint32_t>(spanY_ * sizeof(TOut)), 0U, 0U, 0U};
        for (uint32_t s = 0U; s < cnt; s += kSub) {
            const uint32_t sc = (cnt - s < kSub) ? (cnt - s) : kSub;
            const bool moreSub = (s + kSub < cnt) || moreChunks;
            for (uint32_t i = 0U; i < sc; ++i) {
                GlobalTensor<TIn> aGmI;
                GlobalTensor<TIn> xGmI;
                aGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(s + i)), n_);
                xGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(kChunk + s + i)), 1ULL);
                DataCopyPad(xInUb_[i * kAElems], xGmI[0], cpX1, noPad1);
                DataCopyPad(aInUb_[i * kTinyMaxN], aGmI[0], cpA1, noPad1);
                const uint64_t yAddr = ptrUb_.GetValue(PTR_Y_SLOT * kChunk + s + i);
                yAddrs_[i] = yAddr;
                if (absIncy_ > 1U) {
                    GlobalTensor<TOut> yGmI;
                    yGmI.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddr), spanY_);
                    DataCopyPad(ySlotUb_[i * kMergeSlotStride + kMergeWinOff], yGmI[0], cpYSpan, noPadY);
                }
            }
            SyncHard<HardEvent::MTE2_V>(ev_.mte2V0);
            ComputeAndStoreSub(sc);
            if (moreSub) {
                SyncHard<HardEvent::MTE3_V>(ev_.mte3V0);
                SyncHard<HardEvent::V_MTE2>(ev_.vMte20);
            }
        }
        if (moreChunks) {
            SyncHard<HardEvent::S_MTE2>(ev_.sMte2);
        }
    }

    GEMV_INLINE void ProcessChunk(uint32_t b0)
    {
        const uint32_t cnt = (bEnd_ - b0 < kChunk) ? (bEnd_ - b0) : kChunk;
        const bool moreChunks = (b0 + kChunk < bEnd_);
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(cnt * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPad(ptrUb_[0], aArrayGm_[b0], cpP, noPadP);
        DataCopyPad(ptrUb_[kChunk], xArrayGm_[b0], cpP, noPadP);
        DataCopyPad(ptrUb_[PTR_Y_SLOT * kChunk], yArrayGm_[b0], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(ev_.mte2S);

        const uint64_t a0 = ptrUb_.GetValue(0);
        const uint64_t x0 = ptrUb_.GetValue(kChunk);
        const uint64_t y0 = ptrUb_.GetValue(PTR_Y_SLOT * kChunk);
        const uint32_t maxB = (bEnd_ - bBegin_ < kChunk) ? (bEnd_ - bBegin_) : kChunk;
        const bool canContig = (tiling_.incy == 1) || (maxB * spanY_ <= kContigMergeMax);
        if (canContig && CheckChunkContig(cnt, a0, x0, y0)) {
            ProcessContigChunk(cnt, a0, x0, y0, moreChunks);
            return;
        }
        ProcessScatteredChunk(cnt, moreChunks);
    }
};

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_flat, GemvBatchedTFlatKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_flat_mid, GemvBatchedTFlatMidKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_flat_mid_smally, GemvBatchedTFlatMidSmallYKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t1_tiny, GemvBatchedT1TinyKernel)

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
 * \file gemv_batched_t_smalln_kernel.cpp
 * \brief Ascend C Trans=T/C SmallM, SingleDot, SmallN, and TinySmallY raw kernels
 *        for aclblasGemvBatched on Atlas A2/A3 (arch22 / dav-2201).
 */

#include "gemv_batched_t_fast_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

// ============================================================================
// Kernel 3B: Dedicated Lean Small-M Trans=T/C Kernel (m <= 16, lda == m)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedTSmallMKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!ctx_.Begin(aArray, xArray, yArray, tiling, pipe)) {
            return;
        }
        INIT_FAST_IO_TBUFS(ctx_, pipe, kSmallAElems, kSmallAElems, kSmallMXPadElems, T_SMALL_OUT_BUF);
        TBuf<TPosition::VECCALC> bufStoreScr;
        TBuf<TPosition::VECCALC> bufRmwMerge;
        TBuf<TPosition::VECCALC> bufRmwOff;
        InitSmallMState(pipe, bufStoreScr, bufRmwMerge, bufRmwOff);
        for (uint64_t tid = ctx_.plan.loopStart; tid < ctx_.plan.loopEnd; tid += ctx_.plan.loopStep) {
            ProcessTile(tid);
        }
        mte3State_.Drain(ctx_.ev);
    }

private:
    static constexpr uint32_t kOutAlign = AlignElems<TOut>();
    static constexpr uint32_t kSmallAElems = 8192U;
    static constexpr uint32_t kSmallMXPadElems = 128U;
    static constexpr uint32_t kSmallMMax = 16U;
    static constexpr uint32_t kScrSlotBlocks = 512U;
    static constexpr uint32_t kScrSlotElems = kScrSlotBlocks * kOutAlign;
    static constexpr uint32_t kRmwMaxSpan = 4096U;
    static constexpr uint32_t kRmwDataBase = 128U;
    static constexpr uint32_t kRmwSlotElems = kRmwDataBase + kRmwMaxSpan;

    FastTiledContext<TIn, TOut> ctx_;
    StreamMte3State mte3State_{};
    LocalTensor<TOut> storeScrUb_;
    LocalTensor<TOut> rmwMergeUb_;
    LocalTensor<uint32_t> rmwOffUb_;
    bool useStreamMte3_ = false;
    bool useVecRmwF16_ = false;
    uint32_t rmwChunkCap_ = 1U;
    uint32_t safeChunk_ = kOutAlign;
    uint64_t gapYBytes_ = 0ULL;
    uint64_t yL2Off_ = 0ULL;
    float xLocal_[kSmallMMax];

    GEMV_INLINE void InitVecRmwF16State(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufStoreScr, TBuf<TPosition::VECCALC>& bufRmwMerge,
        TBuf<TPosition::VECCALC>& bufRmwOff)
    {
        ctx_.ev.InitPingPongExtra(pipe);
        ctx_.ev.InitStreamMte3(pipe);
        ctx_.ev.InitMte3Mte2(pipe);
        pipe->InitBuffer(bufStoreScr, PING_PONG_SLOTS * kRmwSlotElems * F16_BYTES);
        pipe->InitBuffer(bufRmwMerge, PING_PONG_SLOTS * kRmwMaxSpan * F16_BYTES);
        pipe->InitBuffer(bufRmwOff, kRmwMaxSpan * F32_BYTES);
        storeScrUb_ = bufStoreScr.Get<TOut>();
        rmwMergeUb_ = bufRmwMerge.Get<TOut>();
        rmwOffUb_ = bufRmwOff.Get<uint32_t>();
        const uint32_t step = static_cast<uint32_t>(ctx_.geom.absIncy);
        const uint32_t rawCap = (kRmwMaxSpan - 1U) / step + 1U;
        const uint32_t clamped = (rawCap < kRmwDataBase) ? rawCap : kRmwDataBase;
        rmwChunkCap_ = (clamped >= BLK_F16_ELEMS) ? (clamped & ~BLK_F16_MASK) : clamped;
        const uint32_t maxSpan = (rmwChunkCap_ - 1U) * step + 1U;
        const uint32_t vecSpan = AlignUpU32(maxSpan, BLK_F32_ELEMS);
        BuildLinearByteOffsets(
            rmwOffUb_, static_cast<int32_t>(kRmwDataBase * F16_BYTES), static_cast<int32_t>(F16_BYTES), vecSpan);
        SyncHard<HardEvent::V_S>(ctx_.ev.vS);
        uint32_t p = 0U;
        for (uint32_t k = 0U; k < rmwChunkCap_; ++k) {
            rmwOffUb_.SetValue(p, k * F16_BYTES);
            p += step;
        }
        SyncHard<HardEvent::S_V>(ctx_.ev.sV);
    }

    GEMV_INLINE void InitSmallMState(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufStoreScr, TBuf<TPosition::VECCALC>& bufRmwMerge,
        TBuf<TPosition::VECCALC>& bufRmwOff)
    {
        InitStoreMergeOffsets<TOut>(ctx_.io.storeOff, ctx_.geom.incy64, ctx_.tiling.n, ctx_.ev.vS, ctx_.ev.sV);

        const uint32_t maxColsA = SafeDivU32(kSmallAElems, ctx_.tiling.m);
        const uint32_t colChunk = (maxColsA < T_SMALL_OUT_BUF) ? (maxColsA & ~(kOutAlign - 1U)) : T_SMALL_OUT_BUF;
        safeChunk_ = (colChunk > 0U) ? colChunk : kOutAlign;
        gapYBytes_ =
            (ctx_.geom.absIncy > 0ULL) ? ((ctx_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        useVecRmwF16_ = (sizeof(TOut) == F16_BYTES) && (ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64) &&
                        (ctx_.geom.absIncy <= SMALL_STRIDE_F16_RMW_MAX_U64) && (gapYBytes_ <= UINT32_MAX_U64);
        useStreamMte3_ = !useVecRmwF16_ && (ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64) && (gapYBytes_ <= UINT32_MAX_U64);
        if (useStreamMte3_) {
            ctx_.ev.InitStreamMte3(pipe);
            pipe->InitBuffer(bufStoreScr, PING_PONG_SLOTS * kScrSlotBlocks * ALIGN_BYTES);
            storeScrUb_ = bufStoreScr.Get<TOut>();
        } else if (useVecRmwF16_) {
            InitVecRmwF16State(pipe, bufStoreScr, bufRmwMerge, bufRmwOff);
        }
        const uint64_t totalYBytes =
            ctx_.geom.spanY * static_cast<uint64_t>(sizeof(TOut)) * static_cast<uint64_t>(ctx_.tiling.batchCount);
        yL2Off_ = GetL2BypassOffset(ctx_.geom.absIncy > SMALL_STRIDE_MAX_U64 && totalYBytes > L2_BYPASS_MIN_A_BYTES);
    }

    GEMV_INLINE void IssueRmwF16Load(GlobalTensor<TOut> yGm, uint32_t slot, uint32_t yIdx, uint32_t cnt)
    {
        const uint32_t step = static_cast<uint32_t>(ctx_.geom.absIncy);
        const uint32_t span = (cnt - 1U) * step + 1U;
        const int64_t phys = CalcStridedBasePhys(ctx_.geom.startOffY, ctx_.geom.incy64, yIdx, cnt);
        DataCopyPadExtParams<TOut> noPad{false, 0U, 0U, static_cast<TOut>(0.0F)};
        DataCopyPad(
            storeScrUb_[slot * kRmwSlotElems + kRmwDataBase], yGm[static_cast<uint64_t>(phys)],
            DataCopyExtParams{1U, span * F16_BYTES, 0U, 0U, 0U}, noPad);
        SetFlag<HardEvent::MTE2_V>((slot == 0U) ? ctx_.ev.mte2V0 : ctx_.ev.mte2V1);
    }

    GEMV_INLINE void MergeAndStoreRmwF16Slot(
        GlobalTensor<TOut> yGm, uint32_t slot, uint32_t yIdx, uint32_t cnt, LocalTensor<TOut> srcChunk,
        bool releaseSlot)
    {
        const uint32_t step = static_cast<uint32_t>(ctx_.geom.absIncy);
        const uint32_t span = (cnt - 1U) * step + 1U;
        LocalTensor<TOut> slotIn = storeScrUb_[slot * kRmwSlotElems];
        if (ctx_.geom.incy64 > 0LL) {
            BitExactCopyUb<TOut>(slotIn, srcChunk, cnt);
        } else {
            ReverseCopyToUb<TOut>(slotIn, srcChunk, ctx_.io.off, cnt);
        }
        WaitFlag<HardEvent::MTE2_V>((slot == 0U) ? ctx_.ev.mte2V0 : ctx_.ev.mte2V1);
        LocalTensor<TOut> merged = rmwMergeUb_[slot * kRmwMaxSpan];
        VecGather<TOut>(merged, slotIn, rmwOffUb_, span);
        if (releaseSlot) {
            SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
        }
        SyncHard<HardEvent::V_MTE3>((slot == 0U) ? ctx_.ev.vMte30 : ctx_.ev.vMte31);
        const int64_t curPhys = CalcStridedBasePhys(ctx_.geom.startOffY, ctx_.geom.incy64, yIdx, cnt);
        DataCopyPad(yGm[static_cast<uint64_t>(curPhys)], merged, DataCopyExtParams{1U, span * F16_BYTES, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_V>((slot == 0U) ? ctx_.ev.mte3V0 : ctx_.ev.mte3V1);
    }

    __aicore__ __attribute__((noinline)) void StoreVecRmwF16PingPong(
        GlobalTensor<TOut> yGm, uint32_t cStart, uint32_t cCnt, LocalTensor<TOut> src)
    {
        if constexpr (sizeof(TOut) != F16_BYTES) {
            return;
        }
        const uint32_t chunkCap = rmwChunkCap_;
        uint32_t slot = 0U;
        bool mte3Used0 = false;
        bool mte3Used1 = false;
        const uint32_t firstCnt = (cCnt < chunkCap) ? cCnt : chunkCap;
        IssueRmwF16Load(yGm, 0U, cStart, firstCnt);

        for (uint32_t done = 0U; done < cCnt; done += chunkCap) {
            const uint32_t cnt = (cCnt - done < chunkCap) ? (cCnt - done) : chunkCap;
            const uint32_t nextDone = done + chunkCap;
            const uint32_t nextSlot = 1U - slot;
            if (nextDone < cCnt) {
                if (done >= chunkCap) {
                    WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? ctx_.ev.vMte20 : ctx_.ev.vMte21);
                }
                const uint32_t nextCnt = (cCnt - nextDone < chunkCap) ? (cCnt - nextDone) : chunkCap;
                IssueRmwF16Load(yGm, nextSlot, cStart + nextDone, nextCnt);
            }
            if ((slot == 0U) ? mte3Used0 : mte3Used1) {
                WaitFlag<HardEvent::MTE3_V>((slot == 0U) ? ctx_.ev.mte3V0 : ctx_.ev.mte3V1);
            }
            MergeAndStoreRmwF16Slot(yGm, slot, cStart + done, cnt, src[done], nextDone + chunkCap < cCnt);
            if (slot == 0U) {
                mte3Used0 = true;
            } else {
                mte3Used1 = true;
            }
            slot = nextSlot;
        }
        if (mte3Used0) {
            WaitFlag<HardEvent::MTE3_V>(ctx_.ev.mte3V0);
        }
        if (mte3Used1) {
            WaitFlag<HardEvent::MTE3_V>(ctx_.ev.mte3V1);
        }
        SyncHard<HardEvent::V_MTE2>(ctx_.ev.vMte20);
    }

    GEMV_INLINE void LoadXScalars(GlobalTensor<TIn> xGm)
    {
        const int64_t incx = (ctx_.tiling.m == 1U) ? 1LL : ctx_.geom.incx64;
        LoadVecFast<TIn>(
            xGm, ctx_.geom.startOffX, incx, 0U, ctx_.tiling.m, ctx_.io.xIn, ctx_.io.winIn, ctx_.io.off, ctx_.ev.mte2V2,
            ctx_.ev.vMte22);
        LocalTensor<float> x32 =
            std::is_same<TIn, float>::value ? ctx_.io.xIn.template ReinterpretCast<float>() : ctx_.io.x32;
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(x32, ctx_.io.xIn, ctx_.tiling.m);
        }
        SyncHard<HardEvent::V_S>(ctx_.ev.vS);
        for (uint32_t r = 0U; r < ctx_.tiling.m; ++r) {
            xLocal_[r] = x32.GetValue(r);
        }
        SyncHard<HardEvent::S_V>(ctx_.ev.sV);
        SyncHard<HardEvent::S_MTE2>(ctx_.ev.sMte2);
    }

    GEMV_INLINE void ComputeChunkDots(uint32_t cCnt)
    {
        LocalTensor<float> aSrc =
            std::is_same<TIn, float>::value ? ctx_.io.aInAll.template ReinterpretCast<float>() : ctx_.io.a32;
        if (ctx_.tiling.m == 1U) {
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(aSrc, ctx_.io.aInAll, cCnt);
            }
            Muls(ctx_.io.dotsOut, aSrc, xLocal_[0], static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            return;
        }
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(aSrc, ctx_.io.aInAll, cCnt * ctx_.tiling.m);
        }
        Duplicate(ctx_.io.dotsOut, 0.0F, static_cast<int32_t>(cCnt));
        BuildLinearByteOffsets(ctx_.io.off, 0, static_cast<int32_t>(ctx_.tiling.m * sizeof(float)), cCnt);
        for (uint32_t r = 0U; r < ctx_.tiling.m; ++r) {
            VecGatherBase<float>(ctx_.io.dots, aSrc, ctx_.io.off, r * static_cast<uint32_t>(sizeof(float)), cCnt);
            Axpy(ctx_.io.dotsOut, ctx_.io.dots, xLocal_[r], static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
        }
    }

    GEMV_INLINE void ProcessColChunk(GlobalTensor<TIn> aGm, GlobalTensor<TOut> yGm, uint32_t cStart, uint32_t cCnt)
    {
        CopyFlat1D<TIn>(ctx_.io.aInAll, aGm, static_cast<uint64_t>(cStart) * ctx_.tiling.m, cCnt * ctx_.tiling.m);
        SyncHard<HardEvent::MTE2_V>(ctx_.ev.mte2V2);
        ComputeChunkDots(cCnt);
        SyncHard<HardEvent::V_MTE2>(ctx_.ev.vMte22);

        ScaleAddBetaAndCast<TOut>(
            ctx_.io.dotsOut, yGm, ctx_.geom.startOffY, ctx_.geom.incy64, cStart, cCnt, ctx_.tiling.alpha,
            ctx_.tiling.beta, ctx_.betaZero, ctx_.io.y, ctx_.io.y32, ctx_.io.winOut, ctx_.io.off, ctx_.ev.mte2V2,
            ctx_.ev.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? ctx_.io.dotsOut.template ReinterpretCast<TOut>() : ctx_.io.y;
        if constexpr (sizeof(TOut) == F16_BYTES) {
            if (useVecRmwF16_) {
                StoreVecRmwF16PingPong(yGm, cStart, cCnt, storeSrc);
                return;
            }
        }
        if (useStreamMte3_) {
            StreamMte3StoreBlocks<TOut, false>(
                yGm, ctx_.geom, gapYBytes_, cStart, cCnt, kScrSlotBlocks, kScrSlotElems, storeSrc, storeScrUb_,
                ctx_.io.winOut, ctx_.io.off, ctx_.io.storeOff, ctx_.ev, mte3State_);
        } else {
            StoreVecUnitOrSmall<TOut>(
                yGm, ctx_.geom.startOffY, ctx_.geom.incy64, cStart, cCnt, storeSrc, ctx_.io.winOut, ctx_.io.off,
                ctx_.io.storeOff, ctx_.ev.mte2V2, ctx_.ev.vMte22, ctx_.ev.vMte30, ctx_.ev.mte3V0);
        }
    }

    GEMV_INLINE void ProcessTile(uint64_t tid)
    {
        uint32_t colBegin = 0U;
        uint32_t colEnd = 0U;
        bool batchChanged = false;
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        if (!ctx_.template PrepareTile<true>(tid, kOutAlign, yL2Off_, colBegin, colEnd, batchChanged, aGm, xGm, yGm)) {
            return;
        }
        if (batchChanged) {
            LoadXScalars(xGm);
        }
        for (uint32_t cStart = colBegin; cStart < colEnd; cStart += safeChunk_) {
            const uint32_t cCnt = (colEnd - cStart < safeChunk_) ? (colEnd - cStart) : safeChunk_;
            ProcessColChunk(aGm, yGm, cStart, cCnt);
        }
    }
};

// ============================================================================
// Kernel 3B1b: Dedicated Standalone Single-Dot Kernel (bc==1, n==1, m<=64)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedSingleDotKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (GetBlockIdx() != 0 || tiling.usedCoreNum == 0U || tiling.batchCount == 0U || tiling.m == 0U ||
            tiling.n == 0U) {
            return;
        }
        const uint32_t m = tiling.m;
        const bool betaZero = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        const uint64_t absIncx = (tiling.incx > 0) ? static_cast<uint64_t>(tiling.incx) :
                                                     static_cast<uint64_t>(-static_cast<int64_t>(tiling.incx));
        const bool unitX = (m == 1U || tiling.incx == 1);
        const uint32_t xSpan = unitX ? m : static_cast<uint32_t>(1ULL + static_cast<uint64_t>(m - 1U) * absIncx);

        TBuf<TPosition::VECCALC> bWork;
        pipe->InitBuffer(bWork, kSdWorkBytes);
        LocalTensor<uint8_t> work = bWork.Get<uint8_t>();
        const event_t evMte2S = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_S));
        const event_t evMte2V = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        const event_t evVMte3 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));

        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        FetchSingleDotTensors(
            aArray, xArray, yArray, m, xSpan, work[kSdOffPtr].ReinterpretCast<uint64_t>(), evMte2S, aGm, xGm, yGm);

        CopyFlat1D<TIn>(work[kSdOffAIn].ReinterpretCast<TIn>(), aGm, 0ULL, m);
        CopyFlat1D<TIn>(work[unitX ? kSdOffXIn : kSdOffXWin].ReinterpretCast<TIn>(), xGm, 0ULL, xSpan);
        if (!betaZero) {
            CopyFlat1D<TOut>(work[kSdOffY].ReinterpretCast<TOut>(), yGm, 0ULL, 1U);
        }
        SetFlag<HardEvent::MTE2_V>(evMte2V);

        if (!unitX) {
            const int32_t stepBytes = static_cast<int32_t>(absIncx * sizeof(TIn));
            const int32_t startBytes = (tiling.incx > 0) ? 0 : static_cast<int32_t>((m - 1U) * absIncx * sizeof(TIn));
            BuildLinearByteOffsets(
                work[kSdOffIdx].ReinterpretCast<uint32_t>(), startBytes, (tiling.incx > 0) ? stepBytes : -stepBytes, m);
        }
        WaitFlag<HardEvent::MTE2_V>(evMte2V);
        ComputeAndStoreSingleDot(work, tiling, unitX, betaZero, yGm, evVMte3);
    }

private:
    static constexpr uint32_t kSingleDotPtrStrideU64 = 4U;
    static constexpr uint32_t kSdOffPtr = 0U;
    static constexpr uint32_t kSdOffAIn = 96U;
    static constexpr uint32_t kSdOffXIn = 352U;
    static constexpr uint32_t kSdOffA32 = 608U;
    static constexpr uint32_t kSdOffX32 = 864U;
    static constexpr uint32_t kSdOffDot = 1120U;
    static constexpr uint32_t kSdOffY = 1184U;
    static constexpr uint32_t kSdOffY32 = 1248U;
    static constexpr uint32_t kSdOffIdx = 1312U;
    static constexpr uint32_t kSdOffXWin = 1568U;
    static constexpr uint32_t kSdWorkBytes = 5664U;

    GEMV_INLINE void FetchSingleDotTensors(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t m, uint32_t xSpan, LocalTensor<uint64_t> ptrUb,
        event_t evMte2S, GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        GlobalTensor<uint64_t> aArrGm;
        GlobalTensor<uint64_t> xArrGm;
        GlobalTensor<uint64_t> yArrGm;
        InitPtrArrays(aArray, xArray, yArray, 1U, aArrGm, xArrGm, yArrGm);
        DataCopyExtParams cpPtr{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadPtr{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb[0], aArrGm[0], cpPtr, noPadPtr);
        DataCopyPad(ptrUb[kSingleDotPtrStrideU64], xArrGm[0], cpPtr, noPadPtr);
        DataCopyPad(ptrUb[PTR_Y_SLOT * kSingleDotPtrStrideU64], yArrGm[0], cpPtr, noPadPtr);
        SyncHard<HardEvent::MTE2_S>(evMte2S);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb.GetValue(0)), m);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb.GetValue(kSingleDotPtrStrideU64)), xSpan);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrUb.GetValue(PTR_Y_SLOT * kSingleDotPtrStrideU64)), 1U);
    }

    GEMV_INLINE void ScaleAddBetaSingleDot(
        LocalTensor<uint8_t> work, LocalTensor<float> dotUb, LocalTensor<TOut> yUb, const GemvBatchedTilingData& tiling,
        bool betaZero)
    {
        if (tiling.alpha != 1.0F) {
            Muls(dotUb, dotUb, tiling.alpha, 1);
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero) {
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(dotUb, yUb.template ReinterpretCast<float>(), tiling.beta, 1);
            } else {
                LocalTensor<float> y32 = work[kSdOffY32].ReinterpretCast<float>();
                CastToF32<TOut>(y32, yUb, 1U);
                Axpy(dotUb, y32, tiling.beta, 1);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yUb, dotUb, 1U);
        }
    }

    GEMV_INLINE void ComputeAndStoreSingleDot(
        LocalTensor<uint8_t> work, const GemvBatchedTilingData& tiling, bool unitX, bool betaZero,
        GlobalTensor<TOut> yGm, event_t evVMte3)
    {
        const uint32_t m = tiling.m;
        LocalTensor<TIn> aInUb = work[kSdOffAIn].ReinterpretCast<TIn>();
        LocalTensor<TIn> xInUb = work[kSdOffXIn].ReinterpretCast<TIn>();
        LocalTensor<float> a32 = std::is_same<TIn, float>::value ? aInUb.template ReinterpretCast<float>() :
                                                                   work[kSdOffA32].ReinterpretCast<float>();
        LocalTensor<float> x32 = std::is_same<TIn, float>::value ? xInUb.template ReinterpretCast<float>() :
                                                                   work[kSdOffX32].ReinterpretCast<float>();
        if (!unitX) {
            VecGather<TIn>(
                xInUb, work[kSdOffXWin].ReinterpretCast<TIn>(), work[kSdOffIdx].ReinterpretCast<uint32_t>(), m);
        }
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(a32, aInUb, RoundMode::CAST_NONE, m);
        }
        if (!unitX) {
            PipeBarrier<PIPE_V>();
        }
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(x32, xInUb, RoundMode::CAST_NONE, m);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> dotUb = work[kSdOffDot].ReinterpretCast<float>();
        LocalTensor<TOut> yUb = work[kSdOffY].ReinterpretCast<TOut>();
        Mul(a32, a32, x32, static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dotUb, a32, static_cast<int32_t>(m), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        ScaleAddBetaSingleDot(work, dotUb, yUb, tiling, betaZero);
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? dotUb.template ReinterpretCast<TOut>() : yUb;
        SyncHard<HardEvent::V_MTE3>(evVMte3);
        DataCopyExtParams cpY{1U, static_cast<uint32_t>(sizeof(TOut)), 0U, 0U, 0U};
        DataCopyPad(yGm[0], storeSrc, cpY);
    }
};

// ============================================================================
// Kernel 3B2: Dedicated Ultra-Lean Small-N Trans=T/C Kernel
// ============================================================================
struct SmallNTBufs {
    TBuf<TPosition::VECCALC> bufAIn;
    TBuf<TPosition::VECCALC> bufA32;
    TBuf<TPosition::VECCALC> bufXWin;
    TBuf<TPosition::VECCALC> bufXIn;
    TBuf<TPosition::VECCALC> bufX32;
    TBuf<TPosition::VECCALC> bufSums;
    TBuf<TPosition::VECCALC> bufDots;
    TBuf<TPosition::VECCALC> bufY;
    TBuf<TPosition::VECCALC> bufYIn;
    TBuf<TPosition::VECCALC> bufYRev;
    TBuf<TPosition::VECCALC> bufY32;
    TBuf<TPosition::VECCALC> bufYWin;
    TBuf<TPosition::VECCALC> bufStoreScr;
    TBuf<TPosition::VECCALC> bufOff;
    TBuf<TPosition::VECCALC> bufYOff;
    TBuf<TPosition::VECCALC> bufPtr;
};

template <typename TIn, typename TOut>
class GemvBatchedTSmallNKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U || tiling.m == 0U ||
            tiling.n == 0U) {
            return;
        }
        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        if (bBegin_ >= bEnd_) {
            return;
        }
        SmallNTBufs tbufs;
        InitState(aArray, xArray, yArray, tiling, pipe, tbufs);
        IssueBatchLoad(bBegin_, 0U);
        InitOffsets();
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            ProcessBatch(b);
        }
        mte3State_.Drain(ev_);
    }

private:
    static constexpr uint32_t kSmallNAElems = 8192U;
    static constexpr uint32_t kMaxXElems = 512U;
    static constexpr uint32_t kSmallNMaxN = 64U;
    static constexpr uint64_t kSmallNL2BypassMinXBytes = 8388608ULL; // 8 MiB
    static constexpr uint32_t kXWinSlotElems = kMaxXElems * AlignElems<TIn>();
    static constexpr uint32_t kYWinSlotElems = kSmallNMaxN * AlignElems<TOut>();
    static constexpr uint32_t kScrElems = kSmallNMaxN * AlignElems<TOut>();

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GemvCoreEvents ev_{};
    GemvPtrCache ptrCache_{};
    StreamMte3State mte3State_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    LocalTensor<TIn> aInUb_;
    LocalTensor<float> a32Ub_;
    LocalTensor<TIn> xWinUb_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<float> sumsUb_;
    LocalTensor<float> dotsUb_;
    LocalTensor<TOut> yUb_;
    LocalTensor<TOut> yInUb_;
    LocalTensor<TOut> yRevUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<TOut> yWinUb_;
    LocalTensor<TOut> storeScrUb_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> yOffUb_;
    LocalTensor<uint64_t> ptrUb_;

    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    bool betaZero_ = false;
    uint32_t rowStride_ = VEC_F32_ELEMS;
    uint32_t lastBlk_ = 0U;
    uint32_t rem_ = 0U;
    int64_t basePhysX_ = 0LL;
    int64_t basePhysY_ = 0LL;
    uint32_t gapXBytes_ = 0U;
    uint32_t gapYBytes_ = 0U;
    uint64_t xL2Off_ = 0ULL;
    uint64_t yAddrSlot_[PING_PONG_SLOTS] = {};

    GEMV_INLINE void InitBuffers(TPipe* pipe, SmallNTBufs& tb)
    {
        pipe->InitBuffer(tb.bufAIn, PING_PONG_SLOTS * kSmallNAElems * sizeof(TIn));
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(tb.bufA32, kSmallNAElems * sizeof(float));
            pipe->InitBuffer(tb.bufX32, kMaxXElems * sizeof(float));
            a32Ub_ = tb.bufA32.Get<float>();
            x32Ub_ = tb.bufX32.Get<float>();
        }
        pipe->InitBuffer(tb.bufXWin, PING_PONG_SLOTS * kMaxXElems * ALIGN_BYTES);
        pipe->InitBuffer(tb.bufXIn, PING_PONG_SLOTS * kMaxXElems * sizeof(TIn));
        pipe->InitBuffer(tb.bufSums, REDUCE_SUMS_BUF_ELEMS * sizeof(float));
        pipe->InitBuffer(tb.bufDots, kSmallNMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufY, kSmallNMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufYIn, PING_PONG_SLOTS * kSmallNMaxN * sizeof(float));
        pipe->InitBuffer(tb.bufYRev, kSmallNMaxN * sizeof(float));
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(tb.bufY32, kSmallNMaxN * sizeof(float));
            y32Ub_ = tb.bufY32.Get<float>();
        }
        pipe->InitBuffer(tb.bufYWin, PING_PONG_SLOTS * kSmallNMaxN * ALIGN_BYTES);
        pipe->InitBuffer(tb.bufStoreScr, PING_PONG_SLOTS * kSmallNMaxN * ALIGN_BYTES);
        pipe->InitBuffer(tb.bufOff, kMaxXElems * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufYOff, kSmallNMaxN * sizeof(uint32_t));
        pipe->InitBuffer(tb.bufPtr, PTR_ARRAY_COUNT * PTR_CHUNK * sizeof(uint64_t));

        aInUb_ = tb.bufAIn.Get<TIn>();
        xWinUb_ = tb.bufXWin.Get<TIn>();
        xInUb_ = tb.bufXIn.Get<TIn>();
        sumsUb_ = tb.bufSums.Get<float>();
        dotsUb_ = tb.bufDots.Get<float>();
        yUb_ = tb.bufY.Get<TOut>();
        yInUb_ = tb.bufYIn.Get<TOut>();
        yRevUb_ = tb.bufYRev.Get<TOut>();
        yWinUb_ = tb.bufYWin.Get<TOut>();
        storeScrUb_ = tb.bufStoreScr.Get<TOut>();
        offUb_ = tb.bufOff.Get<uint32_t>();
        yOffUb_ = tb.bufYOff.Get<uint32_t>();
        ptrUb_ = tb.bufPtr.Get<uint64_t>();
    }

    GEMV_INLINE void InitOffsets()
    {
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        if (geom_.incx64 > 1LL) {
            BuildLinearByteOffsets(offUb_, 0, static_cast<int32_t>(ALIGN_BYTES), m);
        } else if (geom_.incx64 < 0LL) {
            BuildLinearByteOffsets(
                offUb_, static_cast<int32_t>((m - 1U) * ALIGN_BYTES), -static_cast<int32_t>(ALIGN_BYTES), m);
        }
        if (!betaZero_ && geom_.incy64 != 1LL) {
            if (geom_.incy64 > 0LL) {
                BuildLinearByteOffsets(yOffUb_, 0, static_cast<int32_t>(ALIGN_BYTES), n);
            } else {
                BuildLinearByteOffsets(
                    yOffUb_, static_cast<int32_t>((n - 1U) * ALIGN_BYTES), -static_cast<int32_t>(ALIGN_BYTES), n);
            }
        } else if (geom_.incy64 < 0LL) {
            BuildLinearByteOffsets(
                yOffUb_, static_cast<int32_t>((n - 1U) * sizeof(TOut)), -static_cast<int32_t>(sizeof(TOut)), n);
        }
    }

    GEMV_INLINE void InitState(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe,
        SmallNTBufs& tb)
    {
        tiling_ = tiling;
        betaZero_ = (tiling_.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        const uint32_t m = tiling_.m;
        const uint32_t n = tiling_.n;
        rowStride_ = AlignUpU32(m, VEC_F32_ELEMS);
        lastBlk_ = (m / VEC_F32_ELEMS) * VEC_F32_ELEMS;
        rem_ = m & VEC_F32_MASK;

        geom_.Init(tiling_, false);
        InitPtrArrays(aArray, xArray, yArray, tiling_.batchCount, aArrayGm_, xArrayGm_, yArrayGm_);
        InitBuffers(pipe, tb);
        ev_.InitPingPong(pipe);
        ev_.InitStreamMte3(pipe);

        gapXBytes_ = (geom_.absIncx > 0ULL) ? static_cast<uint32_t>((geom_.absIncx - 1ULL) * sizeof(TIn)) : 0U;
        gapYBytes_ = (geom_.absIncy > 0ULL) ? static_cast<uint32_t>((geom_.absIncy - 1ULL) * sizeof(TOut)) : 0U;
        basePhysX_ = CalcStridedBasePhys(geom_.startOffX, geom_.incx64, 0U, m);
        basePhysY_ = CalcStridedBasePhys(geom_.startOffY, geom_.incy64, 0U, n);
        if constexpr (std::is_same<TIn, float>::value) {
            const uint64_t totalXBytes =
                geom_.spanX * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(tiling_.batchCount);
            xL2Off_ = GetL2BypassOffset(
                geom_.absIncx * static_cast<uint64_t>(sizeof(TIn)) > BIG_LOAD_1D_MAX_STEP_BYTES &&
                totalXBytes >= kSmallNL2BypassMinXBytes);
        }
    }

    GEMV_INLINE void ComputeDotsShortStride(LocalTensor<float> aCur, LocalTensor<float> x32)
    {
        const uint32_t n = tiling_.n;
        if (rowStride_ == VEC_F32_ELEMS) {
            const uint8_t repStride = static_cast<uint8_t>(rowStride_ / BLK_F32_ELEMS);
            const BinaryRepeatParams mulP(1U, 1U, 1U, repStride, repStride, 0U);
            Mul(aCur, aCur, x32, static_cast<uint64_t>(tiling_.m), static_cast<uint8_t>(n), mulP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(
                dotsUb_, aCur, static_cast<int32_t>(tiling_.m), static_cast<int32_t>(n), 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
            return;
        }
        MulReduceMultiSliceCols(dotsUb_, sumsUb_, aCur, x32, tiling_.m, n, rowStride_, lastBlk_, rem_);
    }

    GEMV_INLINE void PrepareStridedYSlot(LocalTensor<TOut> slotScr, LocalTensor<TOut> storeSrc)
    {
        const uint32_t n = tiling_.n;
        LocalTensor<TOut> expSrc = storeSrc;
        if (geom_.incy64 < 0LL) {
            if (!betaZero_) {
                BuildLinearByteOffsets(
                    yOffUb_, static_cast<int32_t>((n - 1U) * sizeof(TOut)), -static_cast<int32_t>(sizeof(TOut)), n);
            }
            VecGather<TOut>(yRevUb_, storeSrc, yOffUb_, n);
            expSrc = yRevUb_;
            if (!betaZero_) {
                BuildLinearByteOffsets(
                    yOffUb_, static_cast<int32_t>((n - 1U) * ALIGN_BYTES), -static_cast<int32_t>(ALIGN_BYTES), n);
            }
        }
        VecExpandTo32BBlocks<TOut>(slotScr, expSrc, n);
    }

    GEMV_INLINE void ScaleAddBetaY(uint32_t slot, bool releaseAfterY, event_t curVMte2)
    {
        const uint32_t n = tiling_.n;
        if (tiling_.alpha != 1.0F) {
            Muls(dotsUb_, dotsUb_, tiling_.alpha, static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero_) {
            LocalTensor<TOut> yLoaded = (geom_.incy64 == 1LL) ? yInUb_[slot * kSmallNMaxN] : yUb_;
            if (geom_.incy64 != 1LL) {
                VecGather<TOut>(yUb_, yWinUb_[slot * kYWinSlotElems], yOffUb_, n);
            }
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(dotsUb_, yLoaded.template ReinterpretCast<float>(), tiling_.beta, static_cast<int32_t>(n));
                PipeBarrier<PIPE_V>();
            } else {
                CastToF32<TOut>(y32Ub_, yLoaded, n);
                Axpy(dotsUb_, y32Ub_, tiling_.beta, static_cast<int32_t>(n));
                PipeBarrier<PIPE_V>();
            }
            if (releaseAfterY) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yUb_, dotsUb_, n);
        }
    }

    GEMV_INLINE void ScaleAddAndStoreY(GlobalTensor<TOut> yGm, uint32_t slot, bool releaseAfterY, event_t curVMte2)
    {
        const uint32_t n = tiling_.n;
        ScaleAddBetaY(slot, releaseAfterY, curVMte2);
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? dotsUb_.template ReinterpretCast<TOut>() : yUb_;
        const event_t curVM3 = (mte3State_.slot == 0U) ? ev_.vMte30 : ev_.vMte31;
        const event_t curM3V = (mte3State_.slot == 0U) ? ev_.mte3V0 : ev_.mte3V1;
        if (mte3State_.IsCurUsed()) {
            WaitFlag<HardEvent::MTE3_V>(curM3V);
        }
        LocalTensor<TOut> slotScr = storeScrUb_[mte3State_.slot * kScrElems];
        if (geom_.incy64 == 1LL) {
            BitExactCopyUb<TOut>(slotScr, storeSrc, n);
        } else {
            PrepareStridedYSlot(slotScr, storeSrc);
        }
        SyncHard<HardEvent::V_MTE3>(curVM3);
        const bool unitY = (geom_.incy64 == 1LL);
        const uint64_t yOff = static_cast<uint64_t>(unitY ? geom_.startOffY : basePhysY_);
        DataCopyExtParams cpY =
            unitY ?
                DataCopyExtParams{1U, static_cast<uint32_t>(n * sizeof(TOut)), 0U, 0U, 0U} :
                DataCopyExtParams{static_cast<uint16_t>(n), static_cast<uint32_t>(sizeof(TOut)), 0U, gapYBytes_, 0U};
        DataCopyPad(yGm[yOff], slotScr, cpY);
        SetFlag<HardEvent::MTE3_V>(curM3V);
        mte3State_.MarkCurAndFlip();
    }

    GEMV_INLINE void IssueBatchLoad(uint32_t b, uint32_t slot)
    {
        (void)ptrCache_.FetchBatchPtrs(b, bEnd_, true, aArrayGm_, xArrayGm_, yArrayGm_, ptrUb_, ev_.mte2S, ev_.sMte2);
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        SetBatchGlobalTensors<TIn, TOut>(ptrCache_, geom_, 0ULL, aGm, xGm, yGm);
        if constexpr (std::is_same<TIn, float>::value) {
            if (xL2Off_ != 0ULL) {
                xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache_.xPtr + xL2Off_), geom_.spanX);
            }
        }
        yAddrSlot_[slot] = ptrCache_.yPtr;

        DataCopyPadExtParams<TIn> noPadX{false, 0U, 0U, static_cast<TIn>(0.0F)};
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        if (geom_.incx64 == 1LL) {
            CopyFlat1D<TIn>(xInUb_[slot * kMaxXElems], xGm, static_cast<uint64_t>(geom_.startOffX), tiling_.m);
        } else {
            DataCopyExtParams cpX2D{
                static_cast<uint16_t>(tiling_.m), static_cast<uint32_t>(sizeof(TIn)), gapXBytes_, 0U, 0U};
            DataCopyPad(xWinUb_[slot * kXWinSlotElems], xGm[static_cast<uint64_t>(basePhysX_)], cpX2D, noPadX);
        }
        CopyMatrixTile2D<TIn>(aInUb_[slot * kSmallNAElems], aGm, 0ULL, tiling_.m, tiling_.n, geom_.uLda, rowStride_);
        if (!betaZero_) {
            if (geom_.incy64 == 1LL) {
                DataCopyExtParams cpY1D{1U, static_cast<uint32_t>(tiling_.n * sizeof(TOut)), 0U, 0U, 0U};
                DataCopyPad(yInUb_[slot * kSmallNMaxN], yGm[static_cast<uint64_t>(geom_.startOffY)], cpY1D, noPadY);
            } else {
                DataCopyExtParams cpY2DIn{
                    static_cast<uint16_t>(tiling_.n), static_cast<uint32_t>(sizeof(TOut)), gapYBytes_, 0U, 0U};
                DataCopyPad(yWinUb_[slot * kYWinSlotElems], yGm[static_cast<uint64_t>(basePhysY_)], cpY2DIn, noPadY);
            }
        }
        SetFlag<HardEvent::MTE2_V>((slot == 0U) ? ev_.mte2V0 : ev_.mte2V1);
    }

    GEMV_INLINE void ProcessBatch(uint32_t b)
    {
        const uint32_t slot = (b - bBegin_) & 1U;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;
        const bool hasNextTwo = (b + PING_PONG_SLOTS < bEnd_);
        const uint64_t curYAddr = yAddrSlot_[slot];

        if (b + 1U < bEnd_) {
            if (b > bBegin_) {
                WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
            }
            IssueBatchLoad(b + 1U, nextSlot);
        }

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlot = aInUb_[slot * kSmallNAElems];
        LocalTensor<TIn> xSlot = xInUb_[slot * kMaxXElems];
        if (geom_.incx64 != 1LL) {
            VecGather<TIn>(xSlot, xWinUb_[slot * kXWinSlotElems], offUb_[0U], tiling_.m);
        }
        LocalTensor<float> x32 = std::is_same<TIn, float>::value ? xSlot.template ReinterpretCast<float>() : x32Ub_;
        LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlot.template ReinterpretCast<float>() : a32Ub_;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(x32, xSlot, RoundMode::CAST_NONE, tiling_.m);
            Cast(aCur, aSlot, RoundMode::CAST_NONE, tiling_.n * rowStride_);
            PipeBarrier<PIPE_V>();
            if (hasNextTwo && betaZero_) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        if (rowStride_ > VEC_F32_ELEMS && rem_ != 0U) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
            Duplicate(x32[lastBlk_], 0.0F, tailMask, 1U, 1U, VEC_REP_BLKS_U8);
        }
        ComputeDotsShortStride(aCur, x32);
        if constexpr (std::is_same<TIn, float>::value) {
            if (hasNextTwo && betaZero_) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        GlobalTensor<TOut> yGm;
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(curYAddr), geom_.spanY);
        ScaleAddAndStoreY(yGm, slot, hasNextTwo && !betaZero_, curVMte2);
    }
};

// ============================================================================
// Ultra-Lean Zero-TPipe 1D-RMW Raw CCE Kernel for Tiny Small-Y Trans=T/C
// (lda == m, 1 <= m <= 32, 1 <= n <= 32, beta == 0, 1 <= |incx| <= 16, 2 <= |incy| <= 16, bc <= usedCoreNum)
// - Eliminates TPipe overhead, pointer-DMA barrier, and 2D DataCopyPad same-cacheline write-hazard stalls
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedTSmallTinySmallYRawKernel {
public:
    GEMV_INLINE static void Process(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            const bool validShape = (tiling.m > 0U && tiling.m <= kMaxM && tiling.n > 0U && tiling.n <= kMaxN);
            if (bid >= tiling.batchCount || !validShape) {
                return;
            }
            const uint32_t m = tiling.m;
            const uint32_t n = tiling.n;
            dcci(reinterpret_cast<__gm__ void*>(aArray), ENTIRE_DATA_CACHE, CACHELINE_OUT);
            const uint64_t aAddr = reinterpret_cast<__gm__ const uint64_t*>(aArray)[bid];
            const uint64_t xAddr = reinterpret_cast<__gm__ const uint64_t*>(xArray)[bid];
            const uint64_t yAddr = reinterpret_cast<__gm__ const uint64_t*>(yArray)[bid];

            const int64_t incx = static_cast<int64_t>(tiling.incx);
            const int64_t incy = static_cast<int64_t>(tiling.incy);
            const uint32_t absIncx = static_cast<uint32_t>((incx < 0LL) ? -incx : incx);
            const uint32_t absIncy = static_cast<uint32_t>((incy < 0LL) ? -incy : incy);
            const uint32_t spanX = 1U + (m - 1U) * absIncx;
            const uint32_t spanY = 1U + (n - 1U) * absIncy;

            IssueTinyLoadsRaw(aAddr, xAddr, yAddr, m, n, spanX, spanY);
            BuildTinyXOffsetsRaw(m, incx, absIncx);
            const uint64_t mMask = (1ULL << m) - 1ULL;
            const uint64_t nMask = (1ULL << n) - 1ULL;
            __ubuf__ float* a32 = GatherAndCastTinyInputsRaw(n, mMask);
            ComputeScaleAndCastTinyDotsRaw(a32, n, nMask, tiling.alpha);
            MergeAndStoreTinyYRaw(yAddr, n, incy, absIncy, spanY);
        }
    }

private:
    static constexpr uint32_t kMaxM = 32U;
    static constexpr uint32_t kMaxN = 32U;
    static constexpr uint32_t kRowStride = 64U;
    static constexpr uint32_t kMaxSpanElems = 512U;

    static constexpr uintptr_t kUbXWin = 0U;
    static constexpr uintptr_t kUbYWin = kUbXWin + static_cast<uintptr_t>(kMaxSpanElems) * F32_BYTES;
    static constexpr uintptr_t kUbOffX = kUbYWin + static_cast<uintptr_t>(kMaxSpanElems) * F32_BYTES;
    static constexpr uintptr_t kUbXIn = kUbOffX + static_cast<uintptr_t>(kRowStride) * F32_BYTES;
    static constexpr uintptr_t kUbX32 = kUbXIn + static_cast<uintptr_t>(kRowStride) * F32_BYTES;
    static constexpr uintptr_t kUbDots = kUbX32 + static_cast<uintptr_t>(kRowStride) * F32_BYTES;
    static constexpr uintptr_t kUbYOut = kUbDots + static_cast<uintptr_t>(kRowStride) * F32_BYTES;
    static constexpr uintptr_t kUbAIn = kUbYOut + static_cast<uintptr_t>(kRowStride) * F32_BYTES;
    static constexpr uintptr_t kUbA32 = kUbAIn + static_cast<uintptr_t>(kMaxN) * kRowStride * F32_BYTES;

    template <typename T>
    GEMV_INLINE static __ubuf__ T* UbPtr(uintptr_t byteOff)
    {
        return reinterpret_cast<__ubuf__ T*>(byteOff);
    }

    GEMV_INLINE static void IssueTinyLoadsRaw(
        uint64_t aAddr, uint64_t xAddr, uint64_t yAddr, uint32_t m, uint32_t n, uint32_t spanX, uint32_t spanY)
    {
        if ASCEND_IS_AIV {
            if constexpr (std::is_same<TIn, float>::value) {
                const uint16_t writtenBlks = static_cast<uint16_t>((m + BLK_F32_MASK) / BLK_F32_ELEMS);
                const uint16_t dstGapBlks = static_cast<uint16_t>(VEC_REP_BLKS_U8 - writtenBlks);
                copy_gm_to_ubuf_align_b32(
                    UbPtr<void>(kUbAIn), reinterpret_cast<__gm__ void*>(aAddr), 0, static_cast<uint16_t>(n),
                    m * F32_BYTES, 0, 0, 0, dstGapBlks);
                copy_gm_to_ubuf_align_b32(
                    UbPtr<void>(kUbXWin), reinterpret_cast<__gm__ void*>(xAddr), 0, 1, spanX * F32_BYTES, 0, 0, 0, 0);
            } else {
                const uint16_t writtenBlks = static_cast<uint16_t>((m + BLK_F16_MASK) / BLK_F16_ELEMS);
                const uint16_t dstGapBlks = static_cast<uint16_t>(HALF_REP_BLKS_U8 - writtenBlks);
                copy_gm_to_ubuf_align_b16(
                    UbPtr<void>(kUbAIn), reinterpret_cast<__gm__ void*>(aAddr), 0, static_cast<uint16_t>(n),
                    m * F16_BYTES, 0, 0, 0, dstGapBlks);
                copy_gm_to_ubuf_align_b16(
                    UbPtr<void>(kUbXWin), reinterpret_cast<__gm__ void*>(xAddr), 0, 1, spanX * F16_BYTES, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            if constexpr (std::is_same<TOut, float>::value) {
                copy_gm_to_ubuf_align_b32(
                    UbPtr<void>(kUbYWin), reinterpret_cast<__gm__ void*>(yAddr), 0, 1, spanY * F32_BYTES, 0, 0, 0, 0);
            } else {
                copy_gm_to_ubuf_align_b16(
                    UbPtr<void>(kUbYWin), reinterpret_cast<__gm__ void*>(yAddr), 0, 1, spanY * F16_BYTES, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        }
    }

    GEMV_INLINE static void BuildTinyXOffsetsRaw(uint32_t m, int64_t incx, uint32_t absIncx)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* offX = UbPtr<uint32_t>(kUbOffX);
            const uint32_t xElemBytes = static_cast<uint32_t>(sizeof(TIn));
            for (uint32_t i = 0U; i < m; ++i) {
                const uint32_t xIdx = (incx > 0LL) ? i : (m - 1U - i);
                offX[i] = xIdx * absIncx * xElemBytes;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID5);
        }
    }

    GEMV_INLINE static __ubuf__ float* GatherAndCastTinyInputsRaw(uint32_t n, uint64_t mMask)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* offX = UbPtr<uint32_t>(kUbOffX);
            __ubuf__ float* x32 = UbPtr<float>(kUbX32);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            set_mask_norm();
            set_vector_mask(0ULL, mMask);
            if constexpr (std::is_same<TIn, float>::value) {
                vgather(UbPtr<uint32_t>(kUbX32), offX, static_cast<uint32_t>(kUbXWin), VEC_REP_BLKS_U8, 1);
                pipe_barrier(PIPE_V);
                return UbPtr<float>(kUbAIn);
            } else {
                vgather(UbPtr<uint16_t>(kUbXIn), offX, static_cast<uint32_t>(kUbXWin), VEC_REP_BLKS_U8, 1);
                pipe_barrier(PIPE_V);
                __ubuf__ float* a32 = UbPtr<float>(kUbA32);
                if constexpr (std::is_same<TIn, half>::value) {
                    vconv_f162f32(x32, UbPtr<half>(kUbXIn), 1, 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
                    vconv_f162f32(
                        a32, UbPtr<half>(kUbAIn), static_cast<uint8_t>(n), 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
                } else {
                    vconv_bf162f32(x32, UbPtr<bfloat16_t>(kUbXIn), 1, 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
                    vconv_bf162f32(
                        a32, UbPtr<bfloat16_t>(kUbAIn), static_cast<uint8_t>(n), 1, 1, VEC_REP_BLKS_U8,
                        HALF_REP_BLKS_U8);
                }
                pipe_barrier(PIPE_V);
                return a32;
            }
        }
        return nullptr;
    }

    GEMV_INLINE static void ComputeScaleAndCastTinyDotsRaw(
        __ubuf__ float* a32, uint32_t n, uint64_t nMask, float alphaIn)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* x32 = UbPtr<float>(kUbX32);
            vmul(a32, a32, x32, static_cast<uint8_t>(n), 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8, 0);
            pipe_barrier(PIPE_V);
            __ubuf__ float* dots = UbPtr<float>(kUbDots);
            vcadd(dots, a32, static_cast<uint8_t>(n), 1, 1, VEC_REP_BLKS_U8, 0);
            pipe_barrier(PIPE_V);

            set_vector_mask(0ULL, nMask);
            float alpha = alphaIn;
            if (alpha != 1.0F) {
                vmuls(dots, dots, alpha, 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
                pipe_barrier(PIPE_V);
            }
            if constexpr (!std::is_same<TOut, float>::value) {
                if constexpr (std::is_same<TOut, half>::value) {
                    vconv_f322f16(UbPtr<half>(kUbYOut), dots, 1, 1, 1, HALF_REP_BLKS_U8, VEC_REP_BLKS_U8);
                } else {
                    vconv_f322bf16r(UbPtr<bfloat16_t>(kUbYOut), dots, 1, 1, 1, HALF_REP_BLKS_U8, VEC_REP_BLKS_U8);
                }
                pipe_barrier(PIPE_V);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        }
    }

    GEMV_INLINE static void MergeAndStoreTinyYRaw(
        uint64_t yAddr, uint32_t n, int64_t incy, uint32_t absIncy, uint32_t spanY)
    {
        if ASCEND_IS_AIV {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
            using ElemU = typename std::conditional<std::is_same<TOut, float>::value, uint32_t, uint16_t>::type;
            constexpr uintptr_t kResUb = std::is_same<TOut, float>::value ? kUbDots : kUbYOut;
            __ubuf__ ElemU* yWin = UbPtr<ElemU>(kUbYWin);
            __ubuf__ ElemU* yRes = UbPtr<ElemU>(kResUb);
            for (uint32_t j = 0U; j < n; ++j) {
                const uint32_t yPos = ((incy > 0LL) ? j : (n - 1U - j)) * absIncy;
                yWin[yPos] = yRes[j];
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
            if constexpr (std::is_same<TOut, float>::value) {
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yAddr), UbPtr<void>(kUbYWin), 0, 1, spanY * F32_BYTES, 0, 0, 0, 0);
            } else {
                copy_ubuf_to_gm_align_b16(
                    reinterpret_cast<__gm__ void*>(yAddr), UbPtr<void>(kUbYWin), 0, 1, spanY * F16_BYTES, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
        }
    }
};

inline bool CanUseSmallTinySmallYRawHost(const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kMaxM = 32U;
    constexpr uint32_t kMaxN = 32U;
    if (tiling.usedCoreNum == 0U || tiling.batchCount == 0U || tiling.batchCount > tiling.usedCoreNum ||
        tiling.m == 0U || tiling.m > kMaxM || tiling.n == 0U || tiling.n > kMaxN ||
        static_cast<uint32_t>(tiling.lda) != tiling.m || tiling.beta != 0.0F || tiling.alpha == 0.0F) {
        return false;
    }
    const int64_t incx = static_cast<int64_t>(tiling.incx);
    const int64_t incy = static_cast<int64_t>(tiling.incy);
    const uint64_t absIncx = static_cast<uint64_t>((incx < 0LL) ? -incx : incx);
    const uint64_t absIncy = static_cast<uint64_t>((incy < 0LL) ? -incy : incy);
    return (absIncx >= 1ULL) && (absIncx <= static_cast<uint64_t>(SMALL_STRIDE_MAX_I64)) &&
           (absIncy >= SMALL_STRIDE_MIN_U64) && (absIncy <= static_cast<uint64_t>(SMALL_STRIDE_MAX_I64));
}

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_smallm, GemvBatchedTSmallMKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_t_smalln_base, GemvBatchedTSmallNKernel)

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_small_tiny_smally_raw_s_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallTinySmallYRawKernel<float, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_small_tiny_smally_raw_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallTinySmallYRawKernel<half, half>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_small_tiny_smally_raw_hss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallTinySmallYRawKernel<half, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_small_tiny_smally_raw_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallTinySmallYRawKernel<bfloat16_t, bfloat16_t>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_small_tiny_smally_raw_tss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallTinySmallYRawKernel<bfloat16_t, float>::Process(aArray, xArray, yArray, tiling);
}

aclError gemv_batched_t_smalln_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    if (CanUseSmallTinySmallYRawHost(tiling)) {
        switch (tiling.dtype) {
            case GEMV_BATCHED_DTYPE_S:
                gemv_batched_t_small_tiny_smally_raw_s_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSH:
                gemv_batched_t_small_tiny_smally_raw_hsh_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSS:
                gemv_batched_t_small_tiny_smally_raw_hss_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TST:
                gemv_batched_t_small_tiny_smally_raw_tst_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TSS:
                gemv_batched_t_small_tiny_smally_raw_tss_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            default:
                break;
        }
    }
    return gemv_batched_t_smalln_base_kernel_do(aArray, xArray, yArray, tiling, numBlocks, stream);
}

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_single_dot, GemvBatchedSingleDotKernel)

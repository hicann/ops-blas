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
 * \file gemv_batched_t_smalln_1dx_kernel.cpp
 * \brief Ascend C Trans=T/C SmallN 1D-X strided and raw fixed-shape fast kernels
 *        for aclblasGemvBatched on Atlas A2/A3 (arch22 / dav-2201).
 */

#include "gemv_batched_t_fast_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

// ============================================================================
// Ultra-Lean <14 KB 16-bit Trans=T/C Strided 1D-Aligned-X Micro-Kernel
// (1 <= m <= 512, 1 <= n <= 128, 16 < incx <= 128, |incy| > 16, any beta)
// - Replaces slow 2B 2D DataCopyPad with 32B-aligned 1D DataCopy (32 KB bursts)
// - Overlaps next-batch X loads with col-tiled A + optional beta!=0 Y prefetch
// ============================================================================
template <typename TIn>
__aicore__ __attribute__((noinline)) void RecomputeExactSmallN1DXBetaDots(
    GlobalTensor<TIn> aGm, LocalTensor<TIn> aIn0, LocalTensor<float> a32, LocalTensor<float> work,
    LocalTensor<float> xShift0, LocalTensor<float> sums, LocalTensor<float> dots, uint32_t m, uint32_t n,
    uint32_t shiftStride, uint32_t tmpSumOff)
{
    PipeBarrier<PIPE_ALL>();
    for (uint32_t j = 0U; j < n; ++j) {
        CopyFlat1D<TIn>(aIn0, aGm, static_cast<uint64_t>(j) * m, m);
        PipeBarrier<PIPE_ALL>();
        Cast(a32, aIn0, RoundMode::CAST_NONE, m);
        PipeBarrier<PIPE_V>();
        Mul(work, a32, xShift0, static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        ZeroTailFloats(work, m, shiftStride);
        BlockReduceSumContig(sums, work, shiftStride);
        WholeReduceSum(
            sums[tmpSumOff], sums, static_cast<int32_t>(shiftStride / BLK_F32_ELEMS), 1, 1, 1,
            static_cast<int32_t>(shiftStride / VEC_F32_ELEMS));
        PipeBarrier<PIPE_ALL>();
        dots.SetValue(j, sums[tmpSumOff].GetValue(0U));
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename TIn, typename TOut, bool kBetaZero = true>
class GemvBatchedTSmallN1DXKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        if (!InitState(aArray, xArray, yArray, tiling)) {
            return;
        }
        TBuf<TPosition::VECCALC> bXWin;
        TBuf<TPosition::VECCALC> bAIn;
        TBuf<TPosition::VECCALC> bA32;
        TBuf<TPosition::VECCALC> bXIn;
        TBuf<TPosition::VECCALC> bX32;
        TBuf<TPosition::VECCALC> bXShift;
        TBuf<TPosition::VECCALC> bWork;
        TBuf<TPosition::VECCALC> bSums;
        TBuf<TPosition::VECCALC> bDots;
        TBuf<TPosition::VECCALC> bY;
        TBuf<TPosition::VECCALC> bY32;
        TBuf<TPosition::VECCALC> bYIn;
        TBuf<TPosition::VECCALC> bYRev;
        TBuf<TPosition::VECCALC> bYScr;
        TBuf<TPosition::VECCALC> bOff;
        TBuf<TPosition::VECCALC> bPtr;
        InitCoreBuffers(pipe, bXWin, bAIn, bA32, bXIn, bX32, bXShift, bWork, bSums);
        InitOutputAndAuxBuffers(pipe, bDots, bY, bY32, bYIn, bYRev, bYScr, bOff, bPtr);
        InitEventsAndBetaOffsets(pipe);
        LoadPtrChunk(bBegin_, false);
        RunBatches();
        if (mte3Used_[0U]) {
            WaitFlag<HardEvent::MTE3_V>(mte3V_[0U]);
        }
        if (mte3Used_[1U]) {
            WaitFlag<HardEvent::MTE3_V>(mte3V_[1U]);
        }
    }

private:
    static constexpr uint32_t kXSlots = PING_PONG_SLOTS;
    static constexpr uint32_t kXChunkBetaZero = 256U;
    static constexpr uint32_t kXChunkBeta = 144U;
    static constexpr uint32_t kXChunk = kBetaZero ? kXChunkBetaZero : kXChunkBeta;
    static constexpr uint32_t kXWinSlotElemsBetaZero = 33280U;
    static constexpr uint32_t kXWinSlotElemsBeta = 18336U;
    static constexpr uint32_t kXWinSlotElems = kBetaZero ? kXWinSlotElemsBetaZero : kXWinSlotElemsBeta;
    static constexpr uint32_t kASlotElemsBetaZero = 4096U;
    static constexpr uint32_t kASlotElemsBeta = 4224U;
    static constexpr uint32_t kASlotElems = kBetaZero ? kASlotElemsBetaZero : kASlotElemsBeta;
    static constexpr uint32_t kA32Elems = kBetaZero ? kASlotElemsBetaZero : kASlotElems;
    static constexpr uint32_t kSlotGuardElems = 128U;
    static constexpr uint32_t kYInBytes = 32768U;
    static constexpr uint32_t kMaxMBetaZero = 512U;
    static constexpr uint32_t kMaxMBeta = 256U;
    static constexpr uint32_t kMaxM = kBetaZero ? kMaxMBetaZero : kMaxMBeta;
    static constexpr uint32_t kMaxN = 128U;
    static constexpr uint32_t kBetaMaxCols = 16U;
    static constexpr uint32_t kBetaMaxShiftStride = 320U;
    static constexpr uint32_t kBetaXPadElems = 384U;
    static constexpr uint32_t kBetaSumsElems = kBetaMaxCols * (kBetaMaxShiftStride / BLK_F32_ELEMS);
    static constexpr uint32_t kPtrChunk = 32U;
    static constexpr uint32_t kOffYRevBase = kMaxM;
    static constexpr uint32_t kOffYInBase = kOffYRevBase + kMaxN;
    static constexpr uint32_t kOffShiftBase = kOffYInBase + kMaxN;
    static constexpr uint32_t kOffTotalElems =
        kBetaZero ? (kOffYRevBase + kMaxN) : (kOffShiftBase + kBetaMaxShiftStride);

    GEMV_INLINE void InitBatchRange(uint32_t blockIdx, const GemvBatchedTilingData& tiling)
    {
        if constexpr (!kBetaZero) {
            const uint32_t ebid = ((tiling.usedCoreNum & 1U) == 0U) ?
                                      ((blockIdx >> 1U) + (((blockIdx & 1U) != 0U) ? (tiling.usedCoreNum >> 1U) : 0U)) :
                                      blockIdx;
            const uint32_t baseB = SafeDivU32(tiling.batchCount, tiling.usedCoreNum);
            const uint32_t remB = tiling.batchCount - baseB * tiling.usedCoreNum;
            bBegin_ = ebid * baseB + ((ebid < remB) ? ebid : remB);
            bEnd_ = bBegin_ + baseB + ((ebid < remB) ? 1U : 0U);
        } else {
            ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        }
    }

    GEMV_INLINE void InitTilingGeometry()
    {
        rowStride_ = AlignUpU32(tiling_.m, AlignElems<TIn>());
        lastBlk_ = (tiling_.m / VEC_F32_ELEMS) * VEC_F32_ELEMS;
        rem_ = tiling_.m & VEC_F32_MASK;
        if constexpr (!kBetaZero) {
            shiftStride_ = AlignUpU32(tiling_.m + BLK_F32_MASK, VEC_F32_ELEMS);
            const uint32_t bySlot = SafeDivU32(kASlotElems - kSlotGuardElems, tiling_.m);
            const uint32_t capA = (bySlot < kBetaMaxCols) ? bySlot : kBetaMaxCols;
            const uint32_t clampedC = (capA < tiling_.n) ? capA : tiling_.n;
            const uint32_t rawC = (clampedC > 0U) ? clampedC : 1U;
            colTile_ = (rawC >= BLK_F32_ELEMS) ? (rawC & ~BLK_F32_MASK) : rawC;
            ySpan1D_ = static_cast<uint32_t>(1ULL + static_cast<uint64_t>(tiling_.n - 1U) * geom_.absIncy);
        } else {
            const uint32_t bySlot = SafeDivU32(kA32Elems, rowStride_);
            const uint32_t bySums = SafeDivU32(REDUCE_SUMS_BUF_ELEMS, rowStride_ / BLK_F32_ELEMS);
            const uint32_t capA = (bySlot < bySums) ? bySlot : bySums;
            const uint32_t clampedC = (capA < tiling_.n) ? capA : tiling_.n;
            colTile_ = (clampedC > 0U) ? clampedC : 1U;
        }
        colTiles_ = SafeDivU32(tiling_.n + colTile_ - 1U, colTile_);
        xChunkElems_ = (kBetaZero && geom_.spanX <= static_cast<uint64_t>(kXWinSlotElems)) ? tiling_.m : kXChunk;
        nXChunks_ = SafeDivU32(tiling_.m + xChunkElems_ - 1U, xChunkElems_);
        xL2Off_ = GetL2BypassOffset(true);
    }

    GEMV_INLINE bool InitState(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U || tiling.m == 0U ||
            tiling.m > kMaxM || tiling.n == 0U || tiling.n > kMaxN) {
            return false;
        }
        InitBatchRange(blockIdx, tiling);
        if (bBegin_ >= bEnd_) {
            return false;
        }
        tiling_ = tiling;
        geom_.Init(tiling_, false);
        InitTilingGeometry();
        const uint64_t yGapBytes =
            (geom_.absIncy > 0ULL) ? ((geom_.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        cpY_ = DataCopyExtParams{
            static_cast<uint16_t>(tiling_.n), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(yGapBytes),
            0U};
        basePhysY_ = CalcStridedBasePhys(geom_.startOffY, geom_.incy64, 0U, tiling_.n);
        InitPtrArrays(aArray, xArray, yArray, tiling_.batchCount, aArrayGm_, xArrayGm_, yArrayGm_);
        return true;
    }

    GEMV_INLINE void InitCoreBuffers(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bXWin, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32,
        TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32, TBuf<TPosition::VECCALC>& bXShift,
        TBuf<TPosition::VECCALC>& bWork, TBuf<TPosition::VECCALC>& bSums)
    {
        pipe->InitBuffer(bXWin, kXSlots * kXWinSlotElems * F16_BYTES);
        pipe->InitBuffer(bAIn, PING_PONG_SLOTS * kASlotElems * F16_BYTES);
        pipe->InitBuffer(bA32, kA32Elems * F32_BYTES);
        pipe->InitBuffer(bXIn, PING_PONG_SLOTS * kMaxM * F16_BYTES);
        pipe->InitBuffer(bX32, (kBetaZero ? kMaxM : kBetaXPadElems) * F32_BYTES);
        if constexpr (!kBetaZero) {
            pipe->InitBuffer(bXShift, BLK_F32_ELEMS * kBetaMaxShiftStride * F32_BYTES);
            pipe->InitBuffer(bWork, kBetaMaxCols * kBetaMaxShiftStride * F32_BYTES);
            pipe->InitBuffer(bSums, kBetaSumsElems * F32_BYTES);
            xShift_ = bXShift.Get<float>();
            work_ = bWork.Get<float>();
        } else {
            (void)bXShift;
            (void)bWork;
            pipe->InitBuffer(bSums, REDUCE_SUMS_BUF_ELEMS * F32_BYTES);
        }
        xWin_ = bXWin.Get<uint16_t>();
        aIn_ = bAIn.Get<TIn>();
        a32_ = bA32.Get<float>();
        xInAll_ = bXIn.Get<TIn>();
        x32_ = bX32.Get<float>();
        sums_ = bSums.Get<float>();
    }

    GEMV_INLINE void InitOutputAndAuxBuffers(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bDots, TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bY32,
        TBuf<TPosition::VECCALC>& bYIn, TBuf<TPosition::VECCALC>& bYRev, TBuf<TPosition::VECCALC>& bYScr,
        TBuf<TPosition::VECCALC>& bOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        pipe->InitBuffer(bDots, kMaxN * F32_BYTES);
        pipe->InitBuffer(bY, kMaxN * F32_BYTES);
        if constexpr (!kBetaZero && !std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, kMaxN * F32_BYTES);
            y32_ = bY32.Get<float>();
        } else {
            (void)bY32;
        }
        if constexpr (!kBetaZero) {
            pipe->InitBuffer(bYIn, kYInBytes);
            yIn_ = bYIn.Get<TOut>();
        } else {
            (void)bYIn;
        }
        pipe->InitBuffer(bYRev, kMaxN * F32_BYTES);
        pipe->InitBuffer(bYScr, PING_PONG_SLOTS * kMaxN * ALIGN_BYTES);
        pipe->InitBuffer(bOff, kOffTotalElems * F32_BYTES);
        pipe->InitBuffer(bPtr, PTR_ARRAY_COUNT * kPtrChunk * sizeof(uint64_t));

        dots_ = bDots.Get<float>();
        yUb_ = bY.Get<TOut>();
        yRev_ = bYRev.Get<TOut>();
        yScr_ = bYScr.Get<TOut>();
        offU_ = bOff.Get<uint32_t>();
        ptrUb_ = bPtr.Get<uint64_t>();
    }

    GEMV_INLINE void InitEventsAndBetaOffsets(TPipe* pipe)
    {
        sV_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_V));
        if constexpr (!kBetaZero) {
            BuildLinearByteOffsets(
                offU_, 0, static_cast<int32_t>(geom_.absIncx * static_cast<uint64_t>(F16_BYTES)), kXChunk);
            BuildLinearByteOffsets(offU_[kOffShiftBase], 0, static_cast<int32_t>(F32_BYTES), shiftStride_);
            const uint32_t unitStep = static_cast<uint32_t>(geom_.absIncy * static_cast<uint64_t>(sizeof(TOut)));
            const int32_t yInStart = (geom_.incy64 > 0LL) ? 0 : static_cast<int32_t>((tiling_.n - 1U) * unitStep);
            const int32_t yInStep =
                (geom_.incy64 > 0LL) ? static_cast<int32_t>(unitStep) : -static_cast<int32_t>(unitStep);
            BuildLinearByteOffsets(offU_[kOffYInBase], yInStart, yInStep, tiling_.n);
            yMte2V_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
            yVMte2_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
            vS_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_S));
            if (geom_.incy64 < 0LL) {
                BuildLinearByteOffsets(
                    offU_[kOffYRevBase], static_cast<int32_t>((tiling_.n - 1U) * sizeof(TOut)),
                    -static_cast<int32_t>(sizeof(TOut)), tiling_.n);
            }
        }
        for (uint32_t s = 0U; s < kXSlots; ++s) {
            xMte2V_[s] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
            xVMte2_[s] = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
        }
        for (uint32_t s = 0U; s < PING_PONG_SLOTS; ++s) {
            aMte2V_[s] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
            aVMte2_[s] = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
            vMte3_[s] = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
            mte3V_[s] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
            mte3Used_[s] = false;
        }
        mte2S_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_S));
        sMte2_ = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_MTE2));
    }

    GEMV_INLINE void LoadPtrChunk(uint32_t startB, bool syncBefore)
    {
        if (syncBefore) {
            SyncHard<HardEvent::S_MTE2>(sMte2_);
        }
        ptrBase_ = startB;
        ptrLen_ = (bEnd_ - startB < kPtrChunk) ? (bEnd_ - startB) : kPtrChunk;
        DataCopyExtParams cpP{1U, static_cast<uint32_t>(ptrLen_ * sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_[0U], aArrayGm_[ptrBase_], cpP, noPadP);
        DataCopyPad(ptrUb_[kPtrChunk], xArrayGm_[ptrBase_], cpP, noPadP);
        DataCopyPad(ptrUb_[PTR_Y_SLOT * kPtrChunk], yArrayGm_[ptrBase_], cpP, noPadP);
        SyncHard<HardEvent::MTE2_S>(mte2S_);
    }

    GEMV_INLINE void ResolveBatchAddrs(
        uint32_t b, bool hasNext, uint64_t& aAddr, uint64_t& yAddr, uint64_t& xNxtAddr, uint64_t& aNxtAddr)
    {
        const uint32_t needEnd = hasNext ? (b + PAIR_FACTOR) : (b + 1U);
        if (needEnd > ptrBase_ + ptrLen_) {
            LoadPtrChunk(b, true);
        }
        const uint32_t lb = b - ptrBase_;
        aAddr = ptrUb_.GetValue(lb);
        yAddr = ptrUb_.GetValue(PTR_Y_SLOT * kPtrChunk + lb);
        xNxtAddr = hasNext ? ptrUb_.GetValue(kPtrChunk + lb + 1U) : 0ULL;
        aNxtAddr = hasNext ? ptrUb_.GetValue(lb + 1U) : 0ULL;
    }

    GEMV_INLINE void BuildBetaZeroOffsets()
    {
        if constexpr (kBetaZero) {
            BuildLinearByteOffsets(
                offU_, 0, static_cast<int32_t>(geom_.absIncx * static_cast<uint64_t>(F16_BYTES)), xChunkElems_);
            if (geom_.incy64 < 0LL) {
                BuildLinearByteOffsets(
                    offU_[kOffYRevBase], static_cast<int32_t>((tiling_.n - 1U) * sizeof(TOut)),
                    -static_cast<int32_t>(sizeof(TOut)), tiling_.n);
            }
        }
    }

    GEMV_INLINE void IssueXChunk(uint32_t sl, GlobalTensor<uint16_t>& xGm, uint32_t xc)
    {
        const uint32_t startElem = xc * xChunkElems_;
        const uint32_t cnt = (tiling_.m - startElem < xChunkElems_) ? (tiling_.m - startElem) : xChunkElems_;
        const uint64_t gmOff = static_cast<uint64_t>(startElem) * geom_.absIncx;
        const uint32_t span = static_cast<uint32_t>(static_cast<uint64_t>(cnt - 1U) * geom_.absIncx + 1ULL);
        CopyFlat1D<uint16_t>(xWin_[sl * kXWinSlotElems], xGm, gmOff, span);
        if constexpr (!std::is_same<TIn, float>::value) {
            SetFlag<HardEvent::MTE2_V>(xMte2V_[sl]);
        }
    }

    GEMV_INLINE void IssueFullBatchLoad(uint32_t b, uint32_t sl)
    {
        if (b >= ptrBase_ + ptrLen_) {
            LoadPtrChunk(b, true);
        }
        const uint32_t lb = b - ptrBase_;
        GlobalTensor<TIn> aGm;
        GlobalTensor<uint16_t> xGm;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(lb)), geom_.spanA);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(ptrUb_.GetValue(kPtrChunk + lb) + xL2Off_), geom_.spanX);
        yAddrSlot_[sl] = ptrUb_.GetValue(PTR_Y_SLOT * kPtrChunk + lb);
        IssueXChunk(sl, xGm, 0U);
        IssueATile(sl, aGm, 0U, tiling_.n);
    }

    GEMV_INLINE void GatherAndPrefetchFullX(uint32_t sl, uint32_t nextB, bool hasNextTwo, LocalTensor<uint16_t> xIn16)
    {
        WaitFlag<HardEvent::MTE2_V>(xMte2V_[sl]);
        Gather(xIn16, xWin_[sl * kXWinSlotElems], offU_[0U], 0U, tiling_.m);
        PipeBarrier<PIPE_V>();
        if (hasNextTwo) {
            if (nextB >= ptrBase_ + ptrLen_) {
                LoadPtrChunk(nextB, true);
            }
            const uint32_t nlb = nextB - ptrBase_;
            yAddrSlot_[sl] = ptrUb_.GetValue(PTR_Y_SLOT * kPtrChunk + nlb);
            SyncHard<HardEvent::V_MTE2>(xVMte2_[sl]);
            GlobalTensor<uint16_t> xNxtGm;
            xNxtGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint16_t*>(ptrUb_.GetValue(kPtrChunk + nlb) + xL2Off_), geom_.spanX);
            IssueXChunk(sl, xNxtGm, 0U);
        }
    }

    GEMV_INLINE void CastInputsAndPrefetchFullA(
        uint32_t sl, uint32_t nextB, bool hasNextTwo, uint8_t castXReps, uint8_t castAReps,
        const UnaryRepeatParams& castP)
    {
        Cast(x32_, xInAll_[0U], RoundMode::CAST_NONE, static_cast<uint64_t>(VEC_F32_ELEMS), castXReps, castP);
        PipeBarrier<PIPE_V>();
        if (rem_ != 0U) {
            uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
            Duplicate(x32_[lastBlk_], 0.0F, tailMask, 1U, 1U, VEC_REP_BLKS_U8);
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(aMte2V_[sl]);
        Cast(
            a32_, aIn_[sl * kASlotElems], RoundMode::CAST_NONE, static_cast<uint64_t>(VEC_F32_ELEMS), castAReps, castP);
        PipeBarrier<PIPE_V>();
        if (hasNextTwo) {
            const uint32_t nlb = nextB - ptrBase_;
            SyncHard<HardEvent::V_MTE2>(aVMte2_[sl]);
            GlobalTensor<TIn> aNxtGm;
            aNxtGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(nlb)), geom_.spanA);
            IssueATile(sl, aNxtGm, 0U, tiling_.n);
        }
    }

    GEMV_INLINE void RunFullBatchSingleX()
    {
        if constexpr (kBetaZero) {
            IssueFullBatchLoad(bBegin_, 0U);
            if (bBegin_ + 1U < bEnd_) {
                IssueFullBatchLoad(bBegin_ + 1U, 1U);
            }
            BuildBetaZeroOffsets();
            const uint8_t castXReps = static_cast<uint8_t>((tiling_.m + VEC_F32_MASK) / VEC_F32_ELEMS);
            const uint8_t castAReps = static_cast<uint8_t>((tiling_.n * rowStride_) / VEC_F32_ELEMS);
            const UnaryRepeatParams castP(1U, 1U, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
            LocalTensor<uint16_t> xIn16 = xInAll_[0U].template ReinterpretCast<uint16_t>();
            for (uint32_t b = bBegin_; b < bEnd_; ++b) {
                const uint32_t sl = (b - bBegin_) & 1U;
                const uint32_t nextB = b + PING_PONG_SLOTS;
                const bool hasNextTwo = (nextB < bEnd_);
                const uint64_t curYAddr = yAddrSlot_[sl];

                GatherAndPrefetchFullX(sl, nextB, hasNextTwo, xIn16);
                CastInputsAndPrefetchFullA(sl, nextB, hasNextTwo, castXReps, castAReps, castP);
                MulReduceMultiSliceCols(dots_, sums_, a32_, x32_, tiling_.m, tiling_.n, rowStride_, lastBlk_, rem_);
                GlobalTensor<TIn> dummyA;
                GlobalTensor<TOut> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(curYAddr), geom_.spanY);
                ApplyAlphaBetaAndStoreY(dummyA, yGm, false);
            }
        }
    }

    GEMV_INLINE void PreloadFirstX(bool preloadFirstA)
    {
        const uint64_t xAddr0 = ptrUb_.GetValue(kPtrChunk);
        GlobalTensor<uint16_t> xGm0;
        xGm0.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xAddr0 + xL2Off_), geom_.spanX);
        if constexpr (kBetaZero) {
            if (preloadFirstA) {
                GlobalTensor<TIn> aGm0;
                aGm0.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb_.GetValue(0U)), geom_.spanA);
                IssueATile(0U, aGm0, 0U, tiling_.n);
            }
        } else {
            (void)preloadFirstA;
        }
        LocalTensor<uint16_t> dstX0 = xInAll_[0U].template ReinterpretCast<uint16_t>();
        IssueXChunk(0U, xGm0, 0U);
        BuildBetaZeroOffsets();
        for (uint32_t c = 0U; c < nXChunks_; ++c) {
            const uint32_t sl = c & 1U;
            const uint32_t nsl = 1U - sl;
            if (c + 1U < nXChunks_) {
                if (c >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(xVMte2_[nsl]);
                }
                IssueXChunk(nsl, xGm0, c + 1U);
            }
            WaitFlag<HardEvent::MTE2_V>(xMte2V_[sl]);
            const uint32_t startElem = c * xChunkElems_;
            const uint32_t cnt = (tiling_.m - startElem < xChunkElems_) ? (tiling_.m - startElem) : xChunkElems_;
            Gather(dstX0[startElem], xWin_[sl * kXWinSlotElems], offU_[0U], 0U, cnt);
            PipeBarrier<PIPE_V>();
            if (c + PING_PONG_SLOTS < nXChunks_) {
                SetFlag<HardEvent::V_MTE2>(xVMte2_[sl]);
            }
        }
        SyncHard<HardEvent::V_MTE2>(xVMte2_[0U]);
    }

    GEMV_INLINE void IssueATile(uint32_t sl, GlobalTensor<TIn>& aGm, uint32_t col, uint32_t cnt)
    {
        if constexpr (!kBetaZero) {
            CopyFlat1D<TIn>(aIn_[sl * kASlotElems], aGm, static_cast<uint64_t>(col) * tiling_.m, cnt * tiling_.m);
        } else {
            CopyMatrixTile2D<TIn>(
                aIn_[sl * kASlotElems], aGm, static_cast<uint64_t>(col) * geom_.uLda, tiling_.m, cnt, geom_.uLda,
                rowStride_);
        }
        SetFlag<HardEvent::MTE2_V>(aMte2V_[sl]);
    }

    GEMV_INLINE void ZeroA32TailBeta(uint32_t validElems)
    {
        if ((validElems & BLK_F32_MASK) == 0U) {
            if ASCEND_IS_AIV {
                vector_dup(
                    reinterpret_cast<__ubuf__ float*>(a32_.GetPhyAddr()) + validElems, 0.0F, 1, 1, 1, VEC_REP_BLKS_U8,
                    0);
                pipe_barrier(PIPE_V);
            }
        } else {
            ZeroTailFloats(a32_, validElems, AlignUpU32(validElems + VEC_F32_ELEMS, VEC_F32_ELEMS));
        }
    }

    GEMV_INLINE void ComputeColTileDotsBeta(uint32_t col, uint32_t cnt, uint32_t sl, bool releaseSlot)
    {
        const uint32_t m = tiling_.m;
        const uint32_t validElems = cnt * m;
        const uint8_t castReps = static_cast<uint8_t>((validElems + VEC_F32_MASK) / VEC_F32_ELEMS);
        Cast16ToF32TensorRaw<TIn>(a32_, aIn_, sl * kASlotElems, castReps);
        PipeBarrier<PIPE_V>();
        if (releaseSlot) {
            SetFlag<HardEvent::V_MTE2>(aVMte2_[sl]);
        }
        ZeroA32TailBeta(validElems);
        const uint32_t ss = shiftStride_;
        const uint8_t ssReps = static_cast<uint8_t>(ss / VEC_F32_ELEMS);
        if (__builtin_expect((col & BLK_F32_MASK) == 0U, 1)) {
            const uint8_t ssBlks = static_cast<uint8_t>(ss / BLK_F32_ELEMS);
            const uint8_t cReps = static_cast<uint8_t>(cnt);
            ShiftBankMulColsRaw(work_, a32_, xShift_, cnt, m, ss, ssReps);
            FoldWorkSlicesAndVcaddRaw(dots_, col, work_, ssReps, cReps, ssBlks, true);
        } else {
            const BinaryRepeatParams mulP(1U, 1U, 1U, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            uint32_t pos = 0U;
            for (uint32_t c = 0U; c < cnt; ++c) {
                Mul(work_[c * ss], a32_[pos & ~BLK_F32_MASK], xShift_[(pos & BLK_F32_MASK) * ss],
                    static_cast<uint64_t>(VEC_F32_ELEMS), ssReps, mulP);
                pos += m;
            }
            PipeBarrier<PIPE_V>();
            BlockReduceSumContig(sums_, work_, cnt * ss);
            WholeReduceSum(
                dots_[col], sums_, static_cast<int32_t>(ss / BLK_F32_ELEMS), static_cast<int32_t>(cnt), 1, 1,
                static_cast<int32_t>(ss / VEC_F32_ELEMS));
            PipeBarrier<PIPE_V>();
        }
    }

    GEMV_INLINE void ComputeColTileDotsBetaZero(uint32_t col, uint32_t cnt, uint32_t sl, bool releaseSlot)
    {
        const uint32_t m = tiling_.m;
        Cast(a32_, aIn_[sl * kASlotElems], RoundMode::CAST_NONE, cnt * rowStride_);
        PipeBarrier<PIPE_V>();
        if (releaseSlot) {
            SetFlag<HardEvent::V_MTE2>(aVMte2_[sl]);
        }
        if (rowStride_ == VEC_F32_ELEMS) {
            const uint8_t repStride = static_cast<uint8_t>(rowStride_ / BLK_F32_ELEMS);
            const BinaryRepeatParams mulP(1U, 1U, 1U, repStride, repStride, 0U);
            Mul(a32_, a32_, x32_, static_cast<uint64_t>(m), static_cast<uint8_t>(cnt), mulP);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(
                dots_[col], a32_, static_cast<int32_t>(m), static_cast<int32_t>(cnt), 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
            return;
        }
        MulReduceMultiSliceCols(dots_[col], sums_, a32_, x32_, m, cnt, rowStride_, lastBlk_, rem_);
    }

    GEMV_INLINE void ComputeColTileDots(uint32_t col, uint32_t cnt, uint32_t sl, bool releaseSlot)
    {
        WaitFlag<HardEvent::MTE2_V>(aMte2V_[sl]);
        if constexpr (!kBetaZero) {
            ComputeColTileDotsBeta(col, cnt, sl, releaseSlot);
        } else {
            ComputeColTileDotsBetaZero(col, cnt, sl, releaseSlot);
        }
    }

    GEMV_INLINE void QueueSmallN1DXDotCheck(uint32_t n)
    {
        if (n <= VEC_F32_ELEMS) {
            WholeReduceSum(sums_, dots_, static_cast<int32_t>(n), 1, 1, 1, static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        } else {
            Adds(work_, dots_[0U], 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
            PipeBarrier<PIPE_V>();
            Add(work_, work_, dots_[VEC_F32_ELEMS], static_cast<int32_t>(n - VEC_F32_ELEMS));
            PipeBarrier<PIPE_V>();
            WholeReduceSum(
                sums_, work_, static_cast<int32_t>(VEC_F32_ELEMS), 1, 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(vS_);
    }

    GEMV_INLINE void GuardAndAccumBetaY(GlobalTensor<TIn>& aGm, uint32_t n, bool hasNext)
    {
        QueueSmallN1DXDotCheck(n);
        WaitFlag<HardEvent::MTE2_V>(yMte2V_);
        VecGather<TOut>(yUb_, yIn_, offU_[kOffYInBase], n);
        if (hasNext) {
            SetFlag<HardEvent::V_MTE2>(yVMte2_);
        }
        if constexpr (!std::is_same<TOut, float>::value) {
            CastToF32<TOut>(y32_, yUb_, n);
        }
        WaitFlag<HardEvent::V_S>(vS_);
        const uint32_t bits = sums_.ReinterpretCast<uint32_t>().GetValue(0U);
        SyncHard<HardEvent::S_V>(sV_);
        if (__builtin_expect((bits & F32_EXP_MASK) == F32_EXP_MASK, 0)) {
            RecomputeExactSmallN1DXBetaDots<TIn>(
                aGm, aIn_[0U], a32_, work_, xShift_[0U], sums_, dots_, tiling_.m, n, shiftStride_,
                kBetaSumsElems - BLK_F32_ELEMS);
        }
        if (tiling_.alpha != 1.0F) {
            Muls(dots_, dots_, tiling_.alpha, static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
        }
        if constexpr (std::is_same<TOut, float>::value) {
            Axpy(dots_, yUb_.template ReinterpretCast<float>(), tiling_.beta, static_cast<int32_t>(n));
        } else {
            Axpy(dots_, y32_, tiling_.beta, static_cast<int32_t>(n));
        }
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void ApplyAlphaBetaAndStoreY(GlobalTensor<TIn>& aGm, GlobalTensor<TOut>& yGm, bool hasNext)
    {
        const uint32_t n = tiling_.n;
        if constexpr (!kBetaZero) {
            GuardAndAccumBetaY(aGm, n, hasNext);
        } else {
            (void)aGm;
            (void)hasNext;
            if (tiling_.alpha != 1.0F) {
                Muls(dots_, dots_, tiling_.alpha, static_cast<int32_t>(n));
                PipeBarrier<PIPE_V>();
            }
        }
        LocalTensor<TOut> storeSrc = std::is_same<TOut, float>::value ? dots_.template ReinterpretCast<TOut>() : yUb_;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(yUb_, dots_, n);
        }
        const uint32_t ms = mte3Slot_;
        if (mte3Used_[ms]) {
            WaitFlag<HardEvent::MTE3_V>(mte3V_[ms]);
        }
        LocalTensor<TOut> expSrc = storeSrc;
        if (geom_.incy64 < 0LL) {
            VecGather<TOut>(yRev_, storeSrc, offU_[kOffYRevBase], n);
            expSrc = yRev_;
        }
        LocalTensor<TOut> slotScr = yScr_[ms * kMaxN * AlignElems<TOut>()];
        VecExpandTo32BBlocks<TOut>(slotScr, expSrc, n);
        SyncHard<HardEvent::V_MTE3>(vMte3_[ms]);
        DataCopyPad(yGm[static_cast<uint64_t>(basePhysY_)], slotScr, cpY_);
        SetFlag<HardEvent::MTE3_V>(mte3V_[ms]);
        mte3Used_[ms] = true;
        mte3Slot_ = 1U - ms;
    }

    GEMV_INLINE void PrepareBatchXAndFirstLoads(
        uint32_t idx, uint32_t curXBuf, bool singleColPipe, GlobalTensor<TIn>& aGm, GlobalTensor<TOut>& yGm)
    {
        const uint32_t firstCols = (tiling_.n < colTile_) ? tiling_.n : colTile_;
        if (!singleColPipe) {
            if (idx > 0U) {
                WaitFlag<HardEvent::V_MTE2>(aVMte2_[0U]);
            }
            IssueATile(0U, aGm, 0U, firstCols);
        }
        if constexpr (!kBetaZero) {
            if (idx > 0U) {
                WaitFlag<HardEvent::V_MTE2>(yVMte2_);
            }
            CopyFlat1D<TOut>(yIn_, yGm, static_cast<uint64_t>(basePhysY_), ySpan1D_);
            SetFlag<HardEvent::MTE2_V>(yMte2V_);
            Cast(x32_[BLK_F32_ELEMS], xInAll_[curXBuf * kMaxM], RoundMode::CAST_NONE, tiling_.m);
            PipeBarrier<PIPE_V>();
            Duplicate(x32_[0U], 0.0F, static_cast<int32_t>(BLK_F32_ELEMS));
            ZeroTailFloats(x32_, BLK_F32_ELEMS + tiling_.m, kBetaXPadElems);
            Adds(xShift_[0U], x32_[BLK_F32_ELEMS], 0.0F, static_cast<int32_t>(shiftStride_));
            for (uint32_t s = 1U; s < BLK_F32_ELEMS; ++s) {
                Gather(
                    xShift_[s * shiftStride_], x32_, offU_[kOffShiftBase], (BLK_F32_ELEMS - s) * F32_BYTES,
                    shiftStride_);
            }
            PipeBarrier<PIPE_V>();
        } else {
            (void)yGm;
            Cast(x32_, xInAll_[curXBuf * kMaxM], RoundMode::CAST_NONE, tiling_.m);
            PipeBarrier<PIPE_V>();
            if (rem_ != 0U) {
                uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem_, 0ULL};
                Duplicate(x32_[lastBlk_], 0.0F, tailMask, 1U, 1U, VEC_REP_BLKS_U8);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    GEMV_INLINE void PrefetchNextBatchInputs(
        uint32_t idx, bool singleColPipe, uint64_t xNxtAddr, uint64_t aNxtAddr, GlobalTensor<uint16_t>& xNxtGm,
        uint32_t& xcIss)
    {
        if constexpr (kBetaZero) {
            if (singleColPipe && idx > 0U) {
                WaitFlag<HardEvent::V_MTE2>(xVMte2_[0U]);
            }
        }
        xNxtGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(xNxtAddr + xL2Off_), geom_.spanX);
        IssueXChunk(0U, xNxtGm, 0U);
        xcIss = 1U;
        if (nXChunks_ > 1U) {
            IssueXChunk(1U, xNxtGm, 1U);
            xcIss = PING_PONG_SLOTS;
        }
        if constexpr (kBetaZero) {
            if (singleColPipe) {
                GlobalTensor<TIn> aNxtGm;
                aNxtGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(aNxtAddr), geom_.spanA);
                const uint32_t nxtASlot = 1U - (idx & 1U);
                if (idx >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(aVMte2_[nxtASlot]);
                }
                IssueATile(nxtASlot, aNxtGm, 0U, tiling_.n);
            }
        } else {
            (void)aNxtAddr;
        }
    }

    GEMV_INLINE void AdvanceNextXGather(
        uint32_t ti, uint32_t b, bool singleColPipe, GlobalTensor<uint16_t>& xNxtGm, LocalTensor<uint16_t> dstXNxt,
        uint32_t& xcIss, uint32_t& xcDone)
    {
        const uint32_t targetDone = SafeDivU32((ti + 1U) * nXChunks_, colTiles_);
        while (xcDone < targetDone) {
            const uint32_t xsl = xcDone & 1U;
            WaitFlag<HardEvent::MTE2_V>(xMte2V_[xsl]);
            const uint32_t startElem = xcDone * xChunkElems_;
            const uint32_t xCnt = (tiling_.m - startElem < xChunkElems_) ? (tiling_.m - startElem) : xChunkElems_;
            Gather(dstXNxt[startElem], xWin_[xsl * kXWinSlotElems], offU_[0U], 0U, xCnt);
            PipeBarrier<PIPE_V>();
            ++xcDone;
            if constexpr (kBetaZero) {
                if (xcIss < nXChunks_) {
                    SyncHard<HardEvent::V_MTE2>(xVMte2_[xsl]);
                    IssueXChunk(xsl, xNxtGm, xcIss);
                    ++xcIss;
                }
            } else {
                (void)xNxtGm;
                (void)xcIss;
            }
        }
        if constexpr (kBetaZero) {
            if (singleColPipe && (b + PING_PONG_SLOTS < bEnd_)) {
                SetFlag<HardEvent::V_MTE2>(xVMte2_[0U]);
            }
        } else {
            (void)b;
            (void)singleColPipe;
        }
    }

    GEMV_INLINE void RunBatchColTiles(
        uint32_t b, uint32_t idx, bool hasNext, bool singleColPipe, GlobalTensor<TIn>& aGm,
        GlobalTensor<uint16_t>& xNxtGm, LocalTensor<uint16_t> dstXNxt, uint32_t& xcIss, uint32_t& xcDone)
    {
        for (uint32_t ti = 0U; ti < colTiles_; ++ti) {
            const uint32_t col = ti * colTile_;
            const uint32_t cnt = (tiling_.n - col < colTile_) ? (tiling_.n - col) : colTile_;
            const uint32_t sl = singleColPipe ? (idx & 1U) : (ti & 1U);
            const uint32_t nsl = 1U - sl;
            if (!singleColPipe && ti + 1U < colTiles_) {
                if (ti >= 1U || idx > 0U) {
                    WaitFlag<HardEvent::V_MTE2>(aVMte2_[nsl]);
                }
                const uint32_t nextCol = col + colTile_;
                const uint32_t nextCnt = (tiling_.n - nextCol < colTile_) ? (tiling_.n - nextCol) : colTile_;
                IssueATile(nsl, aGm, nextCol, nextCnt);
            }
            const bool relSlot =
                singleColPipe ? (b + PING_PONG_SLOTS < bEnd_) : ((ti + PING_PONG_SLOTS < colTiles_) || hasNext);
            ComputeColTileDots(col, cnt, sl, relSlot);
            if (hasNext) {
                AdvanceNextXGather(ti, b, singleColPipe, xNxtGm, dstXNxt, xcIss, xcDone);
            }
        }
    }

    GEMV_INLINE void RunBatches()
    {
        mte3Slot_ = 0U;
        if constexpr (kBetaZero) {
            if (colTiles_ == 1U && nXChunks_ == 1U && rowStride_ > VEC_F32_ELEMS &&
                (tiling_.n * rowStride_) / VEC_F32_ELEMS <= MAX_VEC_REPEAT) {
                RunFullBatchSingleX();
                return;
            }
        }
        const bool singleColPipe = kBetaZero && (colTiles_ == 1U) && (nXChunks_ <= kXSlots);
        PreloadFirstX(singleColPipe);
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            const uint32_t idx = b - bBegin_;
            const bool hasNext = (b + 1U < bEnd_);
            uint64_t aAddr = 0ULL;
            uint64_t yAddr = 0ULL;
            uint64_t xNxtAddr = 0ULL;
            uint64_t aNxtAddr = 0ULL;
            ResolveBatchAddrs(b, hasNext, aAddr, yAddr, xNxtAddr, aNxtAddr);

            GlobalTensor<TIn> aGm;
            GlobalTensor<TOut> yGm;
            aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(aAddr), geom_.spanA);
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yAddr), geom_.spanY);

            const uint32_t curXBuf = idx & 1U;
            PrepareBatchXAndFirstLoads(idx, curXBuf, singleColPipe, aGm, yGm);

            GlobalTensor<uint16_t> xNxtGm;
            LocalTensor<uint16_t> dstXNxt = xInAll_[(1U - curXBuf) * kMaxM].template ReinterpretCast<uint16_t>();
            uint32_t xcIss = 0U;
            uint32_t xcDone = 0U;
            if (hasNext) {
                PrefetchNextBatchInputs(idx, singleColPipe, xNxtAddr, aNxtAddr, xNxtGm, xcIss);
            }
            RunBatchColTiles(b, idx, hasNext, singleColPipe, aGm, xNxtGm, dstXNxt, xcIss, xcDone);
            ApplyAlphaBetaAndStoreY(aGm, yGm, hasNext);
        }
    }

    GemvBatchedTilingData tiling_{};
    GemvBatchGeometry geom_{};
    GlobalTensor<uint64_t> aArrayGm_;
    GlobalTensor<uint64_t> xArrayGm_;
    GlobalTensor<uint64_t> yArrayGm_;
    LocalTensor<uint16_t> xWin_;
    LocalTensor<TIn> aIn_;
    LocalTensor<float> a32_;
    LocalTensor<TIn> xInAll_;
    LocalTensor<float> x32_;
    LocalTensor<float> xShift_;
    LocalTensor<float> work_;
    LocalTensor<float> sums_;
    LocalTensor<float> dots_;
    LocalTensor<TOut> yUb_;
    LocalTensor<float> y32_;
    LocalTensor<TOut> yIn_;
    LocalTensor<TOut> yRev_;
    LocalTensor<TOut> yScr_;
    LocalTensor<uint32_t> offU_;
    LocalTensor<uint64_t> ptrUb_;
    event_t xMte2V_[kXSlots] = {};
    event_t xVMte2_[kXSlots] = {};
    event_t aMte2V_[PING_PONG_SLOTS] = {};
    event_t aVMte2_[PING_PONG_SLOTS] = {};
    event_t vMte3_[PING_PONG_SLOTS] = {};
    event_t mte3V_[PING_PONG_SLOTS] = {};
    bool mte3Used_[PING_PONG_SLOTS] = {false, false};
    event_t yMte2V_ = EVENT_ID0;
    event_t yVMte2_ = EVENT_ID0;
    event_t vS_ = EVENT_ID0;
    event_t sV_ = EVENT_ID0;
    event_t mte2S_ = EVENT_ID0;
    event_t sMte2_ = EVENT_ID0;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t rowStride_ = VEC_F32_ELEMS;
    uint32_t shiftStride_ = VEC_F32_ELEMS;
    uint32_t lastBlk_ = 0U;
    uint32_t rem_ = 0U;
    uint32_t colTile_ = 1U;
    uint32_t colTiles_ = 1U;
    uint32_t nXChunks_ = 1U;
    uint32_t ySpan1D_ = 0U;
    uint32_t ptrBase_ = 0U;
    uint32_t ptrLen_ = 0U;
    uint32_t mte3Slot_ = 0U;
    uint32_t xChunkElems_ = kXChunk;
    uint64_t xL2Off_ = 0ULL;
    uint64_t yAddrSlot_[kXSlots] = {};
    int64_t basePhysY_ = 0LL;
    DataCopyExtParams cpY_{};
};

// ============================================================================
// Shared Raw CCE Constants & Helpers for 257x7 Fixed-Shape Fast Kernels
// ============================================================================
constexpr uint32_t SMALLN_STRIPE_MAX_BATCH = 256U;
constexpr uint32_t SMALLN_MAX_UB_BYTES = 195584U;       // 191 KiB (< 192 KiB UB)
constexpr uintptr_t SMALLN_FAST_UB_CAP_BYTES = 196608U; // 192 KiB physical UB
constexpr uint32_t SMALLN_SHIFT_BITS_PER_WORD = 32U;
constexpr uint32_t SMALLN_FAST_M = 257U;
constexpr uint32_t SMALLN_FAST_N = 7U;
constexpr uint32_t SMALLN_FAST_INCX = 127U;
constexpr uint32_t SMALLN_FAST_INCY = 64U;
constexpr uint32_t SMALLN_FAST_BC = 256U;
constexpr uint32_t SMALLN_FAST_U = 40U;
constexpr uint32_t SMALLN_FAST_ROW_BASE = 256U;
constexpr uint32_t SMALLN_FAST_ROW_HALF = 128U;
constexpr uint32_t SMALLN_FAST_ROW_THREE_QTR = 192U;
constexpr uint32_t SMALLN_FAST_SHIFT_ELEMS = SMALLN_FAST_ROW_BASE + BLK_F32_ELEMS;
constexpr uint32_t SMALLN_FAST_DUP_ELEMS = 320U;
constexpr uint32_t SMALLN_FAST_MASK_WORDS_PER_SLOT = SMALLN_FAST_DUP_ELEMS / SMALLN_SHIFT_BITS_PER_WORD;
constexpr uint32_t SMALLN_FAST_MASK_TABLE_WORDS = 80U;
constexpr uint32_t SMALLN_FAST_PTR_BLK_MASK = 3U;
constexpr uint32_t SMALLN_FAST_PTR_BLK_SHIFT = 2U;
constexpr uint32_t SMALLN_FAST_PTR_SLOTS = 16U;
constexpr uintptr_t SMALLN_FAST_PTR_STRIDE_BYTES = SMALLN_FAST_PTR_SLOTS * sizeof(uint64_t);
constexpr uint32_t SMALLN_FAST_MTE3_SLOTS = 4U;
constexpr uint32_t SMALLN_FAST_MTE3_MASK = SMALLN_FAST_MTE3_SLOTS - 1U;
constexpr uint8_t SMALLN_FAST_A_REP_BLKS = static_cast<uint8_t>(SMALLN_FAST_ROW_BASE / BLK_F32_ELEMS);
constexpr uint8_t SMALLN_FAST_SHIFT_REP_BLKS = static_cast<uint8_t>(SMALLN_FAST_SHIFT_ELEMS / BLK_F32_ELEMS);
constexpr uint8_t SMALLN_FAST_DUP_REP_BLKS = static_cast<uint8_t>(SMALLN_FAST_DUP_ELEMS / BLK_F32_ELEMS);
constexpr uint32_t SMALLN_FAST_MASK24_BITS = 24U;
constexpr uint32_t SMALLN_FAST_MASK16_BITS = 16U;
constexpr uint32_t SMALLN_FAST_MASK8_BITS = 8U;
constexpr uint32_t SMALLN_FAST_MASK6_BITS = 6U;
constexpr uint64_t SMALLN_FAST_MASK24 = (1ULL << SMALLN_FAST_MASK24_BITS) - 1ULL;
constexpr uint64_t SMALLN_FAST_MASK16 = (1ULL << SMALLN_FAST_MASK16_BITS) - 1ULL;
constexpr uint64_t SMALLN_FAST_MASK8 = (1ULL << SMALLN_FAST_MASK8_BITS) - 1ULL;
constexpr uint64_t SMALLN_FAST_MASK7 = (1ULL << SMALLN_FAST_N) - 1ULL;
constexpr uint64_t SMALLN_FAST_MASK6 = (1ULL << SMALLN_FAST_MASK6_BITS) - 1ULL;
constexpr int32_t SMALLN_FAST_MASK_FILL_I32 = -1;
constexpr uint32_t SMALLN_FAST_MASK_U32_ALL = 0xFFFFFFFFU;

template <typename T>
GEMV_INLINE __ubuf__ T* SmallNFastUbPtr(uintptr_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(byteOff);
}

GEMV_INLINE void SmallNFastIssuePtrLoadsRaw(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t bBegin, uint32_t bCnt, uintptr_t ubPtrsOff, uint32_t& lb0,
    __ubuf__ uint64_t*& aPtrUb, __ubuf__ uint64_t*& xPtrUb, __ubuf__ uint64_t*& yPtrUb)
{
    if ASCEND_IS_AIV {
        const uint32_t pAln = bBegin & ~SMALLN_FAST_PTR_BLK_MASK;
        lb0 = bBegin & SMALLN_FAST_PTR_BLK_MASK;
        const uint16_t pBlks =
            static_cast<uint16_t>((lb0 + bCnt + SMALLN_FAST_PTR_BLK_MASK) >> SMALLN_FAST_PTR_BLK_SHIFT);
        aPtrUb = SmallNFastUbPtr<uint64_t>(ubPtrsOff);
        xPtrUb = SmallNFastUbPtr<uint64_t>(ubPtrsOff + SMALLN_FAST_PTR_STRIDE_BYTES);
        yPtrUb = SmallNFastUbPtr<uint64_t>(ubPtrsOff + PAIR_FACTOR * SMALLN_FAST_PTR_STRIDE_BYTES);
        copy_gm_to_ubuf(xPtrUb, reinterpret_cast<__gm__ uint64_t*>(xArray) + pAln, 0, 1, pBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        copy_gm_to_ubuf(aPtrUb, reinterpret_cast<__gm__ uint64_t*>(aArray) + pAln, 0, 1, pBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        copy_gm_to_ubuf(yPtrUb, reinterpret_cast<__gm__ uint64_t*>(yArray) + pAln, 0, 1, pBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }
}

GEMV_INLINE void SmallNFastInitMasksRaw(__ubuf__ float* xPad, __ubuf__ uint32_t* maskUb)
{
    if ASCEND_IS_AIV {
        set_vector_mask(0ULL, SMALLN_FAST_MASK8);
        vector_dup(xPad, 0.0F, 1, 1, 1, VEC_REP_BLKS_U8, 0);
        set_vector_mask(0ULL, SMALLN_FAST_MASK16);
        vector_dup(xPad + SMALLN_FAST_SHIFT_ELEMS, 0.0F, 1, 1, 1, VEC_REP_BLKS_U8, 0);
        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        vector_dup(reinterpret_cast<__ubuf__ int32_t*>(maskUb), SMALLN_FAST_MASK_FILL_I32, 1, 1, 1, VEC_REP_BLKS_U8, 0);
        set_vector_mask(0ULL, SMALLN_FAST_MASK6);
        vector_dup(
            reinterpret_cast<__ubuf__ int32_t*>(maskUb) + VEC_F32_ELEMS, SMALLN_FAST_MASK_FILL_I32, 1, 1, 1,
            VEC_REP_BLKS_U8, 0);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
#pragma clang loop unroll(disable)
        for (uint32_t s = 0U; s < SMALLN_FAST_N; ++s) {
            const uint32_t base = s * SMALLN_FAST_MASK_WORDS_PER_SLOT;
            maskUb[base] = SMALLN_FAST_MASK_U32_ALL << (BLK_F32_ELEMS - s);
            maskUb[base + BLK_F32_ELEMS] = (1U << (BLK_F16_ELEMS - s)) - 1U;
            maskUb[base + BLK_F32_ELEMS + 1U] = 0U;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }
}

template <uint32_t kStepBytes, bool kBarrierAfter>
GEMV_INLINE void SmallNFastInitLinearOffRaw(__ubuf__ int32_t* offI)
{
    if ASCEND_IS_AIV {
        set_mask_norm();
#pragma clang loop unroll(disable)
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            offI[k] = static_cast<int32_t>(k * kStepBytes);
        }
        offI[SMALLN_FAST_ROW_BASE] = static_cast<int32_t>(SMALLN_FAST_ROW_BASE * kStepBytes);
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_vector_mask(0ULL, SMALLN_FAST_MASK8);
        vadds(
            offI + BLK_F32_ELEMS, offI, static_cast<int32_t>(BLK_F32_ELEMS * kStepBytes), 1, 1, 1, VEC_REP_BLKS_U8,
            VEC_REP_BLKS_U8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, SMALLN_FAST_MASK16);
        vadds(
            offI + BLK_F16_ELEMS, offI, static_cast<int32_t>(BLK_F16_ELEMS * kStepBytes), 1, 1, 1, VEC_REP_BLKS_U8,
            VEC_REP_BLKS_U8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(UINT32_MAX_U64));
        vadds(
            offI + ALIGN_BYTES, offI, static_cast<int32_t>(ALIGN_BYTES * kStepBytes), 1, 1, 1, VEC_REP_BLKS_U8,
            VEC_REP_BLKS_U8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        vadds(
            offI + VEC_F32_ELEMS, offI, static_cast<int32_t>(VEC_F32_ELEMS * kStepBytes), 1, 1, 1, VEC_REP_BLKS_U8,
            VEC_REP_BLKS_U8);
        pipe_barrier(PIPE_V);
        vadds(
            offI + SMALLN_FAST_ROW_HALF, offI, static_cast<int32_t>(SMALLN_FAST_ROW_HALF * kStepBytes), PAIR_FACTOR, 1,
            1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
        if constexpr (kBarrierAfter) {
            pipe_barrier(PIPE_V);
        }
    }
}

GEMV_INLINE void SmallNFastBuildShiftedXRaw(
    __ubuf__ float* xSh, __ubuf__ float* xDup, __ubuf__ float* xPad, __ubuf__ uint32_t* maskUb)
{
    if ASCEND_IS_AIV {
        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        vcopy(
            reinterpret_cast<__ubuf__ uint32_t*>(xDup), reinterpret_cast<__ubuf__ uint32_t*>(xPad), SMALLN_FAST_N, 1, 1,
            SMALLN_FAST_DUP_REP_BLKS, 0);
        vcopy(
            reinterpret_cast<__ubuf__ uint32_t*>(xDup + VEC_F32_ELEMS),
            reinterpret_cast<__ubuf__ uint32_t*>(xPad + VEC_F32_ELEMS), SMALLN_FAST_N, 1, 1, SMALLN_FAST_DUP_REP_BLKS,
            0);
        vcopy(
            reinterpret_cast<__ubuf__ uint32_t*>(xDup + SMALLN_FAST_ROW_HALF),
            reinterpret_cast<__ubuf__ uint32_t*>(xPad + SMALLN_FAST_ROW_HALF), SMALLN_FAST_N, 1, 1,
            SMALLN_FAST_DUP_REP_BLKS, 0);
        vcopy(
            reinterpret_cast<__ubuf__ uint32_t*>(xDup + SMALLN_FAST_ROW_THREE_QTR),
            reinterpret_cast<__ubuf__ uint32_t*>(xPad + SMALLN_FAST_ROW_THREE_QTR), SMALLN_FAST_N, 1, 1,
            SMALLN_FAST_DUP_REP_BLKS, 0);
        set_vector_mask(0ULL, SMALLN_FAST_MASK24);
        vcopy(
            reinterpret_cast<__ubuf__ uint32_t*>(xDup + SMALLN_FAST_ROW_BASE),
            reinterpret_cast<__ubuf__ uint32_t*>(xPad + SMALLN_FAST_ROW_BASE), SMALLN_FAST_N, 1, 1,
            SMALLN_FAST_DUP_REP_BLKS, 0);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(SMALLN_FAST_N) * SMALLN_FAST_DUP_ELEMS);
        vreducev2(
            reinterpret_cast<__ubuf__ uint32_t*>(xSh), reinterpret_cast<__ubuf__ uint32_t*>(xDup), maskUb, 1, 1, 0,
            VEC_REP_BLKS_U8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
    }
}

template <bool kSetInitMask>
GEMV_INLINE void SmallNFastMulReduceRaw(
    __ubuf__ float* dots, __ubuf__ float* prod, __ubuf__ float* aCur, __ubuf__ float* xSh)
{
    if ASCEND_IS_AIV {
        if constexpr (kSetInitMask) {
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        }
        vmul(
            prod, aCur, xSh, SMALLN_FAST_N, 1, 1, 1, SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_A_REP_BLKS,
            SMALLN_FAST_SHIFT_REP_BLKS);
        vmul(
            prod + VEC_F32_ELEMS, aCur + VEC_F32_ELEMS, xSh + VEC_F32_ELEMS, SMALLN_FAST_N, 1, 1, 1,
            SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_A_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        vmul(
            prod + SMALLN_FAST_ROW_HALF, aCur + SMALLN_FAST_ROW_HALF, xSh + SMALLN_FAST_ROW_HALF, SMALLN_FAST_N, 1, 1,
            1, SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_A_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        vmul(
            prod + SMALLN_FAST_ROW_THREE_QTR, aCur + SMALLN_FAST_ROW_THREE_QTR, xSh + SMALLN_FAST_ROW_THREE_QTR,
            SMALLN_FAST_N, 1, 1, 1, SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_A_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        set_vector_mask(0ULL, SMALLN_FAST_MASK8);
        vmul(
            prod + SMALLN_FAST_ROW_BASE, aCur + SMALLN_FAST_ROW_BASE, xSh + SMALLN_FAST_ROW_BASE, SMALLN_FAST_N, 1, 1,
            1, SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_A_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        vadd(
            prod, prod, prod + SMALLN_FAST_ROW_HALF, SMALLN_FAST_N, 1, 1, 1, SMALLN_FAST_SHIFT_REP_BLKS,
            SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        vadd(
            prod + VEC_F32_ELEMS, prod + VEC_F32_ELEMS, prod + SMALLN_FAST_ROW_THREE_QTR, SMALLN_FAST_N, 1, 1, 1,
            SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        pipe_barrier(PIPE_V);
        vadd(
            prod, prod, prod + VEC_F32_ELEMS, SMALLN_FAST_N, 1, 1, 1, SMALLN_FAST_SHIFT_REP_BLKS,
            SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, SMALLN_FAST_MASK8);
        vadd(
            prod, prod, prod + SMALLN_FAST_ROW_BASE, SMALLN_FAST_N, 1, 1, 1, SMALLN_FAST_SHIFT_REP_BLKS,
            SMALLN_FAST_SHIFT_REP_BLKS, SMALLN_FAST_SHIFT_REP_BLKS);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        vcadd(dots, prod, SMALLN_FAST_N, 1, 1, SMALLN_FAST_SHIFT_REP_BLKS, 0);
        pipe_barrier(PIPE_V);
    }
}

// Zero-TPipe raw CCE fixed-shape kernel for 257x7 incx=127 incy=64 bc=256 u=40 alpha=1 (all 4 FP16/BF16 variants).
// Eliminates TPipe/TBuf prologue bloat (~1.2 KB) and pairs even AIVs (16-phase L2-bypass, 5 batches)
// with odd AIVs (1D coalesced, 7-8 batches) per physical tile to balance tile-BIU and HBM bandwidth.
template <typename TIn, typename TOut>
class GemvBatchedTSmallN1DF16RawKernel {
public:
    GEMV_INLINE static void ProcessFixed(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            if (bid >= SMALLN_FAST_U) {
                return;
            }
            bool is16pCore = false;
            uint32_t bBegin = 0U;
            uint32_t bCnt = 0U;
            ComputeCoreBatchRange(bid, is16pCore, bBegin, bCnt);
            uint32_t lb0 = 0U;
            __ubuf__ uint64_t* aPtrUb = nullptr;
            __ubuf__ uint64_t* xPtrUb = nullptr;
            __ubuf__ uint64_t* yPtrUb = nullptr;
            const uint64_t l2OffByp = GetL2BypassOffset(true);
            SmallNFastIssuePtrLoadsRaw(aArray, xArray, yArray, bBegin, bCnt, kUbPtrs, lb0, aPtrUb, xPtrUb, yPtrUb);

            uint32_t xMis[PING_PONG_SLOTS] = {0U, 0U};
            const event_t xEv[PING_PONG_SLOTS] = {EVENT_ID0, EVENT_ID1};
            const event_t aEv[kAEvSlots] = {EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
            const event_t yEv[SMALLN_FAST_MTE3_SLOTS] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
            PrefetchFirstTwo(is16pCore, lb0, l2OffByp, aPtrUb, xPtrUb, xMis, xEv, aEv);

            if (is16pCore) {
                Init16pTablesAndMasks(
                    SmallNFastUbPtr<int32_t>(kUbOffBlk), SmallNFastUbPtr<int32_t>(kUbOffPh),
                    SmallNFastUbPtr<int32_t>(kUbMask31), SmallNFastUbPtr<float>(kUbXPad),
                    SmallNFastUbPtr<uint32_t>(kUbMask));
            } else {
                InitOffsetsAndMasks(
                    SmallNFastUbPtr<int32_t>(kUbOff), SmallNFastUbPtr<float>(kUbXPad),
                    SmallNFastUbPtr<uint32_t>(kUbMask));
            }

#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < bCnt; ++i) {
                ProcessBatchStep(i, bCnt, lb0, is16pCore, l2OffByp, aPtrUb, xPtrUb, yPtrUb, xMis, xEv, aEv, yEv);
            }
        }
    }

private:
    static constexpr uint32_t kEvenBatches = 5U;
    static constexpr uint32_t kOddLightBatches = 7U;
    static constexpr uint32_t kMaxBatches = 8U;
    static constexpr uint32_t kHeavyTileCount = 16U;
    static constexpr uint32_t kHeavyTileBatches = kEvenBatches + kMaxBatches;
    static constexpr uint32_t kLightTileBatches = kEvenBatches + kOddLightBatches;
    static constexpr uint32_t kHeavyTileTotal = kHeavyTileCount * kHeavyTileBatches;
    static constexpr uint32_t kPhaseBlks = 16U;
    static constexpr uint32_t kPhaseBlksPerSlot = kPhaseBlks + 1U;
    static constexpr uint32_t kPhasePermStep = 5U;
    static constexpr uint16_t kPhaseSrcStrideBlks = static_cast<uint16_t>(SMALLN_FAST_INCX - 1U);
    static constexpr uint64_t kPhaseStepBytes = static_cast<uint64_t>(kPhaseBlks) * SMALLN_FAST_INCX * F16_BYTES;
    static constexpr uintptr_t kPhaseUbStrideBytes = static_cast<uintptr_t>(kPhaseBlksPerSlot) * ALIGN_BYTES;
    static constexpr uintptr_t kLast16pUbOff = static_cast<uintptr_t>(kPhaseBlks) * ALIGN_BYTES;
    static constexpr uintptr_t kXWin16pSlotBytes = static_cast<uintptr_t>(BLK_F16_ELEMS) * kPhaseUbStrideBytes;
    static constexpr uint32_t kAEvSlots = 4U;
    static constexpr uint32_t kAEvMask = kAEvSlots - 1U;
    static constexpr uint32_t kStepBytesX = SMALLN_FAST_INCX * F16_BYTES;
    static constexpr uint64_t kSpanXBytes =
        (1ULL + static_cast<uint64_t>(SMALLN_FAST_M - 1U) * SMALLN_FAST_INCX) * F16_BYTES;
    static constexpr uint64_t kLastXByteOff = static_cast<uint64_t>(SMALLN_FAST_M - 1U) * SMALLN_FAST_INCX * F16_BYTES;
    static constexpr uint32_t kSpanABytes = SMALLN_FAST_M * SMALLN_FAST_N * F16_BYTES;
    static constexpr uint32_t kASlotElems =
        ((SMALLN_FAST_M * SMALLN_FAST_N + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    static constexpr uint8_t kGatherFullReps = 2U;
    static constexpr uint8_t kAndOffReps = 5U;
    static constexpr uint8_t kCastXFullReps = static_cast<uint8_t>(SMALLN_FAST_ROW_BASE / VEC_F32_ELEMS);
    static constexpr uint8_t kCastAReps = static_cast<uint8_t>(kASlotElems / VEC_F32_ELEMS);
    static constexpr uint32_t kYGapBytes =
        static_cast<uint32_t>((SMALLN_FAST_INCY - 1ULL) * static_cast<uint64_t>(sizeof(TOut)));
    static constexpr uint32_t kYScrSlotBytes = BLK_F32_ELEMS * ALIGN_BYTES;

    // Static 32B-aligned UB layout (total = 188,416 B <= 196,608 B).
    // Even 16-phase cores only use [0, 17,408) of kUbXWin and place 16-phase gather tables in the freed tail.
    static constexpr uintptr_t kXWinSlotBytes = 65120U;
    static constexpr uintptr_t kAInSlotBytes = kASlotElems * F16_BYTES;
    static constexpr uintptr_t kOffTableBytes = SMALLN_FAST_DUP_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbXWin = 0U;
    static constexpr uintptr_t kUbOffBlk = kUbXWin + PING_PONG_SLOTS * kXWin16pSlotBytes;
    static constexpr uintptr_t kUbOffPh = kUbOffBlk + kOffTableBytes;
    static constexpr uintptr_t kUbMask31 = kUbOffPh + kOffTableBytes;
    static constexpr uintptr_t kUbAIn = kUbXWin + PING_PONG_SLOTS * kXWinSlotBytes;
    static constexpr uintptr_t kUbA32 = kUbAIn + kMaxBatches * kAInSlotBytes;
    static constexpr uintptr_t kUbXSh = kUbA32 + kASlotElems * F32_BYTES;
    static constexpr uintptr_t kUbXDup = kUbXSh + SMALLN_FAST_N * SMALLN_FAST_SHIFT_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbXPad = kUbXDup + SMALLN_FAST_N * SMALLN_FAST_DUP_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbXIn = kUbXPad + SMALLN_FAST_DUP_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbDots = kUbXIn + (SMALLN_FAST_ROW_BASE + BLK_F16_ELEMS) * F16_BYTES;
    static constexpr uintptr_t kUbYUb = kUbDots + ALIGN_BYTES;
    static constexpr uintptr_t kUbYScr = kUbYUb + ALIGN_BYTES;
    static constexpr uintptr_t kUbOff = kUbYScr + SMALLN_FAST_MTE3_SLOTS * kYScrSlotBytes;
    static constexpr uintptr_t kUbMask = kUbOff + kOffTableBytes;
    static constexpr uintptr_t kUbPtrs = kUbMask + SMALLN_FAST_MASK_TABLE_WORDS * F32_BYTES;

    GEMV_INLINE static void ComputeCoreBatchRange(uint32_t bid, bool& is16pCore, uint32_t& bBegin, uint32_t& bCnt)
    {
        const uint32_t tile = bid >> 1U;
        is16pCore = ((bid & 1U) == 0U);
        const uint32_t tileOff = (tile <= kHeavyTileCount) ?
                                     (tile * kHeavyTileBatches) :
                                     (kHeavyTileTotal + (tile - kHeavyTileCount) * kLightTileBatches);
        bBegin = is16pCore ? tileOff : (tileOff + kEvenBatches);
        const uint32_t oddBatches = (tile < kHeavyTileCount) ? kMaxBatches : kOddLightBatches;
        bCnt = is16pCore ? kEvenBatches : oddBatches;
    }

    GEMV_INLINE static void PrefetchFirstTwo(
        bool is16pCore, uint32_t lb0, uint64_t l2OffByp, __ubuf__ uint64_t* aPtrUb, __ubuf__ uint64_t* xPtrUb,
        uint32_t* xMis, const event_t* xEv, const event_t* aEv)
    {
        if ASCEND_IS_AIV {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < PING_PONG_SLOTS; ++k) {
                const uint32_t idx = lb0 + k;
                if (is16pCore) {
                    IssueX16p(kUbXWin + k * kXWin16pSlotBytes, xPtrUb[idx], l2OffByp);
                } else {
                    xMis[k] = IssueX1D(kUbXWin + k * kXWinSlotBytes, xPtrUb[idx]);
                }
                set_flag(PIPE_MTE2, PIPE_V, xEv[k]);
                if (k == 0U) {
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                }
                IssueA1D(kUbAIn + k * kAInSlotBytes, aPtrUb[idx]);
                set_flag(PIPE_MTE2, PIPE_V, aEv[k]);
            }
        }
    }

    GEMV_INLINE static void GatherXAndPrefetchNext(
        uint32_t i, uint32_t bCnt, uint32_t lb0, bool is16pCore, uint64_t l2OffByp, __ubuf__ uint64_t* aPtrUb,
        __ubuf__ uint64_t* xPtrUb, uint32_t* xMis, const event_t* xEv, const event_t* aEv)
    {
        if ASCEND_IS_AIV {
            const uint32_t sl = i & 1U;
            const uint32_t nxt = i + PING_PONG_SLOTS;
            __ubuf__ uint32_t* offU = SmallNFastUbPtr<uint32_t>(kUbOff);
            __ubuf__ TIn* xIn = SmallNFastUbPtr<TIn>(kUbXIn);

            if (is16pCore) {
                const uint32_t curMis = static_cast<uint32_t>(xPtrUb[lb0 + i] & ALIGN_MASK_U64);
                Update16pGatherOffsets(
                    SmallNFastUbPtr<int32_t>(kUbOff), SmallNFastUbPtr<int32_t>(kUbOffBlk),
                    SmallNFastUbPtr<int32_t>(kUbOffPh), SmallNFastUbPtr<int32_t>(kUbMask31), curMis);
            }
            wait_flag(PIPE_MTE2, PIPE_V, xEv[sl]);
            set_vector_mask(VEC_MASK_ALL_U64, VEC_MASK_ALL_U64);
            const uint32_t baseAddr = is16pCore ? static_cast<uint32_t>(kUbXWin + sl * kXWin16pSlotBytes) :
                                                  static_cast<uint32_t>(kUbXWin + sl * kXWinSlotBytes + xMis[sl]);
            vgather(reinterpret_cast<__ubuf__ uint16_t*>(xIn), offU, baseAddr, VEC_REP_BLKS_U8, kGatherFullReps);
            set_vector_mask(0ULL, 1ULL);
            vgather(
                reinterpret_cast<__ubuf__ uint16_t*>(xIn) + SMALLN_FAST_ROW_BASE, offU + SMALLN_FAST_ROW_BASE, baseAddr,
                VEC_REP_BLKS_U8, 1);
            pipe_barrier(PIPE_V);

            if (nxt < bCnt) {
                set_flag(PIPE_V, PIPE_MTE2, xEv[sl]);
                wait_flag(PIPE_V, PIPE_MTE2, xEv[sl]);
                const uint32_t nIdx = lb0 + nxt;
                if (is16pCore) {
                    IssueX16p(kUbXWin + sl * kXWin16pSlotBytes, xPtrUb[nIdx], l2OffByp);
                } else {
                    xMis[sl] = IssueX1D(kUbXWin + sl * kXWinSlotBytes, xPtrUb[nIdx]);
                }
                set_flag(PIPE_MTE2, PIPE_V, xEv[sl]);
                IssueA1D(kUbAIn + nxt * kAInSlotBytes, aPtrUb[nIdx]);
                set_flag(PIPE_MTE2, PIPE_V, aEv[nxt & kAEvMask]);
            }
        }
    }

    GEMV_INLINE static void ProcessBatchStep(
        uint32_t i, uint32_t bCnt, uint32_t lb0, bool is16pCore, uint64_t l2OffByp, __ubuf__ uint64_t* aPtrUb,
        __ubuf__ uint64_t* xPtrUb, __ubuf__ uint64_t* yPtrUb, uint32_t* xMis, const event_t* xEv, const event_t* aEv,
        const event_t* yEv)
    {
        if ASCEND_IS_AIV {
            GatherXAndPrefetchNext(i, bCnt, lb0, is16pCore, l2OffByp, aPtrUb, xPtrUb, xMis, xEv, aEv);

            __ubuf__ float* xPad = SmallNFastUbPtr<float>(kUbXPad);
            __ubuf__ TIn* xIn = SmallNFastUbPtr<TIn>(kUbXIn);
            __ubuf__ float* a32 = SmallNFastUbPtr<float>(kUbA32);
            __ubuf__ float* xSh = SmallNFastUbPtr<float>(kUbXSh);
            __ubuf__ float* xDup = SmallNFastUbPtr<float>(kUbXDup);
            __ubuf__ float* dots = SmallNFastUbPtr<float>(kUbDots);

            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            CastInToF32(xPad + BLK_F32_ELEMS, xIn, kCastXFullReps);
            set_vector_mask(0ULL, 1ULL);
            CastInToF32(xPad + BLK_F32_ELEMS + SMALLN_FAST_ROW_BASE, xIn + SMALLN_FAST_ROW_BASE, 1U);
            pipe_barrier(PIPE_V);

            SmallNFastBuildShiftedXRaw(xSh, xDup, xPad, SmallNFastUbPtr<uint32_t>(kUbMask));

            wait_flag(PIPE_MTE2, PIPE_V, aEv[i & kAEvMask]);
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            CastInToF32(a32, SmallNFastUbPtr<TIn>(kUbAIn + i * kAInSlotBytes), kCastAReps);
            pipe_barrier(PIPE_V);

            SmallNFastMulReduceRaw<false>(dots, xDup, a32, xSh);

            const uint32_t ms = i & SMALLN_FAST_MTE3_MASK;
            if (i >= SMALLN_FAST_MTE3_SLOTS) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[ms]);
            }
            if (i == 0U) {
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            }
            StoreBatchY(dots, ms, yPtrUb[lb0 + i], i, bCnt, yEv[ms]);
        }
    }

    GEMV_INLINE static uint32_t IssueX1D(uintptr_t dstOff, uint64_t xAddr)
    {
        if ASCEND_IS_AIV {
            const uint32_t mis = static_cast<uint32_t>(xAddr & ALIGN_MASK_U64);
            const uint64_t alnStart = (xAddr + ALIGN_MASK_U64) & ~ALIGN_MASK_U64;
            const uint64_t alnEnd = (xAddr + kSpanXBytes) & ~ALIGN_MASK_U64;
            const uint16_t nBlks = static_cast<uint16_t>((alnEnd - alnStart) / ALIGN_BYTES);
            copy_gm_to_ubuf(
                SmallNFastUbPtr<void>(dstOff + ((mis == 0U) ? 0U : ALIGN_BYTES)),
                reinterpret_cast<__gm__ void*>(alnStart), 0, 1, nBlks, 0, 0);
            if (mis != 0U) {
                const uint8_t lp = static_cast<uint8_t>(mis / F16_BYTES);
                copy_gm_to_ubuf_align_b16(
                    SmallNFastUbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(xAddr), 0, 1, F16_BYTES, lp, 0, 0, 0);
            }
            if (xAddr + kSpanXBytes > alnEnd) {
                const uint8_t lp = static_cast<uint8_t>(mis / F16_BYTES);
                copy_gm_to_ubuf_align_b16(
                    SmallNFastUbPtr<void>(dstOff + kLastXByteOff),
                    reinterpret_cast<__gm__ void*>(xAddr + kLastXByteOff), 0, 1, F16_BYTES, lp, 0, 0, 0);
            }
            return mis;
        }
        return 0U;
    }

    GEMV_INLINE static void IssueX16p(uintptr_t dstOff, uint64_t xAddr, uint64_t l2Off)
    {
        if ASCEND_IS_AIV {
            const uint32_t mis = static_cast<uint32_t>(xAddr & ALIGN_MASK_U64);
            const uint8_t lp = static_cast<uint8_t>(mis / F16_BYTES);
            if (mis != 0U) {
                const uint64_t p0NextAddr = ((xAddr + kPhaseStepBytes) & ~ALIGN_MASK_U64) + l2Off;
                copy_gm_to_ubuf(
                    SmallNFastUbPtr<void>(dstOff + ALIGN_BYTES), reinterpret_cast<__gm__ void*>(p0NextAddr), 0,
                    kPhaseBlks - 1U, 1, kPhaseSrcStrideBlks, 0);
                copy_gm_to_ubuf_align_b16(
                    SmallNFastUbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(xAddr + l2Off), 0, 1, F16_BYTES, lp,
                    0, 0, 0);
            } else {
                copy_gm_to_ubuf(
                    SmallNFastUbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(xAddr + l2Off), 0, kPhaseBlks, 1,
                    kPhaseSrcStrideBlks, 0);
            }
#pragma clang loop unroll(disable)
            for (uint32_t k = 1U; k < BLK_F16_ELEMS; ++k) {
                const uint32_t p = (k * kPhasePermStep) & BLK_F16_MASK;
                const uint64_t alnAddr = ((xAddr + static_cast<uint64_t>(p) * kStepBytesX) & ~ALIGN_MASK_U64) + l2Off;
                copy_gm_to_ubuf(
                    SmallNFastUbPtr<void>(dstOff + p * kPhaseUbStrideBytes), reinterpret_cast<__gm__ void*>(alnAddr), 0,
                    kPhaseBlks, 1, kPhaseSrcStrideBlks, 0);
            }
            copy_gm_to_ubuf_align_b16(
                SmallNFastUbPtr<void>(dstOff + kLast16pUbOff),
                reinterpret_cast<__gm__ void*>(xAddr + kLastXByteOff + l2Off), 0, 1, F16_BYTES, lp, 0, 0, 0);
        }
    }

    GEMV_INLINE static void IssueA1D(uintptr_t dstOff, uint64_t aAddr)
    {
        if ASCEND_IS_AIV {
            copy_gm_to_ubuf_align_b16(
                SmallNFastUbPtr<void>(dstOff), reinterpret_cast<__gm__ void*>(aAddr), 0, 1, kSpanABytes, 0, 0, 0, 0);
        }
    }

    GEMV_INLINE static void Init16pTablesAndMasks(
        __ubuf__ int32_t* offBlk, __ubuf__ int32_t* offPh, __ubuf__ int32_t* mask31, __ubuf__ float* xPad,
        __ubuf__ uint32_t* maskUb)
    {
        if ASCEND_IS_AIV {
            set_mask_norm();
#pragma clang loop unroll(disable)
            for (uint32_t p = 0U; p < BLK_F16_ELEMS; ++p) {
                offBlk[p] = static_cast<int32_t>(p * kPhaseUbStrideBytes);
                offPh[p] = static_cast<int32_t>(p * kStepBytesX);
            }
            offBlk[SMALLN_FAST_ROW_BASE] = static_cast<int32_t>(kLast16pUbOff);
            offPh[SMALLN_FAST_ROW_BASE] = 0;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            set_vector_mask(0ULL, SMALLN_FAST_MASK16);
            vadds(
                offBlk + BLK_F16_ELEMS, offBlk, static_cast<int32_t>(ALIGN_BYTES), 1, 1, 1, VEC_REP_BLKS_U8,
                VEC_REP_BLKS_U8);
            vadds(offPh + BLK_F16_ELEMS, offPh, 0, 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, static_cast<uint64_t>(UINT32_MAX_U64));
            vadds(
                offBlk + ALIGN_BYTES, offBlk, static_cast<int32_t>(PAIR_FACTOR * ALIGN_BYTES), 1, 1, 1, VEC_REP_BLKS_U8,
                VEC_REP_BLKS_U8);
            vadds(offPh + ALIGN_BYTES, offPh, 0, 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            vadds(
                offBlk + VEC_F32_ELEMS, offBlk, static_cast<int32_t>(VEC_F32_ELEMS * F16_BYTES), 1, 1, 1,
                VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            vadds(offPh + VEC_F32_ELEMS, offPh, 0, 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            pipe_barrier(PIPE_V);
            vadds(
                offBlk + SMALLN_FAST_ROW_HALF, offBlk, static_cast<int32_t>(SMALLN_FAST_ROW_HALF * F16_BYTES),
                PAIR_FACTOR, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            vadds(offPh + SMALLN_FAST_ROW_HALF, offPh, 0, PAIR_FACTOR, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            vector_dup(mask31, static_cast<int32_t>(ALIGN_MASK_BYTES), kAndOffReps, 1, 1, VEC_REP_BLKS_U8, 0);
            pipe_barrier(PIPE_V);
            SmallNFastInitMasksRaw(xPad, maskUb);
        }
    }

    GEMV_INLINE static void Update16pGatherOffsets(
        __ubuf__ int32_t* offI, __ubuf__ int32_t* offBlk, __ubuf__ int32_t* offPh, __ubuf__ int32_t* mask31,
        uint32_t curMis)
    {
        if ASCEND_IS_AIV {
            const int32_t misI32 = static_cast<int32_t>(curMis);
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            vadds(offI, offPh, misI32, kCastXFullReps, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            set_vector_mask(0ULL, 1ULL);
            vadds(
                offI + SMALLN_FAST_ROW_BASE, offPh + SMALLN_FAST_ROW_BASE, misI32, 1, 1, 1, VEC_REP_BLKS_U8,
                VEC_REP_BLKS_U8);
            pipe_barrier(PIPE_V);
            set_vector_mask(VEC_MASK_ALL_U64, VEC_MASK_ALL_U64);
            vand(
                reinterpret_cast<__ubuf__ uint16_t*>(offI), reinterpret_cast<__ubuf__ uint16_t*>(offI),
                reinterpret_cast<__ubuf__ uint16_t*>(mask31), kAndOffReps, 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8,
                VEC_REP_BLKS_U8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            vadd(offI, offI, offBlk, kCastXFullReps, 1, 1, 1, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            set_vector_mask(0ULL, 1ULL);
            vadd(
                offI + SMALLN_FAST_ROW_BASE, offI + SMALLN_FAST_ROW_BASE, offBlk + SMALLN_FAST_ROW_BASE, 1, 1, 1, 1,
                VEC_REP_BLKS_U8, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void CastInToF32(__ubuf__ float* dst, __ubuf__ TIn* src, uint8_t reps)
    {
        if ASCEND_IS_AIV {
            if constexpr (std::is_same<TIn, half>::value) {
                vconv_f162f32(dst, src, reps, 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
            } else {
                vconv_bf162f32(dst, src, reps, 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
            }
        }
    }

    GEMV_INLINE static void InitOffsetsAndMasks(__ubuf__ int32_t* offI, __ubuf__ float* xPad, __ubuf__ uint32_t* maskUb)
    {
        SmallNFastInitLinearOffRaw<kStepBytesX, true>(offI);
        SmallNFastInitMasksRaw(xPad, maskUb);
    }

    GEMV_INLINE static void StoreBatchY(
        __ubuf__ float* dots, uint32_t ms, uint64_t yAddr, uint32_t i, uint32_t bCnt, event_t yEvId)
    {
        if ASCEND_IS_AIV {
            if constexpr (std::is_same<TOut, float>::value) {
                __ubuf__ uint32_t* slotScr = SmallNFastUbPtr<uint32_t>(kUbYScr + ms * kYScrSlotBytes);
                set_vector_mask(VEC_MASK_ALL_U64, VEC_MASK_ALL_U64);
                vbrcb(slotScr, reinterpret_cast<__ubuf__ uint32_t*>(dots), 1, VEC_REP_BLKS_U8, 1);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE3, yEvId);
                wait_flag(PIPE_V, PIPE_MTE3, yEvId);
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yAddr), slotScr, 0, SMALLN_FAST_N, F32_BYTES, 0, 0, 0, kYGapBytes);
            } else {
                __ubuf__ TOut* yUb = SmallNFastUbPtr<TOut>(kUbYUb);
                set_vector_mask(0ULL, SMALLN_FAST_MASK7);
                if constexpr (std::is_same<TOut, half>::value) {
                    vconv_f322f16(yUb, dots, 1, 1, 1, HALF_REP_BLKS_U8, VEC_REP_BLKS_U8);
                } else {
                    vconv_f322bf16r(yUb, dots, 1, 1, 1, HALF_REP_BLKS_U8, VEC_REP_BLKS_U8);
                }
                pipe_barrier(PIPE_V);
                __ubuf__ uint16_t* slotScr = SmallNFastUbPtr<uint16_t>(kUbYScr + ms * kYScrSlotBytes);
                set_vector_mask(VEC_MASK_ALL_U64, VEC_MASK_ALL_U64);
                vbrcb(slotScr, reinterpret_cast<__ubuf__ uint16_t*>(yUb), 1, VEC_REP_BLKS_U8, 1);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE3, yEvId);
                wait_flag(PIPE_V, PIPE_MTE3, yEvId);
                copy_ubuf_to_gm_align_b16(
                    reinterpret_cast<__gm__ void*>(yAddr), slotScr, 0, SMALLN_FAST_N, F16_BYTES, 0, 0, 0, kYGapBytes);
            }
            if (i + SMALLN_FAST_MTE3_SLOTS < bCnt) {
                set_flag(PIPE_MTE3, PIPE_V, yEvId);
            }
        }
    }
};

// Zero-TPipe raw CCE fixed-shape FP32 kernel for 257x7 incx=127 incy=64 bc=256 u=40 alpha=1.
// Pre-issues all core-local batches of 2D L2-bypass X and 1D contiguous A upfront into static UB
// to avoid TPipe/TBuf prologue bloat and DataCopyPad wrapper overhead.
class GemvBatchedTSmallNAllInSRawKernel {
public:
    GEMV_INLINE static void ProcessFixed(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            if (bid >= SMALLN_FAST_U) {
                return;
            }
            uint32_t bBegin = 0U;
            uint32_t bEnd = 0U;
            ComputeAllInBatchRange(bid, bBegin, bEnd);
            if (bBegin >= bEnd) {
                return;
            }
            const uint32_t bCnt = bEnd - bBegin;
            uint32_t lb0 = 0U;
            __ubuf__ uint64_t* aPtrUb = nullptr;
            __ubuf__ uint64_t* xPtrUb = nullptr;
            __ubuf__ uint64_t* yPtrUb = nullptr;
            const uint64_t xL2Off = GetL2BypassOffset(true);
            SmallNFastIssuePtrLoadsRaw(aArray, xArray, yArray, bBegin, bCnt, kUbPtrs, lb0, aPtrUb, xPtrUb, yPtrUb);

            const event_t batchEv[kMaxBatches] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3,
                                                  EVENT_ID4, EVENT_ID5, EVENT_ID6};
            const event_t yEv[SMALLN_FAST_MTE3_SLOTS] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
            IssueAllBatchLoads(lb0, bCnt, xL2Off, aPtrUb, xPtrUb, batchEv);

            InitGatherAndMasks(
                SmallNFastUbPtr<int32_t>(kUbOff), SmallNFastUbPtr<float>(kUbXPad), SmallNFastUbPtr<uint32_t>(kUbMask));

#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < bCnt; ++i) {
                ProcessBatchStep(i, bCnt, lb0, yPtrUb, batchEv, yEv);
            }
        }
    }

private:
    static constexpr uint32_t kMaxBatches = 7U;
    static constexpr uint32_t kHalfU = SMALLN_FAST_U / PAIR_FACTOR;
    static constexpr uint32_t kSpanABytes = SMALLN_FAST_M * SMALLN_FAST_N * F32_BYTES;
    static constexpr uint32_t kASlotElems =
        ((SMALLN_FAST_M * SMALLN_FAST_N + BLK_F32_ELEMS + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    static constexpr uint32_t kXGapBytes =
        static_cast<uint32_t>((SMALLN_FAST_INCX - 1ULL) * static_cast<uint64_t>(F32_BYTES));
    static constexpr uint32_t kYGapBytes =
        static_cast<uint32_t>((SMALLN_FAST_INCY - 1ULL) * static_cast<uint64_t>(F32_BYTES));
    static constexpr uint8_t kGatherXFullReps = static_cast<uint8_t>(SMALLN_FAST_ROW_BASE / VEC_F32_ELEMS);

    // Static 32B-aligned UB layout (total = 130,176 B <= 196,608 B).
    static constexpr uintptr_t kXSlotBytes = static_cast<uintptr_t>(SMALLN_FAST_M) * ALIGN_BYTES;
    static constexpr uintptr_t kASlotBytes = static_cast<uintptr_t>(kASlotElems) * F32_BYTES;
    static constexpr uintptr_t kYScrSlotBytes = static_cast<uintptr_t>(BLK_F32_ELEMS) * ALIGN_BYTES;
    static constexpr uintptr_t kUbXWin = 0U;
    static constexpr uintptr_t kUbAIn = kUbXWin + kMaxBatches * kXSlotBytes;
    static constexpr uintptr_t kUbXSh = kUbAIn + kMaxBatches * kASlotBytes;
    static constexpr uintptr_t kUbXDup = kUbXSh + SMALLN_FAST_N * SMALLN_FAST_SHIFT_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbXPad = kUbXDup + SMALLN_FAST_N * SMALLN_FAST_DUP_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbDots = kUbXPad + SMALLN_FAST_DUP_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbYScr = kUbDots + ALIGN_BYTES;
    static constexpr uintptr_t kUbOff = kUbYScr + SMALLN_FAST_MTE3_SLOTS * kYScrSlotBytes;
    static constexpr uintptr_t kUbMask = kUbOff + SMALLN_FAST_DUP_ELEMS * F32_BYTES;
    static constexpr uintptr_t kUbPtrs = kUbMask + SMALLN_FAST_MASK_TABLE_WORDS * F32_BYTES;
    static constexpr uintptr_t kUbEnd = kUbPtrs + PTR_ARRAY_COUNT * SMALLN_FAST_PTR_STRIDE_BYTES;
    static_assert(kUbEnd <= SMALLN_FAST_UB_CAP_BYTES, "GemvBatchedTSmallNAllInSRawKernel UB overflow");

    GEMV_INLINE static void ComputeAllInBatchRange(uint32_t bid, uint32_t& bBegin, uint32_t& bEnd)
    {
        bBegin = (bid == 0U) ?
                     0U :
                     static_cast<uint32_t>((static_cast<uint64_t>(bid) * SMALLN_FAST_BC + kHalfU) / SMALLN_FAST_U);
        bEnd = (bid + 1U == SMALLN_FAST_U) ?
                   SMALLN_FAST_BC :
                   static_cast<uint32_t>((static_cast<uint64_t>(bid + 1U) * SMALLN_FAST_BC + kHalfU) / SMALLN_FAST_U);
    }

    GEMV_INLINE static void IssueAllBatchLoads(
        uint32_t lb0, uint32_t bCnt, uint64_t xL2Off, __ubuf__ uint64_t* aPtrUb, __ubuf__ uint64_t* xPtrUb,
        const event_t* batchEv)
    {
        if ASCEND_IS_AIV {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            copy_gm_to_ubuf_align_b32(
                SmallNFastUbPtr<void>(kUbXWin), reinterpret_cast<__gm__ void*>(xPtrUb[lb0] + xL2Off), 0, SMALLN_FAST_M,
                F32_BYTES, 0, 0, kXGapBytes, 0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
            copy_gm_to_ubuf_align_b32(
                SmallNFastUbPtr<void>(kUbAIn), reinterpret_cast<__gm__ void*>(aPtrUb[lb0]), 0, 1, kSpanABytes, 0, 0, 0,
                0);
            set_flag(PIPE_MTE2, PIPE_V, batchEv[0U]);
#pragma clang loop unroll(disable)
            for (uint32_t p = 1U; p < bCnt; ++p) {
                copy_gm_to_ubuf_align_b32(
                    SmallNFastUbPtr<void>(kUbXWin + static_cast<uintptr_t>(p) * kXSlotBytes),
                    reinterpret_cast<__gm__ void*>(xPtrUb[lb0 + p] + xL2Off), 0, SMALLN_FAST_M, F32_BYTES, 0, 0,
                    kXGapBytes, 0);
                copy_gm_to_ubuf_align_b32(
                    SmallNFastUbPtr<void>(kUbAIn + static_cast<uintptr_t>(p) * kASlotBytes),
                    reinterpret_cast<__gm__ void*>(aPtrUb[lb0 + p]), 0, 1, kSpanABytes, 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, batchEv[p]);
            }
        }
    }

    GEMV_INLINE static void StoreBatchYRaw(
        __ubuf__ float* dots, uint32_t i, uint32_t bCnt, uint32_t lb0, __ubuf__ uint64_t* yPtrUb, const event_t* yEv)
    {
        if ASCEND_IS_AIV {
            const uint32_t ms = i & SMALLN_FAST_MTE3_MASK;
            if (i >= SMALLN_FAST_MTE3_SLOTS) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[ms]);
            }
            __ubuf__ uint32_t* slotScr =
                SmallNFastUbPtr<uint32_t>(kUbYScr + static_cast<uintptr_t>(ms) * kYScrSlotBytes);
            set_vector_mask(VEC_MASK_ALL_U64, VEC_MASK_ALL_U64);
            vbrcb(slotScr, reinterpret_cast<__ubuf__ uint32_t*>(dots), 1, VEC_REP_BLKS_U8, 1);
            pipe_barrier(PIPE_V);
            if (i == 0U) {
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            }
            set_flag(PIPE_V, PIPE_MTE3, yEv[ms]);
            wait_flag(PIPE_V, PIPE_MTE3, yEv[ms]);
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void*>(yPtrUb[lb0 + i]), slotScr, 0, SMALLN_FAST_N, F32_BYTES, 0, 0, 0,
                kYGapBytes);
            if (i + SMALLN_FAST_MTE3_SLOTS < bCnt) {
                set_flag(PIPE_MTE3, PIPE_V, yEv[ms]);
            }
        }
    }

    GEMV_INLINE static void ProcessBatchStep(
        uint32_t i, uint32_t bCnt, uint32_t lb0, __ubuf__ uint64_t* yPtrUb, const event_t* batchEv, const event_t* yEv)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* offU = SmallNFastUbPtr<uint32_t>(kUbOff);
            __ubuf__ float* xPad = SmallNFastUbPtr<float>(kUbXPad);
            __ubuf__ float* xSh = SmallNFastUbPtr<float>(kUbXSh);
            __ubuf__ float* xDup = SmallNFastUbPtr<float>(kUbXDup);
            __ubuf__ float* dots = SmallNFastUbPtr<float>(kUbDots);

            wait_flag(PIPE_MTE2, PIPE_V, batchEv[i]);
            set_vector_mask(0ULL, VEC_MASK_ALL_U64);
            const uint32_t xBase = static_cast<uint32_t>(kUbXWin + static_cast<uintptr_t>(i) * kXSlotBytes);
            vgather(
                reinterpret_cast<__ubuf__ uint32_t*>(xPad + BLK_F32_ELEMS), offU, xBase, VEC_REP_BLKS_U8,
                kGatherXFullReps);
            set_vector_mask(0ULL, 1ULL);
            vgather(
                reinterpret_cast<__ubuf__ uint32_t*>(xPad + BLK_F32_ELEMS + SMALLN_FAST_ROW_BASE),
                offU + SMALLN_FAST_ROW_BASE, xBase, VEC_REP_BLKS_U8, 1);
            pipe_barrier(PIPE_V);

            SmallNFastBuildShiftedXRaw(xSh, xDup, xPad, SmallNFastUbPtr<uint32_t>(kUbMask));
            __ubuf__ float* aCur = SmallNFastUbPtr<float>(kUbAIn + static_cast<uintptr_t>(i) * kASlotBytes);
            SmallNFastMulReduceRaw<true>(dots, xDup, aCur, xSh);
            StoreBatchYRaw(dots, i, bCnt, lb0, yPtrUb, yEv);
        }
    }

    GEMV_INLINE static void InitGatherAndMasks(__ubuf__ int32_t* offI, __ubuf__ float* xPad, __ubuf__ uint32_t* maskUb)
    {
        SmallNFastInitLinearOffRaw<ALIGN_BYTES, false>(offI);
        SmallNFastInitMasksRaw(xPad, maskUb);
    }
};

inline bool CheckSmallNFastCommonHost(const GemvBatchedTilingData& tiling, uint32_t& maxB)
{
    constexpr uint32_t kMinM = 128U;
    constexpr uint32_t kMaxM = 384U;
    constexpr uint32_t kMaxN = 8U;
    constexpr uint32_t kMaxBatchesPerCore = 8U;
    if (tiling.usedCoreNum == 0U || tiling.batchCount < tiling.usedCoreNum || tiling.m < kMinM || tiling.m > kMaxM ||
        (tiling.m & VEC_F32_MASK) != 1U || tiling.n == 0U || tiling.n > kMaxN ||
        static_cast<uint32_t>(tiling.lda) != tiling.m || tiling.beta != 0.0F ||
        static_cast<int64_t>(tiling.incx) <= SMALL_STRIDE_MAX_I64 ||
        static_cast<int64_t>(tiling.incy) <= SMALL_STRIDE_MAX_I64) {
        return false;
    }
    maxB = (tiling.batchCount + tiling.usedCoreNum - 1U) / tiling.usedCoreNum;
    return maxB <= kMaxBatchesPerCore;
}

inline bool CanUseSmallNAllInSHost(const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kMiscReserveBytes = 2560U;
    uint32_t maxB = 0U;
    if (tiling.dtype != GEMV_BATCHED_DTYPE_S || !CheckSmallNFastCommonHost(tiling, maxB)) {
        return false;
    }
    const uint32_t rowBase = (tiling.m / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t shiftPadElems = rowBase + BLK_F32_ELEMS;
    const uint32_t dupSlotElems = ((shiftPadElems + BLK_F32_ELEMS + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t aSlotElems = ((tiling.n * tiling.m + BLK_F32_ELEMS + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t ubBytes = maxB * (tiling.m * BLK_F32_ELEMS + aSlotElems) * F32_BYTES +
                             (tiling.n * (shiftPadElems + dupSlotElems) + dupSlotElems) * F32_BYTES + kMiscReserveBytes;
    const uint64_t xGapBytes = (static_cast<uint64_t>(tiling.incx) - 1ULL) * static_cast<uint64_t>(F32_BYTES);
    const uint64_t yGapBytes = (static_cast<uint64_t>(tiling.incy) - 1ULL) * static_cast<uint64_t>(F32_BYTES);
    return (ubBytes <= SMALLN_MAX_UB_BYTES) && (xGapBytes <= UINT32_MAX_U64) && (yGapBytes <= UINT32_MAX_U64);
}

inline bool CanUseSmallN1DF16FastHost(const GemvBatchedTilingData& tiling)
{
    constexpr uint64_t kMaxF16SpanX = 33280ULL;
    constexpr uint32_t kMiscReserveBytes = 3200U;
    uint32_t maxB = 0U;
    if (tiling.dtype == GEMV_BATCHED_DTYPE_S || !CheckSmallNFastCommonHost(tiling, maxB)) {
        return false;
    }
    const uint64_t absIncx = static_cast<uint64_t>(tiling.incx);
    const uint64_t spanX = 1ULL + static_cast<uint64_t>(tiling.m - 1U) * absIncx;
    if (spanX > kMaxF16SpanX) {
        return false;
    }
    const uint64_t spanXBytes = spanX * static_cast<uint64_t>(F16_BYTES);
    const uint32_t xWinSlotElems =
        ((static_cast<uint32_t>(spanX) + PAIR_FACTOR * BLK_F16_ELEMS + BLK_F16_MASK) / BLK_F16_ELEMS) * BLK_F16_ELEMS;
    const uint32_t rowBase = (tiling.m / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t shiftPadElems = rowBase + BLK_F32_ELEMS;
    const uint32_t dupSlotElems = ((shiftPadElems + BLK_F32_ELEMS + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t aSlotElems = ((BLK_F16_ELEMS + tiling.n * tiling.m + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t ptrBytes = PTR_ARRAY_COUNT * SMALLN_STRIPE_MAX_BATCH * static_cast<uint32_t>(sizeof(uint64_t));
    const uint32_t ubBytes =
        PING_PONG_SLOTS * xWinSlotElems * F16_BYTES + maxB * aSlotElems * F16_BYTES + aSlotElems * F32_BYTES +
        (BLK_F32_ELEMS * (shiftPadElems + dupSlotElems) + dupSlotElems) * F32_BYTES + ptrBytes + kMiscReserveBytes;
    const uint64_t outBytes =
        (tiling.dtype == GEMV_BATCHED_DTYPE_HSH || tiling.dtype == GEMV_BATCHED_DTYPE_TST) ? F16_BYTES : F32_BYTES;
    const uint64_t yGapBytes = (static_cast<uint64_t>(tiling.incy) - 1ULL) * outBytes;
    return (ubBytes <= SMALLN_MAX_UB_BYTES) && (spanXBytes >= PAIR_FACTOR * ALIGN_BYTES) &&
           ((spanXBytes / ALIGN_BYTES) <= static_cast<uint64_t>(MAX_DATACOPY_LEN_BLKS)) &&
           (yGapBytes <= UINT32_MAX_U64);
}

} // namespace

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_smalln_allin_s_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallNAllInSRawKernel::ProcessFixed(aArray, xArray, yArray);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_smalln_1df16_hsh_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallN1DF16RawKernel<half, half>::ProcessFixed(aArray, xArray, yArray);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_smalln_1df16_hss_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallN1DF16RawKernel<half, float>::ProcessFixed(aArray, xArray, yArray);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_smalln_1df16_tst_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallN1DF16RawKernel<bfloat16_t, bfloat16_t>::ProcessFixed(aArray, xArray, yArray);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_smalln_1df16_tss_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTSmallN1DF16RawKernel<bfloat16_t, float>::ProcessFixed(aArray, xArray, yArray);
}

aclError gemv_batched_t_smalln_1dx_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t blockDim,
    void* stream)
{
    const bool ptrsAligned32 = ((reinterpret_cast<uintptr_t>(aArray) & ALIGN_MASK_U64) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(xArray) & ALIGN_MASK_U64) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(yArray) & ALIGN_MASK_U64) == 0ULL);
    const bool useFixedFast = ptrsAligned32 && (tiling.m == SMALLN_FAST_M) && (tiling.n == SMALLN_FAST_N) &&
                              (tiling.incx == static_cast<int32_t>(SMALLN_FAST_INCX)) &&
                              (tiling.incy == static_cast<int32_t>(SMALLN_FAST_INCY)) &&
                              (tiling.batchCount == SMALLN_FAST_BC) && (tiling.usedCoreNum == SMALLN_FAST_U) &&
                              (tiling.alpha == 1.0F);
    if (useFixedFast && CanUseSmallNAllInSHost(tiling)) {
        gemv_batched_t_smalln_allin_s_fast_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray);
        return ACL_SUCCESS;
    }
    if (useFixedFast && CanUseSmallN1DF16FastHost(tiling)) {
        switch (tiling.dtype) {
            case GEMV_BATCHED_DTYPE_HSH:
                gemv_batched_t_smalln_1df16_hsh_fast_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSS:
                gemv_batched_t_smalln_1df16_hss_fast_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TST:
                gemv_batched_t_smalln_1df16_tst_fast_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TSS:
                gemv_batched_t_smalln_1df16_tss_fast_kernel<<<blockDim, nullptr, stream>>>(aArray, xArray, yArray);
                return ACL_SUCCESS;
            default:
                break;
        }
    }
    return gemv_batched_t_smalln_kernel_do(aArray, xArray, yArray, tiling, blockDim, stream);
}

extern "C" __global__ __aicore__ void gemv_batched_t_smalln_1dx_beta_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedTSmallN1DXKernel<half, half, false> op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_t_smalln_1dx_beta_hss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedTSmallN1DXKernel<half, float, false> op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_t_smalln_1dx_beta_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedTSmallN1DXKernel<bfloat16_t, bfloat16_t, false> op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_t_smalln_1dx_beta_tss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedTSmallN1DXKernel<bfloat16_t, float, false> op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

aclError gemv_batched_t_smalln_1dx_beta_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    switch (tiling.dtype) {
        case GEMV_BATCHED_DTYPE_HSH:
            gemv_batched_t_smalln_1dx_beta_hsh_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_HSS:
            gemv_batched_t_smalln_1dx_beta_hss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_TST:
            gemv_batched_t_smalln_1dx_beta_tst_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_TSS:
            gemv_batched_t_smalln_1dx_beta_tss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        default:
            return ACL_ERROR_INVALID_PARAM;
    }
}

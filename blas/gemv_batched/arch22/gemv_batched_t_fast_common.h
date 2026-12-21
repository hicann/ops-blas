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
 * \file gemv_batched_t_fast_common.h
 * \brief Shared device helpers for Trans=T/C fast-path and SmallN kernels on arch22 aclblasGemvBatched.
 */

#pragma once

#include "gemv_batched_kernel_common.h"

namespace gemv_batched_arch22 {

constexpr uint64_t VEC_MASK_ALL_U64 = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint8_t VEC_REP_BLKS_U8 = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
constexpr uint8_t HALF_REP_BLKS_U8 = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE / PAIR_FACTOR);

GEMV_INLINE void ComputeBatchRange(
    uint32_t blockIdx, uint32_t batchCount, uint32_t usedCoreNum, uint32_t& bBegin, uint32_t& bEnd)
{
    if (usedCoreNum == 0U) {
        bBegin = 0U;
        bEnd = 0U;
        return;
    }
    bBegin = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx) * batchCount) / usedCoreNum);
    bEnd = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx + 1U) * batchCount) / usedCoreNum);
}

GEMV_INLINE void InitPtrArrays(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t batchCount, GlobalTensor<uint64_t>& aArrGm,
    GlobalTensor<uint64_t>& xArrGm, GlobalTensor<uint64_t>& yArrGm)
{
    aArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), batchCount);
    xArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), batchCount);
    yArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), batchCount);
}

template <typename TIn, typename TOut>
GEMV_INLINE void SetBatchGlobalTensors(
    const GemvPtrCache& cache, const GemvBatchGeometry& geom, uint64_t yL2Off, GlobalTensor<TIn>& aGm,
    GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
{
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(cache.aPtr), geom.spanA);
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(cache.xPtr), geom.spanX);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(cache.yPtr + yL2Off), geom.spanY);
}

template <bool AllowUnaligned>
GEMV_INLINE void ComputeFastTileBounds(
    uint32_t dim, uint32_t outAlign, uint32_t tilesPerBatch, uint32_t tileIdx, uint32_t& colBegin, uint32_t& colEnd)
{
    if constexpr (AllowUnaligned) {
        ComputeAlignedTileBounds(dim, outAlign, tilesPerBatch, tileIdx, colBegin, colEnd);
    } else {
        ComputeGroupTileBounds(dim, outAlign, tilesPerBatch, tileIdx, colBegin, colEnd);
    }
}

struct TileLoopPlan {
    bool batchContigMode = true;
    uint32_t bBegin = 0U;
    uint32_t bEnd = 0U;
    uint64_t loopStart = 0ULL;
    uint64_t loopEnd = 0ULL;
    uint64_t loopStep = 1ULL;

    GEMV_INLINE void Init(uint32_t blockIdx, const GemvBatchedTilingData& tiling)
    {
        batchContigMode = (tiling.tilesPerBatch <= 1U);
        if (batchContigMode) {
            ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin, bEnd);
            loopStart = static_cast<uint64_t>(bBegin);
            loopEnd = static_cast<uint64_t>(bEnd);
            loopStep = 1ULL;
        } else {
            bBegin = 0U;
            bEnd = 0U;
            loopStart = static_cast<uint64_t>(blockIdx);
            loopEnd = static_cast<uint64_t>(tiling.batchCount) * tiling.tilesPerBatch;
            loopStep = static_cast<uint64_t>(tiling.usedCoreNum);
        }
    }

    GEMV_INLINE void RebalanceContig(uint32_t usedCoreNum)
    {
        const uint64_t block = loopStart;
        const uint64_t totalTiles = loopEnd;
        loopStart = SafeDivU64Common(block * totalTiles, usedCoreNum);
        loopEnd = SafeDivU64Common((block + 1ULL) * totalTiles, usedCoreNum);
        loopStep = 1ULL;
    }

    GEMV_INLINE void DecodeTile(uint64_t tid, uint32_t tilesPerBatch, uint32_t& b, uint32_t& t) const
    {
        if (batchContigMode || tilesPerBatch == 0U) {
            b = static_cast<uint32_t>(tid);
            t = 0U;
            return;
        }
        b = static_cast<uint32_t>(tid / tilesPerBatch);
        const uint32_t remTid = static_cast<uint32_t>(tid - static_cast<uint64_t>(b) * tilesPerBatch);
        t = (remTid + b * TILE_PERM_PRIME_STEP) % tilesPerBatch;
    }
};

struct StreamMte3State {
    uint32_t slot = 0U;
    bool used0 = false;
    bool used1 = false;

    GEMV_INLINE bool IsCurUsed() const { return (slot == 0U) ? used0 : used1; }

    GEMV_INLINE void MarkCurAndFlip()
    {
        if (slot == 0U) {
            used0 = true;
            slot = 1U;
        } else {
            used1 = true;
            slot = 0U;
        }
    }

    GEMV_INLINE void Drain(const GemvCoreEvents& ev) const
    {
        if (used0) {
            WaitFlag<HardEvent::MTE3_V>(ev.mte3V0);
        }
        if (used1) {
            WaitFlag<HardEvent::MTE3_V>(ev.mte3V1);
        }
    }
};

template <typename TIn, typename TOut>
struct FastIoBufs {
    LocalTensor<TIn> aInAll;
    LocalTensor<float> a32;
    LocalTensor<TIn> xIn;
    LocalTensor<float> x32;
    LocalTensor<float> dots;
    LocalTensor<float> dotsOut;
    LocalTensor<TOut> y;
    LocalTensor<float> y32;
    LocalTensor<TIn> winIn;
    LocalTensor<TOut> winOut;
    LocalTensor<uint32_t> off;
    LocalTensor<uint32_t> storeOff;
    LocalTensor<uint64_t> ptr;

    template <uint32_t kAInElems, uint32_t kA32Elems, uint32_t kXPadElems>
    GEMV_INLINE void InitMatrixBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bXIn,
        TBuf<TPosition::VECCALC>& bX32)
    {
        pipe->InitBuffer(bAIn, kAInElems * static_cast<uint32_t>(sizeof(TIn)));
        pipe->InitBuffer(bXIn, kXPadElems * static_cast<uint32_t>(sizeof(TIn)));
        aInAll = bAIn.Get<TIn>();
        xIn = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, kA32Elems * sizeof(float));
            pipe->InitBuffer(bX32, kXPadElems * sizeof(float));
            a32 = bA32.Get<float>();
            x32 = bX32.Get<float>();
        }
    }

    template <uint32_t kOutBufElems>
    GEMV_INLINE void InitOutBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bDots, TBuf<TPosition::VECCALC>& bDotsOut, TBuf<TPosition::VECCALC>& bY,
        TBuf<TPosition::VECCALC>& bY32)
    {
        pipe->InitBuffer(bDots, kOutBufElems * sizeof(float));
        pipe->InitBuffer(bDotsOut, kOutBufElems * sizeof(float));
        pipe->InitBuffer(bY, kOutBufElems * sizeof(float));
        dots = bDots.Get<float>();
        dotsOut = bDotsOut.Get<float>();
        y = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, kOutBufElems * sizeof(float));
            y32 = bY32.Get<float>();
        } else {
            y32 = y.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitAuxBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        InitAuxIoBufs<TIn, TOut>(pipe, bWin, bOff, bStoreOff, bPtr, winIn, winOut, off, storeOff, ptr);
    }
};

template <typename TIn, typename TOut>
struct FastTiledContext {
    GemvBatchedTilingData tiling;
    GemvBatchGeometry geom;
    GemvCoreEvents ev;
    GemvPtrCache ptrCache;
    TileLoopPlan plan;
    GlobalTensor<uint64_t> aArrayGm;
    GlobalTensor<uint64_t> xArrayGm;
    GlobalTensor<uint64_t> yArrayGm;
    FastIoBufs<TIn, TOut> io;
    bool betaZero;

    GEMV_INLINE bool Begin(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tData, TPipe* pipe)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        if (tData.usedCoreNum == 0U || blockIdx >= tData.usedCoreNum || tData.batchCount == 0U || tData.m == 0U ||
            tData.tilesPerBatch == 0U) {
            return false;
        }
        tiling = tData;
        betaZero = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom.Init(tiling, false);
        InitPtrArrays(aArray, xArray, yArray, tiling.batchCount, aArrayGm, xArrayGm, yArrayGm);
        ev.InitBasic(pipe);
        plan.Init(blockIdx, tiling);
        return true;
    }

    template <bool AllowUnaligned = false, bool AllowMerge = false>
    GEMV_INLINE bool PrepareTile(
        uint64_t tid, uint32_t outAlign, uint64_t yL2Off, uint32_t& colBegin, uint32_t& colEnd, bool& batchChanged,
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm, bool mergeFullBatch = false)
    {
        uint32_t b = 0U;
        uint32_t t = 0U;
        plan.DecodeTile(tid, tiling.tilesPerBatch, b, t);
        if constexpr (AllowMerge) {
            if (mergeFullBatch) {
                colBegin = 0U;
                colEnd = tiling.n;
            } else {
                ComputeFastTileBounds<AllowUnaligned>(tiling.n, outAlign, tiling.tilesPerBatch, t, colBegin, colEnd);
            }
        } else {
            (void)mergeFullBatch;
            ComputeFastTileBounds<AllowUnaligned>(tiling.n, outAlign, tiling.tilesPerBatch, t, colBegin, colEnd);
        }
        if (colBegin >= colEnd) {
            return false;
        }
        batchChanged = ptrCache.FetchBatchPtrs(
            b, plan.bEnd, plan.batchContigMode, aArrayGm, xArrayGm, yArrayGm, io.ptr, ev.mte2S, ev.sMte2);
        SetBatchGlobalTensors<TIn, TOut>(ptrCache, geom, yL2Off, aGm, xGm, yGm);
        return true;
    }
};

template <typename TOut, bool kPrecomputedRev = false>
GEMV_INLINE LocalTensor<TOut> StreamMte3PrepareNegSrc(
    LocalTensor<TOut> storeSrc, LocalTensor<TOut> winOut, LocalTensor<uint32_t> offUb,
    LocalTensor<uint32_t> revOffFullUb, uint32_t done, uint32_t cnt, uint32_t slotBlocks, uint32_t& revBuiltCnt)
{
    if constexpr (kPrecomputedRev) {
        const uint32_t revShift = slotBlocks - cnt;
        if ((revShift & BLK_F32_MASK) == 0U) {
            VecGather<TOut>(winOut, storeSrc[done], revOffFullUb[revShift], cnt);
            return winOut;
        }
    } else {
        (void)revOffFullUb;
        (void)slotBlocks;
    }
    if (cnt != revBuiltCnt) {
        BuildLinearByteOffsets(
            offUb, static_cast<int32_t>((cnt - 1U) * sizeof(TOut)), -static_cast<int32_t>(sizeof(TOut)), cnt);
        revBuiltCnt = cnt;
    }
    VecGather<TOut>(winOut, storeSrc[done], offUb, cnt);
    return winOut;
}

template <typename TOut>
GEMV_INLINE void StreamMte3ExpandRaw(LocalTensor<TOut> slotScr, LocalTensor<TOut> expSrc, uint32_t cnt)
{
    if ASCEND_IS_AIV {
        const uint8_t brcbReps = static_cast<uint8_t>((cnt + BLK_F32_MASK) / BLK_F32_ELEMS);
        set_mask_norm();
        set_vector_mask(VEC_MASK_ALL_U64, VEC_MASK_ALL_U64);
        if constexpr (std::is_same<TOut, float>::value) {
            vbrcb(
                reinterpret_cast<__ubuf__ uint32_t*>(slotScr.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(expSrc.GetPhyAddr()), 1, VEC_REP_BLKS_U8, brcbReps);
        } else {
            vbrcb(
                reinterpret_cast<__ubuf__ uint16_t*>(slotScr.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(expSrc.GetPhyAddr()), 1, VEC_REP_BLKS_U8, brcbReps);
        }
        pipe_barrier(PIPE_V);
    }
}

template <typename TOut, bool kPrecomputedRev = false>
GEMV_INLINE void StreamMte3StoreBlocks(
    GlobalTensor<TOut> yGm, const GemvBatchGeometry& geom, uint64_t gapYBytes, uint32_t yStart, uint32_t totalCnt,
    uint32_t slotBlocks, uint32_t slotElems, LocalTensor<TOut> storeSrc, LocalTensor<TOut> storeScrUb,
    LocalTensor<TOut> winOut, LocalTensor<uint32_t> offUb, LocalTensor<uint32_t> revOffFullUb, const GemvCoreEvents& ev,
    StreamMte3State& st)
{
    uint32_t revBuiltCnt = 0U;
    for (uint32_t done = 0U; done < totalCnt; done += slotBlocks) {
        const uint32_t cnt = (totalCnt - done < slotBlocks) ? (totalCnt - done) : slotBlocks;
        const event_t curVM3 = (st.slot == 0U) ? ev.vMte30 : ev.vMte31;
        const event_t curM3V = (st.slot == 0U) ? ev.mte3V0 : ev.mte3V1;
        if (st.IsCurUsed()) {
            WaitFlag<HardEvent::MTE3_V>(curM3V);
        }
        LocalTensor<TOut> slotScr = storeScrUb[st.slot * slotElems];
        LocalTensor<TOut> expSrc = storeSrc[done];
        if (geom.incy64 < 0LL) {
            expSrc = StreamMte3PrepareNegSrc<TOut, kPrecomputedRev>(
                storeSrc, winOut, offUb, revOffFullUb, done, cnt, slotBlocks, revBuiltCnt);
        }
        StreamMte3ExpandRaw<TOut>(slotScr, expSrc, cnt);
        SyncHard<HardEvent::V_MTE3>(curVM3);
        const uint64_t basePhys =
            static_cast<uint64_t>(CalcStridedBasePhys(geom.startOffY, geom.incy64, yStart + done, cnt));
        DataCopyExtParams cp{
            static_cast<uint16_t>(cnt), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes), 0U};
        DataCopyPad(yGm[basePhys], slotScr, cp);
        SetFlag<HardEvent::MTE3_V>(curM3V);
        st.MarkCurAndFlip();
    }
}

template <typename TIn>
GEMV_INLINE void Cast16ToF32TensorRaw(
    LocalTensor<float> dst, LocalTensor<TIn> src, uint32_t srcOffElems, uint8_t castReps)
{
    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        __ubuf__ float* dstPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
        __ubuf__ TIn* srcPtr = reinterpret_cast<__ubuf__ TIn*>(src.GetPhyAddr()) + srcOffElems;
        if constexpr (std::is_same<TIn, half>::value) {
            vconv_f162f32(dstPtr, srcPtr, castReps, 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
        } else {
            vconv_bf162f32(dstPtr, srcPtr, castReps, 1, 1, VEC_REP_BLKS_U8, HALF_REP_BLKS_U8);
        }
    }
}

template <typename TIn, bool kFastCast = false>
GEMV_INLINE LocalTensor<float> WaitAndCastATile(
    LocalTensor<TIn> aInAll, LocalTensor<float> a32Ub, uint32_t slotElems, uint32_t slot, uint32_t validElems,
    bool releaseEarly, const GemvCoreEvents& ev)
{
    const event_t curMte2V = (slot == 0U) ? ev.mte2V0 : ev.mte2V1;
    const event_t curVMte2 = (slot == 0U) ? ev.vMte20 : ev.vMte21;
    WaitFlag<HardEvent::MTE2_V>(curMte2V);
    LocalTensor<TIn> aSlotIn = aInAll[slot * slotElems];
    LocalTensor<float> aCur = std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : a32Ub;
    if constexpr (!std::is_same<TIn, float>::value) {
        if constexpr (kFastCast) {
            const uint32_t castReps = (validElems + VEC_F32_MASK) / VEC_F32_ELEMS;
            if (castReps <= MAX_VEC_REPEAT) {
                Cast16ToF32TensorRaw<TIn>(aCur, aSlotIn, 0U, static_cast<uint8_t>(castReps));
            } else {
                Cast(aCur, aSlotIn, RoundMode::CAST_NONE, validElems);
            }
        } else {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, validElems);
        }
        PipeBarrier<PIPE_V>();
        if (releaseEarly) {
            SetFlag<HardEvent::V_MTE2>(curVMte2);
        }
    }
    return aCur;
}

GEMV_INLINE void ShiftBankMulColsRaw(
    LocalTensor<float> workUb, LocalTensor<float> aUb, LocalTensor<float> xShUb, uint32_t cCnt, uint32_t m, uint32_t ss,
    uint8_t ssReps)
{
    if ASCEND_IS_AIV {
        __ubuf__ float* workPtr = reinterpret_cast<__ubuf__ float*>(workUb.GetPhyAddr());
        __ubuf__ float* aPtr = reinterpret_cast<__ubuf__ float*>(aUb.GetPhyAddr());
        __ubuf__ float* xShPtr = reinterpret_cast<__ubuf__ float*>(xShUb.GetPhyAddr());
        set_mask_norm();
        set_vector_mask(0ULL, VEC_MASK_ALL_U64);
        uint32_t pos = 0U;
        for (uint32_t c = 0U; c < cCnt; ++c) {
            vmul(
                workPtr + c * ss, aPtr + (pos & ~BLK_F32_MASK), xShPtr + (pos & BLK_F32_MASK) * ss, ssReps, 1, 1, 1,
                VEC_REP_BLKS_U8, VEC_REP_BLKS_U8, VEC_REP_BLKS_U8);
            pos += m;
        }
        pipe_barrier(PIPE_V);
    }
}

GEMV_INLINE void FoldWorkSlicesAndVcaddRaw(
    LocalTensor<float> dotDstUb, uint32_t dotDstOff, LocalTensor<float> workUb, uint8_t ssReps, uint8_t cReps,
    uint8_t ssBlks, bool barrierAfter)
{
    if ASCEND_IS_AIV {
        __ubuf__ float* workPtr = reinterpret_cast<__ubuf__ float*>(workUb.GetPhyAddr());
        __ubuf__ float* dotDstPtr = reinterpret_cast<__ubuf__ float*>(dotDstUb.GetPhyAddr()) + dotDstOff;
        uint32_t active = ssReps;
        while (active > 1U) {
            const uint32_t half = (active + 1U) >> 1U;
            const uint32_t fold = active - half;
            for (uint32_t s = 0U; s < fold; ++s) {
                vadd(
                    workPtr + s * VEC_F32_ELEMS, workPtr + s * VEC_F32_ELEMS, workPtr + (s + half) * VEC_F32_ELEMS,
                    cReps, 1, 1, 1, ssBlks, ssBlks, ssBlks);
            }
            pipe_barrier(PIPE_V);
            active = half;
        }
        vcadd(dotDstPtr, workPtr, cReps, 1, 1, ssBlks, 0);
        if (barrierAfter) {
            pipe_barrier(PIPE_V);
        }
    }
}

GEMV_INLINE void MulReduceMultiSliceCols(
    LocalTensor<float> dotsDst, LocalTensor<float> sumsUb, LocalTensor<float> a32, LocalTensor<float> x32, uint32_t m,
    uint32_t cols, uint32_t rowStride, uint32_t lastBlk, uint32_t rem)
{
    const uint8_t repStride = static_cast<uint8_t>(rowStride / BLK_F32_ELEMS);
    const uint8_t colReps = static_cast<uint8_t>(cols);
    const BinaryRepeatParams mulP(1U, 1U, 1U, repStride, repStride, 0U);
    const uint32_t fullSlices = m / VEC_F32_ELEMS;
    for (uint32_t s = 0U; s < fullSlices; ++s) {
        const uint32_t sOff = s * VEC_F32_ELEMS;
        Mul(a32[sOff], a32[sOff], x32[sOff], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, mulP);
    }
    if (rem != 0U) {
        Mul(a32[lastBlk], a32[lastBlk], x32[lastBlk], static_cast<uint64_t>(rem), colReps, mulP);
        PipeBarrier<PIPE_V>();
        uint64_t tailMask[VEC_MASK_WORDS] = {(~0ULL) << rem, 0ULL};
        Duplicate(a32[lastBlk], 0.0F, tailMask, colReps, 1U, repStride);
    }
    PipeBarrier<PIPE_V>();
    BlockReduceSumContig(sumsUb, a32, cols * rowStride);
    WholeReduceSum(
        dotsDst, sumsUb, static_cast<int32_t>(rowStride / BLK_F32_ELEMS), static_cast<int32_t>(cols), 1, 1,
        static_cast<int32_t>(rowStride / VEC_F32_ELEMS));
    PipeBarrier<PIPE_V>();
}

} // namespace gemv_batched_arch22

#define INIT_FAST_IO_TBUFS(ctxRef, pipePtr, aInN, a32N, xPadN, outN)                                 \
    TBuf<TPosition::VECCALC> bAIn;                                                                   \
    TBuf<TPosition::VECCALC> bA32;                                                                   \
    TBuf<TPosition::VECCALC> bXIn;                                                                   \
    TBuf<TPosition::VECCALC> bX32;                                                                   \
    TBuf<TPosition::VECCALC> bDots;                                                                  \
    TBuf<TPosition::VECCALC> bDotsOut;                                                               \
    TBuf<TPosition::VECCALC> bY;                                                                     \
    TBuf<TPosition::VECCALC> bY32;                                                                   \
    TBuf<TPosition::VECCALC> bWin;                                                                   \
    TBuf<TPosition::VECCALC> bOff;                                                                   \
    TBuf<TPosition::VECCALC> bStoreOff;                                                              \
    TBuf<TPosition::VECCALC> bPtr;                                                                   \
    (ctxRef).io.template InitMatrixBufs<(aInN), (a32N), (xPadN)>((pipePtr), bAIn, bA32, bXIn, bX32); \
    (ctxRef).io.template InitOutBufs<(outN)>((pipePtr), bDots, bDotsOut, bY, bY32);                  \
    (ctxRef).io.InitAuxBufs((pipePtr), bWin, bOff, bStoreOff, bPtr)

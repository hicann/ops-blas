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
 * \file gemv_batched_n_fast_kernel.cpp
 * \brief Trans=N fast-path Ascend C kernels (NFull, NSmallM, NFlat, N64Raw) for arch22 aclblasGemvBatched.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

GEMV_INLINE uint64_t SafeDivU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num / den); }

GEMV_INLINE uint64_t SafeModU64(uint64_t num, uint64_t den) { return (den == 0ULL) ? 0ULL : (num % den); }

GEMV_INLINE bool CheckCoreValid(const GemvBatchedTilingData& tiling, uint32_t& blockIdx, bool requireN)
{
    blockIdx = static_cast<uint32_t>(GetBlockIdx());
    if (tiling.usedCoreNum == 0U || blockIdx >= tiling.usedCoreNum || tiling.batchCount == 0U || tiling.m == 0U) {
        return false;
    }
    return !requireN || (tiling.n != 0U);
}

GEMV_INLINE void ComputeBatchRange(
    uint32_t blockIdx, uint32_t batchCount, uint32_t usedCoreNum, uint32_t& bBegin, uint32_t& bEnd)
{
    const uint64_t coreNum = static_cast<uint64_t>(usedCoreNum);
    bBegin = static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(blockIdx) * batchCount, coreNum));
    bEnd = static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(blockIdx + 1U) * batchCount, coreNum));
}

GEMV_INLINE uint32_t ComputeMaxTileRows(uint32_t m, uint32_t rowAlign, uint32_t tilesPerBatch)
{
    if (tilesPerBatch == 0U || rowAlign == 0U) {
        return m;
    }
    const uint32_t mGroups = SafeDivU32(m + rowAlign - 1U, rowAlign);
    const uint32_t maxTileGroups = SafeDivU32(mGroups + tilesPerBatch - 1U, tilesPerBatch);
    const uint32_t rawRows = maxTileGroups * rowAlign;
    return (rawRows < m) ? rawRows : m;
}

GEMV_INLINE void ComputeRowAlignedTileBounds(
    uint32_t m, uint32_t rowAlign, uint32_t tilesPerBatch, uint32_t tileIdx, uint32_t& rowBegin, uint32_t& rowEnd)
{
    if (tilesPerBatch == 0U || rowAlign == 0U) {
        rowBegin = 0U;
        rowEnd = m;
        return;
    }
    const uint32_t mGroups = SafeDivU32(m + rowAlign - 1U, rowAlign);
    const uint32_t gStart = static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(tileIdx) * mGroups, tilesPerBatch));
    const uint32_t gEnd =
        static_cast<uint32_t>(SafeDivU64(static_cast<uint64_t>(tileIdx + 1U) * mGroups, tilesPerBatch));
    rowBegin = gStart * rowAlign;
    const uint32_t rawEnd = gEnd * rowAlign;
    rowEnd = (rawEnd < m) ? rawEnd : m;
}

GEMV_INLINE void TreeReduceCols(LocalTensor<float> baseUb, uint32_t activeInit, uint32_t strideElems)
{
    uint32_t active = activeInit;
    while (active > 1U) {
        const uint32_t half = (active + 1U) >> 1U;
        const uint32_t fold = active - half;
        Add(baseUb[0U], baseUb[0U], baseUb[half * strideElems], static_cast<int32_t>(fold * strideElems));
        PipeBarrier<PIPE_V>();
        active = half;
    }
}

template <typename TIn, typename TOut>
struct GemvNFastIo {
    GemvBatchedTilingData tiling;
    GemvBatchGeometry geom;
    GemvCoreEvents ev;
    GemvPtrCache ptrCache;

    GlobalTensor<uint64_t> aArrayGm;
    GlobalTensor<uint64_t> xArrayGm;
    GlobalTensor<uint64_t> yArrayGm;

    LocalTensor<TIn> aInAll;
    LocalTensor<float> a32Ub;
    LocalTensor<float> accUb;
    LocalTensor<TIn> xInUb;
    LocalTensor<float> x32Ub;
    LocalTensor<TOut> yUb;
    LocalTensor<float> y32Ub;
    LocalTensor<TIn> winIn;
    LocalTensor<TOut> winOut;
    LocalTensor<uint32_t> offUb;
    LocalTensor<uint32_t> storeOffUb;
    LocalTensor<uint64_t> ptrUb;

    GEMV_INLINE void InitBase(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tilingIn, TPipe* pipe)
    {
        tiling = tilingIn;
        geom.Init(tiling, true);
        aArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling.batchCount);
        xArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling.batchCount);
        yArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling.batchCount);
        ev.InitBasic(pipe);
    }

    GEMV_INLINE void InitAux(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        InitAuxIoBufs<TIn, TOut>(pipe, bWin, bOff, bStoreOff, bPtr, winIn, winOut, offUb, storeOffUb, ptrUb);
    }

    GEMV_INLINE void InitAX(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bAcc,
        TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32, uint32_t aInBytes, uint32_t a32Elems,
        uint32_t xElems, uint32_t accElems)
    {
        pipe->InitBuffer(bAIn, aInBytes);
        pipe->InitBuffer(bAcc, accElems * sizeof(float));
        pipe->InitBuffer(bXIn, xElems * sizeof(TIn));
        aInAll = bAIn.Get<TIn>();
        accUb = bAcc.Get<float>();
        xInUb = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, a32Elems * sizeof(float));
            pipe->InitBuffer(bX32, xElems * sizeof(float));
            a32Ub = bA32.Get<float>();
            x32Ub = bX32.Get<float>();
        } else {
            x32Ub = xInUb.template ReinterpretCast<float>();
        }
    }

    GEMV_INLINE void InitY(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bY, TBuf<TPosition::VECCALC>& bY32, uint32_t yBytes, uint32_t y32Bytes)
    {
        pipe->InitBuffer(bY, yBytes);
        yUb = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            if (y32Bytes > 0U) {
                pipe->InitBuffer(bY32, y32Bytes);
                y32Ub = bY32.Get<float>();
            }
        } else {
            y32Ub = accUb;
        }
    }

    GEMV_INLINE bool FetchBatchGms(
        uint32_t b, uint32_t bEnd, bool batchContig, uint64_t aL2Off, uint64_t aSpan, uint64_t xSpan,
        GlobalTensor<TIn>& aGm, GlobalTensor<TIn>& xGm, GlobalTensor<TOut>& yGm)
    {
        const bool changed =
            ptrCache.FetchBatchPtrs(b, bEnd, batchContig, aArrayGm, xArrayGm, yArrayGm, ptrUb, ev.mte2S, ev.sMte2);
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache.aPtr + aL2Off), aSpan);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrCache.xPtr), xSpan);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(ptrCache.yPtr), geom.spanY);
        return changed;
    }

    GEMV_INLINE LocalTensor<TOut> ScaleAddBetaChunkedAndCast(
        GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows, bool betaZero, event_t evtMte2V, event_t evtVMte2)
    {
        if (tiling.alpha != 1.0F) {
            Muls(accUb, accUb, tiling.alpha, static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
        }
        if (!betaZero) {
            for (uint32_t yOff = 0U; yOff < tileRows; yOff += N_Y_CHUNK) {
                const uint32_t yCnt = (tileRows - yOff < N_Y_CHUNK) ? (tileRows - yOff) : N_Y_CHUNK;
                LoadVecFast<TOut>(
                    yGm, geom.startOffY, geom.incy64, rowBegin + yOff, yCnt, yUb, winOut, offUb, evtMte2V, evtVMte2);
                if constexpr (std::is_same<TOut, float>::value) {
                    Axpy(accUb[yOff], yUb.template ReinterpretCast<float>(), tiling.beta, static_cast<int32_t>(yCnt));
                } else {
                    CastToF32<TOut>(y32Ub, yUb, yCnt);
                    Axpy(accUb[yOff], y32Ub, tiling.beta, static_cast<int32_t>(yCnt));
                }
                PipeBarrier<PIPE_V>();
                SyncHard<HardEvent::V_MTE2>(evtVMte2);
            }
        }
        if constexpr (std::is_same<TOut, float>::value) {
            return accUb.template ReinterpretCast<TOut>();
        } else {
            CastFromF32<TOut>(yUb, accUb, tileRows);
            return yUb;
        }
    }
};

#define INIT_N_FAST_TBUFS(ioRef, pipePtr, aInB, a32E, xE, accE, yB, y32B)                  \
    TBuf<TPosition::VECCALC> bAIn;                                                         \
    TBuf<TPosition::VECCALC> bA32;                                                         \
    TBuf<TPosition::VECCALC> bAcc;                                                         \
    TBuf<TPosition::VECCALC> bXIn;                                                         \
    TBuf<TPosition::VECCALC> bX32;                                                         \
    TBuf<TPosition::VECCALC> bY;                                                           \
    TBuf<TPosition::VECCALC> bY32;                                                         \
    TBuf<TPosition::VECCALC> bWin;                                                         \
    TBuf<TPosition::VECCALC> bOff;                                                         \
    TBuf<TPosition::VECCALC> bStoreOff;                                                    \
    TBuf<TPosition::VECCALC> bPtr;                                                         \
    (ioRef).InitAux((pipePtr), bWin, bOff, bStoreOff, bPtr);                               \
    (ioRef).InitAX((pipePtr), bAIn, bA32, bAcc, bXIn, bX32, (aInB), (a32E), (xE), (accE)); \
    (ioRef).InitY((pipePtr), bY, bY32, (yB), (y32B))

// ============================================================================
// Trans=N Full-Row-Tile Kernel (m <= 4096 per tile, column-tiled ping-pong)
// ============================================================================
enum class NFullStoreMode : uint8_t {
    kGeneral = 0U,
    kStridedYFast = 1U,
    kHalf64RmwFast = 2U,
    kSmallYFast = 3U,
};

template <typename TIn, typename TOut, NFullStoreMode kMode = NFullStoreMode::kGeneral>
class GemvBatchedNFullKernel {
    static constexpr bool kStridedYFast = (kMode == NFullStoreMode::kStridedYFast);
    static constexpr bool kHalf64RmwFast = (kMode == NFullStoreMode::kHalf64RmwFast);
    static constexpr bool kSmallYFast = (kMode == NFullStoreMode::kSmallYFast);

public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, true) || tiling.tilesPerBatch == 0U) {
            return;
        }
        const uint32_t accElems = kStridedYFast ? DEFER_2DY_SLOT_ROWS : N_FULL_MAX_ROWS;
        const uint32_t xElems = (kStridedYFast && tiling.n <= DEFER_2DY_X_ELEMS) ? DEFER_2DY_X_ELEMS : N_X_TILE;
        const uint32_t yBytes = std::is_same<TOut, float>::value ?
                                    static_cast<uint32_t>(N_Y_CHUNK * sizeof(float)) :
                                    static_cast<uint32_t>(N_FULL_MAX_ROWS * sizeof(TOut));
        INIT_N_FAST_TBUFS(
            io_, pipe, A_IN_BYTES, SLOT_ELEMS, xElems, accElems, yBytes,
            static_cast<uint32_t>(N_Y_CHUNK * sizeof(float)));
        TBuf<TPosition::VECCALC> bufBrcb;
        TBuf<TPosition::VECCALC> bufDeferScr;
        InitState(blockIdx, aArray, xArray, yArray, tiling, pipe, bufBrcb, bufDeferScr);
        for (uint64_t tid = loopStart_; tid < loopEnd_; tid += loopStep_) {
            ProcessSingleTile(tid, (tid + loopStep_ < loopEnd_));
        }
        if constexpr (kStridedYFast) {
            if (mte3Used_[0U]) {
                WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
            }
            if (mte3Used_[1U]) {
                WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V1);
            }
        }
    }

private:
    static constexpr uint32_t A_ELEMS = AlignElems<TIn>();
    static constexpr uint32_t OUT_ALIGN = AlignElems<TOut>();
    static constexpr uint32_t ROW_ALIGN = (A_ELEMS > OUT_ALIGN) ? A_ELEMS : OUT_ALIGN;
    static constexpr uint32_t SLOT_ELEMS = std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32 : N_SLOT_ELEMS_F16;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t BRCB_COL_SLOTS = 72U;
    static constexpr uint32_t FULL_MAX_COL_TILE = 64U;
    static constexpr uint32_t DEFER_2DY_SLOT_ROWS = 256U;
    static constexpr uint32_t DEFER_2DY_ROT_SHIFT = 5U;
    static constexpr uint32_t DEFER_2DY_X_ELEMS = 256U;
    static constexpr uint32_t DEFER_2DY_SLOT_ELEMS = DEFER_2DY_SLOT_ROWS * OUT_ALIGN;
    static constexpr uint32_t SMALL_Y_BATCH_CHUNKS = 8U;
    static constexpr uint64_t NFULL_X_L2_BYPASS_MIN_BYTES = 1048576ULL; // 1 MiB

    GemvNFastIo<TIn, TOut> io_;
    LocalTensor<float> brcbUb_;
    LocalTensor<TOut> deferScrUb_;

    bool betaZero_ = false;
    bool batchContigMode_ = false;
    bool ptrContigMode_ = false;
    bool batchMajorSplit_ = false;
    bool hoistX_ = false;
    bool hoistBrcb_ = false;
    bool tileAUsed_ = false;
    bool defer2DY_ = false;
    bool mte3Used_[PING_PONG_SLOTS] = {false, false};
    uint32_t deferSlot_ = 0U;
    uint32_t blockIdx_ = 0U;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t ptrBEnd_ = 0U;
    uint64_t loopStart_ = 0ULL;
    uint64_t loopEnd_ = 0ULL;
    uint64_t loopStep_ = 1ULL;
    uint64_t aL2Off_ = 0ULL;
    uint64_t xL2Off_ = 0ULL;
    uint64_t gapYBytes_ = 0ULL;

    GEMV_INLINE void InitTileSchedule(uint32_t blockIdx, const GemvBatchedTilingData& tiling, uint64_t totalTiles)
    {
        if (batchContigMode_) {
            ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        }
        ptrContigMode_ = batchContigMode_;
        ptrBEnd_ = bEnd_;
        loopStart_ = batchContigMode_ ? static_cast<uint64_t>(bBegin_) : static_cast<uint64_t>(blockIdx);
        loopEnd_ = batchContigMode_ ? static_cast<uint64_t>(bEnd_) : totalTiles;
        loopStep_ = batchContigMode_ ? 1ULL : static_cast<uint64_t>(tiling.usedCoreNum);
        if constexpr ((kSmallYFast || (!kStridedYFast && !kHalf64RmwFast)) && sizeof(TOut) == F16_BYTES) {
            if (!batchContigMode_ && !batchMajorSplit_ && hoistX_) {
                // Assign contiguous row tiles per core so adjacent tiles of the same batch reuse hoisted x.
                loopStart_ = SafeDivU64(static_cast<uint64_t>(blockIdx) * totalTiles, tiling.usedCoreNum);
                loopEnd_ = SafeDivU64(static_cast<uint64_t>(blockIdx + 1U) * totalTiles, tiling.usedCoreNum);
                loopStep_ = 1ULL;
            }
        }
    }

    GEMV_INLINE void InitL2BypassOffsets(const GemvBatchedTilingData& tiling)
    {
        const uint64_t totalABytes =
            io_.geom.spanA * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(tiling.batchCount);
        const uint64_t totalXBytes =
            io_.geom.spanX * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(tiling.batchCount);
        const uint64_t totalYBytes =
            io_.geom.spanY * static_cast<uint64_t>(sizeof(TOut)) * static_cast<uint64_t>(tiling.batchCount);
        aL2Off_ = GetL2BypassOffset(
            io_.geom.absIncy > SMALL_STRIDE_MAX_U64 && totalABytes > L2_BYPASS_MIN_A_BYTES &&
            totalYBytes >= L2_BYPASS_MIN_Y_BYTES);
        if constexpr (std::is_same<TIn, float>::value) {
            xL2Off_ = GetL2BypassOffset(
                io_.geom.absIncx * static_cast<uint64_t>(sizeof(TIn)) > BIG_LOAD_1D_MAX_STEP_BYTES &&
                totalXBytes >= NFULL_X_L2_BYPASS_MIN_BYTES);
        }
    }

    GEMV_INLINE void InitStridedYFastState(
        uint32_t blockIdx, const GemvBatchedTilingData& tiling, uint64_t totalTiles, TPipe* pipe,
        TBuf<TPosition::VECCALC>& bufDeferScr)
    {
        if constexpr (kStridedYFast) {
            gapYBytes_ =
                (io_.geom.absIncy > 0ULL) ? ((io_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
            mte3Used_[0U] = false;
            mte3Used_[1U] = false;
            deferSlot_ = 0U;
            tileAUsed_ = false;
            hoistBrcb_ = hoistX_ && (tiling.n <= FULL_MAX_COL_TILE);
            pipe->InitBuffer(bufDeferScr, PING_PONG_SLOTS * DEFER_2DY_SLOT_ROWS * ALIGN_BYTES);
            deferScrUb_ = bufDeferScr.Get<TOut>();
            if (!batchContigMode_ && tiling.batchCount >= tiling.usedCoreNum) {
                // Keep all row tiles of the same batch consecutive on one core to reuse hoisted x.
                batchMajorSplit_ = false;
                loopStart_ = SafeDivU64(static_cast<uint64_t>(blockIdx) * totalTiles, tiling.usedCoreNum);
                loopEnd_ = SafeDivU64(static_cast<uint64_t>(blockIdx + 1U) * totalTiles, tiling.usedCoreNum);
                loopStep_ = 1ULL;
                if (loopStart_ < loopEnd_) {
                    ptrContigMode_ = true;
                    ptrBEnd_ = static_cast<uint32_t>(SafeDivU64(loopEnd_ - 1ULL, tiling.tilesPerBatch)) + 1U;
                }
            }
        } else {
            (void)blockIdx;
            (void)tiling;
            (void)totalTiles;
            (void)pipe;
            (void)bufDeferScr;
        }
    }

    GEMV_INLINE void InitState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufBrcb, TBuf<TPosition::VECCALC>& bufDeferScr)
    {
        blockIdx_ = blockIdx;
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        batchContigMode_ = (tiling.tilesPerBatch == 1U);
        batchMajorSplit_ = (!batchContigMode_ && tiling.batchCount >= tiling.usedCoreNum);
        hoistX_ = (tiling.n <= N_X_TILE);

        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        io_.ev.InitPingPongExtra(pipe);
        io_.ev.InitStreamMte3(pipe);
        io_.ev.InitMte3Mte2(pipe);
        pipe->InitBuffer(bufBrcb, BRCB_COL_SLOTS * BLK_F32_ELEMS * sizeof(float));
        brcbUb_ = bufBrcb.Get<float>();

        if constexpr (!kStridedYFast && !kHalf64RmwFast) {
            const uint32_t maxTileRows = ComputeMaxTileRows(tiling.m, ROW_ALIGN, tiling.tilesPerBatch);
            InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, maxTileRows, io_.ev.vS, io_.ev.sV);
        }

        const uint64_t totalTiles = static_cast<uint64_t>(tiling.batchCount) * tiling.tilesPerBatch;
        InitTileSchedule(blockIdx, tiling, totalTiles);
        InitL2BypassOffsets(tiling);
        InitStridedYFastState(blockIdx, tiling, totalTiles, pipe, bufDeferScr);
    }

    GEMV_INLINE void DecodeTileId(uint64_t tid, uint32_t& b, uint32_t& t) const
    {
        if (batchContigMode_) {
            b = static_cast<uint32_t>(tid);
            t = 0U;
            return;
        }
        if (batchMajorSplit_) {
            b = static_cast<uint32_t>(SafeModU64(tid, io_.tiling.batchCount));
            t = static_cast<uint32_t>(SafeDivU64(tid, io_.tiling.batchCount));
            return;
        }
        const uint32_t rawB = static_cast<uint32_t>(SafeDivU64(tid, io_.tiling.tilesPerBatch));
        const uint32_t rawT = static_cast<uint32_t>(SafeModU64(tid, io_.tiling.tilesPerBatch));
        b = rawB;
        if constexpr (kStridedYFast) {
            // Rotate tile order by (rawB >> 5) (bijection per batch, uniform across all 8 banks on 40 cores).
            t = static_cast<uint32_t>(
                SafeModU64(static_cast<uint64_t>(rawT) + (rawB >> DEFER_2DY_ROT_SHIFT), io_.tiling.tilesPerBatch));
        } else {
            t = rawT;
        }
    }

    GEMV_INLINE void ComputeTileParams(
        uint32_t tileRows, uint32_t& rowsAligned, uint32_t& colTile, uint32_t& mulRows) const
    {
        const uint32_t rowsAlignedBase = AlignUpU32(tileRows, A_ELEMS);
        const uint32_t rowsAligned64 = AlignUpU32(tileRows, VEC_F32_ELEMS);
        const bool padTo64 = ((tileRows & VEC_F32_MASK) != 0U) && (rowsAligned64 <= N_FULL_MAX_ROWS) &&
                             (SafeDivU32(SLOT_ELEMS, rowsAligned64) >= BLK_F32_ELEMS);
        rowsAligned = padTo64 ? rowsAligned64 : rowsAlignedBase;
        const uint32_t rawColCap = SafeDivU32(SLOT_ELEMS, rowsAligned);
        colTile = (rawColCap > 0U) ? ((rawColCap < FULL_MAX_COL_TILE) ? rawColCap : FULL_MAX_COL_TILE) : 1U;
        mulRows = padTo64 ? rowsAligned64 : tileRows;
    }

    GEMV_INLINE void ScaleAndAccumulateCols(
        LocalTensor<float> aCur, uint32_t xOffInBlk, uint32_t cCnt, uint32_t tileRows, uint32_t rowsAligned,
        uint32_t mulRows)
    {
        const uint32_t full64 = mulRows / VEC_F32_ELEMS;
        const uint32_t rem64 = mulRows & VEC_F32_MASK;
        const BinaryRepeatParams mulRowP(
            1U, 1U, 0U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), 0U);
        for (uint32_t c = 0U; c < cCnt; ++c) {
            LocalTensor<float> colPtr = aCur[c * rowsAligned];
            LocalTensor<float> xBrcb = brcbUb_[(xOffInBlk + c) * BLK_F32_ELEMS];
            if (full64 > 0U) {
                Mul(colPtr, colPtr, xBrcb, static_cast<uint64_t>(VEC_F32_ELEMS), static_cast<uint8_t>(full64), mulRowP);
            }
            if (rem64 > 0U) {
                Mul(colPtr[full64 * VEC_F32_ELEMS], colPtr[full64 * VEC_F32_ELEMS], xBrcb, static_cast<uint64_t>(rem64),
                    1U, mulRowP);
            }
        }
        PipeBarrier<PIPE_V>();
        TreeReduceCols(aCur, cCnt, rowsAligned);
        Add(io_.accUb, io_.accUb, aCur[0U], static_cast<int32_t>(tileRows));
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void PrefetchNextColTile(
        GlobalTensor<TIn> aGm, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t nextOff, uint32_t rowBegin,
        uint32_t tileRows, uint32_t rowsAligned, uint32_t colTile, uint32_t nextSlot)
    {
        const uint32_t nextCols = (xCnt - nextOff < colTile) ? (xCnt - nextOff) : colTile;
        if (cOff >= colTile) {
            WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21);
        }
        CopyMatrixTile2D<TIn>(
            io_.aInAll[nextSlot * SLOT_ELEMS], aGm, static_cast<uint64_t>(xStart + nextOff) * io_.geom.uLda + rowBegin,
            tileRows, nextCols, io_.geom.uLda, rowsAligned);
        SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1);
    }

    GEMV_INLINE void ReleaseColTileFlag(
        uint32_t nextOff, uint32_t xCnt, uint32_t colTile, bool earlyTileRelease, event_t curVMte2)
    {
        if (nextOff + colTile < xCnt) {
            SetFlag<HardEvent::V_MTE2>(curVMte2);
        } else if (earlyTileRelease) {
            SetFlag<HardEvent::V_MTE2>(io_.ev.vMte22);
            tileAUsed_ = true;
        }
    }

    GEMV_INLINE void ProcessColTile(
        GlobalTensor<TIn> aGm, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t rowBegin, uint32_t tileRows,
        uint32_t rowsAligned, uint32_t colTile, uint32_t mulRows, bool hasMoreTiles, uint32_t& slot)
    {
        const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
        const uint32_t nextOff = cOff + colTile;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21;
        if (nextOff < xCnt) {
            PrefetchNextColTile(aGm, xStart, xCnt, cOff, nextOff, rowBegin, tileRows, rowsAligned, colTile, nextSlot);
        }

        const uint32_t xOffInBlk = (kStridedYFast && hoistBrcb_) ? cOff : (cOff & BLK_F32_MASK);
        if (!(kStridedYFast && hoistBrcb_)) {
            const uint32_t xBlk = cOff & ~BLK_F32_MASK;
            Brcb(
                brcbUb_, io_.x32Ub[xBlk], static_cast<uint8_t>((xOffInBlk + cCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
                BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
            PipeBarrier<PIPE_V>();
        }

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = io_.aInAll[slot * SLOT_ELEMS];
        LocalTensor<float> aCur =
            std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : io_.a32Ub;
        const bool earlyTileRelease = kStridedYFast && (xCnt <= colTile) && hasMoreTiles;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, cCnt * rowsAligned);
            PipeBarrier<PIPE_V>();
            ReleaseColTileFlag(nextOff, xCnt, colTile, earlyTileRelease, curVMte2);
        }
        ScaleAndAccumulateCols(aCur, xOffInBlk, cCnt, tileRows, rowsAligned, mulRows);
        if constexpr (std::is_same<TIn, float>::value) {
            ReleaseColTileFlag(nextOff, xCnt, colTile, earlyTileRelease, curVMte2);
        }
        slot = nextSlot;
    }

    GEMV_INLINE void ProcessXTile(
        GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t xStart, uint32_t rowBegin, uint32_t tileRows,
        uint32_t rowsAligned, uint32_t colTile, uint32_t mulRows, bool hasMoreTiles, bool& batchChanged)
    {
        const uint32_t xCnt = (io_.tiling.n - xStart < N_X_TILE) ? (io_.tiling.n - xStart) : N_X_TILE;
        uint32_t slot = 0U;
        const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
        if constexpr (kStridedYFast) {
            if (tileAUsed_) {
                WaitFlag<HardEvent::V_MTE2>(io_.ev.vMte22);
                tileAUsed_ = false;
            }
        }
        CopyMatrixTile2D<TIn>(
            io_.aInAll[0U], aGm, static_cast<uint64_t>(xStart) * io_.geom.uLda + rowBegin, tileRows, firstCols,
            io_.geom.uLda, rowsAligned);
        SetFlag<HardEvent::MTE2_V>(io_.ev.mte2V0);
        if (!hoistX_ || batchChanged) {
            LoadVecFast<TIn>(
                xGm, io_.geom.startOffX, io_.geom.incx64, xStart, xCnt, io_.xInUb, io_.winIn, io_.offUb, io_.ev.mte2V2,
                io_.ev.vMte22);
            if constexpr (!std::is_same<TIn, float>::value) {
                CastToF32<TIn>(io_.x32Ub, io_.xInUb, xCnt);
            }
            if constexpr (kStridedYFast) {
                if (hoistBrcb_) {
                    Brcb(
                        brcbUb_, io_.x32Ub, static_cast<uint8_t>((xCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
                        BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
                    PipeBarrier<PIPE_V>();
                }
            }
            batchChanged = false;
        }
        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            ProcessColTile(
                aGm, xStart, xCnt, cOff, rowBegin, tileRows, rowsAligned, colTile, mulRows, hasMoreTiles, slot);
        }
        if (!hoistX_ || (kStridedYFast && xCnt > colTile && hasMoreTiles)) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE uint32_t PrefetchSmallYChunks(
        GlobalTensor<TOut> yGm, LocalTensor<TOut> scratch, uint32_t rowBegin, uint32_t tileRows, uint32_t chunkCap,
        uint32_t done, uint32_t chunkCnts[SMALL_Y_BATCH_CHUNKS], uint32_t chunkSpans[SMALL_Y_BATCH_CHUNKS],
        int64_t chunkBasePhys[SMALL_Y_BATCH_CHUNKS], uint32_t& scanDone)
    {
        const uint64_t absInc = io_.geom.absIncy;
        DataCopyPadExtParams<TOut> noPad{false, 0U, 0U, static_cast<TOut>(0.0F)};
        uint32_t nChunks = 0U;
        scanDone = done;
        while (nChunks < SMALL_Y_BATCH_CHUNKS && scanDone < tileRows) {
            const uint32_t cCnt = (tileRows - scanDone < chunkCap) ? (tileRows - scanDone) : chunkCap;
            const uint32_t span = static_cast<uint32_t>(static_cast<uint64_t>(cCnt - 1U) * absInc + 1ULL);
            const int64_t basePhys =
                CalcStridedBasePhys(io_.geom.startOffY, io_.geom.incy64, rowBegin + scanDone, cCnt);
            chunkCnts[nChunks] = cCnt;
            chunkSpans[nChunks] = span;
            chunkBasePhys[nChunks] = basePhys;
            DataCopyExtParams cpSpan{1U, static_cast<uint32_t>(span * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(scratch[nChunks * GM_WIN_MAX_SPAN], yGm[static_cast<uint64_t>(basePhys)], cpSpan, noPad);
            scanDone += cCnt;
            ++nChunks;
        }
        SyncHard<HardEvent::MTE2_V>(io_.ev.mte2V2);
        return nChunks;
    }

    GEMV_INLINE void MergeAndStoreSmallYChunks(
        GlobalTensor<TOut> yGm, LocalTensor<TOut> scratch, LocalTensor<TOut> storeSrc, uint32_t done, uint32_t nChunks,
        const uint32_t chunkCnts[SMALL_Y_BATCH_CHUNKS], const uint32_t chunkSpans[SMALL_Y_BATCH_CHUNKS],
        const int64_t chunkBasePhys[SMALL_Y_BATCH_CHUNKS])
    {
        LocalTensor<TOut> gmWin = io_.winOut[GM_WIN_BASE];
        bool mte3Used[PING_PONG_SLOTS] = {false, false};
        uint32_t curDone = done;
        for (uint32_t ci = 0U; ci < nChunks; ++ci) {
            const uint32_t sl = ci & 1U;
            const event_t curVMte3 = (sl == 0U) ? io_.ev.vMte30 : io_.ev.vMte31;
            const event_t curMte3V = (sl == 0U) ? io_.ev.mte3V0 : io_.ev.mte3V1;
            if (mte3Used[sl]) {
                WaitFlag<HardEvent::MTE3_V>(curMte3V);
            }
            const uint32_t cCnt = chunkCnts[ci];
            const uint32_t span = chunkSpans[ci];
            if (io_.geom.incy64 > 0LL) {
                BitExactCopyUb<TOut>(io_.winOut, storeSrc[curDone], cCnt);
            } else {
                ReverseCopyToUb<TOut>(io_.winOut, storeSrc[curDone], io_.offUb, cCnt);
            }
            BitExactCopyUb<TOut>(gmWin, scratch[ci * GM_WIN_MAX_SPAN], span);
            LocalTensor<TOut> outSlot = scratch[(SMALL_Y_BATCH_CHUNKS + sl) * GM_WIN_MAX_SPAN];
            VecGather<TOut>(outSlot, io_.winOut, io_.storeOffUb, span);
            SyncHard<HardEvent::V_MTE3>(curVMte3);
            DataCopyExtParams cpSpan{1U, static_cast<uint32_t>(span * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(yGm[static_cast<uint64_t>(chunkBasePhys[ci])], outSlot, cpSpan);
            SetFlag<HardEvent::MTE3_V>(curMte3V);
            mte3Used[sl] = true;
            curDone += cCnt;
        }
        if (mte3Used[0U]) {
            WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
        }
        if (mte3Used[1U]) {
            WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V1);
        }
    }

    GEMV_INLINE void StoreSmallStrideBatched(
        GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows, LocalTensor<TOut> storeSrc)
    {
        // Reuse io_.aInAll (free after ProcessXTile) to overlap up to 8 GM reads + ping-pong MTE3 stores.
        const uint64_t absInc = io_.geom.absIncy;
        const uint32_t rawChunk = static_cast<uint32_t>((GM_WIN_MAX_SPAN - 1U) / absInc + 1ULL);
        const uint32_t clamped = (rawChunk > SMALL_STRIDE_MAX_CHUNK) ? SMALL_STRIDE_MAX_CHUNK : rawChunk;
        const uint32_t chunkCap = (clamped >= OUT_ALIGN) ? (clamped & ~(OUT_ALIGN - 1U)) : clamped;
        LocalTensor<TOut> scratch = io_.aInAll.template ReinterpretCast<TOut>();

        uint32_t done = 0U;
        while (done < tileRows) {
            uint32_t chunkCnts[SMALL_Y_BATCH_CHUNKS];
            uint32_t chunkSpans[SMALL_Y_BATCH_CHUNKS];
            int64_t chunkBasePhys[SMALL_Y_BATCH_CHUNKS];
            uint32_t scanDone = done;
            const uint32_t nChunks = PrefetchSmallYChunks(
                yGm, scratch, rowBegin, tileRows, chunkCap, done, chunkCnts, chunkSpans, chunkBasePhys, scanDone);
            MergeAndStoreSmallYChunks(yGm, scratch, storeSrc, done, nChunks, chunkCnts, chunkSpans, chunkBasePhys);
            done = scanDone;
            if (done < tileRows) {
                SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
            }
        }
    }

    GEMV_INLINE void StoreTileStridedYFast(GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows)
    {
        if (io_.tiling.alpha != 1.0F) {
            Muls(io_.accUb, io_.accUb, io_.tiling.alpha, static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
        }
        const uint32_t slot = deferSlot_;
        const event_t curVMte3 = (slot == 0U) ? io_.ev.vMte30 : io_.ev.vMte31;
        const event_t curMte3V = (slot == 0U) ? io_.ev.mte3V0 : io_.ev.mte3V1;
        if (mte3Used_[slot]) {
            WaitFlag<HardEvent::MTE3_V>(curMte3V);
        }
        LocalTensor<TOut> slotScr = deferScrUb_[slot * DEFER_2DY_SLOT_ELEMS];
        VecExpandTo32BBlocks<TOut>(slotScr, io_.accUb.template ReinterpretCast<TOut>(), tileRows);
        SyncHard<HardEvent::V_MTE3>(curVMte3);
        const int64_t basePhys = io_.geom.startOffY + static_cast<int64_t>(rowBegin) * io_.geom.incy64;
        DataCopyExtParams cp2D{
            static_cast<uint16_t>(tileRows), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes_),
            0U};
        DataCopyPad(yGm[static_cast<uint64_t>(basePhys)], slotScr, cp2D);
        SetFlag<HardEvent::MTE3_V>(curMte3V);
        mte3Used_[slot] = true;
        deferSlot_ = 1U - slot;
    }

    GEMV_INLINE void StoreTileSmallYFast(
        GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows, bool hasMoreTiles)
    {
        if (io_.tiling.alpha != 1.0F) {
            Muls(io_.accUb, io_.accUb, io_.tiling.alpha, static_cast<int32_t>(tileRows));
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? io_.accUb.template ReinterpretCast<TOut>() : io_.yUb;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(io_.yUb, io_.accUb, tileRows);
        }
        if (io_.geom.incy64 == 1LL) {
            StoreVecUnit<TOut>(yGm, io_.geom.startOffY, rowBegin, tileRows, storeSrc, io_.ev.vMte30, io_.ev.mte3V0);
        } else if (io_.geom.absIncy == 1ULL) {
            StoreVecSmallStride<TOut>(
                yGm, io_.geom.startOffY, io_.geom.incy64, io_.geom.absIncy, rowBegin, tileRows, storeSrc, io_.winOut,
                io_.offUb, io_.storeOffUb, io_.ev.mte2V2, io_.ev.vMte22, io_.ev.vMte30, io_.ev.mte3V0);
        } else {
            StoreSmallStrideBatched(yGm, rowBegin, tileRows, storeSrc);
        }
        if (hasMoreTiles) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void StoreTileResult(GlobalTensor<TOut> yGm, uint32_t rowBegin, uint32_t tileRows, bool hasMoreTiles)
    {
        if constexpr (kStridedYFast) {
            (void)hasMoreTiles;
            StoreTileStridedYFast(yGm, rowBegin, tileRows);
            return;
        } else if constexpr (kHalf64RmwFast) {
            (void)hasMoreTiles;
            LocalTensor<TOut> storeSrc =
                io_.ScaleAddBetaChunkedAndCast(yGm, rowBegin, tileRows, betaZero_, io_.ev.mte2V2, io_.ev.vMte22);
            StoreVec1DRmwHalf64<TOut>(
                yGm, io_.geom.startOffY, rowBegin, tileRows, storeSrc, io_.aInAll.template ReinterpretCast<TOut>(),
                A_IN_BYTES, io_.winOut, io_.ev.mte2V0, io_.ev.mte2V1, io_.ev.vMte30, io_.ev.vMte31, io_.ev.mte3Mte20,
                io_.ev.mte3Mte21);
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
            return;
        } else if constexpr (kSmallYFast) {
            StoreTileSmallYFast(yGm, rowBegin, tileRows, hasMoreTiles);
            return;
        } else {
            LocalTensor<TOut> storeSrc =
                io_.ScaleAddBetaChunkedAndCast(yGm, rowBegin, tileRows, betaZero_, io_.ev.mte2V2, io_.ev.vMte22);
            StoreVecFastBig<TOut>(
                yGm, io_.geom.startOffY, io_.geom.incy64, rowBegin, tileRows, storeSrc, io_.winOut,
                io_.aInAll.template ReinterpretCast<TOut>(), A_IN_BYTES, io_.offUb, io_.storeOffUb, io_.ev.mte2V2,
                io_.ev.vMte22, io_.ev.vMte30, io_.ev.vMte31, io_.ev.mte3V0, io_.ev.mte3V1);
            if (hasMoreTiles) {
                SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
            }
        }
    }

    GEMV_INLINE void ProcessSingleTile(uint64_t tid, bool hasMoreTiles)
    {
        uint32_t b = 0U;
        uint32_t t = 0U;
        DecodeTileId(tid, b, t);
        uint32_t rowBegin = 0U;
        uint32_t rowEnd = 0U;
        ComputeRowAlignedTileBounds(io_.tiling.m, ROW_ALIGN, io_.tiling.tilesPerBatch, t, rowBegin, rowEnd);
        if (rowBegin >= rowEnd) {
            return;
        }
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        bool batchChanged =
            io_.FetchBatchGms(b, ptrBEnd_, ptrContigMode_, aL2Off_, io_.geom.spanA, io_.geom.spanX, aGm, xGm, yGm);
        if constexpr (std::is_same<TIn, float>::value) {
            if (xL2Off_ != 0ULL) {
                xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(io_.ptrCache.xPtr + xL2Off_), io_.geom.spanX);
            }
        }

        const uint32_t tileRows = rowEnd - rowBegin;
        uint32_t rowsAligned = 0U;
        uint32_t colTile = 1U;
        uint32_t mulRows = 0U;
        ComputeTileParams(tileRows, rowsAligned, colTile, mulRows);

        Duplicate(io_.accUb, 0.0F, static_cast<int32_t>(rowsAligned));
        PipeBarrier<PIPE_V>();
        for (uint32_t xStart = 0U; xStart < io_.tiling.n; xStart += N_X_TILE) {
            ProcessXTile(
                aGm, xGm, xStart, rowBegin, tileRows, rowsAligned, colTile, mulRows, hasMoreTiles, batchChanged);
        }
        if constexpr (!kStridedYFast) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
        StoreTileResult(yGm, rowBegin, tileRows, hasMoreTiles);
    }
};

// ============================================================================
// Dedicated Lean Trans=N Small-M Kernel (m <= 16, lda == m, n >= 64)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSmallMKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, true)) {
            return;
        }
        INIT_N_FAST_TBUFS(
            io_, pipe, A_IN_BYTES, SLOT_ELEMS, N_X_TILE, SMALLM_ACC_ELEMS, VEC_F32_ELEMS * sizeof(float),
            VEC_F32_ELEMS * sizeof(float));
        TBuf<TPosition::VECCALC> bufWork;
        InitState(blockIdx, aArray, xArray, yArray, tiling, pipe, bufWork);
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            ProcessBatch(b);
        }
    }

private:
    static constexpr uint32_t SLOT_ELEMS = std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32 : N_SLOT_ELEMS_F16;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t SMALLM_ACC_ELEMS = 256U;
    static constexpr uint32_t SMALLM_WORK_ELEMS = 2048U;
    static constexpr uint32_t SMALLM_DELTA_OFF = 128U;
    static constexpr uint32_t SMALLM_SUMS_OFF = 1024U;

    GemvNFastIo<TIn, TOut> io_;
    LocalTensor<float> deltaUb_;
    LocalTensor<float> row32_;
    LocalTensor<float> sums64_;

    bool betaZero_ = false;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t safeChunk_ = 1U;

    GEMV_INLINE void InitState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bufWork)
    {
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        pipe->InitBuffer(bufWork, SMALLM_WORK_ELEMS * sizeof(float));

        deltaUb_ = io_.accUb[SMALLM_DELTA_OFF];
        LocalTensor<float> workUb = bufWork.Get<float>();
        row32_ = workUb[0U];
        sums64_ = workUb[SMALLM_SUMS_OFF];

        InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, tiling.m, io_.ev.vS, io_.ev.sV);
        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);

        const uint32_t maxColsByA = SafeDivU32(PING_PONG_SLOTS * SLOT_ELEMS, tiling.m);
        const uint32_t maxCols = (maxColsByA < N_X_TILE) ? maxColsByA : N_X_TILE;
        const uint32_t colChunk = (maxCols >= VEC_F32_ELEMS) ? (maxCols & ~VEC_F32_MASK) : maxCols;
        const uint32_t rawSafeChunk = (colChunk < OFF_MAX_ELEMS) ? colChunk : OFF_MAX_ELEMS;
        safeChunk_ = (rawSafeChunk > 0U) ? rawSafeChunk : 1U;
    }

    GEMV_INLINE void AccumulateChunkM1(uint32_t cCnt)
    {
        if constexpr (std::is_same<TIn, float>::value) {
            Mul(row32_, io_.aInAll.template ReinterpretCast<float>(), io_.x32Ub, static_cast<int32_t>(cCnt));
        } else {
            CastToF32<TIn>(io_.a32Ub, io_.aInAll, cCnt);
            Mul(row32_, io_.a32Ub, io_.x32Ub, static_cast<int32_t>(cCnt));
        }
        PipeBarrier<PIPE_V>();
        FoldVecTo64(sums64_, row32_, cCnt);
    }

    GEMV_INLINE void AccumulateChunkMultiM(uint32_t cCnt)
    {
        const uint32_t m = io_.tiling.m;
        BuildLinearByteOffsets(io_.offUb, 0, static_cast<int32_t>(m * sizeof(TIn)), cCnt);
        for (uint32_t r = 0U; r < m; ++r) {
            if constexpr (std::is_same<TIn, float>::value) {
                VecGatherBase<float>(
                    row32_, io_.aInAll.template ReinterpretCast<float>(), io_.offUb, r * sizeof(float), cCnt);
            } else {
                VecGatherBase<TIn>(io_.winIn, io_.aInAll, io_.offUb, r * sizeof(TIn), cCnt);
                CastToF32<TIn>(row32_, io_.winIn, cCnt);
            }
            Mul(row32_, row32_, io_.x32Ub, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            FoldVecTo64(sums64_[r * VEC_F32_ELEMS], row32_, cCnt);
        }
    }

    GEMV_INLINE void ProcessColChunk(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t cStart, uint32_t cCnt)
    {
        const uint32_t m = io_.tiling.m;
        LoadVecFast<TIn>(
            xGm, io_.geom.startOffX, io_.geom.incx64, cStart, cCnt, io_.xInUb, io_.winIn, io_.offUb, io_.ev.mte2V0,
            io_.ev.vMte20);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(io_.x32Ub, io_.xInUb, cCnt);
        }
        CopyFlat1D<TIn>(io_.aInAll, aGm, static_cast<uint64_t>(cStart) * m, cCnt * m);
        SyncHard<HardEvent::MTE2_V>(io_.ev.mte2V0);

        if (m == 1U) {
            AccumulateChunkM1(cCnt);
        } else {
            AccumulateChunkMultiM(cCnt);
        }
        WholeReduceSum(
            deltaUb_, sums64_, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(m), 1, 1,
            static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
        PipeBarrier<PIPE_V>();
        Add(io_.accUb, io_.accUb, deltaUb_, static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();
        SyncHard<HardEvent::V_MTE2>(io_.ev.vMte20);
    }

    GEMV_INLINE void ProcessBatch(uint32_t b)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        (void)io_.FetchBatchGms(b, bEnd_, true, 0ULL, io_.geom.spanA, io_.geom.spanX, aGm, xGm, yGm);

        Duplicate(io_.accUb, 0.0F, static_cast<int32_t>(VEC_F32_ELEMS));
        PipeBarrier<PIPE_V>();
        for (uint32_t cStart = 0U; cStart < io_.tiling.n; cStart += safeChunk_) {
            const uint32_t cCnt = (io_.tiling.n - cStart < safeChunk_) ? (io_.tiling.n - cStart) : safeChunk_;
            ProcessColChunk(aGm, xGm, cStart, cCnt);
        }
        ScaleAddBetaAndCast<TOut>(
            io_.accUb, yGm, io_.geom.startOffY, io_.geom.incy64, 0U, io_.tiling.m, io_.tiling.alpha, io_.tiling.beta,
            betaZero_, io_.yUb, io_.y32Ub, io_.winOut, io_.offUb, io_.ev.mte2V0, io_.ev.vMte20);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? io_.accUb.template ReinterpretCast<TOut>() : io_.yUb;
        StoreVecFast<TOut>(
            yGm, io_.geom.startOffY, io_.geom.incy64, 0U, io_.tiling.m, storeSrc, io_.winOut, io_.offUb, io_.storeOffUb,
            io_.ev.mte2V0, io_.ev.vMte20, io_.ev.vMte30, io_.ev.mte3V0);
    }
};

// ============================================================================
// Dedicated Lean Zero-Gather Phase-Bucket FlatPackN Kernel
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNFlatKernel {
public:
    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        uint32_t blockIdx = 0U;
        if (!CheckCoreValid(tiling, blockIdx, true)) {
            return;
        }
        INIT_N_FAST_TBUFS(
            io_, pipe, A_IN_BYTES, SLOT_ELEMS, N_X_TILE, FLAT_ACC_ELEMS, FLAT_Y_ELEMS * sizeof(float), 0U);
        TBuf<TPosition::VECCALC> bFlatTmp;
        TBuf<TPosition::VECCALC> bBrcb;
        TBuf<TPosition::VECCALC> bFlatOff;
        scr2DUb_ = bStoreOff.template Get<TOut>();
        InitFlatState(blockIdx, aArray, xArray, yArray, tiling, pipe, bFlatTmp, bBrcb, bFlatOff);
        RunFlatBatches();
    }

private:
    static constexpr uint32_t SLOT_ELEMS =
        std::is_same<TIn, float>::value ? N_SLOT_ELEMS_F32_FLAT : N_SLOT_ELEMS_F16_FLAT;
    static constexpr uint32_t A_IN_BYTES = PING_PONG_SLOTS * SLOT_ELEMS * static_cast<uint32_t>(sizeof(TIn));
    static constexpr uint32_t FLAT_ACC_ELEMS = 1792U;
    static constexpr uint32_t FLAT_Y_ELEMS = 256U;
    static constexpr uint32_t FLAT_BUCKET_OFF = 256U;
    static constexpr uint32_t FLAT_TMP_ELEMS = 11968U;
    static constexpr uint32_t FLAT_BRCB_ELEMS = 1024U;
    static constexpr uint32_t FLAT_OFF_ELEMS = 192U;
    static constexpr uint32_t FLAT_MAX_GROUPS = 16U;
    static constexpr uint32_t FLAT_DEFER_MAX_M = 128U;
    static constexpr uint32_t FLAT_DEFER_PP_MAX_M = 64U;
    static constexpr uint32_t FLAT_OUT_ALIGN = AlignElems<TOut>();
    static constexpr uint32_t FLAT_DEFER_PP_SLOT_ELEMS = FLAT_DEFER_PP_MAX_M * FLAT_OUT_ALIGN;
    static constexpr uint32_t BUCKET_FOLD_HALF = 4U;
    static constexpr uint32_t BUCKET_FOLD_QUARTER = 2U;
    static constexpr uint32_t BUCKET_FOLD_REM_COUNT = 3U;
    static constexpr uint32_t BUCKET_FOLD_PAIR_OFF = 5U;
    static constexpr uint64_t FLAT_X_L2_BYPASS_MIN_BYTES = 1048576ULL; // 1 MiB

    GemvNFastIo<TIn, TOut> io_;

    LocalTensor<float> accBucketAll_;
    LocalTensor<float> tmpUb_;
    LocalTensor<float> brcbUb_;
    LocalTensor<TOut> scr2DUb_;
    LocalTensor<uint32_t> linearOffUb_;

    uint32_t lenStride_ = 0U;
    uint32_t grpElems_ = 0U;
    uint32_t maxG_ = 1U;
    uint32_t colTile_ = BLK_F32_ELEMS;
    uint32_t bBegin_ = 0U;
    uint32_t bEnd_ = 0U;
    uint32_t deferSlot_ = 0U;
    uint32_t smallYSpan_ = 0U;
    uint64_t gapYBytes_ = 0ULL;
    uint64_t xL2Off_ = 0ULL;
    bool singleTile_ = false;
    bool defer2DY_ = false;
    bool defer2DPingPong_ = false;
    bool deferSmallY_ = false;
    bool mte3Used_[PING_PONG_SLOTS] = {false, false};
    uint32_t startKArr_[BLK_F32_ELEMS];
    uint32_t dstKArr_[BLK_F32_ELEMS];
    uint32_t shiftKArr_[BLK_F32_ELEMS];

    GEMV_INLINE void InitFlatTables()
    {
        const uint32_t m = io_.tiling.m;
        InitStoreMergeOffsets<TOut>(io_.storeOffUb, io_.geom.incy64, m, io_.ev.vS, io_.ev.sV);
        BuildLinearByteOffsets(linearOffUb_, 0, static_cast<int32_t>(sizeof(float)), m);
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            startKArr_[k] = (k * m) & ~BLK_F32_MASK;
            dstKArr_[k] = k * lenStride_;
            shiftKArr_[k] = (k * m) & BLK_F32_MASK;
        }
    }

    GEMV_INLINE void InitFlatDeferConfig(const GemvBatchedTilingData& tiling)
    {
        const uint32_t m = tiling.m;
        singleTile_ = (tiling.n <= colTile_);
        gapYBytes_ =
            (io_.geom.absIncy > 0ULL) ? ((io_.geom.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        if constexpr (std::is_same<TIn, float>::value) {
            const uint64_t totalXBytes =
                io_.geom.spanX * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(tiling.batchCount);
            xL2Off_ = GetL2BypassOffset(
                io_.geom.absIncx * static_cast<uint64_t>(sizeof(TIn)) > BIG_LOAD_1D_MAX_STEP_BYTES &&
                totalXBytes >= FLAT_X_L2_BYPASS_MIN_BYTES);
        }
        defer2DY_ =
            (io_.geom.absIncy > SMALL_STRIDE_MAX_U64) && (m <= FLAT_DEFER_MAX_M) && (gapYBytes_ <= UINT32_MAX_U64);
        defer2DPingPong_ = defer2DY_ && (m <= FLAT_DEFER_PP_MAX_M);
        smallYSpan_ = (io_.geom.absIncy <= SMALL_STRIDE_MAX_U64 && m > 0U) ?
                          static_cast<uint32_t>(static_cast<uint64_t>(m - 1U) * io_.geom.absIncy + 1ULL) :
                          0U;
        deferSmallY_ = (io_.geom.absIncy >= SMALL_STRIDE_MIN_U64) && (io_.geom.absIncy <= SMALL_STRIDE_MAX_U64) &&
                       (smallYSpan_ > 0U) && (smallYSpan_ <= GM_WIN_MAX_SPAN);
        mte3Used_[0U] = false;
        mte3Used_[1U] = false;
        deferSlot_ = 0U;
    }

    GEMV_INLINE void InitFlatState(
        uint32_t blockIdx, GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling,
        TPipe* pipe, TBuf<TPosition::VECCALC>& bFlatTmp, TBuf<TPosition::VECCALC>& bBrcb,
        TBuf<TPosition::VECCALC>& bFlatOff)
    {
        const uint32_t m = tiling.m;
        lenStride_ = AlignUpU32(m + BLK_F32_MASK, BLK_F32_ELEMS);
        grpElems_ = BLK_F32_ELEMS * lenStride_;
        const uint32_t byTmp = SafeDivU32(FLAT_TMP_ELEMS, grpElems_);
        const uint32_t bySlot = SafeDivU32(SLOT_ELEMS - VEC_F32_ELEMS, BLK_F32_ELEMS * m);
        const uint32_t byN = (tiling.n + BLK_F32_MASK) / BLK_F32_ELEMS;
        uint32_t gCap = (byTmp < bySlot) ? byTmp : bySlot;
        gCap = (gCap < byN) ? gCap : byN;
        gCap = (gCap < FLAT_MAX_GROUPS) ? gCap : FLAT_MAX_GROUPS;
        maxG_ = (gCap > 0U) ? gCap : 1U;
        colTile_ = maxG_ * BLK_F32_ELEMS;

        io_.InitBase(aArray, xArray, yArray, tiling, pipe);
        io_.ev.InitPingPongExtra(pipe);
        io_.ev.InitStreamMte3(pipe);
        pipe->InitBuffer(bFlatTmp, FLAT_TMP_ELEMS * sizeof(float));
        pipe->InitBuffer(bBrcb, FLAT_BRCB_ELEMS * sizeof(float));
        pipe->InitBuffer(bFlatOff, FLAT_OFF_ELEMS * sizeof(uint32_t));

        accBucketAll_ = io_.accUb[FLAT_BUCKET_OFF];
        tmpUb_ = bFlatTmp.Get<float>();
        brcbUb_ = bBrcb.Get<float>();
        linearOffUb_ = bFlatOff.Get<uint32_t>();
        InitFlatTables();

        ComputeBatchRange(blockIdx, tiling.batchCount, tiling.usedCoreNum, bBegin_, bEnd_);
        InitFlatDeferConfig(tiling);
    }

    GEMV_INLINE void RunPhaseMulSlice(
        LocalTensor<float> aCur, uint32_t sliceOff, uint64_t mask, uint8_t gReps, bool isFirstTile)
    {
        // Each broadcast group holds eight consecutive X values in separate 32-byte blocks.
        const BinaryRepeatParams mulParams(
            1U, 1U, 0U, static_cast<uint8_t>(lenStride_), static_cast<uint8_t>(io_.tiling.m),
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        const uint32_t m = io_.tiling.m;
        if (isFirstTile) {
            for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                if (sliceOff > 0U && shiftKArr_[k] + m <= sliceOff) {
                    continue;
                }
                Mul(tmpUb_[dstKArr_[k] + sliceOff], aCur[startKArr_[k] + sliceOff], brcbUb_[k * BLK_F32_ELEMS], mask,
                    gReps, mulParams);
            }
            return;
        }
        for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
            if (sliceOff > 0U && shiftKArr_[k] + m <= sliceOff) {
                continue;
            }
            MulAddDst(
                tmpUb_[dstKArr_[k] + sliceOff], aCur[startKArr_[k] + sliceOff], brcbUb_[k * BLK_F32_ELEMS], mask, gReps,
                mulParams);
        }
    }

    GEMV_INLINE void AccumulatePhaseBuckets(LocalTensor<float> aCur, uint32_t curG, bool isFirstTile)
    {
        const uint8_t gReps = static_cast<uint8_t>(curG);
        for (uint32_t sliceOff = 0U; sliceOff < lenStride_; sliceOff += VEC_F32_ELEMS) {
            const uint32_t rem = lenStride_ - sliceOff;
            const uint64_t mask =
                (rem < VEC_F32_ELEMS) ? static_cast<uint64_t>(rem) : static_cast<uint64_t>(VEC_F32_ELEMS);
            RunPhaseMulSlice(aCur, sliceOff, mask, gReps, isFirstTile);
        }
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE void PrefetchNextFlatColTile(
        GlobalTensor<TIn> aGm, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t nextOff, uint32_t nextSlot)
    {
        const uint32_t m = io_.tiling.m;
        const uint32_t nextCols = (xCnt - nextOff < colTile_) ? (xCnt - nextOff) : colTile_;
        if (cOff >= colTile_) {
            WaitFlag<HardEvent::V_MTE2>((nextSlot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21);
        }
        CopyFlat1D<TIn>(
            io_.aInAll[nextSlot * SLOT_ELEMS], aGm, static_cast<uint64_t>(xStart + nextOff) * m, nextCols * m);
        SetFlag<HardEvent::MTE2_V>((nextSlot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1);
    }

    GEMV_INLINE void ProcessColTile(
        GlobalTensor<TIn> aGm, uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t& slot)
    {
        const uint32_t m = io_.tiling.m;
        const uint32_t cCnt = (xCnt - cOff < colTile_) ? (xCnt - cOff) : colTile_;
        const uint32_t nextOff = cOff + colTile_;
        const uint32_t nextSlot = 1U - slot;
        const event_t curMte2V = (slot == 0U) ? io_.ev.mte2V0 : io_.ev.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? io_.ev.vMte20 : io_.ev.vMte21;

        if (nextOff < xCnt) {
            PrefetchNextFlatColTile(aGm, xStart, xCnt, cOff, nextOff, nextSlot);
        }

        const uint32_t curG = (cCnt + BLK_F32_MASK) / BLK_F32_ELEMS;
        Brcb(
            brcbUb_, io_.x32Ub[cOff], static_cast<uint8_t>(curG),
            BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = io_.aInAll[slot * SLOT_ELEMS];
        LocalTensor<float> aCur =
            std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : io_.a32Ub;
        const uint32_t validElems = cCnt * m;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, validElems);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile_ < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        if ((cCnt & BLK_F32_MASK) != 0U) {
            ZeroTailFloats(aCur, validElems, AlignUpU32(curG * BLK_F32_ELEMS * m + VEC_F32_ELEMS, VEC_F32_ELEMS));
        }
        AccumulatePhaseBuckets(aCur, curG, (xStart == 0U && cOff == 0U));
        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile_ < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
        }
        slot = nextSlot;
    }

    GEMV_INLINE void ProcessXTile(GlobalTensor<TIn> aGm, GlobalTensor<TIn> xGm, uint32_t xStart)
    {
        const uint32_t m = io_.tiling.m;
        const uint32_t xCnt = (io_.tiling.n - xStart < N_X_TILE) ? (io_.tiling.n - xStart) : N_X_TILE;
        const uint32_t firstCols = (xCnt < colTile_) ? xCnt : colTile_;
        CopyFlat1D<TIn>(io_.aInAll[0U], aGm, static_cast<uint64_t>(xStart) * m, firstCols * m);
        SetFlag<HardEvent::MTE2_V>(io_.ev.mte2V0);
        LoadVecFast<TIn>(
            xGm, io_.geom.startOffX, io_.geom.incx64, xStart, xCnt, io_.xInUb, io_.winIn, io_.offUb, io_.ev.mte2V2,
            io_.ev.vMte22);
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(io_.x32Ub, io_.xInUb, xCnt);
        }
        const uint32_t xPadEnd = AlignUpU32(xCnt, BLK_F32_ELEMS);
        if (xCnt < xPadEnd) {
            ZeroTailFloats(io_.x32Ub, xCnt, AlignUpU32(xCnt, VEC_F32_ELEMS));
        }
        uint32_t slot = 0U;
        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile_) {
            ProcessColTile(aGm, xStart, xCnt, cOff, slot);
        }
        if (xStart + N_X_TILE < io_.tiling.n) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void MergePhaseBucketsAndStore(GlobalTensor<TOut> yGm, bool hasMoreBatches)
    {
        const uint32_t m = io_.tiling.m;
        int64_t smallBasePhys = 0LL;
        DataCopyExtParams cpSmallSpan{1U, static_cast<uint32_t>(smallYSpan_ * sizeof(TOut)), 0U, 0U, 0U};
        if (deferSmallY_) {
            // Prefetch the small-stride y GM window in parallel with bucket reduction.
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
            smallBasePhys = CalcStridedBasePhys(io_.geom.startOffY, io_.geom.incy64, 0U, m);
            DataCopyPadExtParams<TOut> noPad{false, 0U, 0U, static_cast<TOut>(0.0F)};
            DataCopyPad(io_.winOut[GM_WIN_BASE], yGm[static_cast<uint64_t>(smallBasePhys)], cpSmallSpan, noPad);
            SetFlag<HardEvent::MTE2_V>(io_.ev.mte2V2);
        }
        TreeReduceCols(tmpUb_, singleTile_ ? ((io_.tiling.n + BLK_F32_MASK) / BLK_F32_ELEMS) : maxG_, grpElems_);
        if (deferSmallY_ && mte3Used_[0U]) {
            WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
            mte3Used_[0U] = false;
        }

        for (uint32_t k = 1U; k < BLK_F32_ELEMS; ++k) {
            Gather(
                accBucketAll_[k * lenStride_], tmpUb_[k * lenStride_], linearOffUb_,
                shiftKArr_[k] * static_cast<uint32_t>(sizeof(float)), m);
        }
        PipeBarrier<PIPE_V>();
        Add(accBucketAll_[0U], tmpUb_[0U], accBucketAll_[BUCKET_FOLD_HALF * lenStride_], static_cast<int32_t>(m));
        Add(accBucketAll_[lenStride_], accBucketAll_[lenStride_], accBucketAll_[BUCKET_FOLD_PAIR_OFF * lenStride_],
            static_cast<int32_t>(BUCKET_FOLD_REM_COUNT * lenStride_));
        PipeBarrier<PIPE_V>();
        Add(accBucketAll_[0U], accBucketAll_[0U], accBucketAll_[BUCKET_FOLD_QUARTER * lenStride_],
            static_cast<int32_t>(BUCKET_FOLD_QUARTER * lenStride_));
        PipeBarrier<PIPE_V>();
        Add(io_.accUb, accBucketAll_[0U], accBucketAll_[lenStride_], static_cast<int32_t>(m));
        PipeBarrier<PIPE_V>();

        if (io_.tiling.alpha != 1.0F) {
            Muls(io_.accUb, io_.accUb, io_.tiling.alpha, static_cast<int32_t>(m));
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? io_.accUb.template ReinterpretCast<TOut>() : io_.yUb;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(io_.yUb, io_.accUb, m);
        }
        StoreFlatResult(yGm, storeSrc, smallBasePhys, cpSmallSpan, hasMoreBatches);
    }

    GEMV_INLINE void StoreFlatDefer2D(GlobalTensor<TOut> yGm, LocalTensor<TOut> storeSrc)
    {
        const uint32_t m = io_.tiling.m;
        const uint32_t slot = defer2DPingPong_ ? deferSlot_ : 0U;
        const event_t curVMte3 = (slot == 0U) ? io_.ev.vMte30 : io_.ev.vMte31;
        const event_t curMte3V = (slot == 0U) ? io_.ev.mte3V0 : io_.ev.mte3V1;
        if (mte3Used_[slot]) {
            WaitFlag<HardEvent::MTE3_V>(curMte3V);
        }
        LocalTensor<TOut> slotScr = scr2DUb_[slot * FLAT_DEFER_PP_SLOT_ELEMS];
        if (io_.geom.incy64 > 0LL) {
            VecExpandTo32BBlocks<TOut>(slotScr, storeSrc, m);
        } else {
            ReverseCopyToUb<TOut>(io_.winOut, storeSrc, io_.offUb, m);
            VecExpandTo32BBlocks<TOut>(slotScr, io_.winOut, m);
        }
        SyncHard<HardEvent::V_MTE3>(curVMte3);
        const int64_t basePhys2D = CalcStridedBasePhys(io_.geom.startOffY, io_.geom.incy64, 0U, m);
        DataCopyExtParams cp2D{
            static_cast<uint16_t>(m), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes_), 0U};
        DataCopyPad(yGm[static_cast<uint64_t>(basePhys2D)], slotScr, cp2D);
        SetFlag<HardEvent::MTE3_V>(curMte3V);
        mte3Used_[slot] = true;
        if (defer2DPingPong_) {
            deferSlot_ = 1U - slot;
        }
    }

    GEMV_INLINE void StoreFlatResult(
        GlobalTensor<TOut> yGm, LocalTensor<TOut> storeSrc, int64_t smallBasePhys, DataCopyExtParams cpSmallSpan,
        bool hasMoreBatches)
    {
        const uint32_t m = io_.tiling.m;
        if (deferSmallY_) {
            if (io_.geom.incy64 > 0LL) {
                BitExactCopyUb<TOut>(io_.winOut, storeSrc, m);
            } else {
                ReverseCopyToUb<TOut>(io_.winOut, storeSrc, io_.offUb, m);
            }
            WaitFlag<HardEvent::MTE2_V>(io_.ev.mte2V2);
            LocalTensor<TOut> mergedOut = accBucketAll_.template ReinterpretCast<TOut>();
            VecGather<TOut>(mergedOut, io_.winOut, io_.storeOffUb, smallYSpan_);
            SyncHard<HardEvent::V_MTE3>(io_.ev.vMte30);
            DataCopyPad(yGm[static_cast<uint64_t>(smallBasePhys)], mergedOut, cpSmallSpan);
            SetFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
            mte3Used_[0U] = true;
        } else if (defer2DY_) {
            StoreFlatDefer2D(yGm, storeSrc);
        } else {
            StoreVecUnit<TOut>(yGm, io_.geom.startOffY, 0U, m, storeSrc, io_.ev.vMte30, io_.ev.mte3V0);
        }
        if (hasMoreBatches) {
            SyncHard<HardEvent::V_MTE2>(io_.ev.vMte22);
        }
    }

    GEMV_INLINE void ProcessBatch(uint32_t b, bool hasMoreBatches)
    {
        GlobalTensor<TIn> aGm;
        GlobalTensor<TIn> xGm;
        GlobalTensor<TOut> yGm;
        (void)io_.FetchBatchGms(b, bEnd_, true, 0ULL, io_.geom.spanA, io_.geom.spanX, aGm, xGm, yGm);
        if constexpr (std::is_same<TIn, float>::value) {
            if (xL2Off_ != 0ULL) {
                xGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(io_.ptrCache.xPtr + xL2Off_), io_.geom.spanX);
            }
        }

        for (uint32_t xStart = 0U; xStart < io_.tiling.n; xStart += N_X_TILE) {
            ProcessXTile(aGm, xGm, xStart);
        }
        MergePhaseBucketsAndStore(yGm, hasMoreBatches);
    }

    GEMV_INLINE void RunFlatBatches()
    {
        for (uint32_t b = bBegin_; b < bEnd_; ++b) {
            ProcessBatch(b, (b + 1U < bEnd_));
        }
        if (mte3Used_[0U]) {
            WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V0);
        }
        if (mte3Used_[1U]) {
            WaitFlag<HardEvent::MTE3_V>(io_.ev.mte3V1);
        }
    }
};

// ============================================================================
// Ultra-Lean Zero-TPipe 3-Slot Ring FlatPack Kernel for 16-bit Trans=N Strided (m<=64, n<=64, beta==0)
// - Loads BOTH A (m*n*2B) and strided X (spanX*2B) in ONE 1D contiguous burst each
// - 8-phase FlatPack vmul + tree vadd + vgather unshift + async ping-pong MTE3
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedN64StridedRawKernel {
public:
    GEMV_INLINE static void Process(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            const uint32_t usedCoreNum = tiling.usedCoreNum;
            const uint32_t m = tiling.m;
            const uint32_t n = tiling.n;
            if (bid >= usedCoreNum || usedCoreNum == 0U || m == 0U || m > kMaxM || n == 0U || n > kMaxN ||
                tiling.batchCount == 0U) {
                return;
            }
            uint32_t bBegin = 0U;
            uint32_t bEnd = 0U;
            ComputeBatchRange(bid, tiling.batchCount, usedCoreNum, bBegin, bEnd);
            if (bBegin >= bEnd) {
                return;
            }

            N64RunCfg cfg;
            InitN64Config(tiling, cfg);

            const event_t mEv[kRingSlots] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
            const event_t yEv[PING_PONG_SLOTS] = {EVENT_ID5, EVENT_ID6};
            bool yUsed[PING_PONG_SLOTS] = {false, false};
            uint32_t ySlot = 0U;

            for (uint32_t bChunk = bBegin; bChunk < bEnd; bChunk += kPtrChunk) {
                const uint32_t cnt = (bEnd - bChunk < kPtrChunk) ? (bEnd - bChunk) : kPtrChunk;
                LoadPtrChunk(aArray, xArray, yArray, bChunk, bBegin, cnt);
                RunPtrChunkBatches(cnt, cfg, mEv, yEv, yUsed, ySlot);
            }

            if (yUsed[0U]) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[0U]);
            }
            if (yUsed[1U]) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[1U]);
            }
        }
    }

private:
    static constexpr uint32_t kMaxM = 64U;
    static constexpr uint32_t kMaxN = 64U;
    static constexpr uint32_t kMaxLenStride = 72U;
    static constexpr uint32_t kMaxGroups = 8U;
    static constexpr uint32_t kRingSlots = 3U;
    static constexpr uint32_t kPreQueue = kRingSlots - 1U;
    static constexpr uint32_t kPtrChunk = 64U;
    static constexpr uint32_t kMaxXSpanBytes = 16640U;
    static constexpr uint32_t kBucketFoldHalf = 4U;
    static constexpr uint32_t kBucketFoldRem = 3U;
    static constexpr uint32_t kBucketFoldPairOff = 5U;
    static constexpr uintptr_t kA32TailPadElems = 576U;
    static constexpr uint8_t kVecRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
    static constexpr uint8_t kHalfRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE / PAIR_FACTOR);
    static constexpr uint64_t kMaskAll = 0xFFFFFFFFFFFFFFFFULL;

    static constexpr uintptr_t kTmpBytes =
        static_cast<uintptr_t>(kMaxGroups) * BLK_F32_ELEMS * kMaxLenStride * F32_BYTES;           // 18,432 B
    static constexpr uintptr_t kXScrSlotBytes = static_cast<uintptr_t>(kMaxXSpanBytes);           // 16,640 B
    static constexpr uintptr_t kAInSlotBytes = static_cast<uintptr_t>(kMaxN) * kMaxM * F16_BYTES; // 8,192 B
    static constexpr uintptr_t kA32Bytes = (static_cast<uintptr_t>(kMaxN) * kMaxM + kA32TailPadElems) * F32_BYTES;
    static constexpr uintptr_t kYScrSlotBytes = static_cast<uintptr_t>(kMaxM) * ALIGN_BYTES;
    static constexpr uintptr_t kPtrChunkBytes = static_cast<uintptr_t>(kPtrChunk) * sizeof(uint64_t);

    // kUbTmp (0..18,432) and all 3 kUbXScr slots (18,432 / 35,072 / 51,712) stay strictly < 65,536 B for vgather.
    static constexpr uintptr_t kUbTmp = 0U;
    static constexpr uintptr_t kUbXScr = kUbTmp + kTmpBytes;
    static constexpr uintptr_t kUbAIn = kUbXScr + kRingSlots * kXScrSlotBytes;
    static constexpr uintptr_t kUbA32 = kUbAIn + kRingSlots * kAInSlotBytes;
    static constexpr uintptr_t kUbAccBkt = kUbA32 + kA32Bytes;
    static constexpr uintptr_t kUbXIn = kUbAccBkt + static_cast<uintptr_t>(BLK_F32_ELEMS) * kMaxM * F32_BYTES;
    static constexpr uintptr_t kUbX32 = kUbXIn + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbBrcb = kUbX32 + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbOffX = kUbBrcb + static_cast<uintptr_t>(kMaxN) * ALIGN_BYTES;
    static constexpr uintptr_t kUbOffLin = kUbOffX + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbYUb = kUbOffLin + static_cast<uintptr_t>(kMaxM) * F32_BYTES;
    static constexpr uintptr_t kUbYScr = kUbYUb + static_cast<uintptr_t>(kMaxM) * F32_BYTES;
    static constexpr uintptr_t kUbAPtrs = kUbYScr + PING_PONG_SLOTS * kYScrSlotBytes;
    static constexpr uintptr_t kUbXPtrs = kUbAPtrs + kPtrChunkBytes;
    static constexpr uintptr_t kUbYPtrs = kUbXPtrs + kPtrChunkBytes;

    struct N64RunCfg {
        uint32_t m = 0U;
        uint32_t n = 0U;
        uint32_t lenStride = 0U;
        uint32_t nGroups = 0U;
        uint32_t aTotalElems = 0U;
        uint32_t aTotalBytes = 0U;
        uint32_t aCastReps = 0U;
        uint32_t xSpanBytes = 0U;
        uint32_t yGapBytes = 0U;
        uint64_t mMask = 0ULL;
        uint64_t nMask = 0ULL;
        uint8_t brcbXReps = 0U;
        uint8_t brcbYReps = 0U;
        float alpha = 1.0F;
        uint32_t startK[BLK_F32_ELEMS];
        uint32_t shiftK[BLK_F32_ELEMS];
    };

    template <typename T>
    GEMV_INLINE static __ubuf__ T* UbPtr(uintptr_t byteOff)
    {
        return reinterpret_cast<__ubuf__ T*>(byteOff);
    }

    GEMV_INLINE static void InitN64Config(const GemvBatchedTilingData& tiling, N64RunCfg& cfg)
    {
        if ASCEND_IS_AIV {
            cfg.m = tiling.m;
            cfg.n = tiling.n;
            const uint32_t incxBytes = static_cast<uint32_t>(tiling.incx) * F16_BYTES;
            __ubuf__ uint32_t* offX = UbPtr<uint32_t>(kUbOffX);
#pragma clang loop unroll(disable)
            for (uint32_t c = 0U; c < cfg.n; ++c) {
                offX[c] = c * incxBytes;
            }
            __ubuf__ uint32_t* offLin = UbPtr<uint32_t>(kUbOffLin);
#pragma clang loop unroll(disable)
            for (uint32_t r = 0U; r < cfg.m; ++r) {
                offLin[r] = r * F32_BYTES;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);

            cfg.lenStride = AlignUpU32(cfg.m + BLK_F32_MASK, BLK_F32_ELEMS);
            cfg.nGroups = (cfg.n + BLK_F32_MASK) / BLK_F32_ELEMS;
            cfg.aTotalElems = cfg.n * cfg.m;
            cfg.aTotalBytes = cfg.aTotalElems * F16_BYTES;
            cfg.aCastReps = (cfg.aTotalElems + VEC_F32_MASK) / VEC_F32_ELEMS;
            cfg.xSpanBytes = (1U + (cfg.n - 1U) * static_cast<uint32_t>(tiling.incx)) * F16_BYTES;
            const uint64_t yGap64 = (static_cast<uint64_t>(tiling.incy) - 1ULL) * static_cast<uint64_t>(sizeof(TOut));
            cfg.yGapBytes = static_cast<uint32_t>(yGap64);
            cfg.mMask = (cfg.m == kMaxM) ? kMaskAll : ((1ULL << cfg.m) - 1ULL);
            cfg.nMask = (cfg.n == kMaxN) ? kMaskAll : ((1ULL << cfg.n) - 1ULL);
            cfg.brcbXReps = static_cast<uint8_t>(cfg.nGroups);
            cfg.brcbYReps = static_cast<uint8_t>((cfg.m + BLK_F32_MASK) / BLK_F32_ELEMS);
            cfg.alpha = tiling.alpha;
            for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                cfg.startK[k] = (k * cfg.m) & ~BLK_F32_MASK;
                cfg.shiftK[k] = (k * cfg.m) & BLK_F32_MASK;
            }
        }
    }

    GEMV_INLINE static void LoadPtrChunk(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t bChunk, uint32_t bBegin, uint32_t cnt)
    {
        if ASCEND_IS_AIV {
            const uint32_t ptrBytes = cnt * static_cast<uint32_t>(sizeof(uint64_t));
            if (bChunk > bBegin) {
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
            }
            copy_gm_to_ubuf_align_b16(
                UbPtr<void>(kUbAPtrs), reinterpret_cast<__gm__ uint64_t*>(aArray) + bChunk, 0, 1, ptrBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b16(
                UbPtr<void>(kUbXPtrs), reinterpret_cast<__gm__ uint64_t*>(xArray) + bChunk, 0, 1, ptrBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b16(
                UbPtr<void>(kUbYPtrs), reinterpret_cast<__gm__ uint64_t*>(yArray) + bChunk, 0, 1, ptrBytes, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        }
    }

    GEMV_INLINE static void RunPtrChunkBatches(
        uint32_t cnt, const N64RunCfg& cfg, const event_t mEv[kRingSlots], const event_t yEv[PING_PONG_SLOTS],
        bool yUsed[PING_PONG_SLOTS], uint32_t& ySlot)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* aPtr = UbPtr<uint64_t>(kUbAPtrs);
            __ubuf__ uint64_t* xPtr = UbPtr<uint64_t>(kUbXPtrs);
            __ubuf__ uint64_t* yPtr = UbPtr<uint64_t>(kUbYPtrs);

#pragma clang loop unroll(disable)
            for (uint32_t p = 0U; p < kPreQueue && p < cnt; ++p) {
                IssueBatchMte(p, p, cfg.aTotalBytes, cfg.xSpanBytes, aPtr, xPtr);
                set_flag(PIPE_MTE2, PIPE_V, mEv[p]);
            }

            uint32_t sl = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uint32_t slNext = (sl + 1U == kRingSlots) ? 0U : (sl + 1U);
                const uint32_t slPre =
                    (sl + kPreQueue >= kRingSlots) ? (sl + kPreQueue - kRingSlots) : (sl + kPreQueue);
                if (i + kPreQueue < cnt) {
                    if (i >= 1U) {
                        wait_flag(PIPE_V, PIPE_MTE2, mEv[slPre]);
                    }
                    IssueBatchMte(slPre, i + kPreQueue, cfg.aTotalBytes, cfg.xSpanBytes, aPtr, xPtr);
                    set_flag(PIPE_MTE2, PIPE_V, mEv[slPre]);
                }

                wait_flag(PIPE_MTE2, PIPE_V, mEv[sl]);
                ComputeAndStoreBatch(sl, cfg, yPtr[i], mEv[sl], yEv, yUsed, ySlot);
                sl = slNext;
            }

            const uint32_t drainCnt = (cnt < kRingSlots) ? cnt : kRingSlots;
#pragma clang loop unroll(disable)
            for (uint32_t d = 1U; d <= drainCnt; ++d) {
                const uint32_t dsl = (cnt - d) % kRingSlots;
                wait_flag(PIPE_V, PIPE_MTE2, mEv[dsl]);
            }
        }
    }

    GEMV_INLINE static void CastInToF32(__ubuf__ float* dst, __ubuf__ TIn* src, uint8_t reps)
    {
        if ASCEND_IS_AIV {
            if constexpr (std::is_same<TIn, half>::value) {
                vconv_f162f32(dst, src, reps, 1, 1, kVecRepBlks, kHalfRepBlks);
            } else {
                vconv_bf162f32(dst, src, reps, 1, 1, kVecRepBlks, kHalfRepBlks);
            }
        }
    }

    GEMV_INLINE static void IssueBatchMte(
        uint32_t sl, uint32_t localIdx, uint32_t aTotalBytes, uint32_t xSpanBytes, __ubuf__ uint64_t* aPtr,
        __ubuf__ uint64_t* xPtr)
    {
        if ASCEND_IS_AIV {
            const uintptr_t xUb = kUbXScr + static_cast<uintptr_t>(sl) * kXScrSlotBytes;
            const uintptr_t aUb = kUbAIn + static_cast<uintptr_t>(sl) * kAInSlotBytes;
            copy_gm_to_ubuf_align_b16(
                UbPtr<void>(xUb), reinterpret_cast<__gm__ void*>(xPtr[localIdx]), 0, 1, xSpanBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b16(
                UbPtr<void>(aUb), reinterpret_cast<__gm__ void*>(aPtr[localIdx]), 0, 1, aTotalBytes, 0, 0, 0, 0);
        }
    }

    GEMV_INLINE static void LoadCastXAndA(uint32_t sl, const N64RunCfg& cfg, event_t mEv)
    {
        if ASCEND_IS_AIV {
            __ubuf__ TIn* aIn = UbPtr<TIn>(kUbAIn + static_cast<uintptr_t>(sl) * kAInSlotBytes);
            __ubuf__ TIn* xIn = UbPtr<TIn>(kUbXIn);
            __ubuf__ float* a32 = UbPtr<float>(kUbA32);
            __ubuf__ float* x32 = UbPtr<float>(kUbX32);
            const uint32_t xScrBase = static_cast<uint32_t>(kUbXScr + static_cast<uintptr_t>(sl) * kXScrSlotBytes);

            set_mask_norm();
            set_vector_mask(0ULL, kMaskAll);
            vector_dup(x32, 0.0F, 1, 1, 1, kVecRepBlks, 0);
            set_vector_mask(0ULL, cfg.nMask);
            vgather(reinterpret_cast<__ubuf__ uint16_t*>(xIn), UbPtr<uint32_t>(kUbOffX), xScrBase, kVecRepBlks, 1);
            pipe_barrier(PIPE_V);
            CastInToF32(x32, xIn, 1U);
            set_vector_mask(0ULL, kMaskAll);
            CastInToF32(a32, aIn, static_cast<uint8_t>(cfg.aCastReps));
            set_flag(PIPE_V, PIPE_MTE2, mEv);
            if ((cfg.n & BLK_F32_MASK) != 0U) {
                const uint32_t padEnd = AlignUpU32(cfg.nGroups * BLK_F32_ELEMS * cfg.m + VEC_F32_ELEMS, VEC_F32_ELEMS);
                const uint32_t zeroStart = cfg.aTotalElems & ~VEC_F32_MASK;
                const uint32_t tailInVec = cfg.aTotalElems & VEC_F32_MASK;
                pipe_barrier(PIPE_V);
                if (tailInVec != 0U) {
                    set_vector_mask(0ULL, (~0ULL) << tailInVec);
                    vector_dup(a32 + zeroStart, 0.0F, 1, 1, 1, kVecRepBlks, 0);
                }
                const uint32_t fullStart = AlignUpU32(cfg.aTotalElems, VEC_F32_ELEMS);
                if (fullStart < padEnd) {
                    set_vector_mask(0ULL, kMaskAll);
                    vector_dup(
                        a32 + fullStart, 0.0F, static_cast<uint8_t>((padEnd - fullStart) / VEC_F32_ELEMS), 1, 1,
                        kVecRepBlks, 0);
                }
            }
            pipe_barrier(PIPE_V);

            set_vector_mask(kMaskAll, kMaskAll);
            vbrcb(UbPtr<uint32_t>(kUbBrcb), UbPtr<uint32_t>(kUbX32), 1, kVecRepBlks, cfg.brcbXReps);
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void MulAndTreeReduceGroups(const N64RunCfg& cfg)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* a32 = UbPtr<float>(kUbA32);
            __ubuf__ float* tmp = UbPtr<float>(kUbTmp);
            __ubuf__ float* brcb = UbPtr<float>(kUbBrcb);

            const uint8_t gReps = static_cast<uint8_t>(cfg.nGroups);
            const uint8_t dstRep = static_cast<uint8_t>(cfg.lenStride);
            const uint8_t src0Rep = static_cast<uint8_t>(cfg.m);
            const uint64_t slice0Mask = (cfg.lenStride >= VEC_F32_ELEMS) ? kMaskAll : ((1ULL << cfg.lenStride) - 1ULL);
            set_vector_mask(0ULL, slice0Mask);
            for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                vmul(
                    tmp + k * cfg.lenStride, a32 + cfg.startK[k], brcb + k * BLK_F32_ELEMS, gReps, 1, 1, 0, dstRep,
                    src0Rep, kVecRepBlks);
            }
            if (cfg.lenStride > VEC_F32_ELEMS) {
                const uint64_t slice1Mask = (1ULL << (cfg.lenStride - VEC_F32_ELEMS)) - 1ULL;
                set_vector_mask(0ULL, slice1Mask);
                for (uint32_t k = 0U; k < BLK_F32_ELEMS; ++k) {
                    if (cfg.shiftK[k] + cfg.m > VEC_F32_ELEMS) {
                        vmul(
                            tmp + k * cfg.lenStride + VEC_F32_ELEMS, a32 + cfg.startK[k] + VEC_F32_ELEMS,
                            brcb + k * BLK_F32_ELEMS, gReps, 1, 1, 0, dstRep, src0Rep, kVecRepBlks);
                    }
                }
            }
            pipe_barrier(PIPE_V);

            const uint32_t grpElems = BLK_F32_ELEMS * cfg.lenStride;
            uint32_t active = cfg.nGroups;
            set_vector_mask(0ULL, kMaskAll);
            while (active > 1U) {
                const uint32_t halfCnt = (active + 1U) >> 1U;
                const uint32_t fold = active - halfCnt;
                const uint8_t addReps = static_cast<uint8_t>((fold * grpElems + VEC_F32_MASK) / VEC_F32_ELEMS);
                vadd(tmp, tmp, tmp + halfCnt * grpElems, addReps, 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
                pipe_barrier(PIPE_V);
                active = halfCnt;
            }
        }
    }

    GEMV_INLINE static void GatherAndFoldBuckets(const N64RunCfg& cfg)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* tmp = UbPtr<float>(kUbTmp);
            __ubuf__ float* accBkt = UbPtr<float>(kUbAccBkt);

            set_vector_mask(0ULL, cfg.mMask);
            for (uint32_t k = 1U; k < BLK_F32_ELEMS; ++k) {
                const uint32_t srcBase =
                    static_cast<uint32_t>(kUbTmp + (k * cfg.lenStride + cfg.shiftK[k]) * F32_BYTES);
                vgather(
                    reinterpret_cast<__ubuf__ uint32_t*>(accBkt + k * kMaxM), UbPtr<uint32_t>(kUbOffLin), srcBase,
                    kVecRepBlks, 1);
            }
            pipe_barrier(PIPE_V);

            vadd(accBkt, tmp, accBkt + kBucketFoldHalf * kMaxM, 1, 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
            vadd(
                accBkt + kMaxM, accBkt + kMaxM, accBkt + kBucketFoldPairOff * kMaxM,
                static_cast<uint8_t>(kBucketFoldRem), 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
            pipe_barrier(PIPE_V);
            vadd(
                accBkt, accBkt, accBkt + PAIR_FACTOR * kMaxM, static_cast<uint8_t>(PAIR_FACTOR), 1, 1, 1, kVecRepBlks,
                kVecRepBlks, kVecRepBlks);
            pipe_barrier(PIPE_V);
            vadd(accBkt, accBkt, accBkt + kMaxM, 1, 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
            pipe_barrier(PIPE_V);
            if (cfg.alpha != 1.0F) {
                float alphaVal = cfg.alpha;
                vmuls(accBkt, accBkt, alphaVal, 1, 1, 1, kVecRepBlks, kVecRepBlks);
                pipe_barrier(PIPE_V);
            }
        }
    }

    GEMV_INLINE static void ExpandAndStoreY(
        const N64RunCfg& cfg, uint64_t yAddr, const event_t yEv[PING_PONG_SLOTS], bool yUsed[PING_PONG_SLOTS],
        uint32_t& ySlot)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* accBkt = UbPtr<float>(kUbAccBkt);
            const uint32_t curYSlot = ySlot;
            if (yUsed[curYSlot]) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[curYSlot]);
                yUsed[curYSlot] = false;
            }
            const uintptr_t yScrSlot = kUbYScr + static_cast<uintptr_t>(curYSlot) * kYScrSlotBytes;
            if constexpr (std::is_same<TOut, float>::value) {
                set_vector_mask(kMaskAll, kMaskAll);
                vbrcb(UbPtr<uint32_t>(yScrSlot), UbPtr<uint32_t>(kUbAccBkt), 1, kVecRepBlks, cfg.brcbYReps);
                set_flag(PIPE_V, PIPE_MTE3, yEv[curYSlot]);
                wait_flag(PIPE_V, PIPE_MTE3, yEv[curYSlot]);
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yAddr), UbPtr<void>(yScrSlot), 0, static_cast<uint16_t>(cfg.m),
                    F32_BYTES, 0, 0, 0, cfg.yGapBytes);
            } else {
                set_vector_mask(0ULL, cfg.mMask);
                if constexpr (std::is_same<TOut, half>::value) {
                    vconv_f322f16(UbPtr<half>(kUbYUb), accBkt, 1, 1, 1, kHalfRepBlks, kVecRepBlks);
                } else {
                    vconv_f322bf16r(UbPtr<bfloat16_t>(kUbYUb), accBkt, 1, 1, 1, kHalfRepBlks, kVecRepBlks);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(kMaskAll, kMaskAll);
                vbrcb(UbPtr<uint16_t>(yScrSlot), UbPtr<uint16_t>(kUbYUb), 1, kVecRepBlks, cfg.brcbYReps);
                set_flag(PIPE_V, PIPE_MTE3, yEv[curYSlot]);
                wait_flag(PIPE_V, PIPE_MTE3, yEv[curYSlot]);
                copy_ubuf_to_gm_align_b16(
                    reinterpret_cast<__gm__ void*>(yAddr), UbPtr<void>(yScrSlot), 0, static_cast<uint16_t>(cfg.m),
                    F16_BYTES, 0, 0, 0, cfg.yGapBytes);
            }
            set_flag(PIPE_MTE3, PIPE_V, yEv[curYSlot]);
            yUsed[curYSlot] = true;
            ySlot = 1U - curYSlot;
        }
    }

    GEMV_INLINE static void ComputeAndStoreBatch(
        uint32_t sl, const N64RunCfg& cfg, uint64_t yAddr, event_t mEv, const event_t yEv[PING_PONG_SLOTS],
        bool yUsed[PING_PONG_SLOTS], uint32_t& ySlot)
    {
        if ASCEND_IS_AIV {
            LoadCastXAndA(sl, cfg, mEv);
            MulAndTreeReduceGroups(cfg);
            GatherAndFoldBuckets(cfg);
            ExpandAndStoreY(cfg, yAddr, yEv, yUsed, ySlot);
        }
    }
};

inline bool CanUseN64StridedRawHost(const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kMinM = 17U;
    constexpr uint32_t kMaxM = 64U;
    constexpr uint32_t kMaxN = 64U;
    constexpr uint32_t kMinBc = 16U;
    constexpr uint64_t kMaxXSpanBytes = 16640ULL;
    if (tiling.dtype == GEMV_BATCHED_DTYPE_S || tiling.tilesPerBatch != 1U || tiling.beta != 0.0F ||
        static_cast<uint32_t>(tiling.lda) != tiling.m || tiling.m < kMinM || tiling.m > kMaxM || tiling.n == 0U ||
        tiling.n > kMaxN || tiling.batchCount < kMinBc || tiling.incx <= static_cast<int32_t>(SMALL_STRIDE_MAX_I64) ||
        tiling.incy <= static_cast<int32_t>(SMALL_STRIDE_MAX_I64)) {
        return false;
    }
    const uint64_t xSpanBytes = (1ULL + static_cast<uint64_t>(tiling.n - 1U) * static_cast<uint64_t>(tiling.incx)) *
                                static_cast<uint64_t>(F16_BYTES);
    const uint64_t outBytes = (tiling.dtype == GEMV_BATCHED_DTYPE_HSH || tiling.dtype == GEMV_BATCHED_DTYPE_TST) ?
                                  static_cast<uint64_t>(F16_BYTES) :
                                  static_cast<uint64_t>(F32_BYTES);
    const uint64_t yGapBytes = (static_cast<uint64_t>(tiling.incy) - 1ULL) * outBytes;
    return (xSpanBytes <= kMaxXSpanBytes) && (yGapBytes <= UINT32_MAX_U64);
}

template <typename TIn, typename TOut>
using GemvBatchedNFullSmallYKernel = GemvBatchedNFullKernel<TIn, TOut, NFullStoreMode::kSmallYFast>;

} // namespace

DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_full, GemvBatchedNFullKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_full_smally, GemvBatchedNFullSmallYKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_smallm, GemvBatchedNSmallMKernel)
DEFINE_GEMV_BATCHED_5_KERNELS(gemv_batched_n_flat_base, GemvBatchedNFlatKernel)

extern "C" __global__ __aicore__ void gemv_batched_n_flat_raw64_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN64StridedRawKernel<half, half>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_flat_raw64_hss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN64StridedRawKernel<half, float>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_flat_raw64_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN64StridedRawKernel<bfloat16_t, bfloat16_t>::Process(aArray, xArray, yArray, tiling);
}

extern "C" __global__ __aicore__ void gemv_batched_n_flat_raw64_tss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedN64StridedRawKernel<bfloat16_t, float>::Process(aArray, xArray, yArray, tiling);
}

aclError gemv_batched_n_flat_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    if (CanUseN64StridedRawHost(tiling)) {
        switch (tiling.dtype) {
            case GEMV_BATCHED_DTYPE_HSH:
                gemv_batched_n_flat_raw64_hsh_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSS:
                gemv_batched_n_flat_raw64_hss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TST:
                gemv_batched_n_flat_raw64_tst_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TSS:
                gemv_batched_n_flat_raw64_tss_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
                return ACL_SUCCESS;
            default:
                break;
        }
    }
    return gemv_batched_n_flat_base_kernel_do(aArray, xArray, yArray, tiling, numBlocks, stream);
}

extern "C" __global__ __aicore__ void gemv_batched_n_full_half64_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedNFullKernel<half, half, NFullStoreMode::kHalf64RmwFast> op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_n_full_half64_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedNFullKernel<bfloat16_t, bfloat16_t, NFullStoreMode::kHalf64RmwFast> op;
    op.Process(aArray, xArray, yArray, tiling, &pipe);
}

aclError gemv_batched_n_full_half64_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    switch (tiling.dtype) {
        case GEMV_BATCHED_DTYPE_HSH:
            gemv_batched_n_full_half64_hsh_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        case GEMV_BATCHED_DTYPE_TST:
            gemv_batched_n_full_half64_tst_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, tiling);
            return ACL_SUCCESS;
        default:
            return ACL_ERROR_INVALID_PARAM;
    }
}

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
 * \file gemv_batched_n_strided_y_kernel.cpp
 * \brief Trans=N strided-Y specialized Ascend C kernels (1D-RMW and fused direct-4B raw) for arch22 aclblasGemvBatched.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

// ============================================================================
// Standalone Lean Pipelined Strided-Y Trans=N Host Eligibility (FP32 output, beta == 0)
// ============================================================================
constexpr uint32_t STRIDED_PIPE_MAX_COL_TILE = 64U;
constexpr uint32_t STRIDED_PIPE_SLOT_ROWS = 256U;
constexpr uint32_t STRIDED_PIPE_SUB_ROWS = 32U;
constexpr uint32_t STRIDED_PIPE_BRCB_SLOTS = 72U;
constexpr uint64_t STRIDED_PIPE_X_L2_BYPASS_MIN_BYTES = 1048576ULL; // 1 MiB

inline bool CanUseStridedYPipeDimsHost(
    const GemvBatchedTilingData& tiling, uint32_t tileRows, uint32_t elemBytes, uint32_t aElems, uint32_t slotElems)
{
    const uint32_t n = tiling.n;
    if (aElems == 0U || tileRows > STRIDED_PIPE_SLOT_ROWS || n == 0U || n > STRIDED_PIPE_MAX_COL_TILE ||
        tileRows * n > slotElems || (tileRows * n) / VEC_F32_ELEMS > MAX_VEC_REPEAT ||
        static_cast<uint32_t>(tiling.lda) != tiling.m) {
        return false;
    }
    if (static_cast<int64_t>(tiling.incx) <= SMALL_STRIDE_MAX_I64 ||
        static_cast<int64_t>(tiling.incy) <= SMALL_STRIDE_MAX_I64) {
        return false;
    }
    const uint64_t gapXBytes = (static_cast<uint64_t>(tiling.incx) - 1ULL) * static_cast<uint64_t>(elemBytes);
    const uint64_t gapYBytes = (static_cast<uint64_t>(tiling.incy) - 1ULL) * static_cast<uint64_t>(F32_BYTES);
    return (gapXBytes <= UINT32_MAX_U64) && (gapYBytes <= UINT32_MAX_U64) &&
           (((tiling.m - STRIDED_PIPE_SUB_ROWS) / aElems) < MAX_DATACOPY_STRIDE_BLKS);
}

inline bool CanUseStridedYPipeHost(const GemvBatchedTilingData& tiling)
{
    const uint32_t tpb = tiling.tilesPerBatch;
    if (tiling.usedCoreNum == 0U || tpb <= 1U || tiling.batchCount < tiling.usedCoreNum ||
        (tiling.m % (tpb * VEC_F32_ELEMS)) != 0U) {
        return false;
    }
    const uint32_t tileRows = tiling.m / tpb;
    const bool isF32 = (tiling.dtype == GEMV_BATCHED_DTYPE_S);
    const uint32_t elemBytes = isF32 ? F32_BYTES : F16_BYTES;
    const uint32_t aElems = isF32 ? BLK_F32_ELEMS : BLK_F16_ELEMS;
    const uint32_t slotElems = isF32 ? N_SLOT_ELEMS_F32 : N_SLOT_ELEMS_F16;
    if (!CanUseStridedYPipeDimsHost(tiling, tileRows, elemBytes, aElems, slotElems)) {
        return false;
    }
    const uint64_t totalTiles = static_cast<uint64_t>(tiling.batchCount) * tpb;
    if (totalTiles > UINT32_MAX_U64) {
        return false;
    }
    const uint64_t maxTilesPerCore = (totalTiles + tiling.usedCoreNum - 1ULL) / tiling.usedCoreNum;
    const uint64_t maxBatchesPerCore = (maxTilesPerCore + tpb - 1ULL) / tpb + 1ULL;
    constexpr uint32_t kMaxBatchesSlot = PTR_CHUNK - (ALIGN_BYTES / static_cast<uint32_t>(sizeof(uint64_t)));
    return (maxTilesPerCore >= PING_PONG_SLOTS) && (maxBatchesPerCore <= kMaxBatchesSlot);
}

// ============================================================================
// Standalone Lean 1D-RMW Strided-Y Trans=N Kernel (FP32 output, incy == 64, beta == 0)
// - Uses 4-slot 1D contiguous DataCopy RMW on Y (32 KB bursts) + 4-slot A ring buffer
//   + depth-2/3 lookahead + 8-row vectorized lane-0 mask Copy when total Y fits in L2 (<= 128 MiB).
// ============================================================================
constexpr uint32_t RMW1D_INCY = 64U;
constexpr uint32_t RMW1D_BLK_STRIDE = (RMW1D_INCY * F32_BYTES) / ALIGN_BYTES;
constexpr uint32_t RMW1D_VEC_ROWS = BLK_F32_ELEMS;
constexpr uint32_t RMW1D_MERGE_DST_REP_STRIDE = RMW1D_VEC_ROWS * RMW1D_BLK_STRIDE;
constexpr uint32_t RMW1D_MERGE_SRC_REP_STRIDE = RMW1D_VEC_ROWS;
constexpr uint64_t RMW1D_LANE0_MASK = 0x0101010101010101ULL;
constexpr uint32_t RMW1D_Y_SLOTS = 4U;
constexpr uint32_t RMW1D_Y_SLOT_MASK = RMW1D_Y_SLOTS - 1U;
constexpr uint32_t RMW1D_A_SLOTS = 4U;
constexpr uint32_t RMW1D_A_SLOT_MASK = RMW1D_A_SLOTS - 1U;
constexpr uint32_t RMW1D_LOOKAHEAD = 2U;
constexpr uint32_t RMW1D_LOOKAHEAD_DEEP = 3U;
constexpr uint32_t RMW1D_LOOKAHEAD_DEEP_MIN_TPB = 4U;
constexpr uint32_t RMW1D_MAX_TILE_ROWS = 128U;
constexpr uint32_t RMW1D_MAX_UB_BYTES = 192512U; // 188 KiB (< 192 KiB UB)
constexpr uint32_t RMW1D_MISC_UB_BYTES = 8192U;
constexpr uint64_t RMW1D_MAX_TOTAL_Y_BYTES = 134217728ULL; // 128 MiB (< 192 MiB L2)
constexpr uint32_t RMW1D_FAST_M = 1024U;
constexpr uint32_t RMW1D_FAST_N = 16U;
constexpr uint32_t RMW1D_FAST_TPB = 8U;
constexpr uint32_t RMW1D_FAST_BC = 256U;
constexpr uint32_t RMW1D_FAST_INCX = 127U;
constexpr uint32_t RMW1D_FAST_U = 40U;
constexpr uint32_t RMW1D_FAST_U48 = 48U;
constexpr uint32_t RMW1D_PTR_U64_PER_BLK = ALIGN_BYTES / static_cast<uint32_t>(sizeof(uint64_t));
constexpr uint32_t RMW1D_PTR_U64_MASK = RMW1D_PTR_U64_PER_BLK - 1U;

GEMV_INLINE void IssueRmw1DYLoadColdPad(
    LocalTensor<float> dst, uint64_t yAddr, uint64_t baseOff, uint32_t curRows, uint64_t spanY)
{
    GlobalTensor<float> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yAddr), spanY);
    const uint32_t spanBytes = ((curRows - 1U) * RMW1D_INCY + 1U) * F32_BYTES;
    const DataCopyExtParams cpSpan{1U, spanBytes, 0U, 0U, 0U};
    const DataCopyPadExtParams<float> noPadF{false, 0U, 0U, 0.0F};
    DataCopyPad(dst[0U], yGm[baseOff], cpSpan, noPadF);
}

GEMV_INLINE void IssueRmw1DYStoreColdPad(
    LocalTensor<float> src, uint64_t yAddr, uint64_t baseOff, uint32_t curRows, uint64_t spanY)
{
    GlobalTensor<float> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yAddr), spanY);
    const uint32_t spanBytes = ((curRows - 1U) * RMW1D_INCY + 1U) * F32_BYTES;
    const DataCopyExtParams cpSpan{1U, spanBytes, 0U, 0U, 0U};
    DataCopyPad(yGm[baseOff], src[0U], cpSpan);
}

GEMV_INLINE void LoadRmw1DPtrsColdPad(
    LocalTensor<uint64_t> ptrUb, GlobalTensor<uint64_t> aArrGm, GlobalTensor<uint64_t> xArrGm,
    GlobalTensor<uint64_t> yArrGm, uint32_t bFirst, uint32_t bCnt)
{
    const DataCopyExtParams cpP{1U, static_cast<uint32_t>(bCnt * sizeof(uint64_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
    DataCopyPad(ptrUb[0U], aArrGm[bFirst], cpP, noPadP);
    DataCopyPad(ptrUb[PTR_CHUNK], xArrGm[bFirst], cpP, noPadP);
    DataCopyPad(ptrUb[PTR_Y_SLOT * PTR_CHUNK], yArrGm[bFirst], cpP, noPadP);
}

template <
    typename TIn, uint32_t kFixedM = 0U, uint32_t kFixedN = 0U, uint32_t kFixedTpb = 0U, uint32_t kFixedBc = 0U,
    uint32_t kFixedIncx = 0U, uint32_t kFixedU = 0U, bool kUnitAlpha = false>
class GemvBatchedNStridedY1DRmwKernel {
public:
    GEMV_INLINE void ProcessParams(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t mArg, uint32_t nArg, uint32_t tpbArg, uint32_t bcArg,
        uint32_t incxArg, uint32_t uArg, float alpha, TPipe* pipe)
    {
        Rmw1DCfg cfg;
        uint32_t incxVal = 0U;
        if (!InitSchedule(mArg, nArg, tpbArg, bcArg, incxArg, uArg, alpha, incxVal, cfg)) {
            return;
        }
        InitGeom(incxVal, cfg);

        TBuf<TPosition::VECCALC> bYWin;
        TBuf<TPosition::VECCALC> bAIn;
        TBuf<TPosition::VECCALC> bA32;
        TBuf<TPosition::VECCALC> bExp;
        TBuf<TPosition::VECCALC> bXWin;
        TBuf<TPosition::VECCALC> bXIn;
        TBuf<TPosition::VECCALC> bX32;
        TBuf<TPosition::VECCALC> bBrcb;
        TBuf<TPosition::VECCALC> bOff;
        TBuf<TPosition::VECCALC> bPtr;
        Rmw1DBufs bufs;
        InitBuffers(pipe, cfg, bYWin, bAIn, bA32, bExp, bXWin, bXIn, bX32, bBrcb, bOff, bPtr, bufs);
        LoadBatchPtrs(aArray, xArray, yArray, cfg, bufs.ptrUb);
        RunPipeline(cfg, bufs);
    }

    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        ProcessParams(
            aArray, xArray, yArray, tiling.m, tiling.n, tiling.tilesPerBatch, tiling.batchCount,
            static_cast<uint32_t>(tiling.incx), tiling.usedCoreNum, tiling.alpha, pipe);
    }

private:
    static constexpr uint32_t A_ELEMS = AlignElems<TIn>();
    static constexpr bool kFixedPtrAln =
        (kFixedBc == RMW1D_FAST_BC) && (kFixedTpb == RMW1D_FAST_TPB) && (kFixedU == RMW1D_FAST_U);

    struct Rmw1DCfg {
        uint32_t m = 0U;
        uint32_t n = 0U;
        uint32_t tpb = 0U;
        uint32_t batchCount = 0U;
        uint32_t tileRows = 0U;
        uint32_t startTid = 0U;
        uint32_t bFirst = 0U;
        uint32_t bCnt = 0U;
        uint32_t nFull = 0U;
        uint32_t lookahead = RMW1D_LOOKAHEAD;
        uint32_t aSlotElems = 0U;
        uint32_t ySlotElems = 0U;
        uint32_t xSlotStride = 0U;
        uint32_t pBase = 0U;
        uint64_t spanA = 0ULL;
        uint64_t spanX = 0ULL;
        uint64_t spanY = 0ULL;
        uint64_t aL2Off = 0ULL;
        uint64_t xL2Off = 0ULL;
        float alpha = 1.0F;
        DataCopyParams cpA;
        DataCopyExtParams cpX;
    };

    struct Rmw1DBufs {
        LocalTensor<float> yWin;
        LocalTensor<TIn> aInAll;
        LocalTensor<float> expUb;
        LocalTensor<TIn> xWin;
        LocalTensor<TIn> xInUb;
        LocalTensor<float> a32Ub;
        LocalTensor<float> x32Ub;
        LocalTensor<float> brcbUb;
        LocalTensor<uint32_t> offUb;
        LocalTensor<uint64_t> ptrUb;
    };

    struct Rmw1DState {
        GlobalTensor<TIn> aLaGm;
        uint32_t curB = 0U;
        uint32_t curT = 0U;
        uint32_t laB = 0U;
        uint32_t laT = 0U;
        uint64_t yCurAddr = 0ULL;
        uint32_t yCurMis = 0U;
        bool yCurF32Aln = false;
        uint64_t yCurMask8 = 0ULL;
        uint64_t laYAddr = 0ULL;
        uint32_t laYMis = 0U;
        bool laYF32Aln = false;
        bool yUsed[RMW1D_Y_SLOTS] = {false, false, false, false};
        bool xSlotUsed[PING_PONG_SLOTS] = {false, false};
    };

    GEMV_INLINE static bool InitSchedule(
        uint32_t mArg, uint32_t nArg, uint32_t tpbArg, uint32_t bcArg, uint32_t incxArg, uint32_t uArg, float alpha,
        uint32_t& incxVal, Rmw1DCfg& cfg)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t u = (kFixedU > 0U) ? kFixedU : uArg;
        const uint32_t batchCount = (kFixedBc > 0U) ? kFixedBc : bcArg;
        if (u == 0U || blockIdx >= u || batchCount == 0U) {
            return false;
        }
        const uint32_t m = (kFixedM > 0U) ? kFixedM : mArg;
        const uint32_t n = (kFixedN > 0U) ? kFixedN : nArg;
        const uint32_t tpb = (kFixedTpb > 0U) ? kFixedTpb : tpbArg;
        incxVal = (kFixedIncx > 0U) ? kFixedIncx : incxArg;
        if (tpb <= 1U) {
            return false;
        }
        const uint32_t totalTiles = batchCount * tpb;
        // Front-load remainder tiles onto lowest-indexed blocks so later-launching tail cores do 1 fewer tile.
        const uint32_t baseTiles = totalTiles / u;
        const uint32_t remTiles = totalTiles - baseTiles * u;
        const uint32_t startTid =
            (blockIdx < remTiles) ? (blockIdx * (baseTiles + 1U)) : (remTiles + blockIdx * baseTiles);
        const uint32_t endTid = startTid + baseTiles + ((blockIdx < remTiles) ? 1U : 0U);
        if (startTid >= endTid) {
            return false;
        }
        cfg.m = m;
        cfg.n = n;
        cfg.tpb = tpb;
        cfg.batchCount = batchCount;
        cfg.tileRows = m / tpb;
        cfg.startTid = startTid;
        cfg.bFirst = startTid / tpb;
        cfg.bCnt = ((endTid - 1U) / tpb) + 1U - cfg.bFirst;
        cfg.nFull = endTid - startTid;
        cfg.alpha = alpha;
        return true;
    }

    GEMV_INLINE static void InitGeom(uint32_t incxVal, Rmw1DCfg& cfg)
    {
        const uint64_t absIncx = static_cast<uint64_t>(incxVal);
        cfg.spanA = static_cast<uint64_t>(cfg.m) * static_cast<uint64_t>(cfg.n);
        cfg.spanX = 1ULL + static_cast<uint64_t>(cfg.n - 1U) * absIncx;
        cfg.spanY = 1ULL + static_cast<uint64_t>(cfg.m - 1U) * static_cast<uint64_t>(RMW1D_INCY);
        const uint64_t totalXBytes =
            cfg.spanX * static_cast<uint64_t>(sizeof(TIn)) * static_cast<uint64_t>(cfg.batchCount);
        cfg.xL2Off = std::is_same<TIn, float>::value ?
                         GetL2BypassOffset(
                             absIncx * static_cast<uint64_t>(sizeof(TIn)) > BIG_LOAD_1D_MAX_STEP_BYTES &&
                             totalXBytes >= STRIDED_PIPE_X_L2_BYPASS_MIN_BYTES) :
                         0ULL;
        cfg.aL2Off = std::is_same<TIn, float>::value ? GetL2BypassOffset(true) : 0ULL;
        cfg.lookahead = (cfg.tpb >= RMW1D_LOOKAHEAD_DEEP_MIN_TPB) ? RMW1D_LOOKAHEAD_DEEP : RMW1D_LOOKAHEAD;
        cfg.aSlotElems = AlignUpU32(cfg.tileRows * cfg.n, VEC_F32_ELEMS);
        cfg.ySlotElems = cfg.tileRows * RMW1D_INCY;
        cfg.xSlotStride = STRIDED_PIPE_MAX_COL_TILE * A_ELEMS;
        const uint32_t gapXBytes = static_cast<uint32_t>((absIncx - 1ULL) * static_cast<uint64_t>(sizeof(TIn)));
        cfg.cpA = DataCopyParams{
            static_cast<uint16_t>(cfg.n), static_cast<uint16_t>(cfg.tileRows / A_ELEMS),
            static_cast<uint16_t>((cfg.m - cfg.tileRows) / A_ELEMS), 0U};
        cfg.cpX =
            DataCopyExtParams{static_cast<uint16_t>(cfg.n), static_cast<uint32_t>(sizeof(TIn)), gapXBytes, 0U, 0U};
    }

    GEMV_INLINE static void InitBuffers(
        TPipe* pipe, const Rmw1DCfg& cfg, TBuf<TPosition::VECCALC>& bYWin, TBuf<TPosition::VECCALC>& bAIn,
        TBuf<TPosition::VECCALC>& bA32, TBuf<TPosition::VECCALC>& bExp, TBuf<TPosition::VECCALC>& bXWin,
        TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32, TBuf<TPosition::VECCALC>& bBrcb,
        TBuf<TPosition::VECCALC>& bOff, TBuf<TPosition::VECCALC>& bPtr, Rmw1DBufs& bufs)
    {
        pipe->InitBuffer(bYWin, RMW1D_Y_SLOTS * cfg.ySlotElems * F32_BYTES);
        pipe->InitBuffer(bAIn, RMW1D_A_SLOTS * cfg.aSlotElems * static_cast<uint32_t>(sizeof(TIn)));
        pipe->InitBuffer(bExp, cfg.tileRows * ALIGN_BYTES);
        pipe->InitBuffer(bXWin, PING_PONG_SLOTS * STRIDED_PIPE_MAX_COL_TILE * ALIGN_BYTES);
        pipe->InitBuffer(bXIn, STRIDED_PIPE_MAX_COL_TILE * static_cast<uint32_t>(sizeof(TIn)));
        bufs.yWin = bYWin.Get<float>();
        bufs.aInAll = bAIn.Get<TIn>();
        bufs.expUb = bExp.Get<float>();
        bufs.xWin = bXWin.Get<TIn>();
        bufs.xInUb = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, cfg.aSlotElems * F32_BYTES);
            pipe->InitBuffer(bX32, STRIDED_PIPE_MAX_COL_TILE * F32_BYTES);
            bufs.a32Ub = bA32.Get<float>();
            bufs.x32Ub = bX32.Get<float>();
        } else {
            (void)bA32;
            (void)bX32;
            bufs.x32Ub = bufs.xInUb.template ReinterpretCast<float>();
        }
        pipe->InitBuffer(bBrcb, STRIDED_PIPE_BRCB_SLOTS * BLK_F32_ELEMS * F32_BYTES);
        pipe->InitBuffer(bOff, STRIDED_PIPE_MAX_COL_TILE * sizeof(uint32_t));
        pipe->InitBuffer(bPtr, PTR_ARRAY_COUNT * PTR_CHUNK * sizeof(uint64_t));
        bufs.brcbUb = bBrcb.Get<float>();
        bufs.offUb = bOff.Get<uint32_t>();
        bufs.ptrUb = bPtr.Get<uint64_t>();
    }

    GEMV_INLINE static void LoadBatchPtrs(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, Rmw1DCfg& cfg, LocalTensor<uint64_t> ptrUb)
    {
        GlobalTensor<uint64_t> aArrGm;
        GlobalTensor<uint64_t> xArrGm;
        GlobalTensor<uint64_t> yArrGm;
        aArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), cfg.batchCount);
        xArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), cfg.batchCount);
        yArrGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), cfg.batchCount);

        const uint32_t pAln = cfg.bFirst & ~RMW1D_PTR_U64_MASK;
        const uint32_t pOff = cfg.bFirst & RMW1D_PTR_U64_MASK;
        const uint16_t pBlks = static_cast<uint16_t>((pOff + cfg.bCnt + RMW1D_PTR_U64_MASK) / RMW1D_PTR_U64_PER_BLK);
        cfg.pBase = pOff;
        if constexpr (kFixedPtrAln) {
            const DataCopyParams cpPAln{1U, pBlks, 0U, 0U};
            DataCopy(ptrUb[0U], aArrGm[pAln], cpPAln);
            DataCopy(ptrUb[PTR_CHUNK], xArrGm[pAln], cpPAln);
            DataCopy(ptrUb[PTR_Y_SLOT * PTR_CHUNK], yArrGm[pAln], cpPAln);
        } else {
            const bool ptrAligned = ((reinterpret_cast<uint64_t>(aArray) & ALIGN_MASK_U64) == 0ULL) &&
                                    ((reinterpret_cast<uint64_t>(xArray) & ALIGN_MASK_U64) == 0ULL) &&
                                    ((reinterpret_cast<uint64_t>(yArray) & ALIGN_MASK_U64) == 0ULL) &&
                                    (pAln + static_cast<uint32_t>(pBlks) * RMW1D_PTR_U64_PER_BLK <= cfg.batchCount) &&
                                    (pOff + cfg.bCnt <= PTR_CHUNK);
            cfg.pBase = ptrAligned ? pOff : 0U;
            if (__builtin_expect(ptrAligned, 1)) {
                const DataCopyParams cpPAln{1U, pBlks, 0U, 0U};
                DataCopy(ptrUb[0U], aArrGm[pAln], cpPAln);
                DataCopy(ptrUb[PTR_CHUNK], xArrGm[pAln], cpPAln);
                DataCopy(ptrUb[PTR_Y_SLOT * PTR_CHUNK], yArrGm[pAln], cpPAln);
            } else {
                LoadRmw1DPtrsColdPad(ptrUb, aArrGm, xArrGm, yArrGm, cfg.bFirst, cfg.bCnt);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }

    GEMV_INLINE static void LoadLookaheadBatchPtrs(const Rmw1DCfg& cfg, LocalTensor<uint64_t> ptrUb, Rmw1DState& st)
    {
        const uint32_t nlb = cfg.pBase + (st.laB - cfg.bFirst);
        st.aLaGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(ptrUb.GetValue(nlb) + cfg.aL2Off), cfg.spanA);
        st.laYAddr = ptrUb.GetValue(PTR_Y_SLOT * PTR_CHUNK + nlb);
        st.laYMis = static_cast<uint32_t>(st.laYAddr & ALIGN_MASK_U64);
        st.laYF32Aln = ((st.laYMis & (F32_BYTES - 1U)) == 0U);
    }

    GEMV_INLINE static void IssueXLoadForBatch(
        const Rmw1DCfg& cfg, LocalTensor<uint64_t> ptrUb, LocalTensor<TIn> xWin, uint32_t batchIdx)
    {
        const DataCopyPadExtParams<TIn> noPadX{false, 0U, 0U, static_cast<TIn>(0.0F)};
        GlobalTensor<TIn> xGm;
        xGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ TIn*>(ptrUb.GetValue(PTR_CHUNK + cfg.pBase + (batchIdx - cfg.bFirst)) + cfg.xL2Off),
            cfg.spanX);
        DataCopyPad(xWin[(batchIdx & 1U) * cfg.xSlotStride], xGm[0U], cfg.cpX, noPadX);
    }

    GEMV_INLINE static void RunPrologue(
        const Rmw1DCfg& cfg, const Rmw1DBufs& bufs, Rmw1DState& st, const event_t aM2V[RMW1D_A_SLOTS],
        const event_t yM2V[RMW1D_Y_SLOTS])
    {
        st.curB = cfg.bFirst;
        st.curT = cfg.startTid - st.curB * cfg.tpb;
        st.laB = st.curB;
        st.laT = st.curT;

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        st.aLaGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(bufs.ptrUb.GetValue(cfg.pBase) + cfg.aL2Off), cfg.spanA);
        st.yCurAddr = bufs.ptrUb.GetValue(PTR_Y_SLOT * PTR_CHUNK + cfg.pBase);
        st.yCurMis = static_cast<uint32_t>(st.yCurAddr & ALIGN_MASK_U64);
        st.yCurF32Aln = ((st.yCurMis & (F32_BYTES - 1U)) == 0U);
        st.yCurMask8 = RMW1D_LANE0_MASK << (st.yCurF32Aln ? (st.yCurMis / F32_BYTES) : 0U);
        st.laYAddr = st.yCurAddr;
        st.laYMis = st.yCurMis;
        st.laYF32Aln = st.yCurF32Aln;

        // Depth-2/3 prologue: issue X before A of the same batch so MTE2 FIFO makes aM2V guarantee both X and A.
        for (uint32_t p = 0U; p < cfg.lookahead && p < cfg.nFull; ++p) {
            if (p > 0U) {
                ++st.laT;
                if (st.laT == cfg.tpb) {
                    st.laT = 0U;
                    ++st.laB;
                    LoadLookaheadBatchPtrs(cfg, bufs.ptrUb, st);
                }
            }
            if (p == 0U || st.laT == 0U) {
                IssueXLoadForBatch(cfg, bufs.ptrUb, bufs.xWin, st.laB);
            }
            IssueYLoad(
                bufs.yWin[p * cfg.ySlotElems], st.laYAddr, st.laYMis, st.laYF32Aln, st.laT * cfg.tileRows, cfg.tileRows,
                cfg.m, cfg.spanY);
            SetFlag<HardEvent::MTE2_V>(yM2V[p]);
            DataCopy(bufs.aInAll[p * cfg.aSlotElems], st.aLaGm[static_cast<uint64_t>(st.laT) * cfg.tileRows], cfg.cpA);
            SetFlag<HardEvent::MTE2_V>(aM2V[p]);
        }
        BuildLinearByteOffsets(bufs.offUb, 0, static_cast<int32_t>(ALIGN_BYTES), cfg.n);
    }

    GEMV_INLINE static void IssueLookaheadTile(
        uint32_t laIdx, const Rmw1DCfg& cfg, const Rmw1DBufs& bufs, Rmw1DState& st, const event_t aM2V[RMW1D_A_SLOTS],
        const event_t aVM2[RMW1D_A_SLOTS], const event_t xVM2[PING_PONG_SLOTS], const event_t yM2V[RMW1D_Y_SLOTS],
        const event_t yM3M2[RMW1D_Y_SLOTS])
    {
        const uint32_t laSl = laIdx & RMW1D_Y_SLOT_MASK;
        if (st.yUsed[laSl]) {
            WaitFlag<HardEvent::MTE3_MTE2>(yM3M2[laSl]);
            st.yUsed[laSl] = false;
        }
        ++st.laT;
        bool laBatchDiff = false;
        if (st.laT == cfg.tpb) {
            st.laT = 0U;
            ++st.laB;
            laBatchDiff = true;
            LoadLookaheadBatchPtrs(cfg, bufs.ptrUb, st);
        }
        IssueYLoad(
            bufs.yWin[laSl * cfg.ySlotElems], st.laYAddr, st.laYMis, st.laYF32Aln, st.laT * cfg.tileRows, cfg.tileRows,
            cfg.m, cfg.spanY);
        SetFlag<HardEvent::MTE2_V>(yM2V[laSl]);
        if (laBatchDiff) {
            const uint32_t laXSlot = st.laB & 1U;
            if (st.xSlotUsed[laXSlot]) {
                WaitFlag<HardEvent::V_MTE2>(xVM2[laXSlot]);
                st.xSlotUsed[laXSlot] = false;
            }
            IssueXLoadForBatch(cfg, bufs.ptrUb, bufs.xWin, st.laB);
        }
        if (laIdx >= RMW1D_A_SLOTS) {
            WaitFlag<HardEvent::V_MTE2>(aVM2[laSl]);
        }
        DataCopy(bufs.aInAll[laSl * cfg.aSlotElems], st.aLaGm[static_cast<uint64_t>(st.laT) * cfg.tileRows], cfg.cpA);
        SetFlag<HardEvent::MTE2_V>(aM2V[laSl]);
    }

    GEMV_INLINE static void PrepareXBroadcast(
        const Rmw1DCfg& cfg, const Rmw1DBufs& bufs, Rmw1DState& st, const event_t xVM2[PING_PONG_SLOTS])
    {
        const uint32_t curXSlot = st.curB & 1U;
        const uint8_t brcbReps = static_cast<uint8_t>((cfg.n + BLK_F32_MASK) / BLK_F32_ELEMS);
        VecGather<TIn>(bufs.xInUb, bufs.xWin[curXSlot * cfg.xSlotStride], bufs.offUb, cfg.n);
        SetFlag<HardEvent::V_MTE2>(xVM2[curXSlot]);
        st.xSlotUsed[curXSlot] = true;
        if constexpr (!std::is_same<TIn, float>::value) {
            CastToF32<TIn>(bufs.x32Ub, bufs.xInUb, cfg.n);
        }
        Brcb(bufs.brcbUb, bufs.x32Ub, brcbReps, BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE static void ReduceColsInPlace(LocalTensor<float> aCur, const Rmw1DCfg& cfg)
    {
        const BinaryRepeatParams addRowP(
            1U, 1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE),
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE));
        if constexpr (kFixedN == RMW1D_FAST_N && kFixedM == RMW1D_FAST_M && kFixedTpb == RMW1D_FAST_TPB) {
            constexpr uint32_t kFixedTileRows = RMW1D_FAST_M / RMW1D_FAST_TPB;
            for (uint32_t active = RMW1D_FAST_N; active > 1U; active >>= 1U) {
                const uint32_t half = active >> 1U;
                const uint8_t addReps = static_cast<uint8_t>((half * kFixedTileRows) / VEC_F32_ELEMS);
                Add(aCur[0U], aCur[0U], aCur[half * kFixedTileRows], static_cast<uint64_t>(VEC_F32_ELEMS), addReps,
                    addRowP);
                PipeBarrier<PIPE_V>();
            }
        } else {
            uint32_t active = cfg.n;
            while (active > 1U) {
                const uint32_t half = (active + 1U) >> 1U;
                const uint32_t fold = active - half;
                const uint8_t addReps = static_cast<uint8_t>((fold * cfg.tileRows) / VEC_F32_ELEMS);
                Add(aCur[0U], aCur[0U], aCur[half * cfg.tileRows], static_cast<uint64_t>(VEC_F32_ELEMS), addReps,
                    addRowP);
                PipeBarrier<PIPE_V>();
                active = half;
            }
        }
    }

    GEMV_INLINE static void ComputeTileAccAndExpand(
        uint32_t sl, bool relA, const Rmw1DCfg& cfg, const Rmw1DBufs& bufs, const event_t aVM2[RMW1D_A_SLOTS])
    {
        const uint8_t mulReps = static_cast<uint8_t>(cfg.tileRows / VEC_F32_ELEMS);
        const uint8_t castReps = static_cast<uint8_t>((cfg.n * cfg.tileRows) / VEC_F32_ELEMS);
        const uint8_t tileBlkStride = static_cast<uint8_t>(cfg.tileRows / BLK_F32_ELEMS);
        const uint8_t colReps = static_cast<uint8_t>(cfg.n);
        // Multiply all n columns per 64-row vector slice in one repeat-over-columns Mul instruction.
        const BinaryRepeatParams mulColP(1U, 1U, 0U, tileBlkStride, tileBlkStride, 1U);
        const UnaryRepeatParams castRowP(
            1U, 1U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE),
            static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE / PAIR_FACTOR));

        LocalTensor<TIn> aSlotIn = bufs.aInAll[sl * cfg.aSlotElems];
        LocalTensor<float> aCur =
            std::is_same<TIn, float>::value ? aSlotIn.template ReinterpretCast<float>() : bufs.a32Ub;
        if constexpr (!std::is_same<TIn, float>::value) {
            Cast(aCur, aSlotIn, RoundMode::CAST_NONE, static_cast<uint64_t>(VEC_F32_ELEMS), castReps, castRowP);
            PipeBarrier<PIPE_V>();
            if (relA) {
                SetFlag<HardEvent::V_MTE2>(aVM2[sl]);
            }
        }
        for (uint32_t s = 0U; s < mulReps; ++s) {
            const uint32_t sOff = s * VEC_F32_ELEMS;
            Mul(aCur[sOff], aCur[sOff], bufs.brcbUb[0U], static_cast<uint64_t>(VEC_F32_ELEMS), colReps, mulColP);
        }
        PipeBarrier<PIPE_V>();
        ReduceColsInPlace(aCur, cfg);
        if constexpr (!kUnitAlpha) {
            if (cfg.alpha != 1.0F) {
                Muls(aCur[0U], aCur[0U], cfg.alpha, static_cast<int32_t>(cfg.tileRows));
                PipeBarrier<PIPE_V>();
            }
        }
        VecExpandTo32BBlocks<float>(bufs.expUb, aCur[0U], cfg.tileRows);
        if constexpr (std::is_same<TIn, float>::value) {
            if (relA) {
                SetFlag<HardEvent::V_MTE2>(aVM2[sl]);
            }
        }
    }

    GEMV_INLINE static void AdvanceCurTile(const Rmw1DCfg& cfg, LocalTensor<uint64_t> ptrUb, Rmw1DState& st)
    {
        ++st.curT;
        if (st.curT == cfg.tpb) {
            st.curT = 0U;
            ++st.curB;
            const uint32_t clb = cfg.pBase + (st.curB - cfg.bFirst);
            st.yCurAddr = ptrUb.GetValue(PTR_Y_SLOT * PTR_CHUNK + clb);
            st.yCurMis = static_cast<uint32_t>(st.yCurAddr & ALIGN_MASK_U64);
            st.yCurF32Aln = ((st.yCurMis & (F32_BYTES - 1U)) == 0U);
            st.yCurMask8 = RMW1D_LANE0_MASK << (st.yCurF32Aln ? (st.yCurMis / F32_BYTES) : 0U);
        }
    }

    GEMV_INLINE static void RunPipeline(const Rmw1DCfg& cfg, const Rmw1DBufs& bufs)
    {
        const event_t aM2V[RMW1D_A_SLOTS] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        const event_t aVM2[RMW1D_A_SLOTS] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        const event_t xVM2[PING_PONG_SLOTS] = {EVENT_ID4, EVENT_ID5};
        const event_t yM2V[RMW1D_Y_SLOTS] = {EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7};
        const event_t yVM3[RMW1D_Y_SLOTS] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        const event_t yM3M2[RMW1D_Y_SLOTS] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        Rmw1DState st;

        RunPrologue(cfg, bufs, st, aM2V, yM2V);
        for (uint32_t idx = 0U; idx < cfg.nFull; ++idx) {
            const uint32_t sl = idx & RMW1D_A_SLOT_MASK;
            const uint32_t laIdx = idx + cfg.lookahead;
            if (laIdx < cfg.nFull) {
                IssueLookaheadTile(laIdx, cfg, bufs, st, aM2V, aVM2, xVM2, yM2V, yM3M2);
            }
            WaitFlag<HardEvent::MTE2_V>(aM2V[sl]);
            if (idx == 0U || st.curT == 0U) {
                PrepareXBroadcast(cfg, bufs, st, xVM2);
            }
            ComputeTileAccAndExpand(sl, (idx + RMW1D_A_SLOTS < cfg.nFull), cfg, bufs, aVM2);

            WaitFlag<HardEvent::MTE2_V>(yM2V[sl]);
            LocalTensor<float> curYWin = bufs.yWin[sl * cfg.ySlotElems];
            MergeYTile(
                curYWin, bufs.expUb, st.yCurMis, st.yCurF32Aln, st.yCurMask8, st.curT * cfg.tileRows, cfg.tileRows,
                cfg.m);
            SyncHard<HardEvent::V_MTE3>(yVM3[sl]);
            IssueYStore(
                curYWin, st.yCurAddr, st.yCurMis, st.yCurF32Aln, st.curT * cfg.tileRows, cfg.tileRows, cfg.m,
                cfg.spanY);
            SetFlag<HardEvent::MTE3_MTE2>(yM3M2[sl]);
            st.yUsed[sl] = true;
            if (idx + 1U < cfg.nFull) {
                AdvanceCurTile(cfg, bufs.ptrUb, st);
            }
        }
        DrainEvents(st, xVM2, yM3M2);
    }

    GEMV_INLINE static void DrainEvents(
        const Rmw1DState& st, const event_t xVM2[PING_PONG_SLOTS], const event_t yM3M2[RMW1D_Y_SLOTS])
    {
        for (uint32_t s = 0U; s < PING_PONG_SLOTS; ++s) {
            if (st.xSlotUsed[s]) {
                WaitFlag<HardEvent::V_MTE2>(xVM2[s]);
            }
        }
        for (uint32_t s = 0U; s < RMW1D_Y_SLOTS; ++s) {
            if (st.yUsed[s]) {
                WaitFlag<HardEvent::MTE3_MTE2>(yM3M2[s]);
            }
        }
    }

    GEMV_INLINE static void MergeYTile(
        LocalTensor<float> yWinSlot, LocalTensor<float> expUb, uint32_t misBytes, bool isF32Aligned, uint64_t maskLane,
        uint32_t rowBegin, uint32_t curRows, uint32_t m)
    {
        uint64_t mask8[VEC_MASK_WORDS] = {maskLane, 0ULL};
        const CopyRepeatParams mergeP(
            static_cast<uint16_t>(RMW1D_BLK_STRIDE), 1U, static_cast<uint8_t>(RMW1D_MERGE_DST_REP_STRIDE),
            static_cast<uint8_t>(RMW1D_MERGE_SRC_REP_STRIDE));
        LocalTensor<uint32_t> yWinU = yWinSlot.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> expU = expUb.template ReinterpretCast<uint32_t>();
        Copy(yWinU, expU, mask8, static_cast<uint8_t>(curRows / RMW1D_VEC_ROWS), mergeP);
        if (misBytes != 0U && isF32Aligned) {
            uint64_t mask0[VEC_MASK_WORDS] = {1ULL, 0ULL};
            const CopyRepeatParams oneP(1U, 1U, 1U, 1U);
            if (rowBegin == 0U) {
                Copy(yWinU[0U], expU[0U], mask0, 1U, oneP);
            } else if (rowBegin + curRows == m) {
                Copy(yWinU[(curRows - 1U) * RMW1D_INCY], expU[(curRows - 1U) * BLK_F32_ELEMS], mask0, 1U, oneP);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    GEMV_INLINE static void IssueYLoad(
        LocalTensor<float> dst, uint64_t yAddr, uint32_t misBytes, bool isF32Aligned, uint32_t rowBegin,
        uint32_t curRows, uint32_t m, uint64_t spanY)
    {
        const uint64_t baseOff = static_cast<uint64_t>(rowBegin) * static_cast<uint64_t>(RMW1D_INCY);
        const bool isLastRows = (rowBegin + curRows == m);
        if (misBytes == 0U) {
            GlobalTensor<float> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yAddr), spanY);
            const uint16_t nBlks = static_cast<uint16_t>((isLastRows ? (curRows - 1U) : curRows) * RMW1D_BLK_STRIDE);
            DataCopy(dst[0U], yGm[baseOff], DataCopyParams{1U, nBlks, 0U, 0U});
        } else if (__builtin_expect(isF32Aligned, 1)) {
            const bool isFirstRows = (rowBegin == 0U);
            const uint64_t firstRowBytes =
                yAddr + (baseOff + (isFirstRows ? static_cast<uint64_t>(RMW1D_INCY) : 0ULL)) * F32_BYTES;
            const uint64_t alnAddr = firstRowBytes & ~ALIGN_MASK_U64;
            const uint32_t bulkRows = (isFirstRows || isLastRows) ? (curRows - 1U) : curRows;
            const uint32_t dstOff = isFirstRows ? RMW1D_INCY : 0U;
            GlobalTensor<float> alnGm;
            alnGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(alnAddr), static_cast<uint64_t>(bulkRows) * RMW1D_INCY);
            DataCopy(
                dst[dstOff], alnGm[0U], DataCopyParams{1U, static_cast<uint16_t>(bulkRows * RMW1D_BLK_STRIDE), 0U, 0U});
        } else {
            IssueRmw1DYLoadColdPad(dst, yAddr, baseOff, curRows, spanY);
        }
    }

    GEMV_INLINE static void IssueYStore(
        LocalTensor<float> src, uint64_t yAddr, uint32_t misBytes, bool isF32Aligned, uint32_t rowBegin,
        uint32_t curRows, uint32_t m, uint64_t spanY)
    {
        const uint64_t baseOff = static_cast<uint64_t>(rowBegin) * static_cast<uint64_t>(RMW1D_INCY);
        const bool isLastRows = (rowBegin + curRows == m);
        if (misBytes == 0U) {
            GlobalTensor<float> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yAddr), spanY);
            const uint16_t nBlks = static_cast<uint16_t>((isLastRows ? (curRows - 1U) : curRows) * RMW1D_BLK_STRIDE);
            DataCopy(yGm[baseOff], src[0U], DataCopyParams{1U, nBlks, 0U, 0U});
            if (isLastRows) {
                const uint32_t lastLocalOff = (curRows - 1U) * RMW1D_INCY;
                const DataCopyExtParams cpOne{1U, F32_BYTES, 0U, 0U, 0U};
                DataCopyPad(yGm[baseOff + static_cast<uint64_t>(lastLocalOff)], src[lastLocalOff], cpOne);
            }
        } else if (__builtin_expect(isF32Aligned, 1)) {
            const bool isFirstRows = (rowBegin == 0U);
            const uint64_t firstRowBytes =
                yAddr + (baseOff + (isFirstRows ? static_cast<uint64_t>(RMW1D_INCY) : 0ULL)) * F32_BYTES;
            const uint64_t alnAddr = firstRowBytes & ~ALIGN_MASK_U64;
            const uint32_t bulkRows = (isFirstRows || isLastRows) ? (curRows - 1U) : curRows;
            const uint32_t srcOff = isFirstRows ? RMW1D_INCY : 0U;
            GlobalTensor<float> alnGm;
            alnGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(alnAddr), static_cast<uint64_t>(bulkRows) * RMW1D_INCY);
            DataCopy(
                alnGm[0U], src[srcOff], DataCopyParams{1U, static_cast<uint16_t>(bulkRows * RMW1D_BLK_STRIDE), 0U, 0U});
            if (isFirstRows || isLastRows) {
                GlobalTensor<float> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yAddr), spanY);
                const DataCopyExtParams cpOne{1U, F32_BYTES, 0U, 0U, 0U};
                if (isFirstRows) {
                    DataCopyPad(yGm[0U], src[0U], cpOne);
                } else {
                    const uint32_t lastLocalOff = (curRows - 1U) * RMW1D_INCY;
                    DataCopyPad(yGm[baseOff + static_cast<uint64_t>(lastLocalOff)], src[lastLocalOff], cpOne);
                }
            }
        } else {
            IssueRmw1DYStoreColdPad(src, yAddr, baseOff, curRows, spanY);
        }
    }
};

// ============================================================================
// Zero-Arg Zero-TPipe Fused 5-Phase Direct-4B Strided-Y Raw CCE Kernel
// (FP32, m=1024, n=16, incy=64, bc=256, beta=0, 40 or 48 AIV cores)
// - Eliminates 64 MiB Y MTE2 read (0 Y reads on MTE2; writes exact 4B Y elements via MTE3)
// - Striped full batches (bid + si * kFixedU for batches 0..239) prevent 32 MiB sibling-AIV bank aliasing,
//   followed by balanced shared slices from batches 240..255 as a compact tail drain
// - 5-phase (1280 B odd co-prime stride) copy_ubuf_to_gm_align_b32 eliminates L2 cacheline MSHR and bank conflicts
// ============================================================================
template <uint32_t kFixedU>
class GemvBatchedNStridedYTwoPhase48KRawKernel {
public:
    GEMV_INLINE static void Process(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            if (bid >= kFixedU) {
                return;
            }
            // Invalidate scalar L1 DCache once up front so direct scalar pointer array reads fetch fresh L2/GM.
            dcci(reinterpret_cast<__gm__ void*>(aArray), ENTIRE_DATA_CACHE, CACHELINE_OUT);
            ProcessFusedDirect4B(aArray, xArray, yArray, bid);
        }
    }

private:
    static_assert(kFixedU == RMW1D_FAST_U || kFixedU == RMW1D_FAST_U48, "Supports 40-core or 48-core launch");

    static constexpr uint32_t kM = RMW1D_FAST_M;
    static constexpr uint32_t kN = RMW1D_FAST_N;
    static constexpr uint32_t kBc = RMW1D_FAST_BC;
    static constexpr uint32_t kIncx = RMW1D_FAST_INCX;
    static constexpr uint32_t kSharedBatchBase = 240U;
    static constexpr uint32_t kFullSegsPerCore = kSharedBatchBase / kFixedU;
    static constexpr uint32_t kYPhases = 5U;
    static constexpr uint32_t kYChunkRows = 512U;
    static constexpr uint32_t kYSlots = 3U;
    static constexpr uint32_t kFoldStep8 = 8U;
    static constexpr uint32_t kFoldStep4 = 4U;
    static constexpr uint32_t kFoldStep2 = 2U;
    static constexpr uint32_t kGrpSize40 = 5U;
    static constexpr uint32_t kGrpBatches40 = 2U;
    static constexpr uint32_t kGrpSplitIdx40 = 2U;
    static constexpr uint32_t kGrpSlot3Idx40 = 3U;
    static constexpr uint32_t kRows40Slot0 = 416U;
    static constexpr uint32_t kRows40Slot1 = 416U;
    static constexpr uint32_t kRows40Slot2A = 192U;
    static constexpr uint32_t kRows40Slot2B = 208U;
    static constexpr uint32_t kRows40Slot3 = 416U;
    static constexpr uint32_t kRows40Slot4 = 400U;
    static constexpr uint32_t kGrpSize48 = 3U;
    static constexpr uint32_t kRows48Slot0 = 352U;
    static constexpr uint32_t kRows48Slot1 = 336U;
    static constexpr uint32_t kRows48Slot2 = 336U;
    static constexpr uint32_t kGapXBytes = (kIncx - 1U) * F32_BYTES;
    static constexpr uint64_t kRowStrideBytes = static_cast<uint64_t>(RMW1D_INCY) * F32_BYTES;
    static constexpr uint32_t kGapYBytes = static_cast<uint32_t>(kRowStrideBytes - F32_BYTES);
    static constexpr uint32_t kPhasedDstStrideBytes = static_cast<uint32_t>(kYPhases * kRowStrideBytes - F32_BYTES);
    static constexpr uint16_t kPhasedSrcStrideBlks = static_cast<uint16_t>(kYPhases - 1U);
    static constexpr uint16_t kWholeABlks = static_cast<uint16_t>((kM * kN) / BLK_F32_ELEMS);
    static constexpr uint8_t kVecRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
    static constexpr uint8_t kBrcbXReps = static_cast<uint8_t>((kN + BLK_F32_MASK) / BLK_F32_ELEMS);
    static constexpr uint64_t kNMask = (1ULL << kN) - 1ULL;
    static constexpr uint64_t kMaskAll = 0xFFFFFFFFFFFFFFFFULL;
    static constexpr uintptr_t kMaxUbBytes = 196608U;
    static constexpr uintptr_t kAlign512Bytes = 512U;
    static constexpr uintptr_t kAlign512Mask = kAlign512Bytes - 1U;

    static constexpr uintptr_t kXWinSlotBytes = static_cast<uintptr_t>(kN) * ALIGN_BYTES;
    static constexpr uintptr_t kAWholeBytes = static_cast<uintptr_t>(kM) * kN * F32_BYTES;
    static constexpr uintptr_t kExpSlotBytes = static_cast<uintptr_t>(kYChunkRows) * ALIGN_BYTES;
    static constexpr uintptr_t kUbYRes = 0U;
    static constexpr uintptr_t kUbXWin = static_cast<uintptr_t>(kM) * F32_BYTES;
    static constexpr uintptr_t kUbXIn = kUbXWin + PING_PONG_SLOTS * kXWinSlotBytes;
    static constexpr uintptr_t kUbBrcb = kUbXIn + static_cast<uintptr_t>(kN) * F32_BYTES;
    static constexpr uintptr_t kUbOffX = kUbBrcb + static_cast<uintptr_t>(kN) * ALIGN_BYTES;
    static constexpr uintptr_t kMetaEnd = kUbOffX + static_cast<uintptr_t>(kN) * F32_BYTES;
    static constexpr uintptr_t kUbASlot0 = ((kMetaEnd + kAlign512Mask) / kAlign512Bytes) * kAlign512Bytes;
    static constexpr uintptr_t kUbExp0 = kUbASlot0 + PING_PONG_SLOTS * kAWholeBytes;
    static_assert(kUbExp0 + kYSlots * kExpSlotBytes <= kMaxUbBytes, "FusedDirect4B exceeds 192 KiB UB");

    template <typename T>
    GEMV_INLINE static __ubuf__ T* UbPtr(uintptr_t byteOff)
    {
        return reinterpret_cast<__ubuf__ T*>(byteOff);
    }

    GEMV_INLINE static uint32_t SegmentCount(uint32_t bid)
    {
        if constexpr (kFixedU == RMW1D_FAST_U) {
            return ((bid % kGrpSize40) == kGrpSplitIdx40) ? (kFullSegsPerCore + kGrpBatches40) :
                                                            (kFullSegsPerCore + 1U);
        } else {
            return kFullSegsPerCore + 1U;
        }
    }

    GEMV_INLINE static void GetTailSeg40(uint32_t bid, uint32_t si, uint32_t& b, uint32_t& r0, uint32_t& rows)
    {
        const uint32_t grp = bid / kGrpSize40;
        const uint32_t inGrp = bid - grp * kGrpSize40;
        const uint32_t tb0 = kSharedBatchBase + grp * kGrpBatches40;
        if (inGrp == 0U) {
            b = tb0;
            r0 = 0U;
            rows = kRows40Slot0;
        } else if (inGrp == 1U) {
            b = tb0;
            r0 = kRows40Slot0;
            rows = kRows40Slot1;
        } else if (inGrp == kGrpSplitIdx40) {
            if (si == kFullSegsPerCore) {
                b = tb0;
                r0 = kRows40Slot0 + kRows40Slot1;
                rows = kRows40Slot2A;
            } else {
                b = tb0 + 1U;
                r0 = 0U;
                rows = kRows40Slot2B;
            }
        } else if (inGrp == kGrpSlot3Idx40) {
            b = tb0 + 1U;
            r0 = kRows40Slot2B;
            rows = kRows40Slot3;
        } else {
            b = tb0 + 1U;
            r0 = kRows40Slot2B + kRows40Slot3;
            rows = kRows40Slot4;
        }
    }

    GEMV_INLINE static void GetTailSeg48(uint32_t bid, uint32_t& b, uint32_t& r0, uint32_t& rows)
    {
        const uint32_t grp = bid / kGrpSize48;
        const uint32_t inGrp = bid - grp * kGrpSize48;
        b = kSharedBatchBase + grp;
        if (inGrp == 0U) {
            r0 = 0U;
            rows = kRows48Slot0;
        } else if (inGrp == 1U) {
            r0 = kRows48Slot0;
            rows = kRows48Slot1;
        } else {
            r0 = kRows48Slot0 + kRows48Slot1;
            rows = kRows48Slot2;
        }
    }

    GEMV_INLINE static void GetStripedSeg(uint32_t bid, uint32_t si, uint32_t& b, uint32_t& r0, uint32_t& rows)
    {
        if (si < kFullSegsPerCore) {
            b = bid + si * kFixedU;
            r0 = 0U;
            rows = kM;
            return;
        }
        if constexpr (kFixedU == RMW1D_FAST_U) {
            GetTailSeg40(bid, si, b, r0, rows);
        } else {
            GetTailSeg48(bid, b, r0, rows);
        }
    }

    GEMV_INLINE static void IssueBatchAX(
        uint32_t sl, uint32_t r0, uint32_t rows, uint64_t aAddr, uint64_t xAddr, uint64_t aL2Off, uint64_t xL2Off)
    {
        const uintptr_t xSlot = kUbXWin + static_cast<uintptr_t>(sl) * kXWinSlotBytes;
        const uintptr_t aSlot = kUbASlot0 + static_cast<uintptr_t>(sl) * kAWholeBytes;
        copy_gm_to_ubuf_align_b32(
            UbPtr<void>(xSlot), reinterpret_cast<__gm__ void*>(xAddr + xL2Off), 0, static_cast<uint16_t>(kN), F32_BYTES,
            0, 0, kGapXBytes, 0);
        if (__builtin_expect((aAddr & ALIGN_MASK_U64) == 0ULL, 1)) {
            if (__builtin_expect(rows == kM, 1)) {
                copy_gm_to_ubuf(
                    UbPtr<void>(aSlot), reinterpret_cast<__gm__ void*>(aAddr + aL2Off), 0, 1, kWholeABlks, 0, 0);
            } else {
                const uint16_t burstBlks = static_cast<uint16_t>(rows / BLK_F32_ELEMS);
                const uint16_t gapBlks = static_cast<uint16_t>((kM - rows) / BLK_F32_ELEMS);
                copy_gm_to_ubuf(
                    UbPtr<void>(aSlot), reinterpret_cast<__gm__ float*>(aAddr + aL2Off) + r0, 0,
                    static_cast<uint16_t>(kN), burstBlks, gapBlks, 0);
            }
        } else {
            const uint32_t burstBytes = rows * F32_BYTES;
            const uint32_t gapBytes = (kM - rows) * F32_BYTES;
            copy_gm_to_ubuf_align_b32(
                UbPtr<void>(aSlot), reinterpret_cast<__gm__ float*>(aAddr + aL2Off) + r0, 0, static_cast<uint16_t>(kN),
                burstBytes, 0, 0, gapBytes, 0);
        }
    }

    GEMV_INLINE static void ScaleBatchColsByX(
        uint32_t sl, __ubuf__ float* aWhole, uint8_t colBlkStride, uint32_t fullSlices, uint32_t rem)
    {
        __ubuf__ float* brcb = UbPtr<float>(kUbBrcb);
        const uint32_t xSlot = static_cast<uint32_t>(kUbXWin + static_cast<uintptr_t>(sl) * kXWinSlotBytes);

        set_mask_norm();
        set_vector_mask(0ULL, kNMask);
        vgather(UbPtr<uint32_t>(kUbXIn), UbPtr<uint32_t>(kUbOffX), xSlot, kVecRepBlks, 1);
        pipe_barrier(PIPE_V);
        set_vector_mask(kMaskAll, kMaskAll);
        vbrcb(UbPtr<uint32_t>(kUbBrcb), UbPtr<uint32_t>(kUbXIn), 1, kVecRepBlks, kBrcbXReps);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, kMaskAll);
#pragma clang loop unroll(disable)
        for (uint32_t s = 0U; s < fullSlices; ++s) {
            const uint32_t sOff = s * VEC_F32_ELEMS;
            vmul(aWhole + sOff, aWhole + sOff, brcb, static_cast<uint8_t>(kN), 1, 1, 0, colBlkStride, colBlkStride, 1);
        }
        if (rem != 0U) {
            set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
            const uint32_t rOff = fullSlices * VEC_F32_ELEMS;
            vmul(aWhole + rOff, aWhole + rOff, brcb, static_cast<uint8_t>(kN), 1, 1, 0, colBlkStride, colBlkStride, 1);
            set_vector_mask(0ULL, kMaskAll);
        }
        pipe_barrier(PIPE_V);
    }

    GEMV_INLINE static void ReduceBatchColsToYRes(
        __ubuf__ float* aWhole, uint32_t rows, uint32_t fullSlices, uint32_t rem)
    {
        __ubuf__ float* yRes = UbPtr<float>(kUbYRes);
        vadd(
            aWhole, aWhole, aWhole + kFoldStep8 * rows, static_cast<uint8_t>((kFoldStep8 * rows) / VEC_F32_ELEMS), 1, 1,
            1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
        pipe_barrier(PIPE_V);
        vadd(
            aWhole, aWhole, aWhole + kFoldStep4 * rows, static_cast<uint8_t>((kFoldStep4 * rows) / VEC_F32_ELEMS), 1, 1,
            1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
        pipe_barrier(PIPE_V);
        const uint32_t f2 = (kFoldStep2 * rows) / VEC_F32_ELEMS;
        const uint32_t r2 = (kFoldStep2 * rows) & VEC_F32_MASK;
        if (f2 > 0U) {
            vadd(
                aWhole, aWhole, aWhole + kFoldStep2 * rows, static_cast<uint8_t>(f2), 1, 1, 1, kVecRepBlks, kVecRepBlks,
                kVecRepBlks);
        }
        if (r2 != 0U) {
            set_vector_mask(0ULL, (1ULL << r2) - 1ULL);
            const uint32_t off2 = f2 * VEC_F32_ELEMS;
            vadd(
                aWhole + off2, aWhole + off2, aWhole + kFoldStep2 * rows + off2, 1, 1, 1, 1, kVecRepBlks, kVecRepBlks,
                kVecRepBlks);
            set_vector_mask(0ULL, kMaskAll);
        }
        pipe_barrier(PIPE_V);
        if (fullSlices > 0U) {
            vadd(
                yRes, aWhole, aWhole + rows, static_cast<uint8_t>(fullSlices), 1, 1, 1, kVecRepBlks, kVecRepBlks,
                kVecRepBlks);
        }
        if (rem != 0U) {
            set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
            const uint32_t off1 = fullSlices * VEC_F32_ELEMS;
            vadd(yRes + off1, aWhole + off1, aWhole + rows + off1, 1, 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
        }
    }

    GEMV_INLINE static void ComputeBatchYRes(uint32_t sl, uint32_t rows)
    {
        const uint8_t colBlkStride = static_cast<uint8_t>(rows / BLK_F32_ELEMS);
        const uint32_t fullSlices = rows / VEC_F32_ELEMS;
        const uint32_t rem = rows & VEC_F32_MASK;
        __ubuf__ float* aWhole = UbPtr<float>(kUbASlot0 + static_cast<uintptr_t>(sl) * kAWholeBytes);
        ScaleBatchColsByX(sl, aWhole, colBlkStride, fullSlices, rem);
        ReduceBatchColsToYRes(aWhole, rows, fullSlices, rem);
    }

    GEMV_INLINE static void IssueDirect4BPhased(uint64_t yDst, uintptr_t expUb, uint32_t rows)
    {
        const uint32_t q = rows / kYPhases;
        const uint32_t rem = rows - q * kYPhases;
        if (q > 0U) {
#pragma clang loop unroll(disable)
            for (uint32_t ph = 0U; ph < kYPhases; ++ph) {
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yDst + static_cast<uint64_t>(ph) * kRowStrideBytes),
                    UbPtr<void>(expUb + static_cast<uintptr_t>(ph) * ALIGN_BYTES), 0, static_cast<uint16_t>(q),
                    F32_BYTES, 0, 0, kPhasedSrcStrideBlks, kPhasedDstStrideBytes);
            }
        }
        if (rem > 0U) {
            const uint32_t base = q * kYPhases;
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void*>(yDst + static_cast<uint64_t>(base) * kRowStrideBytes),
                UbPtr<void>(expUb + static_cast<uintptr_t>(base) * ALIGN_BYTES), 0, static_cast<uint16_t>(rem),
                F32_BYTES, 0, 0, 0, kGapYBytes);
        }
    }

    GEMV_INLINE static void PrimeDirect4BPrologue(
        uint32_t bid, __gm__ const uint64_t* aArrGm, __gm__ const uint64_t* xArrGm, uint64_t aL2Off, uint64_t xL2Off,
        const event_t aEv[PING_PONG_SLOTS])
    {
        // Prime first two A+X batches immediately before scalar offset setup.
        uint32_t b0 = 0U;
        uint32_t r0First = 0U;
        uint32_t rows0 = 0U;
        GetStripedSeg(bid, 0U, b0, r0First, rows0);
        IssueBatchAX(0U, r0First, rows0, aArrGm[b0], xArrGm[b0], aL2Off, xL2Off);
        set_flag(PIPE_MTE2, PIPE_V, aEv[0U]);

        uint32_t b1 = 0U;
        uint32_t r0Second = 0U;
        uint32_t rows1 = 0U;
        GetStripedSeg(bid, 1U, b1, r0Second, rows1);
        IssueBatchAX(1U, r0Second, rows1, aArrGm[b1], xArrGm[b1], aL2Off, xL2Off);
        set_flag(PIPE_MTE2, PIPE_V, aEv[1U]);

        __ubuf__ uint32_t* offX = UbPtr<uint32_t>(kUbOffX);
#pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < kN; ++i) {
            offX[i] = i * ALIGN_BYTES;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    }

    GEMV_INLINE static void StoreBatchDirect4B(
        uint64_t yBase, uint32_t r0, uint32_t rows, const event_t yEv[kYSlots], bool yUsed[kYSlots], uint32_t& ySl)
    {
        uint32_t done = 0U;
#pragma clang loop unroll(disable)
        while (done < rows) {
            const uint32_t remRows = rows - done;
            const uint32_t chunk = (remRows > kYChunkRows) ? kYChunkRows : remRows;
            if (yUsed[ySl]) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[ySl]);
                yUsed[ySl] = false;
            }
            set_mask_norm();
            set_vector_mask(kMaskAll, kMaskAll);
            const uintptr_t expUb = kUbExp0 + static_cast<uintptr_t>(ySl) * kExpSlotBytes;
            vbrcb(
                UbPtr<uint32_t>(expUb), UbPtr<uint32_t>(kUbYRes + static_cast<uintptr_t>(done) * F32_BYTES), 1,
                kVecRepBlks, static_cast<uint8_t>(chunk / BLK_F32_ELEMS));
            set_flag(PIPE_V, PIPE_MTE3, yEv[ySl]);
            wait_flag(PIPE_V, PIPE_MTE3, yEv[ySl]);
            const uint64_t yDst = yBase + static_cast<uint64_t>(r0 + done) * kRowStrideBytes;
            IssueDirect4BPhased(yDst, expUb, chunk);
            set_flag(PIPE_MTE3, PIPE_V, yEv[ySl]);
            yUsed[ySl] = true;
            ySl = (ySl == kYSlots - 1U) ? 0U : (ySl + 1U);
            done += chunk;
        }
    }

    GEMV_INLINE static void ProcessFusedDirect4B(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t bid)
    {
        const uint32_t nSeg = SegmentCount(bid);
        __gm__ const uint64_t* aArrGm = reinterpret_cast<__gm__ const uint64_t*>(aArray);
        __gm__ const uint64_t* xArrGm = reinterpret_cast<__gm__ const uint64_t*>(xArray);
        __gm__ const uint64_t* yArrGm = reinterpret_cast<__gm__ const uint64_t*>(yArray);
        const uint64_t aL2Off = GetL2BypassOffset(true);
        const uint64_t xL2Off = GetL2BypassOffset(true);
        const event_t aEv[PING_PONG_SLOTS] = {EVENT_ID4, EVENT_ID5};
        const event_t yEv[kYSlots] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
        bool yUsed[kYSlots] = {false, false, false};

        PrimeDirect4BPrologue(bid, aArrGm, xArrGm, aL2Off, xL2Off, aEv);

        uint32_t ySl = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t si = 0U; si < nSeg; ++si) {
            const uint32_t aSl = si & 1U;
            uint32_t b = 0U;
            uint32_t r0 = 0U;
            uint32_t rows = 0U;
            GetStripedSeg(bid, si, b, r0, rows);

            wait_flag(PIPE_MTE2, PIPE_V, aEv[aSl]);
            ComputeBatchYRes(aSl, rows);
            if (si + PING_PONG_SLOTS < nSeg) {
                set_flag(PIPE_V, PIPE_MTE2, aEv[aSl]);
                wait_flag(PIPE_V, PIPE_MTE2, aEv[aSl]);
                uint32_t nb = 0U;
                uint32_t nr0 = 0U;
                uint32_t nrows = 0U;
                GetStripedSeg(bid, si + PING_PONG_SLOTS, nb, nr0, nrows);
                IssueBatchAX(aSl, nr0, nrows, aArrGm[nb], xArrGm[nb], aL2Off, xL2Off);
                set_flag(PIPE_MTE2, PIPE_V, aEv[aSl]);
            }
            pipe_barrier(PIPE_V);
            StoreBatchDirect4B(yArrGm[b], r0, rows, yEv, yUsed, ySl);
        }

        for (uint32_t s = 0U; s < kYSlots; ++s) {
            if (yUsed[s]) {
                wait_flag(PIPE_MTE3, PIPE_V, yEv[s]);
            }
        }
    }
};

inline bool CanUseStridedY1DRmwHost(const GemvBatchedTilingData& tiling)
{
    if (!CanUseStridedYPipeHost(tiling) || tiling.incy != static_cast<int32_t>(RMW1D_INCY) || tiling.beta != 0.0F) {
        return false;
    }
    const uint32_t tileRows = tiling.m / tiling.tilesPerBatch;
    if (tileRows > RMW1D_MAX_TILE_ROWS || (tileRows % VEC_F32_ELEMS) != 0U) {
        return false;
    }
    const uint32_t aSlotElems = ((tileRows * tiling.n + VEC_F32_MASK) / VEC_F32_ELEMS) * VEC_F32_ELEMS;
    const uint32_t inBytes = (tiling.dtype == GEMV_BATCHED_DTYPE_S) ? F32_BYTES : F16_BYTES;
    const uint32_t a32Bytes = (tiling.dtype == GEMV_BATCHED_DTYPE_S) ? 0U : (aSlotElems * F32_BYTES);
    const uint32_t yBufBytes = RMW1D_Y_SLOTS * tileRows * RMW1D_INCY * F32_BYTES;
    const uint32_t ubBytes =
        yBufBytes + RMW1D_A_SLOTS * aSlotElems * inBytes + a32Bytes + tileRows * ALIGN_BYTES + RMW1D_MISC_UB_BYTES;
    if (ubBytes > RMW1D_MAX_UB_BYTES) {
        return false;
    }
    const uint64_t spanY = 1ULL + static_cast<uint64_t>(tiling.m - 1U) * static_cast<uint64_t>(RMW1D_INCY);
    const uint64_t totalYBytes = spanY * static_cast<uint64_t>(F32_BYTES) * static_cast<uint64_t>(tiling.batchCount);
    return totalYBytes <= RMW1D_MAX_TOTAL_Y_BYTES;
}

inline bool CanUseStridedYWholeARawF32Host(const GemvBatchedTilingData& tiling)
{
    return (tiling.dtype == GEMV_BATCHED_DTYPE_S) && (tiling.beta == 0.0F) && (tiling.alpha == 1.0F) &&
           (tiling.m == RMW1D_FAST_M) && (static_cast<uint32_t>(tiling.lda) == RMW1D_FAST_M) &&
           (tiling.n == RMW1D_FAST_N) && (tiling.tilesPerBatch == RMW1D_FAST_TPB) &&
           (tiling.batchCount == RMW1D_FAST_BC) && (tiling.incx == static_cast<int32_t>(RMW1D_FAST_INCX)) &&
           (tiling.incy == static_cast<int32_t>(RMW1D_INCY)) &&
           (tiling.usedCoreNum == RMW1D_FAST_U || tiling.usedCoreNum == RMW1D_FAST_U48);
}

} // namespace

extern "C" __global__ __aicore__ void gemv_batched_n_strided_y_1drmw_hss_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedNStridedY1DRmwKernel<
        half, RMW1D_FAST_M, RMW1D_FAST_N, RMW1D_FAST_TPB, RMW1D_FAST_BC, RMW1D_FAST_INCX, RMW1D_FAST_U, true>
        op;
    op.ProcessParams(
        aArray, xArray, yArray, RMW1D_FAST_M, RMW1D_FAST_N, RMW1D_FAST_TPB, RMW1D_FAST_BC, RMW1D_FAST_INCX,
        RMW1D_FAST_U, 1.0F, &pipe);
}

extern "C" __global__ __aicore__ void gemv_batched_n_strided_y_1drmw_tss_fast_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    GemvBatchedNStridedY1DRmwKernel<
        bfloat16_t, RMW1D_FAST_M, RMW1D_FAST_N, RMW1D_FAST_TPB, RMW1D_FAST_BC, RMW1D_FAST_INCX, RMW1D_FAST_U, true>
        op;
    op.ProcessParams(
        aArray, xArray, yArray, RMW1D_FAST_M, RMW1D_FAST_N, RMW1D_FAST_TPB, RMW1D_FAST_BC, RMW1D_FAST_INCX,
        RMW1D_FAST_U, 1.0F, &pipe);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n_strided_y_twophase_s_48_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNStridedYTwoPhase48KRawKernel<RMW1D_FAST_U48>::Process(aArray, xArray, yArray);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n_strided_y_twophase_s_40_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNStridedYTwoPhase48KRawKernel<RMW1D_FAST_U>::Process(aArray, xArray, yArray);
}

aclError gemv_batched_n_full_strided_y_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, const GemvBatchedTilingData& tiling, uint32_t numBlocks,
    void* stream)
{
    const bool ptrsAligned32 = ((reinterpret_cast<uintptr_t>(aArray) & ALIGN_MASK_U64) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(xArray) & ALIGN_MASK_U64) == 0ULL) &&
                               ((reinterpret_cast<uintptr_t>(yArray) & ALIGN_MASK_U64) == 0ULL);
    if (ptrsAligned32 && CanUseStridedYWholeARawF32Host(tiling)) {
        if (tiling.usedCoreNum == RMW1D_FAST_U48) {
            gemv_batched_n_strided_y_twophase_s_48_kernel<<<RMW1D_FAST_U48, nullptr, stream>>>(aArray, xArray, yArray);
        } else {
            gemv_batched_n_strided_y_twophase_s_40_kernel<<<RMW1D_FAST_U, nullptr, stream>>>(aArray, xArray, yArray);
        }
        return ACL_SUCCESS;
    }
    if (CanUseStridedY1DRmwHost(tiling)) {
        const bool useFixedFast = ptrsAligned32 && (tiling.m == RMW1D_FAST_M) && (tiling.n == RMW1D_FAST_N) &&
                                  (tiling.tilesPerBatch == RMW1D_FAST_TPB) && (tiling.batchCount == RMW1D_FAST_BC) &&
                                  (tiling.incx == static_cast<int32_t>(RMW1D_FAST_INCX)) &&
                                  (tiling.usedCoreNum == RMW1D_FAST_U) && (tiling.alpha == 1.0F);
        if (useFixedFast) {
            if (tiling.dtype == GEMV_BATCHED_DTYPE_HSS) {
                gemv_batched_n_strided_y_1drmw_hss_fast_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray);
                return ACL_SUCCESS;
            }
            if (tiling.dtype == GEMV_BATCHED_DTYPE_TSS) {
                gemv_batched_n_strided_y_1drmw_tss_fast_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray);
                return ACL_SUCCESS;
            }
        }
    }
    return gemv_batched_n_full_kernel_do(aArray, xArray, yArray, tiling, numBlocks, stream);
}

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
 * \file gemv_batched_t_bigm_dual_kernel.cpp
 * \brief Raw-CCE Dual-Engine Split-M FP32 Trans=T/C kernels (4-slot ring & hybrid-A) on arch22.
 */

#include "gemv_batched_t_bigm_sync_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

constexpr uint32_t kDualMaxM = 4096U;
constexpr uint32_t kDualMaxN = 128U;
constexpr uint32_t kDualSplitAlignShift = 7U;
constexpr uint32_t kDualFastXChunk = 1U << kDualSplitAlignShift;
constexpr uint32_t kDualX2dChunk = 1024U;
constexpr uint32_t kDualHybridXChunkShift = 9U;
constexpr uint32_t kDualHybridXChunk = 1U << kDualHybridXChunkShift;
constexpr uint32_t kDualX2dPhases = 8U;
constexpr uint32_t kDualMin2dIncx = 32U;
constexpr uint32_t kDualPlainThresh = 2048U;
constexpr uint32_t kDualOff256Elems = 256U;
constexpr uint32_t kDualOff256Shift = 8U;
constexpr uint32_t kDualOff256Mask = kDualOff256Elems - 1U;
constexpr uint32_t kDualF32Shift = 2U;
constexpr uint32_t kDualMaxLocalBc = 64U;
constexpr uint32_t kDualEdgeGuardFirst = 1U;
constexpr uint32_t kDualEdgeGuardLast = PAIR_FACTOR;
constexpr uint64_t kDualXL2BypassMinBytes = 16777216ULL;

GEMV_INLINE void BuildSeqVecU32(__ubuf__ int32_t* dst, __ubuf__ int32_t* tmp64, uint32_t step, uint32_t totalElems)
{
    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
        for (uint32_t n = VEC_F32_ELEMS; n < totalElems; n <<= 1U) {
            const uint8_t reps = static_cast<uint8_t>(n / VEC_F32_ELEMS);
            vector_dup(tmp64, static_cast<int32_t>(n * step), 1, 1, 1, RAW_VEC_REP_BLKS, 0);
            pipe_barrier(PIPE_V);
            vadd(dst + n, dst, tmp64, reps, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, 0);
            pipe_barrier(PIPE_V);
        }
    }
}

template <bool kHybrid>
struct DualUbLayout;

// Static 32B-aligned UB layout for 4-slot 32 KiB ring (total = 180,736 B <= 196,608 B).
// Low buffers (kUbDots, kUbTileDots) sit below 65,536 B for direct 16-bit vgather baseAddr.
template <>
struct DualUbLayout<false> {
    static constexpr uint32_t kRingSlots = 4U;
    static constexpr uint32_t kRingSlotElems = 8192U;
    static constexpr uint32_t kMte3Slots = 2U;
    static constexpr uintptr_t kDotBufBytes = static_cast<uintptr_t>(kDualMaxN) * F32_BYTES;
    static constexpr uintptr_t kTileDotsBytes = static_cast<uintptr_t>(kDualMaxN) * ALIGN_BYTES;
    static constexpr uintptr_t kTmp64Bytes = static_cast<uintptr_t>(VEC_F32_ELEMS) * F32_BYTES;
    static constexpr uintptr_t kOffXSlotBytes = static_cast<uintptr_t>(kDualX2dChunk) * F32_BYTES;
    static constexpr uintptr_t kYScrSlotBytes = static_cast<uintptr_t>(kDualMaxN) * ALIGN_BYTES;
    static constexpr uintptr_t kPtrBufBytes = static_cast<uintptr_t>(kDualMaxLocalBc) * sizeof(uint64_t);
    static constexpr uintptr_t kXInBytes = static_cast<uintptr_t>(kDualMaxM) * F32_BYTES;
    static constexpr uintptr_t kRingSlotBytes = static_cast<uintptr_t>(kRingSlotElems) * F32_BYTES;

    static constexpr uintptr_t kUbDots = 0U;
    static constexpr uintptr_t kUbWsBuf = kUbDots + kDotBufBytes;
    static constexpr uintptr_t kUbYRev = kUbWsBuf + kDotBufBytes;
    static constexpr uintptr_t kUbRevOff = kUbYRev + kDotBufBytes;
    static constexpr uintptr_t kUbDotPackOff = kUbRevOff + kDotBufBytes;
    static constexpr uintptr_t kUbTileDots = kUbDotPackOff + kDotBufBytes;
    static constexpr uintptr_t kUbTmp64 = kUbTileDots + kTileDotsBytes;
    static constexpr uintptr_t kUbOffX = kUbTmp64 + kTmp64Bytes;
    static constexpr uintptr_t kUbYScr = kUbOffX + kRingSlots * kOffXSlotBytes;
    static constexpr uintptr_t kUbSyncTmp = kUbYScr + kMte3Slots * kYScrSlotBytes;
    static constexpr uintptr_t kUbAPtrs = kUbSyncTmp + PAIR_FACTOR * ALIGN_BYTES;
    static constexpr uintptr_t kUbXPtrs = kUbAPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbYPtrs = kUbXPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbXIn = kUbYPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbRing =
        ((kUbXIn + kXInBytes + (RAW_UB_ALIGN_512 - 1U)) / RAW_UB_ALIGN_512) * RAW_UB_ALIGN_512;
    static constexpr uintptr_t kUbEnd = kUbRing + kRingSlots * kRingSlotBytes;

    static_assert(kUbDots < RAW_VGATHER_BASE_LIMIT, "kUbDots must fit 16-bit vgather baseAddr");
    static_assert(kUbTileDots + kTileDotsBytes <= RAW_VGATHER_BASE_LIMIT, "kUbTileDots must fit 16-bit baseAddr");
    static_assert(kUbEnd <= RAW_UB_LIMIT_BYTES, "GemvBatchedTBigMDualKernel<false> UB overflow");
};

// Static 32B-aligned UB layout for hybrid-A 3-slot ring (total = 196,256 B <= 196,608 B).
// kUbZero8, kUbXIn, kUbDots, kUbTileDots, and all 3 ring slot starts sit below 65,536 B for 16-bit vgather base.
template <>
struct DualUbLayout<true> {
    static constexpr uint32_t kRingSlots = 3U;
    static constexpr uint32_t kSlotUsableElems = 4096U;
    static constexpr uint32_t kShiftCopies = BLK_F32_ELEMS - 1U;
    static constexpr uint32_t kMte3Slots = 1U;
    static constexpr uintptr_t kDotBufBytes = static_cast<uintptr_t>(kDualMaxN) * F32_BYTES;
    static constexpr uintptr_t kTileDotsBytes = static_cast<uintptr_t>(kDualMaxN) * ALIGN_BYTES;
    static constexpr uintptr_t kRingSlotBytes = static_cast<uintptr_t>(kSlotUsableElems + BLK_F32_ELEMS) * F32_BYTES;
    static constexpr uintptr_t kXCopyBytes = kRingSlotBytes;
    static constexpr uintptr_t kOff256Bytes = static_cast<uintptr_t>(kDualOff256Elems) * F32_BYTES;
    static constexpr uintptr_t kTmp64Bytes = static_cast<uintptr_t>(VEC_F32_ELEMS) * F32_BYTES;
    static constexpr uintptr_t kPtrBufBytes = static_cast<uintptr_t>(kDualMaxLocalBc) * sizeof(uint64_t);
    static constexpr uintptr_t kOffXBytes = static_cast<uintptr_t>(kDualHybridXChunk) * F32_BYTES;
    static constexpr uintptr_t kYScrSlotBytes = static_cast<uintptr_t>(kDualMaxN) * ALIGN_BYTES;
    static constexpr uintptr_t kXInBytes = static_cast<uintptr_t>(kDualMaxM) * F32_BYTES;

    static constexpr uintptr_t kUbZero8 = 0U;
    static constexpr uintptr_t kUbXIn = kUbZero8 + ALIGN_BYTES;
    static constexpr uintptr_t kUbDots = kUbXIn + kXInBytes;
    static constexpr uintptr_t kUbWsBuf = kUbDots + kDotBufBytes;
    static constexpr uintptr_t kUbYRev = kUbWsBuf + kDotBufBytes;
    static constexpr uintptr_t kUbTileDots = kUbYRev + kDotBufBytes;
    static constexpr uintptr_t kUbRing = kUbTileDots + kTileDotsBytes;
    static constexpr uintptr_t kUbRevOff = kUbRing + kRingSlots * kRingSlotBytes;
    static constexpr uintptr_t kUbDotPackOff = kUbRevOff + kDotBufBytes;
    static constexpr uintptr_t kUbOff256 = kUbDotPackOff + kDotBufBytes;
    static constexpr uintptr_t kUbTmp64 = kUbOff256 + kOff256Bytes;
    static constexpr uintptr_t kUbSyncTmp = kUbTmp64 + kTmp64Bytes;
    static constexpr uintptr_t kUbAPtrs = kUbSyncTmp + PAIR_FACTOR * ALIGN_BYTES;
    static constexpr uintptr_t kUbXPtrs = kUbAPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbYPtrs = kUbXPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbOffX = kUbYPtrs + kPtrBufBytes;
    static constexpr uintptr_t kUbYScr = kUbOffX + kOffXBytes;
    static constexpr uintptr_t kUbXShiftBase = kUbYScr + kYScrSlotBytes;
    static constexpr uintptr_t kUbEnd = kUbXShiftBase + kShiftCopies * kXCopyBytes;

    static_assert(
        kUbRing + (kRingSlots - 1U) * kRingSlotBytes + ALIGN_BYTES <= RAW_VGATHER_BASE_LIMIT,
        "Ring must fit 16-bit base");
    static_assert(kUbEnd <= RAW_UB_LIMIT_BYTES, "GemvBatchedTBigMDualKernel<true> UB overflow");
};

// Zero-TPipe raw CCE Dual-Engine Split-M kernel for strided-X FP32 OP_T/C:
// - kHybrid=false: 4-slot 32 KiB ring (1000 <= m <= 4096, lda == m, n <= 128, 8 < incx <= 64, |incy| > 8, beta == 0).
// - kHybrid=true:  Hybrid-A + 8-phase 2D 32B strided-X (m > 2048, incx >= 32, multiple of 8): slices with sr > 2048
//   use plain 32B-aligned 1D copy_gm_to_ubuf for A + lazy 8-shift kUbXIn[0..7]; slices with sr <= 2048 use multi-col
//   copy_gm_to_ubuf_align_b32.
template <bool kHybrid>
class GemvBatchedTBigMDualKernel {
public:
    GEMV_INLINE static void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf,
        const GemvBatchedTilingData& tiling)
    {
        if ASCEND_IS_AIV {
            DualBatchCtx ctx;
            if (!InitBatchCtx(tiling, static_cast<uint32_t>(get_block_idx()), ctx)) {
                return;
            }
            LoadBatchPtrsAndSeedTables(aArray, xArray, yArray, ctx);

            DualRingState ring;
            InitRingState(ring);
            DualMte3State mte3;
            InitMte3State(mte3);

            uint32_t preIssuedX = 0U;
            uint32_t preIssuedT = 0U;
            PreIssueFirstBatchAndBuildTables(ctx, ring, preIssuedX, preIssuedT);

            uint32_t lastPackColTile = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t k = 0U; k < ctx.localBc; ++k) {
                RunSingleBatch(ctx, k, workspace, syncBuf, preIssuedX, preIssuedT, lastPackColTile, ring, mte3);
            }
            DrainMte3(mte3);
        }
    }

private:
    using L = DualUbLayout<kHybrid>;
    static constexpr uint32_t kRingSlots = L::kRingSlots;
    static constexpr uint32_t kMte3Slots = L::kMte3Slots;
    static constexpr uint32_t kRingSlot0 = 0U;
    static constexpr uint32_t kRingSlot1 = 1U;
    static constexpr uint32_t kRingSlot2 = 2U;
    static constexpr uint32_t kRingSlot3 = 3U;

    struct DualBatchCtx {
        uint32_t m = 0U;
        uint32_t n = 0U;
        uint32_t incx = 0U;
        uint32_t logBid = 0U;
        uint32_t bFirst = 0U;
        uint32_t localBc = 0U;
        uint32_t xChunk = 0U;
        uint32_t elemUbBytes = 0U;
        uint32_t yGapBytes = 0U;
        uint32_t wsStride = 0U;
        uint64_t gStart = 0ULL;
        uint64_t gEnd = 0ULL;
        uint64_t xL2Off = 0ULL;
        uint16_t xChunkBlks = 0U;
        uint16_t wsBlks = 0U;
        uint8_t nVecReps = 0U;
        uint8_t brcbReps = 0U;
        float alpha = 1.0F;
        bool use2dX = false;
        bool negY = false;
    };

    struct DualSliceGeom {
        uint32_t rowBegin = 0U;
        uint32_t rows = 0U;
        uint32_t rowStride = 0U;
        uint32_t colTile = 1U;
        uint32_t colTiles = 1U;
        uint32_t nxChunks = 1U;
        bool usePlain = false;
    };

    struct DualRingState {
        event_t rEv[kRingSlots];
        uint32_t mis[kRingSlots];
        uint32_t edge[kRingSlots];
        uint32_t iss = 0U;
        uint32_t con = 0U;
        uint32_t totalOps = 0U;
    };

    struct DualMte3State {
        event_t yEv[kMte3Slots];
        bool used[kMte3Slots];
        uint32_t slot = 0U;
    };

    GEMV_INLINE static uint32_t RingSlot(uint32_t idx)
    {
        if constexpr (kHybrid) {
            return SafeModU32Common(idx, kRingSlots);
        } else {
            return idx & (kRingSlots - 1U);
        }
    }

    GEMV_INLINE static void InitRingState(DualRingState& ring)
    {
        ring.rEv[kRingSlot0] = EVENT_ID0;
        ring.rEv[kRingSlot1] = EVENT_ID1;
        ring.rEv[kRingSlot2] = EVENT_ID2;
        if constexpr (!kHybrid) {
            ring.rEv[kRingSlot3] = EVENT_ID3;
        }
        for (uint32_t s = 0U; s < kRingSlots; ++s) {
            ring.mis[s] = 0U;
            ring.edge[s] = 0U;
        }
        ring.iss = 0U;
        ring.con = 0U;
        ring.totalOps = 0U;
    }

    GEMV_INLINE static void InitMte3State(DualMte3State& mte3)
    {
        if constexpr (kHybrid) {
            mte3.yEv[0U] = EVENT_ID6;
            mte3.used[0U] = false;
        } else {
            mte3.yEv[0U] = EVENT_ID4;
            mte3.yEv[1U] = EVENT_ID5;
            mte3.used[0U] = false;
            mte3.used[1U] = false;
        }
        mte3.slot = 0U;
    }

    GEMV_INLINE static void DrainMte3(DualMte3State& mte3)
    {
        if ASCEND_IS_AIV {
            if constexpr (kHybrid) {
                if (mte3.used[0U]) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                    mte3.used[0U] = false;
                }
                return;
            }
            for (uint32_t s = 0U; s < kMte3Slots; ++s) {
                if (mte3.used[s]) {
                    wait_flag(PIPE_MTE3, PIPE_V, mte3.yEv[s]);
                    mte3.used[s] = false;
                }
            }
        }
    }

    GEMV_INLINE static uint64_t AlignSplitRow(uint64_t pos, uint32_t m)
    {
        const uint64_t b = SafeDivU64Common(pos, m);
        const uint32_t off = static_cast<uint32_t>(pos - b * static_cast<uint64_t>(m));
        if (off == 0U) {
            return pos;
        }
        const uint32_t aligned = ((off + (kDualFastXChunk / PAIR_FACTOR)) >> kDualSplitAlignShift)
                                 << kDualSplitAlignShift;
        if (aligned == 0U) {
            return b * static_cast<uint64_t>(m);
        }
        if (aligned >= m) {
            return (b + 1ULL) * static_cast<uint64_t>(m);
        }
        return b * static_cast<uint64_t>(m) + static_cast<uint64_t>(aligned);
    }

    GEMV_INLINE static bool ValidateEntry(const GemvBatchedTilingData& tiling, uint32_t bid)
    {
        const uint32_t usedCoreNum = tiling.usedCoreNum;
        const uint32_t m = tiling.m;
        const uint32_t n = tiling.n;
        const uint32_t bc = tiling.batchCount;
        if (usedCoreNum == 0U || bid >= usedCoreNum || m == 0U || m > kDualMaxM || n == 0U || n > kDualMaxN ||
            bc < usedCoreNum) {
            return false;
        }
        if constexpr (kHybrid) {
            const uint32_t incx = static_cast<uint32_t>(tiling.incx);
            if (incx < kDualMin2dIncx || (incx & BLK_F32_MASK) != 0U) {
                return false;
            }
        }
        return true;
    }

    GEMV_INLINE static bool ComputeCoreRowRange(
        uint32_t bid, uint32_t usedCoreNum, uint32_t m, uint32_t bc, uint32_t& logBid, uint64_t& gStart, uint64_t& gEnd)
    {
        logBid = ((usedCoreNum & 1U) == 0U) ? ((bid >> 1U) + (((bid & 1U) != 0U) ? (usedCoreNum >> 1U) : 0U)) : bid;
        const bool exactBatchSplit = (SafeModU32Common(bc, usedCoreNum) == 0U);
        if (exactBatchSplit) {
            const uint32_t bPerCore = SafeDivU32(bc, usedCoreNum);
            gStart = static_cast<uint64_t>(logBid * bPerCore) * static_cast<uint64_t>(m);
            gEnd = static_cast<uint64_t>((logBid + 1U) * bPerCore) * static_cast<uint64_t>(m);
        } else {
            const uint64_t totalRows = static_cast<uint64_t>(bc) * static_cast<uint64_t>(m);
            const uint64_t rawStart = SafeDivU64Common(static_cast<uint64_t>(logBid) * totalRows, usedCoreNum);
            const uint64_t rawEnd = SafeDivU64Common(static_cast<uint64_t>(logBid + 1U) * totalRows, usedCoreNum);
            gStart = (logBid == 0U) ? 0ULL : AlignSplitRow(rawStart, m);
            gEnd = (logBid + 1U == usedCoreNum) ? totalRows : AlignSplitRow(rawEnd, m);
        }
        return gStart < gEnd;
    }

    GEMV_INLINE static bool InitBatchCtx(const GemvBatchedTilingData& tiling, uint32_t bid, DualBatchCtx& ctx)
    {
        if (!ValidateEntry(tiling, bid)) {
            return false;
        }
        ctx.m = tiling.m;
        ctx.n = tiling.n;
        const uint32_t bc = tiling.batchCount;
        if (!ComputeCoreRowRange(bid, tiling.usedCoreNum, ctx.m, bc, ctx.logBid, ctx.gStart, ctx.gEnd)) {
            return false;
        }
        ctx.bFirst = static_cast<uint32_t>(SafeDivU64Common(ctx.gStart, ctx.m));
        const uint32_t bLast = static_cast<uint32_t>(SafeDivU64Common(ctx.gEnd - 1ULL, ctx.m));
        ctx.localBc = bLast - ctx.bFirst + 1U;
        if (ctx.localBc > kDualMaxLocalBc) {
            return false;
        }

        ctx.incx = static_cast<uint32_t>(tiling.incx);
        if constexpr (kHybrid) {
            ctx.use2dX = true;
            ctx.xChunk = kDualHybridXChunk;
            ctx.elemUbBytes = ALIGN_BYTES;
            ctx.xChunkBlks = 0U;
        } else {
            ctx.use2dX = (ctx.incx >= kDualMin2dIncx) && ((ctx.incx & BLK_F32_MASK) == 0U);
            ctx.xChunk = ctx.use2dX ? kDualX2dChunk : kDualFastXChunk;
            ctx.elemUbBytes = ctx.use2dX ? ALIGN_BYTES : (ctx.incx * F32_BYTES);
            const uint32_t xChunkSpan = (kDualFastXChunk - 1U) * ctx.incx + 1U;
            ctx.xChunkBlks = static_cast<uint16_t>((xChunkSpan + BLK_F32_ELEMS + BLK_F32_MASK) / BLK_F32_ELEMS);
        }

        const int64_t incy64 = static_cast<int64_t>(tiling.incy);
        ctx.negY = (incy64 < 0LL);
        const uint64_t absIncy = static_cast<uint64_t>(ctx.negY ? -incy64 : incy64);
        ctx.yGapBytes = static_cast<uint32_t>((absIncy - 1ULL) * static_cast<uint64_t>(F32_BYTES));
        ctx.wsStride = AlignUpU32(ctx.n, BLK_F32_ELEMS);
        ctx.wsBlks = static_cast<uint16_t>(ctx.wsStride / BLK_F32_ELEMS);
        ctx.nVecReps = static_cast<uint8_t>((ctx.n + VEC_F32_MASK) / VEC_F32_ELEMS);
        ctx.brcbReps = static_cast<uint8_t>((ctx.n + BLK_F32_MASK) / BLK_F32_ELEMS);
        const uint64_t totalXBytes =
            (1ULL + static_cast<uint64_t>(ctx.m - 1U) * static_cast<uint64_t>(ctx.incx)) * F32_BYTES * bc;
        ctx.xL2Off = GetL2BypassOffset(totalXBytes >= kDualXL2BypassMinBytes);
        ctx.alpha = tiling.alpha;
        return true;
    }

    GEMV_INLINE static void GetSliceBounds(
        uint32_t bIdx, uint64_t gStart, uint64_t gEnd, uint32_t m, uint32_t& rowBegin, uint32_t& sliceRows)
    {
        const uint64_t bBase = static_cast<uint64_t>(bIdx) * static_cast<uint64_t>(m);
        const uint64_t bLimit = bBase + static_cast<uint64_t>(m);
        const uint64_t sPos = (gStart > bBase) ? gStart : bBase;
        const uint64_t ePos = (gEnd < bLimit) ? gEnd : bLimit;
        rowBegin = static_cast<uint32_t>(sPos - bBase);
        sliceRows = static_cast<uint32_t>(ePos - sPos);
    }

    GEMV_INLINE static uint32_t ComputeNXChunks(uint32_t rows, uint32_t xChunk)
    {
        if constexpr (kHybrid) {
            (void)xChunk;
            return (rows + kDualHybridXChunk - 1U) >> kDualHybridXChunkShift;
        } else {
            return SafeDivU32(rows + xChunk - 1U, xChunk);
        }
    }

    GEMV_INLINE static void ComputeSliceGeom(const DualBatchCtx& ctx, uint32_t bIdx, DualSliceGeom& sl)
    {
        GetSliceBounds(bIdx, ctx.gStart, ctx.gEnd, ctx.m, sl.rowBegin, sl.rows);
        sl.rowStride = AlignUpU32(sl.rows, VEC_F32_ELEMS);
        sl.nxChunks = ComputeNXChunks(sl.rows, ctx.xChunk);
        if constexpr (kHybrid) {
            if (sl.rows > kDualPlainThresh) {
                sl.usePlain = true;
                sl.colTile = 1U;
                sl.colTiles = ctx.n;
                return;
            }
            sl.usePlain = false;
            const uint32_t rawTile = SafeDivU32(L::kSlotUsableElems, sl.rowStride);
            sl.colTile = (rawTile >= BLK_F32_ELEMS) ? (rawTile & ~BLK_F32_MASK) : ((rawTile > 0U) ? rawTile : 1U);
            sl.colTiles = SafeDivU32(ctx.n + sl.colTile - 1U, sl.colTile);
        } else {
            sl.usePlain = false;
            const uint32_t rawTile = SafeDivU32(L::kRingSlotElems, sl.rowStride);
            sl.colTile = (rawTile >= BLK_F32_ELEMS) ? (rawTile & ~BLK_F32_MASK) : ((rawTile > 0U) ? rawTile : 1U);
            sl.colTiles = SafeDivU32(ctx.n + sl.colTile - 1U, sl.colTile);
        }
    }

    GEMV_INLINE static void LoadBatchPtrsAndSeedTables(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, const DualBatchCtx& ctx)
    {
        if ASCEND_IS_AIV {
            const uint32_t ptrBytes = ctx.localBc * static_cast<uint32_t>(sizeof(uint64_t));
            copy_gm_to_ubuf_align_b32(
                RawUbPtr<uint64_t>(L::kUbAPtrs), reinterpret_cast<__gm__ uint64_t*>(aArray) + ctx.bFirst, 0, 1,
                ptrBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(
                RawUbPtr<uint64_t>(L::kUbXPtrs), reinterpret_cast<__gm__ uint64_t*>(xArray) + ctx.bFirst, 0, 1,
                ptrBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(
                RawUbPtr<uint64_t>(L::kUbYPtrs), reinterpret_cast<__gm__ uint64_t*>(yArray) + ctx.bFirst, 0, 1,
                ptrBytes, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

            if constexpr (kHybrid) {
                __ubuf__ float* z8 = RawUbPtr<float>(L::kUbZero8);
                for (uint32_t i = 0U; i < BLK_F32_ELEMS; ++i) {
                    z8[i] = 0.0F;
                }
                __ubuf__ uint32_t* off256 = RawUbPtr<uint32_t>(L::kUbOff256);
                __ubuf__ uint32_t* offX = RawUbPtr<uint32_t>(L::kUbOffX);
#pragma clang loop unroll(disable)
                for (uint32_t i = 0U; i < VEC_F32_ELEMS; ++i) {
                    off256[i] = i * F32_BYTES;
                    offX[i] = i * ALIGN_BYTES;
                }
            } else {
                __ubuf__ uint32_t* off0 = RawUbPtr<uint32_t>(L::kUbOffX);
                const uint32_t slot0Base = static_cast<uint32_t>(L::kUbRing);
#pragma clang loop unroll(disable)
                for (uint32_t i = 0U; i < VEC_F32_ELEMS; ++i) {
                    off0[i] = slot0Base + i * ctx.elemUbBytes;
                }
            }
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        }
    }

    GEMV_INLINE static void ExpandGatherOffsetTables(const DualBatchCtx& ctx)
    {
        if ASCEND_IS_AIV {
            if constexpr (kHybrid) {
                BuildSeqVecU32(
                    RawUbPtr<int32_t>(L::kUbOff256), RawUbPtr<int32_t>(L::kUbTmp64), F32_BYTES, kDualOff256Elems);
                BuildSeqVecU32(
                    RawUbPtr<int32_t>(L::kUbOffX), RawUbPtr<int32_t>(L::kUbTmp64), ALIGN_BYTES, kDualHybridXChunk);
            } else {
                BuildSeqVecU32(
                    RawUbPtr<int32_t>(L::kUbOffX), RawUbPtr<int32_t>(L::kUbTmp64), ctx.elemUbBytes, ctx.xChunk);
                const uint8_t offReps = static_cast<uint8_t>(ctx.xChunk / VEC_F32_ELEMS);
                set_mask_norm();
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                for (uint32_t s = 1U; s < kRingSlots; ++s) {
                    vector_dup(
                        RawUbPtr<int32_t>(L::kUbTmp64), static_cast<int32_t>(s * L::kRingSlotBytes), 1, 1, 1,
                        RAW_VEC_REP_BLKS, 0);
                    pipe_barrier(PIPE_V);
                    vadd(
                        RawUbPtr<int32_t>(L::kUbOffX + static_cast<uintptr_t>(s) * L::kOffXSlotBytes),
                        RawUbPtr<int32_t>(L::kUbOffX), RawUbPtr<int32_t>(L::kUbTmp64), offReps, 1, 1, 1,
                        RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, 0);
                    pipe_barrier(PIPE_V);
                }
            }
        }
    }

    GEMV_INLINE static uint32_t CountTotalRingOps(const DualBatchCtx& ctx)
    {
        uint32_t total = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t k = 0U; k < ctx.localBc; ++k) {
            DualSliceGeom sl;
            ComputeSliceGeom(ctx, ctx.bFirst + k, sl);
            total += sl.nxChunks + sl.colTiles;
        }
        return total;
    }

    GEMV_INLINE static void PreIssueFirstBatchAndBuildTables(
        const DualBatchCtx& ctx, DualRingState& ring, uint32_t& initXcIss, uint32_t& initTiIss)
    {
        if ASCEND_IS_AIV {
            DualSliceGeom sl0;
            ComputeSliceGeom(ctx, ctx.bFirst, sl0);
            const uint64_t a0 = RawUbPtr<uint64_t>(L::kUbAPtrs)[0U];
            const uint64_t x0 = RawUbPtr<uint64_t>(L::kUbXPtrs)[0U];
            initXcIss = 0U;
            initTiIss = 0U;
            while (ring.iss < kRingSlots - 1U && (initXcIss < sl0.nxChunks || initTiIss < sl0.colTiles)) {
                if (initXcIss < sl0.nxChunks) {
                    IssueXChunk(ctx, x0, sl0.rowBegin, sl0.rows, sl0.nxChunks, initXcIss++, ring);
                } else {
                    IssueASliceTile(ctx, sl0, a0, initTiIss++, ring);
                }
            }

            if (ctx.negY) {
                __ubuf__ uint32_t* revOff = RawUbPtr<uint32_t>(L::kUbRevOff);
#pragma clang loop unroll(disable)
                for (uint32_t c = 0U; c < kDualMaxN; ++c) {
                    revOff[c] = (c < ctx.n) ? ((ctx.n - 1U - c) * F32_BYTES) : 0U;
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);

            ring.totalOps = CountTotalRingOps(ctx);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            ExpandGatherOffsetTables(ctx);
        }
    }

    GEMV_INLINE static void IssueX2dEdgeGuards(
        uintptr_t dstUb, uint64_t chunkAddr, uint64_t xL2Off, uint64_t xStepBytes, uint32_t cnt, bool guardFirst,
        bool guardLast, uint32_t& slotEdge)
    {
        if ASCEND_IS_AIV {
            if (guardFirst) {
                copy_gm_to_ubuf_align_b32(
                    RawUbPtr<void>(dstUb), reinterpret_cast<__gm__ void*>(chunkAddr + xL2Off), 0, 1, F32_BYTES, 0, 0, 0,
                    0);
                slotEdge |= kDualEdgeGuardFirst;
            }
            if (guardLast && (!guardFirst || cnt > 1U)) {
                const uint32_t li = cnt - 1U;
                copy_gm_to_ubuf_align_b32(
                    RawUbPtr<void>(dstUb + static_cast<uintptr_t>(li) * ALIGN_BYTES),
                    reinterpret_cast<__gm__ void*>(chunkAddr + static_cast<uint64_t>(li) * xStepBytes + xL2Off), 0, 1,
                    F32_BYTES, 0, 0, 0, 0);
                slotEdge |= kDualEdgeGuardLast;
            }
        }
    }

    GEMV_INLINE static void IssueX2dPhaseLoads(
        uintptr_t dstUb, uint64_t chunkAddr, uint64_t xL2Off, uint32_t absElem, uint32_t cnt, uint32_t m, uint32_t incx,
        uint32_t misBytes, uint32_t& slotMis, uint32_t& slotEdge)
    {
        if ASCEND_IS_AIV {
            const uint64_t xStepBytes = static_cast<uint64_t>(incx) * F32_BYTES;
            const uint16_t srcStride = static_cast<uint16_t>(incx - 1U);
            constexpr uint16_t kDstStride = static_cast<uint16_t>(kDualX2dPhases - 1U);
            const bool guardFirst = (absElem == 0U && misBytes != 0U);
            const bool guardLast = (absElem + cnt == m);
            const uint32_t iStart = guardFirst ? 1U : 0U;
            const uint32_t iEnd = guardLast ? (cnt - 1U) : cnt;
            if (iStart < iEnd) {
                const uint32_t fastCnt = iEnd - iStart;
                const uint64_t fastAddr = chunkAddr + static_cast<uint64_t>(iStart) * xStepBytes;
                const uint64_t alignedBase = (fastAddr & ~ALIGN_MASK_U64) + xL2Off;
                const uintptr_t dstBase = dstUb + static_cast<uintptr_t>(iStart) * ALIGN_BYTES;
#pragma unroll
                for (uint32_t p = 0U; p < kDualX2dPhases; ++p) {
                    if (p < fastCnt) {
                        const uint16_t bp = static_cast<uint16_t>(((fastCnt - 1U - p) / kDualX2dPhases) + 1U);
                        copy_gm_to_ubuf(
                            RawUbPtr<void>(dstBase + static_cast<uintptr_t>(p) * ALIGN_BYTES),
                            reinterpret_cast<__gm__ void*>(alignedBase + static_cast<uint64_t>(p) * xStepBytes), 0, bp,
                            1U, srcStride, kDstStride);
                    }
                }
                slotMis = misBytes;
            } else {
                slotMis = 0U;
            }
            IssueX2dEdgeGuards(dstUb, chunkAddr, xL2Off, xStepBytes, cnt, guardFirst, guardLast, slotEdge);
        }
    }

    GEMV_INLINE static void IssueXNonHybridBody(
        const DualBatchCtx& ctx, uintptr_t dstUb, uint64_t chunkAddr, uint32_t absElem, uint32_t cnt, uint32_t xc,
        uint32_t sliceNXChunks, uint32_t misBytes, uint32_t& slotMis, uint32_t& slotEdge)
    {
        if ASCEND_IS_AIV {
            if (ctx.use2dX) {
                IssueX2dPhaseLoads(
                    dstUb, chunkAddr, ctx.xL2Off, absElem, cnt, ctx.m, ctx.incx, misBytes, slotMis, slotEdge);
            } else if (
                (xc + 1U < sliceNXChunks || absElem + kDualFastXChunk < ctx.m) && (absElem > 0U || misBytes == 0U)) {
                const uint64_t alignedAddr = (chunkAddr & ~ALIGN_MASK_U64) + ctx.xL2Off;
                copy_gm_to_ubuf(
                    RawUbPtr<void>(dstUb), reinterpret_cast<__gm__ void*>(alignedAddr), 0, 1, ctx.xChunkBlks, 0, 0);
                slotMis = misBytes;
            } else {
                const uint32_t span = (cnt - 1U) * ctx.incx + 1U;
                copy_gm_to_ubuf_align_b32(
                    RawUbPtr<void>(dstUb), reinterpret_cast<__gm__ void*>(chunkAddr + ctx.xL2Off), 0, 1,
                    span * F32_BYTES, 0, 0, 0, 0);
                slotMis = 0U;
            }
        }
    }

    GEMV_INLINE static void IssueXChunk(
        const DualBatchCtx& ctx, uint64_t xAddr, uint32_t rowBegin, uint32_t sliceRows, uint32_t sliceNXChunks,
        uint32_t xc, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            const uint32_t s = RingSlot(ring.iss);
            if (ring.iss >= kRingSlots) {
                wait_flag(PIPE_V, PIPE_MTE2, ring.rEv[s]);
            }
            const uintptr_t dstUb = L::kUbRing + static_cast<uintptr_t>(s) * L::kRingSlotBytes;
            const uint32_t startElem = kHybrid ? (xc << kDualHybridXChunkShift) : (xc * ctx.xChunk);
            const uint32_t cnt = (sliceRows - startElem < ctx.xChunk) ? (sliceRows - startElem) : ctx.xChunk;
            const uint32_t absElem = rowBegin + startElem;
            const uint64_t xStepBytes = static_cast<uint64_t>(ctx.incx) * F32_BYTES;
            const uint64_t chunkAddr = xAddr + static_cast<uint64_t>(absElem) * xStepBytes;
            const uint32_t misBytes = static_cast<uint32_t>(chunkAddr & ALIGN_MASK_U64);
            ring.edge[s] = 0U;
            if constexpr (kHybrid) {
                (void)sliceNXChunks;
                IssueX2dPhaseLoads(
                    dstUb, chunkAddr, ctx.xL2Off, absElem, cnt, ctx.m, ctx.incx, misBytes, ring.mis[s], ring.edge[s]);
            } else {
                IssueXNonHybridBody(
                    ctx, dstUb, chunkAddr, absElem, cnt, xc, sliceNXChunks, misBytes, ring.mis[s], ring.edge[s]);
            }
            set_flag(PIPE_MTE2, PIPE_V, ring.rEv[s]);
            ++ring.iss;
        }
    }

    GEMV_INLINE static void IssueAPlain1(
        const DualBatchCtx& ctx, uint64_t aAddr, uint32_t rowBegin, uint32_t sliceRows, uint32_t col,
        DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            const uint32_t s = RingSlot(ring.iss);
            if (ring.iss >= kRingSlots) {
                wait_flag(PIPE_V, PIPE_MTE2, ring.rEv[s]);
            }
            const uintptr_t dstUb = L::kUbRing + static_cast<uintptr_t>(s) * L::kRingSlotBytes;
            const uint64_t aColAddr =
                aAddr + (static_cast<uint64_t>(col) * static_cast<uint64_t>(ctx.m) + rowBegin) * F32_BYTES;
            const uint32_t misBytes = static_cast<uint32_t>(aColAddr & ALIGN_MASK_U64);
            const uint32_t misFloats = misBytes >> kDualF32Shift;
            const uint32_t padEnd = (BLK_F32_ELEMS - ((misFloats + sliceRows) & BLK_F32_MASK)) & BLK_F32_MASK;
            const bool guardStart = (col == 0U && rowBegin < misFloats);
            const bool guardEnd = (col + 1U == ctx.n && (ctx.m - rowBegin - sliceRows) < padEnd);
            if (!guardStart && !guardEnd) {
                const uint16_t blks = static_cast<uint16_t>((misFloats + sliceRows + BLK_F32_MASK) / BLK_F32_ELEMS);
                copy_gm_to_ubuf(
                    RawUbPtr<void>(dstUb), reinterpret_cast<__gm__ void*>(aColAddr & ~ALIGN_MASK_U64), 0, 1, blks, 0,
                    0);
                ring.mis[s] = misBytes;
            } else {
                copy_gm_to_ubuf_align_b32(
                    RawUbPtr<void>(dstUb), reinterpret_cast<__gm__ void*>(aColAddr), 0, 1, sliceRows * F32_BYTES, 0, 0,
                    0, 0);
                ring.mis[s] = 0U;
            }
            set_flag(PIPE_MTE2, PIPE_V, ring.rEv[s]);
            ++ring.iss;
        }
    }

    GEMV_INLINE static void IssueAMulti(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint64_t aAddr, uint32_t ti, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            const uint32_t s = RingSlot(ring.iss);
            if (ring.iss >= kRingSlots) {
                wait_flag(PIPE_V, PIPE_MTE2, ring.rEv[s]);
            }
            const uint32_t localCol = ti * sl.colTile;
            const uint32_t cnt = (ctx.n - localCol < sl.colTile) ? (ctx.n - localCol) : sl.colTile;
            const uint64_t srcAddr =
                aAddr + (static_cast<uint64_t>(localCol) * static_cast<uint64_t>(ctx.m) + sl.rowBegin) * F32_BYTES;
            const uint32_t lenBytes = sl.rows * F32_BYTES;
            const uint32_t srcGapBytes = (ctx.m - sl.rows) * F32_BYTES;
            const uint32_t dstGapBlks = (sl.rowStride - AlignUpU32(sl.rows, BLK_F32_ELEMS)) / BLK_F32_ELEMS;
            copy_gm_to_ubuf_align_b32(
                RawUbPtr<void>(L::kUbRing + static_cast<uintptr_t>(s) * L::kRingSlotBytes),
                reinterpret_cast<__gm__ void*>(srcAddr), 0, static_cast<uint16_t>(cnt), lenBytes, 0, 0, srcGapBytes,
                static_cast<uint16_t>(dstGapBlks));
            set_flag(PIPE_MTE2, PIPE_V, ring.rEv[s]);
            ++ring.iss;
        }
    }

    GEMV_INLINE static void IssueASliceTile(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint64_t aAddr, uint32_t ti, DualRingState& ring)
    {
        if constexpr (kHybrid) {
            if (sl.usePlain) {
                IssueAPlain1(ctx, aAddr, sl.rowBegin, sl.rows, ti, ring);
                return;
            }
        }
        IssueAMulti(ctx, sl, aAddr, ti, ring);
    }

    GEMV_INLINE static void ReleaseRingSlot(uint32_t s, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            if (ring.con + kRingSlots < ring.totalOps) {
                set_flag(PIPE_V, PIPE_MTE2, ring.rEv[s]);
            }
            ++ring.con;
        }
    }

    GEMV_INLINE static void GatherXEdgeFixup(
        __ubuf__ uint32_t* xDst, __ubuf__ uint32_t* offS, uint32_t base0, uint32_t cnt, uint32_t edgeMask)
    {
        if ASCEND_IS_AIV {
            pipe_barrier(PIPE_V);
            if ((edgeMask & kDualEdgeGuardFirst) != 0U) {
                set_vector_mask(0ULL, 1ULL);
                vgather(xDst, offS, base0, RAW_VEC_REP_BLKS, 1);
            }
            if ((edgeMask & kDualEdgeGuardLast) != 0U) {
                const uint32_t li = cnt - 1U;
                const uint32_t lg = li & ~VEC_F32_MASK;
                const uint32_t ll = li & VEC_F32_MASK;
                set_vector_mask(0ULL, 1ULL << ll);
                vgather(xDst + lg, offS + lg, base0, RAW_VEC_REP_BLKS, 1);
            }
        }
    }

    GEMV_INLINE static void GatherXFromRing(
        uint32_t s, uint32_t startElem, uint32_t cnt, uint32_t misBytes, uint32_t edgeMask)
    {
        if ASCEND_IS_AIV {
            uint32_t base0 = 0U;
            __ubuf__ uint32_t* offS = nullptr;
            if constexpr (kHybrid) {
                base0 = static_cast<uint32_t>(L::kUbRing + static_cast<uintptr_t>(s) * L::kRingSlotBytes);
                offS = RawUbPtr<uint32_t>(L::kUbOffX);
            } else {
                offS = RawUbPtr<uint32_t>(L::kUbOffX + static_cast<uintptr_t>(s) * L::kOffXSlotBytes);
            }
            __ubuf__ uint32_t* xDst = RawUbPtr<uint32_t>(L::kUbXIn) + startElem;
            set_mask_norm();
            const uint32_t full = cnt / VEC_F32_ELEMS;
            const uint32_t rem = cnt & VEC_F32_MASK;
            if (full > 0U) {
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                vgather(xDst, offS, base0 + misBytes, RAW_VEC_REP_BLKS, static_cast<uint8_t>(full));
            }
            if (rem > 0U) {
                set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
                vgather(
                    xDst + full * VEC_F32_ELEMS, offS + full * VEC_F32_ELEMS, base0 + misBytes, RAW_VEC_REP_BLKS, 1);
            }
            if (edgeMask != 0U) {
                GatherXEdgeFixup(xDst, offS, base0, cnt, edgeMask);
            }
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static uintptr_t XCopyOff(uint32_t misFloats)
    {
        if constexpr (kHybrid) {
            return (misFloats == 0U) ? L::kUbXIn :
                                       (L::kUbXShiftBase + static_cast<uintptr_t>(misFloats - 1U) * L::kXCopyBytes);
        } else {
            (void)misFloats;
            return L::kUbXIn;
        }
    }

    GEMV_INLINE static void BuildShiftedX(uint32_t misFloats, uint32_t sliceRows)
    {
        if constexpr (kHybrid) {
            if ASCEND_IS_AIV {
                __ubuf__ uint32_t* dstU = RawUbPtr<uint32_t>(XCopyOff(misFloats));
                __ubuf__ uint32_t* off256 = RawUbPtr<uint32_t>(L::kUbOff256);
                const uint32_t total = misFloats + sliceRows;
                const uint32_t f256 = total >> kDualOff256Shift;
                const uint32_t rem256 = total & kDualOff256Mask;
                const uint32_t rem64 = rem256 / VEC_F32_ELEMS;
                const uint32_t remTail = rem256 & VEC_F32_MASK;
                constexpr uint8_t kReps256 = static_cast<uint8_t>(kDualOff256Elems / VEC_F32_ELEMS);
                set_mask_norm();
                if (f256 > 0U) {
                    set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
#pragma clang loop unroll(disable)
                    for (uint32_t b = 0U; b < f256; ++b) {
                        const uint32_t srcBase =
                            static_cast<uint32_t>(L::kUbXIn) + (b * kDualOff256Elems - misFloats) * F32_BYTES;
                        vgather(dstU + (b << kDualOff256Shift), off256, srcBase, RAW_VEC_REP_BLKS, kReps256);
                    }
                }
                const uint32_t baseOff = f256 << kDualOff256Shift;
                if (rem64 > 0U) {
                    set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                    const uint32_t srcBase = static_cast<uint32_t>(L::kUbXIn) + (baseOff - misFloats) * F32_BYTES;
                    vgather(dstU + baseOff, off256, srcBase, RAW_VEC_REP_BLKS, static_cast<uint8_t>(rem64));
                }
                if (remTail > 0U) {
                    const uint32_t tailOff = baseOff + rem64 * VEC_F32_ELEMS;
                    set_vector_mask(0ULL, (1ULL << remTail) - 1ULL);
                    const uint32_t srcBase = static_cast<uint32_t>(L::kUbXIn) + (tailOff - misFloats) * F32_BYTES;
                    vgather(dstU + tailOff, off256, srcBase, RAW_VEC_REP_BLKS, 1);
                }
                pipe_barrier(PIPE_V);
            }
        }
    }

    GEMV_INLINE static void FoldSingleCol64(__ubuf__ float* aW, uint32_t full64)
    {
        if ASCEND_IS_AIV {
            uint32_t active = full64;
            if (active > 1U) {
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                while (active > 1U) {
                    const uint32_t half = (active + 1U) >> 1U;
                    const uint32_t fold = active - half;
                    vadd(
                        aW, aW, aW + half * VEC_F32_ELEMS, static_cast<uint8_t>(fold), 1, 1, 1, RAW_VEC_REP_BLKS,
                        RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                    pipe_barrier(PIPE_V);
                    active = half;
                }
            }
        }
    }

    GEMV_INLINE static void ComputeAColShift(uint32_t s, uint32_t col, uint32_t sliceRows, uint32_t misFloats)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* aW = RawUbPtr<float>(L::kUbRing + static_cast<uintptr_t>(s) * L::kRingSlotBytes);
            __ubuf__ float* xI = RawUbPtr<float>(XCopyOff(misFloats));
            const uint32_t total = misFloats + sliceRows;
            const uint32_t full64 = total / VEC_F32_ELEMS;
            const uint32_t rem = total & VEC_F32_MASK;
            const uint64_t remMask = (rem > 0U) ? ((1ULL << rem) - 1ULL) : 0ULL;

            set_mask_norm();
            if (misFloats > 0U) {
                set_vector_mask(0ULL, (1ULL << misFloats) - 1ULL);
                vector_dup(aW, 0.0F, 1, 1, 1, RAW_VEC_REP_BLKS, 0);
                pipe_barrier(PIPE_V);
            }
            if (full64 > 0U) {
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                vmul(
                    aW, aW, xI, static_cast<uint8_t>(full64), 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS,
                    RAW_VEC_REP_BLKS);
            }
            if (rem > 0U) {
                set_vector_mask(0ULL, remMask);
                const uint32_t tailOff = full64 * VEC_F32_ELEMS;
                vmul(
                    aW + tailOff, aW + tailOff, xI + tailOff, 1, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS,
                    RAW_VEC_REP_BLKS);
            }
            pipe_barrier(PIPE_V);
            if (full64 > 0U && rem > 0U) {
                set_vector_mask(0ULL, remMask);
                vadd(
                    aW, aW, aW + full64 * VEC_F32_ELEMS, 1, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS,
                    RAW_VEC_REP_BLKS);
                pipe_barrier(PIPE_V);
            }
            FoldSingleCol64(aW, full64);
            set_vector_mask(0ULL, (full64 > 0U) ? RAW_VEC_MASK_ALL : remMask);
            vcadd(RawUbPtr<float>(L::kUbTileDots) + col * BLK_F32_ELEMS, aW, 1, 1, 1, RAW_VEC_REP_BLKS, 0);
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void MulColsWithX(
        __ubuf__ float* aSlot, __ubuf__ float* xIn, uint32_t cnt, uint32_t sliceRowStride, uint32_t full64,
        uint32_t rem, uint64_t remMask)
    {
        if ASCEND_IS_AIV {
            set_mask_norm();
            if (full64 > 0U) {
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                for (uint32_t c = 0U; c < cnt; ++c) {
                    __ubuf__ float* aCol = aSlot + c * sliceRowStride;
                    vmul(
                        aCol, aCol, xIn, static_cast<uint8_t>(full64), 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS,
                        RAW_VEC_REP_BLKS);
                }
            }
            if (rem > 0U) {
                set_vector_mask(0ULL, remMask);
                const uint32_t tailOff = full64 * VEC_F32_ELEMS;
                for (uint32_t c = 0U; c < cnt; ++c) {
                    __ubuf__ float* aCol = aSlot + c * sliceRowStride + tailOff;
                    vmul(aCol, aCol, xIn + tailOff, 1, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                }
            }
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void FoldMultiCols64(
        __ubuf__ float* aSlot, uint32_t cnt, uint32_t sliceRowStride, uint32_t full64)
    {
        if ASCEND_IS_AIV {
            uint32_t active = full64;
            if (active <= 1U) {
                return;
            }
            set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
            while (active > 1U) {
                const uint32_t half = (active + 1U) >> 1U;
                const uint32_t fold = active - half;
                const uint32_t halfOff = half * VEC_F32_ELEMS;
                for (uint32_t c = 0U; c < cnt; ++c) {
                    __ubuf__ float* aCol = aSlot + c * sliceRowStride;
                    vadd(
                        aCol, aCol, aCol + halfOff, static_cast<uint8_t>(fold), 1, 1, 1, RAW_VEC_REP_BLKS,
                        RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                }
                pipe_barrier(PIPE_V);
                active = half;
            }
        }
    }

    GEMV_INLINE static void ComputeAMulti(
        uint32_t s, uint32_t ti, uint32_t localCol, uint32_t cnt, uint32_t sliceRows, uint32_t sliceRowStride,
        bool needPackDots)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* aSlot = RawUbPtr<float>(L::kUbRing + static_cast<uintptr_t>(s) * L::kRingSlotBytes);
            __ubuf__ float* xIn = RawUbPtr<float>(L::kUbXIn);
            const uint32_t full64 = sliceRows / VEC_F32_ELEMS;
            const uint32_t rem = sliceRows & VEC_F32_MASK;
            const uint64_t remMask = (rem > 0U) ? ((1ULL << rem) - 1ULL) : 0ULL;
            const uint16_t colBlks = static_cast<uint16_t>(sliceRowStride / BLK_F32_ELEMS);

            MulColsWithX(aSlot, xIn, cnt, sliceRowStride, full64, rem, remMask);
            if (full64 > 0U && rem > 0U) {
                set_vector_mask(0ULL, remMask);
                const uint32_t tailOff = full64 * VEC_F32_ELEMS;
                for (uint32_t c = 0U; c < cnt; ++c) {
                    __ubuf__ float* aCol = aSlot + c * sliceRowStride;
                    vadd(aCol, aCol, aCol + tailOff, 1, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                }
                pipe_barrier(PIPE_V);
            }
            FoldMultiCols64(aSlot, cnt, sliceRowStride, full64);
            set_vector_mask(0ULL, (full64 > 0U) ? RAW_VEC_MASK_ALL : remMask);
            __ubuf__ float* dstDot = needPackDots ? (RawUbPtr<float>(L::kUbTileDots) + ti * BLK_F32_ELEMS) :
                                                    (RawUbPtr<float>(L::kUbDots) + localCol);
            vcadd(dstDot, aSlot, static_cast<uint8_t>(cnt), 1, 1, colBlks, 0);
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void MaybeBuildDotPackTable(uint32_t n, uint32_t sliceColTile, uint32_t& lastPackColTile)
    {
        if ASCEND_IS_AIV {
            if (sliceColTile >= BLK_F32_ELEMS || sliceColTile == lastPackColTile) {
                return;
            }
            if (lastPackColTile != 0U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            }
            __ubuf__ uint32_t* packOff = RawUbPtr<uint32_t>(L::kUbDotPackOff);
#pragma clang loop unroll(disable)
            for (uint32_t col = 0U; col < kDualMaxN; ++col) {
                const uint32_t ti = SafeDivU32(col, sliceColTile);
                const uint32_t cInTi = col - ti * sliceColTile;
                packOff[col] = (col < n) ? (ti * ALIGN_BYTES + cInTi * F32_BYTES) : 0U;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            lastPackColTile = sliceColTile;
        }
    }

    GEMV_INLINE static void RunStage1GatherX(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint64_t xAddr, uint64_t aAddr, uint32_t& xcIss,
        uint32_t& tiIss, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
            for (uint32_t xc = 0U; xc < sl.nxChunks; ++xc) {
                if (xcIss < sl.nxChunks) {
                    IssueXChunk(ctx, xAddr, sl.rowBegin, sl.rows, sl.nxChunks, xcIss++, ring);
                } else if (tiIss < sl.colTiles) {
                    IssueASliceTile(ctx, sl, aAddr, tiIss++, ring);
                }
                const uint32_t s = RingSlot(ring.con);
                wait_flag(PIPE_MTE2, PIPE_V, ring.rEv[s]);
                const uint32_t startElem = kHybrid ? (xc << kDualHybridXChunkShift) : (xc * ctx.xChunk);
                const uint32_t cnt = (sl.rows - startElem < ctx.xChunk) ? (sl.rows - startElem) : ctx.xChunk;
                GatherXFromRing(s, startElem, cnt, ring.mis[s], ring.edge[s]);
                ReleaseRingSlot(s, ring);
            }
        }
    }

    GEMV_INLINE static void IssueStage2NextMte(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint64_t aAddr, uint64_t xNxtAddr, bool hasNext,
        uint32_t nxtRowBegin, uint32_t nxtSliceRows, uint32_t nxtNXChunks, bool isHead, GM_ADDR syncBuf,
        uint32_t& tiIss, uint32_t& nxtXcIss, bool& prefetchedFlag, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            if (tiIss < sl.colTiles) {
                IssueASliceTile(ctx, sl, aAddr, tiIss++, ring);
            } else if (hasNext && nxtXcIss < nxtNXChunks) {
                IssueXChunk(ctx, xNxtAddr, nxtRowBegin, nxtSliceRows, nxtNXChunks, nxtXcIss++, ring);
            } else if (isHead && !prefetchedFlag) {
                __gm__ uint32_t* flagGm = reinterpret_cast<__gm__ uint32_t*>(syncBuf) +
                                          static_cast<uint64_t>(ctx.logBid) * RAW_SYNC_SLOT_U32_STRIDE;
                QueueRawSyncFlagRead<EVENT_ID6>(RawUbPtr<uint32_t>(L::kUbSyncTmp), flagGm);
                prefetchedFlag = true;
            }
        }
    }

    GEMV_INLINE static void ConsumeStage2PlainTile(
        uint32_t s, uint32_t ti, uint32_t sliceRows, DualRingState& ring, uint32_t& xBuiltMask)
    {
        if ASCEND_IS_AIV {
            const uint32_t misFloats = ring.mis[s] >> kDualF32Shift;
            if ((xBuiltMask & (1U << misFloats)) == 0U) {
                BuildShiftedX(misFloats, sliceRows);
                xBuiltMask |= (1U << misFloats);
            }
            wait_flag(PIPE_MTE2, PIPE_V, ring.rEv[s]);
            ComputeAColShift(s, ti, sliceRows, misFloats);
            ReleaseRingSlot(s, ring);
        }
    }

    GEMV_INLINE static void ConsumeStage2Tile(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint32_t ti, bool needPackDots, uint32_t& xBuiltMask,
        DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            const uint32_t s = RingSlot(ring.con);
            if constexpr (kHybrid) {
                if (sl.usePlain) {
                    ConsumeStage2PlainTile(s, ti, sl.rows, ring, xBuiltMask);
                    return;
                }
            } else {
                (void)xBuiltMask;
            }
            const uint32_t localCol = ti * sl.colTile;
            const uint32_t cnt = (ctx.n - localCol < sl.colTile) ? (ctx.n - localCol) : sl.colTile;
            wait_flag(PIPE_MTE2, PIPE_V, ring.rEv[s]);
            ComputeAMulti(s, ti, localCol, cnt, sl.rows, sl.rowStride, needPackDots);
            ReleaseRingSlot(s, ring);
        }
    }

    GEMV_INLINE static void RunStage2ComputeA(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint64_t aAddr, uint64_t xNxtAddr, bool hasNext,
        uint32_t nxtRowBegin, uint32_t nxtSliceRows, uint32_t nxtNXChunks, bool isHead, GM_ADDR syncBuf,
        bool needPackDots, uint32_t& tiIss, uint32_t& nxtXcIss, bool& prefetchedFlag, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            uint32_t xBuiltMask = 1U;
#pragma clang loop unroll(disable)
            for (uint32_t ti = 0U; ti < sl.colTiles; ++ti) {
                IssueStage2NextMte(
                    ctx, sl, aAddr, xNxtAddr, hasNext, nxtRowBegin, nxtSliceRows, nxtNXChunks, isHead, syncBuf, tiIss,
                    nxtXcIss, prefetchedFlag, ring);
                ConsumeStage2Tile(ctx, sl, ti, needPackDots, xBuiltMask, ring);
            }
        }
    }

    GEMV_INLINE static void PublishTail(
        const DualBatchCtx& ctx, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t bIdx, DualMte3State& mte3)
    {
        if ASCEND_IS_AIV {
            DrainMte3(mte3);
            constexpr event_t kPubEv = kHybrid ? EVENT_ID6 : EVENT_ID7;
            const uint32_t slotIdx = ctx.logBid - 1U;
            __gm__ float* wsGm =
                reinterpret_cast<__gm__ float*>(workspace) + static_cast<uint64_t>(bIdx) * ctx.wsStride;
            __gm__ uint32_t* flagGm =
                reinterpret_cast<__gm__ uint32_t*>(syncBuf) + static_cast<uint64_t>(slotIdx) * RAW_SYNC_SLOT_U32_STRIDE;
            PublishWsAndSignalRawSyncFlag<kPubEv>(
                wsGm, RawUbPtr<void>(L::kUbDots), ctx.wsBlks, RawUbPtr<uint32_t>(L::kUbSyncTmp), flagGm);
            event_t pubEv = kPubEv;
            wait_flag(PIPE_MTE3, PIPE_V, pubEv);
        }
    }

    GEMV_INLINE static void FlushY(const DualBatchCtx& ctx, uint64_t yAddr, DualMte3State& mte3)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* dots = RawUbPtr<float>(L::kUbDots);
            set_mask_norm();
            if (ctx.alpha != 1.0F) {
                float alphaVal = ctx.alpha;
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                vmuls(dots, dots, alphaVal, ctx.nVecReps, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                pipe_barrier(PIPE_V);
            }
            const uint32_t ms = kHybrid ? 0U : mte3.slot;
            event_t ev = kHybrid ? EVENT_ID6 : mte3.yEv[ms];
            if (mte3.used[ms]) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            __ubuf__ uint32_t* expSrc = reinterpret_cast<__ubuf__ uint32_t*>(dots);
            if (ctx.negY) {
                __ubuf__ uint32_t* yRev = RawUbPtr<uint32_t>(L::kUbYRev);
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                vgather(
                    yRev, RawUbPtr<uint32_t>(L::kUbRevOff), static_cast<uint32_t>(L::kUbDots), RAW_VEC_REP_BLKS,
                    ctx.nVecReps);
                pipe_barrier(PIPE_V);
                expSrc = yRev;
            }
            const uintptr_t yScrOff =
                kHybrid ? L::kUbYScr : (L::kUbYScr + static_cast<uintptr_t>(ms) * L::kYScrSlotBytes);
            __ubuf__ uint32_t* yScr = RawUbPtr<uint32_t>(yScrOff);
            set_vector_mask(RAW_VEC_MASK_ALL, RAW_VEC_MASK_ALL);
            vbrcb(yScr, expSrc, 1, RAW_VEC_REP_BLKS, ctx.brcbReps);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void*>(yAddr), yScr, 0, static_cast<uint16_t>(ctx.n), F32_BYTES, 0, 0, 0,
                ctx.yGapBytes);
            set_flag(PIPE_MTE3, PIPE_V, ev);
            mte3.used[ms] = true;
            if constexpr (!kHybrid) {
                mte3.slot = 1U - ms;
            }
        }
    }

    GEMV_INLINE static void FinishHeadBatch(
        const DualBatchCtx& ctx, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t bIdx, uint64_t yAddr, bool prefetchedFlag,
        DualMte3State& mte3)
    {
        if ASCEND_IS_AIV {
            constexpr event_t kFetchEv = kHybrid ? EVENT_ID7 : EVENT_ID6;
            __gm__ uint32_t* flagGm = reinterpret_cast<__gm__ uint32_t*>(syncBuf) +
                                      static_cast<uint64_t>(ctx.logBid) * RAW_SYNC_SLOT_U32_STRIDE;
            __ubuf__ uint32_t* flagUb = RawUbPtr<uint32_t>(L::kUbSyncTmp);
            PollRawSyncFlagReady<EVENT_ID6>(flagUb, flagGm, prefetchedFlag);

            __gm__ float* wsGm =
                reinterpret_cast<__gm__ float*>(workspace) + static_cast<uint64_t>(bIdx) * ctx.wsStride;
            FetchWsAndResetRawSyncFlag<kFetchEv>(RawUbPtr<void>(L::kUbWsBuf), wsGm, ctx.wsBlks, flagUb, flagGm);

            event_t fetchEv = kFetchEv;
            wait_flag(PIPE_MTE2, PIPE_V, fetchEv);
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
            vadd(
                RawUbPtr<float>(L::kUbDots), RawUbPtr<float>(L::kUbDots), RawUbPtr<float>(L::kUbWsBuf), ctx.nVecReps, 1,
                1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
            pipe_barrier(PIPE_V);
            FlushY(ctx, yAddr, mte3);
            wait_flag(PIPE_MTE3, PIPE_S, fetchEv);
        }
    }

    GEMV_INLINE static void PrefillBatchRing(
        const DualBatchCtx& ctx, const DualSliceGeom& sl, uint64_t aAddr, uint64_t xAddr, uint32_t& xcIss,
        uint32_t& tiIss, DualRingState& ring)
    {
        if ASCEND_IS_AIV {
            while (ring.iss - ring.con < kRingSlots - 1U && (xcIss < sl.nxChunks || tiIss < sl.colTiles)) {
                if (xcIss < sl.nxChunks) {
                    IssueXChunk(ctx, xAddr, sl.rowBegin, sl.rows, sl.nxChunks, xcIss++, ring);
                } else {
                    IssueASliceTile(ctx, sl, aAddr, tiIss++, ring);
                }
            }
        }
    }

    GEMV_INLINE static void FinalizeBatchOutput(
        const DualBatchCtx& ctx, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t bIdx, uint64_t yAddr, bool needPackDots,
        bool isTail, bool isHead, bool prefetchedFlag, DualMte3State& mte3)
    {
        if ASCEND_IS_AIV {
            if (needPackDots) {
                set_mask_norm();
                set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
                vgather(
                    RawUbPtr<uint32_t>(L::kUbDots), RawUbPtr<uint32_t>(L::kUbDotPackOff),
                    static_cast<uint32_t>(L::kUbTileDots), RAW_VEC_REP_BLKS, ctx.nVecReps);
                pipe_barrier(PIPE_V);
            }
            if (isTail) {
                PublishTail(ctx, workspace, syncBuf, bIdx, mte3);
            } else if (isHead) {
                FinishHeadBatch(ctx, workspace, syncBuf, bIdx, yAddr, prefetchedFlag, mte3);
            } else {
                FlushY(ctx, yAddr, mte3);
            }
        }
    }

    GEMV_INLINE static void RunSingleBatch(
        const DualBatchCtx& ctx, uint32_t k, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t& preIssuedX,
        uint32_t& preIssuedT, uint32_t& lastPackColTile, DualRingState& ring, DualMte3State& mte3)
    {
        if ASCEND_IS_AIV {
            const bool hasNext = (k + 1U < ctx.localBc);
            const uint32_t bIdx = ctx.bFirst + k;
            DualSliceGeom sl;
            ComputeSliceGeom(ctx, bIdx, sl);
            const bool needPackDots = (sl.colTile < BLK_F32_ELEMS);

            uint32_t nxtRowBegin = 0U;
            uint32_t nxtSliceRows = 0U;
            uint32_t nxtNXChunks = 0U;
            if (hasNext) {
                GetSliceBounds(bIdx + 1U, ctx.gStart, ctx.gEnd, ctx.m, nxtRowBegin, nxtSliceRows);
                nxtNXChunks = ComputeNXChunks(nxtSliceRows, ctx.xChunk);
            }

            const uint64_t aAddr = RawUbPtr<uint64_t>(L::kUbAPtrs)[k];
            const uint64_t xAddr = RawUbPtr<uint64_t>(L::kUbXPtrs)[k];
            const uint64_t yAddr = RawUbPtr<uint64_t>(L::kUbYPtrs)[k];
            const uint64_t xNxtAddr = hasNext ? RawUbPtr<uint64_t>(L::kUbXPtrs)[k + 1U] : 0ULL;

            uint32_t xcIss = preIssuedX;
            uint32_t tiIss = preIssuedT;
            preIssuedT = 0U;
            PrefillBatchRing(ctx, sl, aAddr, xAddr, xcIss, tiIss, ring);
            MaybeBuildDotPackTable(ctx.n, sl.colTile, lastPackColTile);
            RunStage1GatherX(ctx, sl, xAddr, aAddr, xcIss, tiIss, ring);

            const bool isHead = (sl.rowBegin == 0U) && (sl.rows < ctx.m);
            const bool isTail = (sl.rowBegin > 0U);
            bool prefetchedFlag = false;
            uint32_t nxtXcIss = 0U;
            RunStage2ComputeA(
                ctx, sl, aAddr, xNxtAddr, hasNext, nxtRowBegin, nxtSliceRows, nxtNXChunks, isHead, syncBuf,
                needPackDots, tiIss, nxtXcIss, prefetchedFlag, ring);
            preIssuedX = nxtXcIss;

            FinalizeBatchOutput(
                ctx, workspace, syncBuf, bIdx, yAddr, needPackDots, isTail, isHead, prefetchedFlag, mte3);
        }
    }
};

} // namespace

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_bigm_fast_s_dual_raw_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTBigMDualKernel<false>::Process(aArray, xArray, yArray, workspace, syncBuf, tiling);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_bigm_fast_s_dual_raw_hybrid_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTBigMDualKernel<true>::Process(aArray, xArray, yArray, workspace, syncBuf, tiling);
}

aclError gemv_batched_t_bigm_fast_s_dual_raw_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, uint8_t* workspace, uint8_t* syncBuf,
    const GemvBatchedTilingData& tiling, uint32_t numBlocks, void* stream)
{
    constexpr uint32_t kHybridMinM = 2048U;
    constexpr int32_t kHybridMinIncx = 32;
    if (tiling.m > kHybridMinM && tiling.incx >= kHybridMinIncx &&
        (static_cast<uint32_t>(tiling.incx) & BLK_F32_MASK) == 0U) {
        gemv_batched_t_bigm_fast_s_dual_raw_hybrid_kernel<<<numBlocks, nullptr, stream>>>(
            aArray, xArray, yArray, workspace, syncBuf, tiling);
        return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }
    gemv_batched_t_bigm_fast_s_dual_raw_kernel<<<numBlocks, nullptr, stream>>>(
        aArray, xArray, yArray, workspace, syncBuf, tiling);
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}

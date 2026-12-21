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
 * \file gemv_batched_t_bigm_pin_kernel.cpp
 * \brief Raw-CCE Dual-Engine Split-M Trans=T/C kernel for big-M strided-X pinned batches on arch22.
 */

#include "gemv_batched_t_bigm_sync_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

// Zero-TPipe raw CCE Dual-Engine 256-row Split-M kernel for m=4096, lda=4096, incx=127, bc=256, beta=0, n<=32.
// Overlaps three independent AIV pipelines in a 4-slot (kPreQueue=3) unrolled ring buffer:
//   1. PIPE_MTE2: 4-phase align_b16 L2-bypass loads of 199/256 X elements ([57..255]) + 2D L2-bypass load of n cols of
//      A;
//   2. PIPE_S:    strict-FIFO continuous 13-way 4-phase L2-bypass scalar loads of 57/256 front X elements ([0..56],
//                 12-bit UB immediate addressing keeps hot-loop ICache stalls <= 0.06 us) + xSlPre shift register;
//   3. PIPE_V:    unified 256-elem 2-call vgather + 4-instr broadcast-row vmul + deferred MTE3 output;
//   4. Zero-FFTS: self-resetting 0->1->0 pairwise GM handshake overlapped behind ComputeSlice(nCh-1), plus
//                 chip-agnostic persistent COREID+SYS_CNT clean-start self-calibration across physical AIV cores.
template <typename TIn, typename TOut>
class GemvBatchedTBigMPinKernel {
public:
    GEMV_INLINE static void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t usedCoreNum,
        uint32_t chunkBaseOff, uint32_t chunkRem, uint32_t n, int32_t incy, float alpha)
    {
        if ASCEND_IS_AIV {
            const uint32_t bid = static_cast<uint32_t>(get_block_idx());
            if (bid >= usedCoreNum || usedCoreNum < PAIR_FACTOR || n == 0U || n > kMaxN) {
                return;
            }

            // Invalidate scalar L1 DCache once up front so planBuf, aArray/xArray, and X loads all read fresh L2/GM.
            dcci(reinterpret_cast<__gm__ void*>(syncBuf), ENTIRE_DATA_CACHE, CACHELINE_OUT);

            const uint32_t myCid = ReadCoreId();
            uint32_t logBid = 0U;
            uint32_t chStart = 0U;
            uint32_t nCh = 0U;
            uint32_t recDtTag = 0U;
            ResolveCoreAssignment(
                bid, usedCoreNum, chunkBaseOff, chunkRem, n, myCid, syncBuf, logBid, chStart, nCh, recDtTag);

            const uint64_t tStart = (recDtTag != 0U) ? ReadSysCnt() : 0ULL;
            const uint32_t chEnd = chStart + nCh;
            const uint32_t bStart = chStart >> kChunksPerBatchShift;
            const uint32_t bEnd = (chEnd - 1U) >> kChunksPerBatchShift;
            const uint32_t bBase = bStart & ~kPtrAlignMask;
            const uint16_t ptrBlks = static_cast<uint16_t>(((bEnd - bBase) / kPtrAlignElems) + 1U);

            const uint32_t wsStride = AlignUpU32(n, BLK_F32_ELEMS);
            const uint16_t wsBlks = static_cast<uint16_t>(wsStride / BLK_F32_ELEMS);
            const uint32_t yGapBytes =
                static_cast<uint32_t>((static_cast<uint64_t>(incy) - 1ULL) * static_cast<uint64_t>(sizeof(TOut)));
            const uint64_t l2Byp = GetL2BypassOffset(true);

            UniformAxInfo axInfo;
            const bool uniformAx = PrefetchPrologueAndCheckUniform(
                aArray, xArray, yArray, chStart, bStart, bEnd, bBase, ptrBlks, n, l2Byp, axInfo);

            bool mte3Pending = false;
            bool prefetchedFlag = false;
            if (__builtin_expect(!uniformAx, 0)) {
                mte3Pending = HandleNonUniformFallback(
                    aArray, xArray, workspace, syncBuf, logBid, wsStride, wsBlks, yGapBytes, bBase, alpha, myCid,
                    tStart, nCh, chStart, chEnd, n, l2Byp);
            } else {
                RunUniformPath(
                    workspace, syncBuf, logBid, wsStride, wsBlks, yGapBytes, bBase, alpha, myCid, tStart, recDtTag, nCh,
                    chStart, chEnd, n, axInfo, prefetchedFlag, mte3Pending);
            }

            FinishEpilogueAndRecordDt(chEnd, prefetchedFlag, mte3Pending);
        }
    }

private:
    struct UniformAxInfo {
        uint64_t a0 = 0ULL;
        uint64_t aStr = 0ULL;
        uint64_t x0 = 0ULL;
        uint64_t xStr = 0ULL;
        uint64_t xSl0 = 0ULL;
        uint64_t xSl1 = 0ULL;
        uint64_t xSl2Init = 0ULL;
    };

    static constexpr uint32_t kFixedM = 4096U;
    static constexpr uint32_t kFixedIncx = 127U;
    static constexpr uint32_t kFixedBc = 256U;
    static constexpr uint32_t kChunkRows = 256U;
    static constexpr uint32_t kChunksPerBatchShift = 4U;
    static constexpr uint32_t kChunksPerBatch = 1U << kChunksPerBatchShift;
    static constexpr uint32_t kChunksPerBatchMask = kChunksPerBatch - 1U;
    static constexpr uint32_t kTotalChunks = kFixedBc * kChunksPerBatch;
    static constexpr uint32_t kTotalChunksShift = 12U;
    static constexpr uint32_t kTotalChunksMask = kTotalChunks - 1U;
    static constexpr uint32_t kMinChunkBase = 64U;
    static constexpr uint32_t kMinCalibCh = 48U;
    static constexpr uint32_t kCalibNChMask = 0x7FU;
    static constexpr uint32_t kCalibWindowLo = 16U;
    static constexpr uint32_t kCalibWindowHi = 18U;
    static constexpr uint32_t kChunkBaseOffMask = 0x7FU;
    static constexpr uint32_t kChunkRemMask = 0x3FU;
    static constexpr uint32_t kMaxN = 32U;
    static constexpr uint32_t kTagCoreShift = 8U;
    static constexpr uint32_t kTagNShift = 2U;
    static constexpr uint32_t kDtypeBf16Bit = 2U;
    static constexpr uint32_t kRingSlots = 4U;
    static constexpr uint32_t kRingSlot0 = 0U;
    static constexpr uint32_t kRingSlot1 = 1U;
    static constexpr uint32_t kRingSlot2 = 2U;
    static constexpr uint32_t kRingSlot3 = 3U;
    static constexpr uint32_t kPreQueue = 3U;
    static constexpr uint32_t kMtePhases = 4U;
    static constexpr uint32_t kMtePhasesShift = 2U;
    static constexpr uint32_t kScalPhases = 4U;
    static constexpr uint32_t kScalElems = 57U;
    static constexpr uint32_t kMteElems = kChunkRows - kScalElems;
    static constexpr uint32_t kScalWin = 13U;
    static constexpr uint32_t kStepBytesX = kFixedIncx * F16_BYTES;
    static constexpr uint32_t kSrcGapMteBytes = kMtePhases * kStepBytesX - F16_BYTES;
    static constexpr uint16_t kABurstBlks = static_cast<uint16_t>(kChunkRows / BLK_F16_ELEMS);
    static constexpr uint16_t kASrcStrideBlks = static_cast<uint16_t>((kFixedM - kChunkRows) / BLK_F16_ELEMS);
    static constexpr uint8_t kChunkVecReps = static_cast<uint8_t>(kChunkRows / VEC_F32_ELEMS);
    static constexpr uint8_t kColF32Blks = static_cast<uint8_t>(kChunkRows / BLK_F32_ELEMS);
    static constexpr uint8_t kSumsRepBlks = static_cast<uint8_t>((kChunkRows / BLK_F32_ELEMS) / BLK_F32_ELEMS);
    static constexpr uint8_t kHalfRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE / PAIR_FACTOR);
    static constexpr uint32_t kXScrHalfStride = ALIGN_BYTES / F16_BYTES;
    static constexpr uint32_t kPtrAlignElems = ALIGN_BYTES / static_cast<uint32_t>(sizeof(uint64_t));
    static constexpr uint32_t kPtrAlignMask = kPtrAlignElems - 1U;
    static constexpr uint32_t kMaxLocalPtrs = 32U;
    static constexpr uint32_t kU32Shift = 32U;

    // Handle-workspace tail syncBuf layout (14,336 B total, 512B-aligned; zero separate aclrtMalloc):
    //   [0, 2048):      64 Split-M handshake slots (32B each, zeroed per launch via aclrtMemsetAsync)
    //   [2048, 6144):   128 physical-core dtBuf[0] slots (32B each: {tag, dt, prevNCh, magic})
    //   [6144, 10240):  128 physical-core dtBuf[1] slots (32B each: double-buffered)
    //   [10240, 14336): 128 physical-core planBuf slots  (32B each: {tag, logBid, chStart, nCh, magic, csum})
    static constexpr uint32_t kMaxSyncCores = 64U;
    static constexpr uint32_t kMaxPhysCores = 128U;
    static constexpr uint32_t kPhysCoreMask = kMaxPhysCores - 1U;
    static constexpr uintptr_t kSbSplitOff = 0U;
    static constexpr uintptr_t kSbDt0Off = static_cast<uintptr_t>(kMaxSyncCores) * ALIGN_BYTES;
    static constexpr uintptr_t kSbDt1Off = kSbDt0Off + static_cast<uintptr_t>(kMaxPhysCores) * ALIGN_BYTES;
    static constexpr uintptr_t kSbPlanOff = kSbDt1Off + static_cast<uintptr_t>(kMaxPhysCores) * ALIGN_BYTES;
    static constexpr uint32_t kCalibStateUniform = 0U;
    static constexpr uint32_t kCalibStateGen1 = 1U;
    static constexpr uint32_t kCalibStateGen2 = 2U;
    static constexpr uint32_t kCalibStateFinal = 4U;
    static constexpr uint32_t kCalibStateBits = 3U;
    static constexpr uint32_t kCalibGainGen1 = 11U;
    static constexpr uint32_t kCalibGainFinal = 11U;
    static constexpr uint32_t kCalibFixedShift = 16U;
    static constexpr uint32_t kCalibHalfRound = 1U << (kCalibFixedShift - 1U);
    static constexpr int32_t kCalibInvDivBits = 12;
    static constexpr int32_t kCalibAvgDivBits = 20;
    static constexpr uint32_t kCalibOldWOffU32 = 64U;
    static constexpr uint32_t kPlanWordTag = 0U;
    static constexpr uint32_t kPlanWordLogBid = 1U;
    static constexpr uint32_t kPlanWordChStart = 2U;
    static constexpr uint32_t kPlanWordNCh = 3U;
    static constexpr uint32_t kPlanWordMagic = 4U;
    static constexpr uint32_t kPlanWordCsum = 5U;
    static constexpr uint32_t kDtWordTag = 0U;
    static constexpr uint32_t kDtWordVal = 1U;
    static constexpr uint32_t kDtWordNCh = 2U;
    static constexpr uint32_t kDtWordMagic = 3U;
    static constexpr uint32_t kPlanMagic = 0x5A3C96A5U;
    static constexpr uint32_t kDtMagic = 0xA5C3695AU;

    // Cold metadata indices stashed in UB (keeps hot-loop scalar register footprint <= 304B stack).
    static constexpr uint32_t kMetaWsAddr = 0U;
    static constexpr uint32_t kMetaSyncAddr = 1U;
    static constexpr uint32_t kMetaLogBidFlags = 2U;
    static constexpr uint32_t kMetaGapBase = 3U;
    static constexpr uint32_t kMetaChStartEnd = 4U;
    static constexpr uint32_t kMetaAlphaCid = 5U;
    static constexpr uint32_t kMetaTStart = 6U;
    static constexpr uint32_t kMetaRecTagNCh = 7U;
    static constexpr uint32_t kMetaWsInfo = 8U;
    static constexpr uint32_t kMetaN = 9U;
    static constexpr uint32_t kMetaWords = 10U;

    // 4-slot 32B-aligned UB layout (kUbXScr max slot offset 24,576 B < 65,536 B for direct vgather baseAddr).
    static constexpr uintptr_t kXScrSlotBytes = static_cast<uintptr_t>(kChunkRows) * ALIGN_BYTES;
    static constexpr uintptr_t kAInSlotBytes = static_cast<uintptr_t>(kMaxN) * kChunkRows * F16_BYTES;
    static constexpr uintptr_t kXInSlotBytes = static_cast<uintptr_t>(kChunkRows) * F16_BYTES;
    static constexpr uintptr_t kLocalPtrBytes = static_cast<uintptr_t>(kMaxLocalPtrs) * sizeof(uint64_t);
    static constexpr uintptr_t kDtBufBytes = static_cast<uintptr_t>(kMaxPhysCores) * ALIGN_BYTES;
    static constexpr uintptr_t kWArrBytes = static_cast<uintptr_t>(kMaxPhysCores) * F32_BYTES;
    static constexpr uintptr_t kUbXScr = 0U;
    static constexpr uintptr_t kUbAIn = kUbXScr + kRingSlots * kXScrSlotBytes;
    static constexpr uintptr_t kUbXIn = kUbAIn + kRingSlots * kAInSlotBytes;
    static constexpr uintptr_t kUbA32 = kUbXIn + kRingSlots * kXInSlotBytes;
    static constexpr uintptr_t kUbX32 = kUbA32 + static_cast<uintptr_t>(kMaxN) * kChunkRows * F32_BYTES;
    static constexpr uintptr_t kUbSums0 = kUbX32 + static_cast<uintptr_t>(kChunkRows) * F32_BYTES;
    static constexpr uintptr_t kUbDotsSl = kUbSums0 + static_cast<uintptr_t>(kMaxN) * ALIGN_BYTES * F32_BYTES;
    static constexpr uintptr_t kUbDotsAcc = kUbDotsSl + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbWsBuf = kUbDotsAcc + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbYUb = kUbWsBuf + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbYScr = kUbYUb + static_cast<uintptr_t>(kMaxN) * F32_BYTES;
    static constexpr uintptr_t kUbOffMte = kUbYScr + static_cast<uintptr_t>(kMaxN) * ALIGN_BYTES;
    static constexpr uintptr_t kUbSyncTmp = kUbOffMte + static_cast<uintptr_t>(kChunkRows) * F32_BYTES;
    static constexpr uintptr_t kUbPlanTmp = kUbSyncTmp + PAIR_FACTOR * ALIGN_BYTES;
    static constexpr uintptr_t kUbDtBuf = kUbPlanTmp + PAIR_FACTOR * ALIGN_BYTES;
    static constexpr uintptr_t kUbDtBuf2 = kUbDtBuf + kDtBufBytes;
    static constexpr uintptr_t kUbWArr = kUbDtBuf2 + kDtBufBytes;
    static constexpr uintptr_t kUbOldW = kUbWArr + kWArrBytes;
    static constexpr uintptr_t kUbYPtrs = kUbOldW + kWArrBytes;
    static constexpr uintptr_t kUbMeta = kUbYPtrs + kLocalPtrBytes;
    static_assert(
        kUbMeta + static_cast<uintptr_t>(kMetaWords) * sizeof(uint64_t) <= RAW_UB_LIMIT_BYTES,
        "GemvBatchedTBigMPinKernel UB overflow");

    GEMV_INLINE static event_t EvOf(uint32_t sl)
    {
        return (sl == kRingSlot0) ? EVENT_ID0 :
                                    ((sl == kRingSlot1) ? EVENT_ID1 : ((sl == kRingSlot2) ? EVENT_ID2 : EVENT_ID3));
    }

    GEMV_INLINE static uint64_t ReadSysCnt()
    {
        uint64_t cnt = 0ULL;
        if ASCEND_IS_AIV {
            asm volatile("MOV %0, SYS_CNT\n" : "+l"(cnt));
        }
        return cnt;
    }

    GEMV_INLINE static uint32_t ReadCoreId()
    {
        uint64_t cid = 0ULL;
        if ASCEND_IS_AIV {
            asm volatile("MOV %0, COREID\n" : "+l"(cid));
        }
        return static_cast<uint32_t>(cid & static_cast<uint64_t>(kPhysCoreMask));
    }

    GEMV_INLINE static uint32_t BuildCalibTagBase(uint32_t usedCoreNum, uint32_t n)
    {
        constexpr uint32_t kDtypeInBit = std::is_same<TIn, half>::value ? 0U : kDtypeBf16Bit;
        constexpr uint32_t kDtypeOutBit = std::is_same<TOut, float>::value ? 1U : 0U;
        constexpr uint32_t kDtypeId = kDtypeInBit | kDtypeOutBit;
        return ((usedCoreNum << kTagCoreShift) | (n << kTagNShift) | kDtypeId) << kCalibStateBits;
    }

    GEMV_INLINE static uint32_t ReconstructCalibNCh(uint32_t rawNCh)
    {
        return ((rawNCh - kMinCalibCh) & kCalibNChMask) + kMinCalibCh;
    }

    __aicore__ static constexpr uint32_t PermScal4(uint32_t t)
    {
        uint32_t rem = t;
        for (uint32_t p = 0U; p < kScalPhases; ++p) {
            const uint32_t cnt = (kScalElems + kScalPhases - 1U - p) / kScalPhases;
            if (rem < cnt) {
                return p + rem * kScalPhases;
            }
            rem -= cnt;
        }
        return kScalElems - 1U;
    }

    template <uint32_t kShift>
    GEMV_INLINE static void RotateBufToZero(uint16_t (&buf)[kScalWin])
    {
        if constexpr ((kShift % kScalWin) != 0U) {
            uint16_t tmp[kScalWin];
#pragma unroll
            for (uint32_t r = 0U; r < kScalWin; ++r) {
                tmp[r] = buf[(kShift + r) % kScalWin];
            }
#pragma unroll
            for (uint32_t r = 0U; r < kScalWin; ++r) {
                buf[r] = tmp[r];
            }
        }
    }

    GEMV_INLINE static bool IsValidCalibPlanSlot(
        __gm__ const uint32_t* pGm, uint32_t expTag, uint32_t usedCoreNum, uint32_t& outLogBid, uint32_t& outChStart,
        uint32_t& outNCh)
    {
        const uint32_t tag = pGm[kPlanWordTag];
        const uint32_t magic = pGm[kPlanWordMagic];
        if (tag != expTag || magic != kPlanMagic) {
            return false;
        }
        const uint32_t lb = pGm[kPlanWordLogBid];
        const uint32_t cs = pGm[kPlanWordChStart];
        const uint32_t nc = pGm[kPlanWordNCh];
        const uint32_t expCsum = tag ^ lb ^ cs ^ nc ^ kPlanMagic;
        if (pGm[kPlanWordCsum] != expCsum || lb >= usedCoreNum || cs >= kTotalChunks || nc < kMinCalibCh ||
            cs + nc > kTotalChunks) {
            return false;
        }
        outLogBid = lb;
        outChStart = cs;
        outNCh = nc;
        return true;
    }

    GEMV_INLINE static bool IsValidCalibDtSlot(__gm__ const uint32_t* dGm, uint32_t expTag)
    {
        return dGm[kDtWordTag] == expTag && dGm[kDtWordMagic] == kDtMagic && dGm[kDtWordVal] != 0U;
    }

    GEMV_INLINE static void ResolveCalibSlowPath(
        uint32_t myCid, uint32_t usedCoreNum, uint32_t base, uint32_t tagBase, GM_ADDR syncBuf,
        __gm__ const uint32_t* pGm, uint32_t& logBid, uint32_t& chStart, uint32_t& nCh, bool& usePlan,
        uint32_t& recDtTag)
    {
        bool needBuild = false;
        bool isFinalAvg = false;
        uint32_t gen1Lb = 0U;
        uint32_t gen1Cs = 0U;
        uint32_t gen1Nc = 0U;
        const bool hasValidGen1 =
            IsValidCalibPlanSlot(pGm, tagBase | kCalibStateGen1, usedCoreNum, gen1Lb, gen1Cs, gen1Nc);
        __gm__ const uint32_t* d0Gm =
            reinterpret_cast<__gm__ const uint32_t*>(syncBuf + kSbDt0Off) + myCid * RAW_SYNC_SLOT_U32_STRIDE;
        if (hasValidGen1) {
            __gm__ const uint32_t* d1Gm =
                reinterpret_cast<__gm__ const uint32_t*>(syncBuf + kSbDt1Off) + myCid * RAW_SYNC_SLOT_U32_STRIDE;
            if (!IsValidCalibDtSlot(d1Gm, tagBase | kCalibStateGen1)) {
                usePlan = true;
                recDtTag = tagBase | kCalibStateGen1;
            } else if (!IsValidCalibDtSlot(d0Gm, tagBase | kCalibStateGen2)) {
                usePlan = true;
                recDtTag = tagBase | kCalibStateGen2;
            } else {
                needBuild = true;
                isFinalAvg = true;
            }
        } else if (IsValidCalibDtSlot(d0Gm, tagBase | kCalibStateUniform)) {
            needBuild = true;
        } else {
            recDtTag = tagBase | kCalibStateUniform;
        }
        if (needBuild) {
            if (TryBuildCleanPlan(myCid, usedCoreNum, base, tagBase, isFinalAvg, syncBuf, logBid, chStart, nCh)) {
                chStart &= kTotalChunksMask;
                nCh = ReconstructCalibNCh(nCh);
            } else if (isFinalAvg) {
                usePlan = true;
            } else {
                recDtTag = tagBase | kCalibStateUniform;
            }
        }
        if (usePlan) {
            logBid = gen1Lb;
            chStart = gen1Cs & kTotalChunksMask;
            nCh = ReconstructCalibNCh(gen1Nc);
        }
    }

    GEMV_INLINE static void ResolveCoreAssignment(
        uint32_t bid, uint32_t usedCoreNum, uint32_t chunkBaseOff, uint32_t chunkRem, uint32_t n, uint32_t myCid,
        GM_ADDR syncBuf, uint32_t& logBid, uint32_t& chStart, uint32_t& nCh, uint32_t& recDtTag)
    {
        // Opposite-half dual-AIV tile pairing separates sibling AIVs by half the batch span (~128 batches).
        const uint32_t halfCores = usedCoreNum >> 1U;
        logBid = (bid >> 1U) + (((bid & 1U) != 0U) ? halfCores : 0U);
        const uint32_t base = (chunkBaseOff & kChunkBaseOffMask) + kMinChunkBase;
        const uint32_t rem = chunkRem & kChunkRemMask;
        chStart = logBid * base + ((logBid < rem) ? logBid : rem);
        nCh = base + ((logBid < rem) ? 1U : 0U);

        const uint32_t tagBase = BuildCalibTagBase(usedCoreNum, n);
        const uint32_t tagFinal = tagBase | kCalibStateFinal;
        recDtTag = 0U;

        __gm__ const uint32_t* pGm =
            reinterpret_cast<__gm__ const uint32_t*>(syncBuf + kSbPlanOff) + myCid * RAW_SYNC_SLOT_U32_STRIDE;
        uint32_t planLb = 0U;
        uint32_t planCs = 0U;
        uint32_t planNc = 0U;
        bool usePlan = IsValidCalibPlanSlot(pGm, tagFinal, usedCoreNum, planLb, planCs, planNc);
        if (__builtin_expect(usePlan, 1)) {
            logBid = planLb;
            chStart = planCs & kTotalChunksMask;
            nCh = ReconstructCalibNCh(planNc);
            return;
        }
        ResolveCalibSlowPath(myCid, usedCoreNum, base, tagBase, syncBuf, pGm, logBid, chStart, nCh, usePlan, recDtTag);
    }

    template <uint32_t kSlot, event_t kEv>
    GEMV_INLINE static uint64_t IssueUniformChunkMte(
        uint32_t ch, uint64_t a0, uint64_t aStr, uint64_t x0, uint64_t xStr, uint32_t n)
    {
        if ASCEND_IS_AIV {
            const uint32_t b = ch >> kChunksPerBatchShift;
            const uint32_t rb = (ch & kChunksPerBatchMask) * kChunkRows;
            const uint64_t aSl = a0 + static_cast<uint64_t>(b) * aStr + static_cast<uint64_t>(rb) * F16_BYTES;
            const uint64_t xSl = x0 + static_cast<uint64_t>(b) * xStr + static_cast<uint64_t>(rb) * kStepBytesX;
            IssueMteM4Raw(kSlot, aSl, xSl, n);
            set_flag(PIPE_MTE2, PIPE_V, kEv);
            return xSl;
        }
        return 0ULL;
    }

    GEMV_INLINE static bool PrefetchPrologueAndCheckUniform(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint32_t chStart, uint32_t bStart, uint32_t bEnd,
        uint32_t bBase, uint16_t ptrBlks, uint32_t n, uint64_t l2Byp, UniformAxInfo& ax)
    {
        if ASCEND_IS_AIV {
            // Detect uniform batch stride directly via L2-cached scalar loads (zero MTE2->S prologue barrier).
            // Fire MTE2 chunks 0 & 1 + yPtr immediately at cycle ~0 before checking batches [bStart+2..bEnd],
            // because ch0 (batch bStart) and ch1 (batch bStart or bStart+1) match a0 + b*aStr identically
            // even for non-uniform pointer arrays.
            __gm__ const uint64_t* aArrGm = reinterpret_cast<__gm__ const uint64_t*>(aArray);
            __gm__ const uint64_t* xArrGm = reinterpret_cast<__gm__ const uint64_t*>(xArray);
            const uint64_t aFirst = aArrGm[bStart];
            const uint64_t xFirst = xArrGm[bStart];
            ax.aStr = (bEnd > bStart) ? (aArrGm[bStart + 1U] - aFirst) : 0ULL;
            ax.xStr = (bEnd > bStart) ? (xArrGm[bStart + 1U] - xFirst) : 0ULL;
            ax.a0 = (aFirst + l2Byp) - static_cast<uint64_t>(bStart) * ax.aStr;
            ax.x0 = (xFirst + l2Byp) - static_cast<uint64_t>(bStart) * ax.xStr;

            ax.xSl0 = IssueUniformChunkMte<kRingSlot0, EVENT_ID0>(chStart, ax.a0, ax.aStr, ax.x0, ax.xStr, n);
            ax.xSl1 = IssueUniformChunkMte<kRingSlot1, EVENT_ID1>(chStart + 1U, ax.a0, ax.aStr, ax.x0, ax.xStr, n);
            ax.xSl2Init =
                IssueUniformChunkMte<kRingSlot2, EVENT_ID2>(chStart + kRingSlot2, ax.a0, ax.aStr, ax.x0, ax.xStr, n);

            __ubuf__ uint64_t* yPtr = RawUbPtr<uint64_t>(kUbYPtrs);
            copy_gm_to_ubuf(yPtr, reinterpret_cast<__gm__ uint64_t*>(yArray) + bBase, 0, 1, ptrBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);

            bool uniformAx = true;
            uint64_t expA = aFirst + ax.aStr;
            uint64_t expX = xFirst + ax.xStr;
#pragma clang loop unroll(disable)
            for (uint32_t bIdx = bStart + PAIR_FACTOR; bIdx <= bEnd; ++bIdx) {
                expA += ax.aStr;
                expX += ax.xStr;
                if (aArrGm[bIdx] != expA || xArrGm[bIdx] != expX) {
                    uniformAx = false;
                }
            }
            return uniformAx;
        }
        return false;
    }

    GEMV_INLINE static void StoreMeta(
        GM_ADDR workspace, GM_ADDR syncBuf, uint32_t logBid, uint32_t wsStride, uint16_t wsBlks, uint32_t yGapBytes,
        uint32_t bBase, float alpha, uint32_t myCid, uint64_t tStart, uint32_t recDtTag, uint32_t nCh, uint32_t chStart,
        uint32_t chEnd, uint32_t n)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            meta[kMetaWsAddr] = reinterpret_cast<uint64_t>(workspace);
            meta[kMetaSyncAddr] = reinterpret_cast<uint64_t>(syncBuf);
            meta[kMetaLogBidFlags] = static_cast<uint64_t>(logBid);
            meta[kMetaGapBase] = static_cast<uint64_t>(yGapBytes) | (static_cast<uint64_t>(bBase) << kU32Shift);
            meta[kMetaChStartEnd] = static_cast<uint64_t>(chStart) | (static_cast<uint64_t>(chEnd) << kU32Shift);
            *RawUbPtr<float>(kUbMeta + static_cast<uintptr_t>(kMetaAlphaCid) * sizeof(uint64_t)) = alpha;
            *RawUbPtr<uint32_t>(kUbMeta + static_cast<uintptr_t>(kMetaAlphaCid) * sizeof(uint64_t) + F32_BYTES) = myCid;
            meta[kMetaTStart] = tStart;
            meta[kMetaRecTagNCh] = static_cast<uint64_t>(recDtTag) | (static_cast<uint64_t>(nCh) << kU32Shift);
            meta[kMetaWsInfo] = static_cast<uint64_t>(wsStride) | (static_cast<uint64_t>(wsBlks) << kU32Shift);
            meta[kMetaN] = static_cast<uint64_t>(n);
        }
    }

    GEMV_INLINE static void LoadCalibDtBuffers(bool isFinalAvg, GM_ADDR syncBuf)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* dtUb = RawUbPtr<uint32_t>(kUbDtBuf);
            __ubuf__ uint32_t* dtUb2 = RawUbPtr<uint32_t>(kUbDtBuf2);
            if (isFinalAvg) {
                copy_gm_to_ubuf(
                    dtUb, reinterpret_cast<__gm__ uint32_t*>(syncBuf + kSbDt1Off), 0, 1, kMaxPhysCores, 0, 0);
                copy_gm_to_ubuf(
                    dtUb2, reinterpret_cast<__gm__ uint32_t*>(syncBuf + kSbDt0Off), 0, 1, kMaxPhysCores, 0, 0);
            } else {
                copy_gm_to_ubuf(
                    dtUb, reinterpret_cast<__gm__ uint32_t*>(syncBuf + kSbDt0Off), 0, 1, kMaxPhysCores, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        }
    }

    GEMV_INLINE static bool CollectCalibDtSamples(
        uint32_t myCid, uint32_t usedCoreNum, uint32_t tagBase, bool isFinalAvg, uint32_t& sumDt, uint32_t& myRank)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* dtUb = RawUbPtr<uint32_t>(kUbDtBuf);
            __ubuf__ uint32_t* dtUb2 = RawUbPtr<uint32_t>(kUbDtBuf2);
            __ubuf__ uint32_t* wArr = RawUbPtr<uint32_t>(kUbWArr);
            __ubuf__ uint32_t* oldW = RawUbPtr<uint32_t>(kUbOldW);
            const uint32_t expA = isFinalAvg ? (tagBase | kCalibStateGen1) : (tagBase | kCalibStateUniform);
            const uint32_t expB = tagBase | kCalibStateGen2;

            uint32_t activeCnt = 0U;
            sumDt = 0U;
            myRank = 0U;
            bool foundSelf = false;
#pragma clang loop unroll(disable)
            for (uint32_t p = 0U; p < kMaxPhysCores; ++p) {
                const uint32_t slotOff = p * RAW_SYNC_SLOT_U32_STRIDE;
                const uint32_t tA = dtUb[slotOff + kDtWordTag];
                const uint32_t dA = dtUb[slotOff + kDtWordVal];
                const uint32_t wA = dtUb[slotOff + kDtWordNCh];
                const uint32_t mA = dtUb[slotOff + kDtWordMagic];
                bool ok = (tA == expA && dA != 0U && mA == kDtMagic);
                uint32_t dUse = dA;
                if (isFinalAvg) {
                    const uint32_t tB = dtUb2[slotOff + kDtWordTag];
                    const uint32_t dB = dtUb2[slotOff + kDtWordVal];
                    const uint32_t mB = dtUb2[slotOff + kDtWordMagic];
                    ok = ok && (tB == expB && dB != 0U && mB == kDtMagic);
                    dUse = (dA + dB) >> 1U;
                }
                if (ok) {
                    if (p == myCid) {
                        myRank = activeCnt;
                        foundSelf = true;
                    }
                    wArr[activeCnt] = dUse;
                    oldW[activeCnt] = wA;
                    sumDt += dUse;
                    ++activeCnt;
                }
            }
            return foundSelf && (activeCnt == usedCoreNum) && (sumDt >= kTotalChunks);
        }
        return false;
    }

    GEMV_INLINE static void ComputeCalibDivisors(
        uint32_t sumDt, uint32_t usedCoreNum, uint32_t gainNum, uint32_t& step, uint32_t& avgDt, uint32_t& invStep)
    {
        // Exact integer divisions avgDt = sumDt / usedCoreNum and invStep = (gainNum << 12) / step without soft-div.
        step = (sumDt >> kTotalChunksShift) | 1U;
        uint32_t divOut[PAIR_FACTOR] = {0U, 0U};
#pragma clang loop unroll(disable)
        for (uint32_t k = 0U; k < PAIR_FACTOR; ++k) {
            uint32_t q = 0U;
            uint32_t rem = (k == 0U) ? sumDt : (gainNum << static_cast<uint32_t>(kCalibInvDivBits));
            const uint32_t den = (k == 0U) ? usedCoreNum : step;
            const int32_t topBit = (k == 0U) ? kCalibAvgDivBits : kCalibInvDivBits;
#pragma clang loop unroll(disable)
            for (int32_t b = topBit; b >= 0; --b) {
                const uint32_t d = den << static_cast<uint32_t>(b);
                if (rem >= d) {
                    rem -= d;
                    q |= (1U << static_cast<uint32_t>(b));
                }
            }
            divOut[k] = q;
        }
        avgDt = divOut[0U];
        invStep = divOut[1U];
    }

    GEMV_INLINE static void ComputeInitialCalibWeights(
        uint32_t usedCoreNum, uint32_t baseCh, uint32_t avgDt, uint32_t invStep, uint32_t step, uint32_t& wMin,
        uint32_t& wMax, uint32_t& sumW)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* dtUb = RawUbPtr<uint32_t>(kUbDtBuf);
            __ubuf__ uint32_t* wArr = RawUbPtr<uint32_t>(kUbWArr);
            const uint32_t wMinRaw = (baseCh > kCalibWindowLo) ? (baseCh - kCalibWindowLo) : kMinCalibCh;
            wMin = (wMinRaw < kMinCalibCh) ? kMinCalibCh : wMinRaw;
            const uint32_t wMaxCap = kMinCalibCh + kCalibNChMask;
            wMax = ((baseCh + kCalibWindowHi) > wMaxCap) ? wMaxCap : (baseCh + kCalibWindowHi);

            sumW = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t lb = 0U; lb < usedCoreNum; ++lb) {
                const int32_t diffT = static_cast<int32_t>(avgDt) - static_cast<int32_t>(dtUb[lb]);
                const int32_t prod = diffT * static_cast<int32_t>(invStep);
                const int32_t delta = (prod >= 0) ?
                                          ((prod + static_cast<int32_t>(kCalibHalfRound)) >> kCalibFixedShift) :
                                          -(((-prod) + static_cast<int32_t>(kCalibHalfRound)) >> kCalibFixedShift);
                int32_t w = static_cast<int32_t>(dtUb[kCalibOldWOffU32 + lb]) + delta;
                if (w < static_cast<int32_t>(wMin)) {
                    w = static_cast<int32_t>(wMin);
                }
                if (w > static_cast<int32_t>(wMax)) {
                    w = static_cast<int32_t>(wMax);
                }
                wArr[lb] = static_cast<uint32_t>(w);
                const int32_t predDt = static_cast<int32_t>(dtUb[lb]) + delta * static_cast<int32_t>(step);
                dtUb[lb] = (predDt > 0) ? static_cast<uint32_t>(predDt) : 1U;
                sumW += static_cast<uint32_t>(w);
            }
        }
    }

    GEMV_INLINE static void BalanceCalibWeights(
        uint32_t usedCoreNum, uint32_t step, uint32_t wMin, uint32_t wMax, uint32_t sumW)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* dtUb = RawUbPtr<uint32_t>(kUbDtBuf);
            __ubuf__ uint32_t* wArr = RawUbPtr<uint32_t>(kUbWArr);
            int32_t diff = static_cast<int32_t>(kTotalChunks) - static_cast<int32_t>(sumW);
#pragma clang loop unroll(disable)
            while (diff != 0) {
                const bool addOne = (diff > 0);
                uint32_t best = 0U;
                uint32_t bestDt = addOne ? static_cast<uint32_t>(UINT32_MAX_U64) : 0U;
#pragma clang loop unroll(disable)
                for (uint32_t lb = 0U; lb < usedCoreNum; ++lb) {
                    const uint32_t d = dtUb[lb];
                    if (addOne ? (wArr[lb] < wMax && d < bestDt) : (wArr[lb] > wMin && d > bestDt)) {
                        bestDt = d;
                        best = lb;
                    }
                }
                if (addOne) {
                    wArr[best] += 1U;
                    dtUb[best] += step;
                    --diff;
                } else {
                    wArr[best] -= 1U;
                    dtUb[best] = (dtUb[best] > step) ? (dtUb[best] - step) : 1U;
                    ++diff;
                }
            }
        }
    }

    GEMV_INLINE static void StoreCalibPlanToGm(
        uint32_t myCid, uint32_t newPlanTag, uint32_t outLogBid, uint32_t outChStart, uint32_t outNCh, GM_ADDR syncBuf)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* pUb = RawUbPtr<uint32_t>(kUbPlanTmp);
            pUb[kPlanWordTag] = newPlanTag;
            pUb[kPlanWordLogBid] = outLogBid;
            pUb[kPlanWordChStart] = outChStart;
            pUb[kPlanWordNCh] = outNCh;
            pUb[kPlanWordMagic] = kPlanMagic;
            pUb[kPlanWordCsum] = newPlanTag ^ outLogBid ^ outChStart ^ outNCh ^ kPlanMagic;
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
            copy_ubuf_to_gm(
                reinterpret_cast<__gm__ uint32_t*>(syncBuf + kSbPlanOff) + myCid * RAW_SYNC_SLOT_U32_STRIDE, pUb, 0, 1,
                1, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        }
    }

    // Cold helper (Launch 1 and Launch 4 only): single inlined call site keeps kernel a 100% leaf function (<=336B
    // stack).
    GEMV_INLINE static bool TryBuildCleanPlan(
        uint32_t myCid, uint32_t usedCoreNum, uint32_t baseCh, uint32_t tagBase, bool isFinalAvg, GM_ADDR syncBuf,
        uint32_t& outLogBid, uint32_t& outChStart, uint32_t& outNCh)
    {
        if ASCEND_IS_AIV {
            LoadCalibDtBuffers(isFinalAvg, syncBuf);
            uint32_t sumDt = 0U;
            uint32_t myRank = 0U;
            if (!CollectCalibDtSamples(myCid, usedCoreNum, tagBase, isFinalAvg, sumDt, myRank)) {
                return false;
            }

            __ubuf__ uint32_t* dtUb = RawUbPtr<uint32_t>(kUbDtBuf);
            __ubuf__ uint32_t* wArr = RawUbPtr<uint32_t>(kUbWArr);
            __ubuf__ uint32_t* oldW = RawUbPtr<uint32_t>(kUbOldW);
            const uint32_t halfCores = usedCoreNum >> 1U;
#pragma clang loop unroll(disable)
            for (uint32_t r = 0U; r < usedCoreNum; ++r) {
                const uint32_t lb = (r >> 1U) + (((r & 1U) != 0U) ? halfCores : 0U);
                dtUb[lb] = wArr[r];
                dtUb[kCalibOldWOffU32 + lb] = oldW[r];
            }
            const uint32_t myLogBid = (myRank >> 1U) + (((myRank & 1U) != 0U) ? halfCores : 0U);

            const uint32_t newPlanTag = isFinalAvg ? (tagBase | kCalibStateFinal) : (tagBase | kCalibStateGen1);
            const uint32_t gainNum = isFinalAvg ? kCalibGainFinal : kCalibGainGen1;
            uint32_t step = 0U;
            uint32_t avgDt = 0U;
            uint32_t invStep = 0U;
            ComputeCalibDivisors(sumDt, usedCoreNum, gainNum, step, avgDt, invStep);

            uint32_t wMin = 0U;
            uint32_t wMax = 0U;
            uint32_t sumW = 0U;
            ComputeInitialCalibWeights(usedCoreNum, baseCh, avgDt, invStep, step, wMin, wMax, sumW);
            BalanceCalibWeights(usedCoreNum, step, wMin, wMax, sumW);

            uint32_t off = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t lb = 0U; lb < myLogBid; ++lb) {
                off += wArr[lb];
            }
            outLogBid = myLogBid;
            outChStart = off;
            outNCh = wArr[myLogBid];
            StoreCalibPlanToGm(myCid, newPlanTag, outLogBid, outChStart, outNCh, syncBuf);
            return true;
        }
        return false;
    }

    GEMV_INLINE static void CastInToF32(__ubuf__ float* dst, __ubuf__ TIn* src, uint8_t reps)
    {
        if ASCEND_IS_AIV {
            if constexpr (std::is_same<TIn, half>::value) {
                vconv_f162f32(dst, src, reps, 1, 1, RAW_VEC_REP_BLKS, kHalfRepBlks);
            } else {
                vconv_bf162f32(dst, src, reps, 1, 1, RAW_VEC_REP_BLKS, kHalfRepBlks);
            }
        }
    }

    GEMV_INLINE static void InitGatherTableNoBarrier()
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint32_t* offMte = RawUbPtr<uint32_t>(kUbOffMte);
// Scalar loads occupy front rows [0..kScalElems-1] (12-bit UB imm); MTE2 occupies [kScalElems..255].
#pragma clang loop unroll(disable)
            for (uint32_t u = 0U; u < kScalElems; ++u) {
                offMte[u] = u * ALIGN_BYTES;
            }
            constexpr uint32_t kMteRem = kMteElems & (kMtePhases - 1U);
            constexpr uint32_t kMteBase = kMteElems >> kMtePhasesShift;
#pragma clang loop unroll(disable)
            for (uint32_t r = 0U; r < kMteElems; ++r) {
                const uint32_t j = r >> kMtePhasesShift;
                const uint32_t p = r & (kMtePhases - 1U);
                const uint32_t extra = (p < kMteRem) ? p : kMteRem;
                const uint32_t prefix = p * kMteBase + extra;
                offMte[kScalElems + r] = (kScalElems + prefix + j) * ALIGN_BYTES;
            }
        }
    }

    GEMV_INLINE static void IssueMteM4Raw(uint32_t sl, uint64_t aSl, uint64_t xSl, uint32_t n)
    {
        if ASCEND_IS_AIV {
            const uintptr_t xUb = kUbXScr + static_cast<uintptr_t>(sl) * kXScrSlotBytes +
                                  static_cast<uintptr_t>(kScalElems) * ALIGN_BYTES;
            const uintptr_t aUb = kUbAIn + static_cast<uintptr_t>(sl) * kAInSlotBytes;
            const uint64_t xBase = xSl + static_cast<uint64_t>(kScalElems) * kStepBytesX;
            uint32_t prefix = 0U;
#pragma unroll
            for (uint32_t p = 0U; p < kMtePhases; ++p) {
                const uint16_t bp = static_cast<uint16_t>((kMteElems + kMtePhases - 1U - p) / kMtePhases);
                copy_gm_to_ubuf_align_b16(
                    RawUbPtr<void>(xUb + static_cast<uintptr_t>(prefix) * ALIGN_BYTES),
                    reinterpret_cast<__gm__ void*>(xBase + static_cast<uint64_t>(p) * kStepBytesX), 0, bp, F16_BYTES, 0,
                    0, kSrcGapMteBytes, 0);
                prefix += static_cast<uint32_t>(bp);
            }
            copy_gm_to_ubuf(
                RawUbPtr<void>(aUb), reinterpret_cast<__gm__ void*>(aSl), 0, static_cast<uint16_t>(n), kABurstBlks,
                kASrcStrideBlks, 0);
        }
    }

    template <bool kUnroll>
    GEMV_INLINE static void MultiplyAndReduceSlice(bool firstInBatch)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* a32 = RawUbPtr<float>(kUbA32);
            __ubuf__ float* x32 = RawUbPtr<float>(kUbX32);
            __ubuf__ float* sums0 = RawUbPtr<float>(kUbSums0);
            __ubuf__ float* dotsS = RawUbPtr<float>(kUbDotsSl);
            __ubuf__ float* dotsA = RawUbPtr<float>(kUbDotsAcc);
            constexpr uint8_t kNReps = static_cast<uint8_t>(kMaxN);
            constexpr uint8_t kAReps = static_cast<uint8_t>(kMaxN * kChunkVecReps);

            if constexpr (kUnroll) {
#pragma unroll
                for (uint32_t s = 0U; s < kChunkVecReps; ++s) {
                    vmul(
                        a32 + s * VEC_F32_ELEMS, a32 + s * VEC_F32_ELEMS, x32 + s * VEC_F32_ELEMS, kNReps, 1, 1, 1,
                        kColF32Blks, kColF32Blks, 0);
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t s = 0U; s < kChunkVecReps; ++s) {
                    vmul(
                        a32 + s * VEC_F32_ELEMS, a32 + s * VEC_F32_ELEMS, x32 + s * VEC_F32_ELEMS, kNReps, 1, 1, 1,
                        kColF32Blks, kColF32Blks, 0);
                }
            }
            pipe_barrier(PIPE_V);
            vcgadd(sums0, a32, kAReps, 1, 1, RAW_VEC_REP_BLKS);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, UINT32_MAX_U64);
            if (firstInBatch) {
                vcadd(dotsA, sums0, kNReps, 1, 1, kSumsRepBlks, 0);
            } else {
                vcadd(dotsS, sums0, kNReps, 1, 1, kSumsRepBlks, 0);
                pipe_barrier(PIPE_V);
                vadd(dotsA, dotsA, dotsS, 1, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
            }
        }
    }

    // Vector pipeline always processes fixed kMaxN=32 independent column lanes in UB so all vector repeat/config words
    // fold to immediate constants (zero hoisted scalar registers across StepFifoUniform); GM reads/writes stay strictly
    // n.
    GEMV_INLINE static void ComputeSlice(uint32_t sl, bool firstInBatch, event_t ev)
    {
        if ASCEND_IS_AIV {
            __ubuf__ TIn* xIn = RawUbPtr<TIn>(kUbXIn + static_cast<uintptr_t>(sl) * kXInSlotBytes);
            __ubuf__ TIn* aIn = RawUbPtr<TIn>(kUbAIn + static_cast<uintptr_t>(sl) * kAInSlotBytes);
            const uint32_t xScrBase = static_cast<uint32_t>(kUbXScr + static_cast<uintptr_t>(sl) * kXScrSlotBytes);
            constexpr uint8_t kAReps = static_cast<uint8_t>(kMaxN * kChunkVecReps);

            set_mask_norm();
            set_vector_mask(RAW_VEC_MASK_ALL, RAW_VEC_MASK_ALL);
            vgather(
                reinterpret_cast<__ubuf__ uint16_t*>(xIn), RawUbPtr<uint32_t>(kUbOffMte), xScrBase, RAW_VEC_REP_BLKS,
                1);
            vgather(
                reinterpret_cast<__ubuf__ uint16_t*>(xIn) + PAIR_FACTOR * VEC_F32_ELEMS,
                RawUbPtr<uint32_t>(kUbOffMte) + PAIR_FACTOR * VEC_F32_ELEMS, xScrBase, RAW_VEC_REP_BLKS, 1);
            set_flag(PIPE_V, PIPE_S, ev);

            set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
            CastInToF32(RawUbPtr<float>(kUbA32), aIn, kAReps);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            pipe_barrier(PIPE_V);
            CastInToF32(RawUbPtr<float>(kUbX32), xIn, kChunkVecReps);
            pipe_barrier(PIPE_V);
            MultiplyAndReduceSlice<true>(firstInBatch);
        }
    }

    GEMV_INLINE static void EnsureYPtrReadyFromMeta()
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            if ((meta[kMetaLogBidFlags] >> kU32Shift) == 0ULL) {
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
                meta[kMetaLogBidFlags] |= (1ULL << kU32Shift);
            }
        }
    }

    GEMV_INLINE static void StoreDotsAToY(uint64_t yAddr, uint32_t n, uint32_t yGapBytes)
    {
        if ASCEND_IS_AIV {
            constexpr uint8_t kBrcbReps = static_cast<uint8_t>(kMaxN / BLK_F32_ELEMS);
            __ubuf__ float* dotsA = RawUbPtr<float>(kUbDotsAcc);
            if constexpr (std::is_same<TOut, float>::value) {
                pipe_barrier(PIPE_V);
                set_vector_mask(RAW_VEC_MASK_ALL, RAW_VEC_MASK_ALL);
                vbrcb(RawUbPtr<uint32_t>(kUbYScr), RawUbPtr<uint32_t>(kUbDotsAcc), 1, RAW_VEC_REP_BLKS, kBrcbReps);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yAddr), RawUbPtr<void>(kUbYScr), 0, static_cast<uint16_t>(n),
                    F32_BYTES, 0, 0, 0, yGapBytes);
            } else {
                pipe_barrier(PIPE_V);
                if constexpr (std::is_same<TOut, half>::value) {
                    vconv_f322f16(RawUbPtr<half>(kUbYUb), dotsA, 1, 1, 1, kHalfRepBlks, RAW_VEC_REP_BLKS);
                } else {
                    vconv_f322bf16r(RawUbPtr<bfloat16_t>(kUbYUb), dotsA, 1, 1, 1, kHalfRepBlks, RAW_VEC_REP_BLKS);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(RAW_VEC_MASK_ALL, RAW_VEC_MASK_ALL);
                vbrcb(RawUbPtr<uint16_t>(kUbYScr), RawUbPtr<uint16_t>(kUbYUb), 1, RAW_VEC_REP_BLKS, kBrcbReps);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
                copy_ubuf_to_gm_align_b16(
                    reinterpret_cast<__gm__ void*>(yAddr), RawUbPtr<void>(kUbYScr), 0, static_cast<uint16_t>(n),
                    F16_BYTES, 0, 0, 0, yGapBytes);
            }
        }
    }

    GEMV_INLINE static void FlushBatchFromMeta(uint32_t bIdx, bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            EnsureYPtrReadyFromMeta();
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            const uint32_t n = static_cast<uint32_t>(meta[kMetaN]);
            const uint64_t gapBase = meta[kMetaGapBase];
            const uint32_t yGapBytes = static_cast<uint32_t>(gapBase & UINT32_MAX_U64);
            const uint32_t bBase = static_cast<uint32_t>(gapBase >> kU32Shift);
            float alpha = *RawUbPtr<float>(kUbMeta + static_cast<uintptr_t>(kMetaAlphaCid) * sizeof(uint64_t));
            const uint64_t yAddr = RawUbPtr<uint64_t>(kUbYPtrs)[bIdx - bBase];
            __ubuf__ float* dotsA = RawUbPtr<float>(kUbDotsAcc);

            if (alpha != 1.0F) {
                pipe_barrier(PIPE_V);
                vmuls(dotsA, dotsA, alpha, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
            }
            if (mte3Pending) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                mte3Pending = false;
            }
            StoreDotsAToY(yAddr, n, yGapBytes);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            mte3Pending = true;
        }
    }

    GEMV_INLINE static void PublishTailPartial(uint32_t bIdx, bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            const uint64_t wsAddr = meta[kMetaWsAddr];
            const uint64_t syncAddr = meta[kMetaSyncAddr] + kSbSplitOff;
            const uint32_t slotIdx = static_cast<uint32_t>(meta[kMetaLogBidFlags] & UINT32_MAX_U64) - 1U;
            const uint64_t wsInfo = meta[kMetaWsInfo];
            const uint32_t wsStride = static_cast<uint32_t>(wsInfo & UINT32_MAX_U64);
            const uint16_t wsBlks = static_cast<uint16_t>(wsInfo >> kU32Shift);

            if (mte3Pending) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                mte3Pending = false;
            }
            __gm__ float* wsGm = reinterpret_cast<__gm__ float*>(wsAddr) + static_cast<uint64_t>(bIdx) * wsStride;
            __gm__ uint32_t* flagGm = reinterpret_cast<__gm__ uint32_t*>(syncAddr) +
                                      static_cast<uint64_t>(slotIdx) * RAW_SYNC_SLOT_U32_STRIDE;
            PublishWsAndSignalRawSyncFlag<EVENT_ID7>(
                wsGm, RawUbPtr<void>(kUbDotsAcc), wsBlks, RawUbPtr<uint32_t>(kUbSyncTmp), flagGm);
            mte3Pending = true;
        }
    }

    GEMV_INLINE static void HandleBatchEnd(uint32_t ch, bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            const uint32_t chStart =
                static_cast<uint32_t>(RawUbPtr<uint64_t>(kUbMeta)[kMetaChStartEnd] & UINT32_MAX_U64);
            const uint32_t bIdx = ch >> kChunksPerBatchShift;
            if ((ch - chStart) < kChunksPerBatchMask && (chStart & kChunksPerBatchMask) != 0U) {
                PublishTailPartial(bIdx, mte3Pending);
            } else {
                FlushBatchFromMeta(bIdx, mte3Pending);
            }
        }
    }

    GEMV_INLINE static void QueueSplitMFlagRead()
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            const uint32_t slotIdx = static_cast<uint32_t>(meta[kMetaLogBidFlags] & UINT32_MAX_U64);
            __gm__ uint32_t* flagGm = reinterpret_cast<__gm__ uint32_t*>(meta[kMetaSyncAddr] + kSbSplitOff) +
                                      static_cast<uint64_t>(slotIdx) * RAW_SYNC_SLOT_U32_STRIDE;
            QueueRawSyncFlagRead<EVENT_ID6>(RawUbPtr<uint32_t>(kUbSyncTmp), flagGm);
        }
    }

    GEMV_INLINE static void FinishSplitMEpilogue(uint32_t chEnd, bool prefetchedFlag, bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            if ((chEnd & kChunksPerBatchMask) != 0U) {
                __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
                const uint32_t slotIdx = static_cast<uint32_t>(meta[kMetaLogBidFlags] & UINT32_MAX_U64);
                const uint64_t wsInfo = meta[kMetaWsInfo];
                const uint32_t wsStride = static_cast<uint32_t>(wsInfo & UINT32_MAX_U64);
                const uint16_t wsBlks = static_cast<uint16_t>(wsInfo >> kU32Shift);
                __gm__ uint32_t* flagGm = reinterpret_cast<__gm__ uint32_t*>(meta[kMetaSyncAddr] + kSbSplitOff) +
                                          static_cast<uint64_t>(slotIdx) * RAW_SYNC_SLOT_U32_STRIDE;
                __ubuf__ uint32_t* flagUb = RawUbPtr<uint32_t>(kUbSyncTmp);
                PollRawSyncFlagReady<EVENT_ID6>(flagUb, flagGm, prefetchedFlag);

                const uint32_t bLast = (chEnd - 1U) >> kChunksPerBatchShift;
                __gm__ float* wsGm =
                    reinterpret_cast<__gm__ float*>(meta[kMetaWsAddr]) + static_cast<uint64_t>(bLast) * wsStride;
                FetchWsAndResetRawSyncFlag<EVENT_ID6>(RawUbPtr<void>(kUbWsBuf), wsGm, wsBlks, flagUb, flagGm);

                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, UINT32_MAX_U64);
                vadd(
                    RawUbPtr<float>(kUbDotsAcc), RawUbPtr<float>(kUbDotsAcc), RawUbPtr<float>(kUbWsBuf), 1, 1, 1, 1,
                    RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                FlushBatchFromMeta(bLast, mte3Pending);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
            }
        }
    }

    GEMV_INLINE static void FinishEpilogueAndRecordDt(uint32_t chEnd, bool prefetchedFlag, bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            FinishSplitMEpilogue(chEnd, prefetchedFlag, mte3Pending);
            EnsureYPtrReadyFromMeta();
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            if (mte3Pending) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            }

            const uint64_t recPack = meta[kMetaRecTagNCh];
            const uint32_t recTag = static_cast<uint32_t>(recPack & UINT32_MAX_U64);
            if (__builtin_expect(recTag != 0U, 0)) {
                const uint32_t rawDt = static_cast<uint32_t>(ReadSysCnt() - meta[kMetaTStart]);
                const uint32_t cidE =
                    *RawUbPtr<uint32_t>(kUbMeta + static_cast<uintptr_t>(kMetaAlphaCid) * sizeof(uint64_t) + F32_BYTES);
                const uint32_t usedNCh = static_cast<uint32_t>(recPack >> kU32Shift);
                const uintptr_t dtOff = ((recTag & 1U) == 0U) ? kSbDt0Off : kSbDt1Off;
                __ubuf__ uint32_t* dUb = RawUbPtr<uint32_t>(kUbSyncTmp);
                dUb[kDtWordTag] = recTag;
                dUb[kDtWordVal] = rawDt | 1U;
                dUb[kDtWordNCh] = usedNCh;
                dUb[kDtWordMagic] = kDtMagic;
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
                copy_ubuf_to_gm(
                    reinterpret_cast<__gm__ uint32_t*>(meta[kMetaSyncAddr] + dtOff) + cidE * RAW_SYNC_SLOT_U32_STRIDE,
                    dUb, 0, 1, 1, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            }
        }
    }

    template <uint32_t kSlNxt, uint32_t kHead>
    GEMV_INLINE static void AdvanceScalarFifoSlot(
        bool needWaitScal, event_t evNxt, uint64_t xSlNxt, uint64_t xSlPre, uint16_t (&buf)[kScalWin])
    {
        if ASCEND_IS_AIV {
            if (needWaitScal) {
                wait_flag(PIPE_V, PIPE_S, evNxt);
            }
            __gm__ const uint16_t* pXN = reinterpret_cast<__gm__ const uint16_t*>(xSlNxt);
            __gm__ const uint16_t* pX2 = reinterpret_cast<__gm__ const uint16_t*>(xSlPre);
            __ubuf__ uint16_t* dst = RawUbPtr<uint16_t>(kUbXScr + static_cast<uintptr_t>(kSlNxt) * kXScrSlotBytes);

#pragma unroll
            for (uint32_t k = 0U; k + kScalWin < kScalElems; ++k) {
                const uint32_t idx = (kHead + k) % kScalWin;
                dst[PermScal4(k) * kXScrHalfStride] = buf[idx];
                buf[idx] = pXN[PermScal4(k + kScalWin) * kFixedIncx];
            }
#pragma unroll
            for (uint32_t r = 0U; r < kScalWin; ++r) {
                const uint32_t k = (kScalElems - kScalWin) + r;
                const uint32_t idx = (kHead + k) % kScalWin;
                dst[PermScal4(k) * kXScrHalfStride] = buf[idx];
                buf[idx] = pX2[PermScal4(r) * kFixedIncx];
            }
            set_flag(PIPE_S, PIPE_V, evNxt);
        }
    }

    template <uint32_t kSl, uint32_t kHead>
    GEMV_INLINE static void StepFifoUniform(
        uint32_t ch, bool isVeryFirst, bool needWaitMte2, bool needWaitScal, uint64_t a0, uint64_t aStr, uint64_t x0,
        uint64_t xStr, uint64_t& xSlNxt, uint64_t& xSlPre, uint16_t (&buf)[kScalWin], bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            constexpr uint32_t kSlNxt = (kSl + 1U == kRingSlots) ? 0U : (kSl + 1U);
            constexpr uint32_t kSlPre =
                (kSl + kPreQueue >= kRingSlots) ? (kSl + kPreQueue - kRingSlots) : (kSl + kPreQueue);
            const event_t evCur = EvOf(kSl);
            const event_t evNxt = EvOf(kSlNxt);
            const event_t evPre = EvOf(kSlPre);

            const uint32_t chM = ch + kPreQueue;
            const uint32_t bM = chM >> kChunksPerBatchShift;
            const uint32_t rbM = (chM & kChunksPerBatchMask) * kChunkRows;
            const uint64_t xSl3 = x0 + static_cast<uint64_t>(bM) * xStr + static_cast<uint64_t>(rbM) * kStepBytesX;
            if (needWaitMte2) {
                wait_flag(PIPE_V, PIPE_MTE2, evPre);
            }
            IssueMteM4Raw(
                kSlPre, a0 + static_cast<uint64_t>(bM) * aStr + static_cast<uint64_t>(rbM) * F16_BYTES, xSl3,
                static_cast<uint32_t>(RawUbPtr<uint64_t>(kUbMeta)[kMetaN]));
            set_flag(PIPE_MTE2, PIPE_V, evPre);

            wait_flag(PIPE_MTE2, PIPE_V, evCur);
            wait_flag(PIPE_S, PIPE_V, evCur);
            const uint32_t cInB = ch & kChunksPerBatchMask;
            ComputeSlice(kSl, isVeryFirst || (cInB == 0U), evCur);
            if (cInB == kChunksPerBatchMask) {
                HandleBatchEnd(ch, mte3Pending);
            }

            AdvanceScalarFifoSlot<kSlNxt, kHead>(needWaitScal, evNxt, xSlNxt, xSlPre, buf);
            xSlNxt = xSlPre;
            xSlPre = xSl3;
        }
    }

    GEMV_INLINE static void PrimeScalarFifoAndInitMeta(
        GM_ADDR workspace, GM_ADDR syncBuf, uint32_t logBid, uint32_t wsStride, uint16_t wsBlks, uint32_t yGapBytes,
        uint32_t bBase, float alpha, uint32_t myCid, uint64_t tStart, uint32_t recDtTag, uint32_t nCh, uint32_t chStart,
        uint32_t chEnd, uint32_t n, uint64_t xSl0, uint64_t xSl1, uint16_t (&buf)[kScalWin])
    {
        if ASCEND_IS_AIV {
            // Prime chunk 0's first kScalWin HBM scalar loads (rows [0..kScalElems-1] in front for 12-bit UB imm).
            __gm__ const uint16_t* pX0 = reinterpret_cast<__gm__ const uint16_t*>(xSl0);
            __gm__ const uint16_t* pX1 = reinterpret_cast<__gm__ const uint16_t*>(xSl1);
#pragma unroll
            for (uint32_t k = 0U; k < kScalWin; ++k) {
                buf[k] = pX0[PermScal4(k) * kFixedIncx];
            }

            StoreMeta(
                workspace, syncBuf, logBid, wsStride, wsBlks, yGapBytes, bBase, alpha, myCid, tStart, recDtTag, nCh,
                chStart, chEnd, n);
            InitGatherTableNoBarrier();

            __ubuf__ uint16_t* dst0 = RawUbPtr<uint16_t>(kUbXScr);
#pragma unroll
            for (uint32_t k = 0U; k + kScalWin < kScalElems; ++k) {
                dst0[PermScal4(k) * kXScrHalfStride] = buf[k % kScalWin];
                buf[k % kScalWin] = pX0[PermScal4(k + kScalWin) * kFixedIncx];
            }
#pragma unroll
            for (uint32_t r = 0U; r < kScalWin; ++r) {
                const uint32_t k = (kScalElems - kScalWin) + r;
                const uint32_t idx = k % kScalWin;
                dst0[PermScal4(k) * kXScrHalfStride] = buf[idx];
                buf[idx] = pX1[PermScal4(r) * kFixedIncx];
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            RotateBufToZero<kScalElems % kScalWin>(buf);
        }
    }

    GEMV_INLINE static uint32_t RunUniformMainLoop(
        uint32_t chStart, uint32_t nCh, const UniformAxInfo& ax, uint64_t& xSlNxt, uint64_t& xSlPre,
        uint16_t (&buf)[kScalWin], bool& mte3Pending)
    {
        constexpr uint32_t kH0 = 0U;
        constexpr uint32_t kH1 = kScalElems % kScalWin;
        constexpr uint32_t kH2 = (PAIR_FACTOR * kScalElems) % kScalWin;
        constexpr uint32_t kH3 = (kRingSlot3 * kScalElems) % kScalWin;
        constexpr uint32_t kH4 = (kRingSlots * kScalElems) % kScalWin;

        uint32_t i = 0U;
#pragma clang loop unroll(disable)
        for (; i + kRingSlots <= nCh - kPreQueue; i += kRingSlots) {
            const uint32_t ch = chStart + i;
            const bool firstIter = (i == 0U);
            StepFifoUniform<kRingSlot0, kH0>(
                ch + kRingSlot0, firstIter, !firstIter, !firstIter, ax.a0, ax.aStr, ax.x0, ax.xStr, xSlNxt, xSlPre, buf,
                mte3Pending);
            StepFifoUniform<kRingSlot1, kH1>(
                ch + kRingSlot1, false, true, !firstIter, ax.a0, ax.aStr, ax.x0, ax.xStr, xSlNxt, xSlPre, buf,
                mte3Pending);
            StepFifoUniform<kRingSlot2, kH2>(
                ch + kRingSlot2, false, true, !firstIter, ax.a0, ax.aStr, ax.x0, ax.xStr, xSlNxt, xSlPre, buf,
                mte3Pending);
            StepFifoUniform<kRingSlot3, kH3>(
                ch + kRingSlot3, false, true, true, ax.a0, ax.aStr, ax.x0, ax.xStr, xSlNxt, xSlPre, buf, mte3Pending);
            RotateBufToZero<kH4>(buf);
        }
        return i;
    }

    GEMV_INLINE static void ReloadScalarTailSlot(
        uint32_t ch, uint32_t chEnd, uint32_t slNxt, event_t evNxt, uint64_t xSl3, uint64_t& xSlNxt, uint64_t& xSlPre,
        uint16_t (&buf)[kScalWin])
    {
        if ASCEND_IS_AIV {
            wait_flag(PIPE_V, PIPE_S, evNxt);
            __gm__ const uint16_t* pXN = reinterpret_cast<__gm__ const uint16_t*>(xSlNxt);
            __ubuf__ uint16_t* dst = RawUbPtr<uint16_t>(kUbXScr + static_cast<uintptr_t>(slNxt) * kXScrSlotBytes);
#pragma unroll
            for (uint32_t k = 0U; k + kScalWin < kScalElems; ++k) {
                dst[PermScal4(k) * kXScrHalfStride] = buf[k % kScalWin];
                buf[k % kScalWin] = pXN[PermScal4(k + kScalWin) * kFixedIncx];
            }
#pragma unroll
            for (uint32_t r = 0U; r < kScalWin; ++r) {
                const uint32_t k = (kScalElems - kScalWin) + r;
                dst[PermScal4(k) * kXScrHalfStride] = buf[k % kScalWin];
            }
            if (ch + PAIR_FACTOR < chEnd) {
                __gm__ const uint16_t* pX2 = reinterpret_cast<__gm__ const uint16_t*>(xSlPre);
#pragma unroll
                for (uint32_t r = 0U; r < kScalWin; ++r) {
                    buf[r] = pX2[PermScal4(r) * kFixedIncx];
                }
                xSlNxt = xSlPre;
                xSlPre = xSl3;
            }
            set_flag(PIPE_S, PIPE_V, evNxt);
        }
    }

    GEMV_INLINE static void RunUniformTailLoop(
        uint32_t chInit, uint32_t chEnd, const UniformAxInfo& ax, uint64_t& xSlNxt, uint64_t& xSlPre,
        uint16_t (&buf)[kScalWin], bool& prefetchedFlag, bool& mte3Pending)
    {
        if ASCEND_IS_AIV {
            uint32_t sl = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t ch = chInit; ch < chEnd; ++ch) {
                const uint32_t slNxt = (sl + 1U == kRingSlots) ? 0U : (sl + 1U);
                const uint32_t slPre = (sl + kPreQueue >= kRingSlots) ? (sl - 1U) : (sl + kPreQueue);
                const event_t evCur = EvOf(sl);
                const event_t evNxt = EvOf(slNxt);
                const event_t evPre = EvOf(slPre);
                uint64_t xSl3 = 0ULL;
                if (ch + kPreQueue < chEnd) {
                    wait_flag(PIPE_V, PIPE_MTE2, evPre);
                    const uint32_t chM = ch + kPreQueue;
                    const uint32_t bM = chM >> kChunksPerBatchShift;
                    const uint32_t rbM = (chM & kChunksPerBatchMask) * kChunkRows;
                    xSl3 = ax.x0 + static_cast<uint64_t>(bM) * ax.xStr + static_cast<uint64_t>(rbM) * kStepBytesX;
                    IssueMteM4Raw(
                        slPre, ax.a0 + static_cast<uint64_t>(bM) * ax.aStr + static_cast<uint64_t>(rbM) * F16_BYTES,
                        xSl3, static_cast<uint32_t>(RawUbPtr<uint64_t>(kUbMeta)[kMetaN]));
                    set_flag(PIPE_MTE2, PIPE_V, evPre);
                } else if (!prefetchedFlag && (chEnd & kChunksPerBatchMask) != 0U) {
                    QueueSplitMFlagRead();
                    prefetchedFlag = true;
                }
                wait_flag(PIPE_MTE2, PIPE_V, evCur);
                wait_flag(PIPE_S, PIPE_V, evCur);
                const uint32_t cInB = ch & kChunksPerBatchMask;
                ComputeSlice(sl, cInB == 0U, evCur);
                if (cInB == kChunksPerBatchMask) {
                    FlushBatchFromMeta(ch >> kChunksPerBatchShift, mte3Pending);
                }
                if (ch + 1U < chEnd) {
                    ReloadScalarTailSlot(ch, chEnd, slNxt, evNxt, xSl3, xSlNxt, xSlPre, buf);
                }
                sl = slNxt;
            }
        }
    }

    GEMV_INLINE static void RunUniformPath(
        GM_ADDR workspace, GM_ADDR syncBuf, uint32_t logBid, uint32_t wsStride, uint16_t wsBlks, uint32_t yGapBytes,
        uint32_t bBase, float alpha, uint32_t myCid, uint64_t tStart, uint32_t recDtTag, uint32_t nCh, uint32_t chStart,
        uint32_t chEnd, uint32_t n, const UniformAxInfo& ax, bool& prefetchedFlag, bool& mte3Pending)
    {
        uint16_t buf[kScalWin];
        PrimeScalarFifoAndInitMeta(
            workspace, syncBuf, logBid, wsStride, wsBlks, yGapBytes, bBase, alpha, myCid, tStart, recDtTag, nCh,
            chStart, chEnd, n, ax.xSl0, ax.xSl1, buf);
        uint64_t xSlNxt = ax.xSl1;
        uint64_t xSlPre = ax.xSl2Init;
        const uint32_t i = RunUniformMainLoop(chStart, nCh, ax, xSlNxt, xSlPre, buf, mte3Pending);
        RunUniformTailLoop(chStart + i, chEnd, ax, xSlNxt, xSlPre, buf, prefetchedFlag, mte3Pending);
    }

    GEMV_INLINE static bool HandleNonUniformFallback(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t logBid, uint32_t wsStride,
        uint16_t wsBlks, uint32_t yGapBytes, uint32_t bBase, float alpha, uint32_t myCid, uint64_t tStart, uint32_t nCh,
        uint32_t chStart, uint32_t chEnd, uint32_t n, uint64_t l2Byp)
    {
        if ASCEND_IS_AIV {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            StoreMeta(
                workspace, syncBuf, logBid, wsStride, wsBlks, yGapBytes, bBase, alpha, myCid, tStart, 0U, nCh, chStart,
                chEnd, n);
            return RunArbitraryInline(
                reinterpret_cast<__gm__ const uint64_t*>(aArray), reinterpret_cast<__gm__ const uint64_t*>(xArray),
                chStart, nCh, n, l2Byp);
        }
        return false;
    }

    GEMV_INLINE static void LoadArbitrarySlice(
        __gm__ const uint64_t* aArrGm, __gm__ const uint64_t* xArrGm, uint32_t ch, uint32_t n, uint64_t l2Byp)
    {
        if ASCEND_IS_AIV {
            const uint32_t bIdx = ch >> kChunksPerBatchShift;
            const uint32_t rb = (ch & kChunksPerBatchMask) * kChunkRows;
            const uint64_t aSl = aArrGm[bIdx] + static_cast<uint64_t>(rb) * F16_BYTES + l2Byp;
            const uint64_t xSl = xArrGm[bIdx] + static_cast<uint64_t>(rb) * kStepBytesX + l2Byp;
            copy_gm_to_ubuf(
                RawUbPtr<void>(kUbAIn), reinterpret_cast<__gm__ void*>(aSl), 0, static_cast<uint16_t>(n), kABurstBlks,
                kASrcStrideBlks, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            __gm__ const uint16_t* pX = reinterpret_cast<__gm__ const uint16_t*>(xSl);
            __ubuf__ uint16_t* dstX = RawUbPtr<uint16_t>(kUbXIn);
#pragma clang loop unroll(disable)
            for (uint32_t r = 0U; r < kChunkRows; ++r) {
                dstX[r] = pX[r * kFixedIncx];
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
    }

    GEMV_INLINE static void ComputeArbitrarySlice(bool firstInBatch)
    {
        if ASCEND_IS_AIV {
            constexpr uint8_t kAReps = static_cast<uint8_t>(kMaxN * kChunkVecReps);
            set_mask_norm();
            set_vector_mask(0ULL, RAW_VEC_MASK_ALL);
            CastInToF32(RawUbPtr<float>(kUbA32), RawUbPtr<TIn>(kUbAIn), kAReps);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            pipe_barrier(PIPE_V);
            CastInToF32(RawUbPtr<float>(kUbX32), RawUbPtr<TIn>(kUbXIn), kChunkVecReps);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            pipe_barrier(PIPE_V);
            MultiplyAndReduceSlice<false>(firstInBatch);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
    }

    GEMV_INLINE static void FlushArbitraryBatchEnd(
        uint32_t i, uint32_t bIdx, uint32_t chStart, uint32_t bBase, uint32_t n, uint32_t yGapBytes, float alpha)
    {
        if ASCEND_IS_AIV {
            bool dummyPend = false;
            if (i < kChunksPerBatchMask && (chStart & kChunksPerBatchMask) != 0U) {
                PublishTailPartial(bIdx, dummyPend);
            } else {
                __ubuf__ float* dotsA = RawUbPtr<float>(kUbDotsAcc);
                pipe_barrier(PIPE_V);
                vmuls(dotsA, dotsA, alpha, 1, 1, 1, RAW_VEC_REP_BLKS, RAW_VEC_REP_BLKS);
                const uint64_t yAddr = RawUbPtr<uint64_t>(kUbYPtrs)[bIdx - bBase];
                StoreDotsAToY(yAddr, n, yGapBytes);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
                dummyPend = true;
            }
            if (dummyPend) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            }
        }
    }

    GEMV_INLINE static void SignalAllRingSlotsFree()
    {
        if ASCEND_IS_AIV {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        }
    }

    // Compact cold fallback for non-uniform arbitrary pointer arrays (reuses pre-queued yPtr & FinishEpilogue).
    GEMV_INLINE static bool RunArbitraryInline(
        __gm__ const uint64_t* aArrGm, __gm__ const uint64_t* xArrGm, uint32_t chStart, uint32_t nCh, uint32_t n,
        uint64_t l2Byp)
    {
        if ASCEND_IS_AIV {
            EnsureYPtrReadyFromMeta();
            __ubuf__ uint64_t* meta = RawUbPtr<uint64_t>(kUbMeta);
            const uint64_t gapBase = meta[kMetaGapBase];
            const uint32_t yGapBytes = static_cast<uint32_t>(gapBase & UINT32_MAX_U64);
            const uint32_t bBase = static_cast<uint32_t>(gapBase >> kU32Shift);
            float alpha = *RawUbPtr<float>(kUbMeta + static_cast<uintptr_t>(kMetaAlphaCid) * sizeof(uint64_t));
#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < nCh; ++i) {
                const uint32_t ch = chStart + i;
                const uint32_t cInB = ch & kChunksPerBatchMask;
                LoadArbitrarySlice(aArrGm, xArrGm, ch, n, l2Byp);
                ComputeArbitrarySlice((i == 0U) || (cInB == 0U));
                if (cInB == kChunksPerBatchMask) {
                    FlushArbitraryBatchEnd(i, ch >> kChunksPerBatchShift, chStart, bBase, n, yGapBytes, alpha);
                }
            }
            SignalAllRingSlotsFree();
            return false;
        }
        return false;
    }
};

inline bool AreBigMPinPtrsAligned32Host(
    const uint8_t* aArray, const uint8_t* xArray, const uint8_t* yArray, const uint8_t* workspace,
    const uint8_t* syncBuf)
{
    return (workspace != nullptr) && (syncBuf != nullptr) &&
           ((reinterpret_cast<uintptr_t>(aArray) & ALIGN_MASK_U64) == 0ULL) &&
           ((reinterpret_cast<uintptr_t>(xArray) & ALIGN_MASK_U64) == 0ULL) &&
           ((reinterpret_cast<uintptr_t>(yArray) & ALIGN_MASK_U64) == 0ULL) &&
           ((reinterpret_cast<uintptr_t>(workspace) & ALIGN_MASK_U64) == 0ULL) &&
           ((reinterpret_cast<uintptr_t>(syncBuf) & ALIGN_MASK_U64) == 0ULL);
}

inline bool CanUseBigMPinHybridRawHost(
    const uint8_t* aArray, const uint8_t* xArray, const uint8_t* yArray, const uint8_t* workspace,
    const uint8_t* syncBuf, const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kFixedM = 4096U;
    constexpr uint32_t kFixedIncx = 127U;
    constexpr uint32_t kFixedBc = 256U;
    constexpr uint32_t kMaxN = 32U;
    constexpr uint32_t kMinHybridCores = 32U;
    constexpr uint32_t kMaxHybridCores = 64U;
    const bool ptrsAligned32 = AreBigMPinPtrsAligned32Host(aArray, xArray, yArray, workspace, syncBuf);
    return ptrsAligned32 && (tiling.dtype != GEMV_BATCHED_DTYPE_S) && (tiling.m == kFixedM) &&
           (static_cast<uint32_t>(tiling.lda) == kFixedM) && (tiling.n > 0U) && (tiling.n <= kMaxN) &&
           (tiling.incx == static_cast<int32_t>(kFixedIncx)) &&
           (static_cast<int64_t>(tiling.incy) > SMALL_STRIDE_MAX_I64) && (tiling.batchCount == kFixedBc) &&
           (tiling.beta == 0.0F) && (tiling.usedCoreNum >= kMinHybridCores) &&
           (tiling.usedCoreNum <= kMaxHybridCores) && ((tiling.usedCoreNum & 1U) == 0U);
}

} // namespace

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_bigm_pin_hybrid_hsh_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t usedCoreNum,
    uint32_t chunkBaseOff, uint32_t chunkRem, uint32_t n, int32_t incy, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTBigMPinKernel<half, half>::Process(
        aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, n, incy, alpha);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_bigm_pin_hybrid_hss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t usedCoreNum,
    uint32_t chunkBaseOff, uint32_t chunkRem, uint32_t n, int32_t incy, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTBigMPinKernel<half, float>::Process(
        aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, n, incy, alpha);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_bigm_pin_hybrid_tst_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t usedCoreNum,
    uint32_t chunkBaseOff, uint32_t chunkRem, uint32_t n, int32_t incy, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTBigMPinKernel<bfloat16_t, bfloat16_t>::Process(
        aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, n, incy, alpha);
}

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_t_bigm_pin_hybrid_tss_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GM_ADDR syncBuf, uint32_t usedCoreNum,
    uint32_t chunkBaseOff, uint32_t chunkRem, uint32_t n, int32_t incy, float alpha)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedTBigMPinKernel<bfloat16_t, float>::Process(
        aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, n, incy, alpha);
}

aclError gemv_batched_t_bigm_pin_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, uint8_t* workspace, uint8_t* syncBuf,
    const GemvBatchedTilingData& tiling, uint32_t numBlocks, void* stream)
{
    if (tiling.usedCoreNum > 0U && CanUseBigMPinHybridRawHost(aArray, xArray, yArray, workspace, syncBuf, tiling)) {
        constexpr uint32_t kHybridTotalChunks = 4096U;
        constexpr uint32_t kHybridMinChunkBase = 64U;
        const uint32_t usedCoreNum = tiling.usedCoreNum;
        const uint32_t chunkBaseOff = (kHybridTotalChunks / usedCoreNum) - kHybridMinChunkBase;
        const uint32_t chunkRem = kHybridTotalChunks % usedCoreNum;
        switch (tiling.dtype) {
            case GEMV_BATCHED_DTYPE_HSH:
                gemv_batched_t_bigm_pin_hybrid_hsh_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, tiling.n,
                    tiling.incy, tiling.alpha);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_HSS:
                gemv_batched_t_bigm_pin_hybrid_hss_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, tiling.n,
                    tiling.incy, tiling.alpha);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TST:
                gemv_batched_t_bigm_pin_hybrid_tst_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, tiling.n,
                    tiling.incy, tiling.alpha);
                return ACL_SUCCESS;
            case GEMV_BATCHED_DTYPE_TSS:
                gemv_batched_t_bigm_pin_hybrid_tss_kernel<<<numBlocks, nullptr, stream>>>(
                    aArray, xArray, yArray, workspace, syncBuf, usedCoreNum, chunkBaseOff, chunkRem, tiling.n,
                    tiling.incy, tiling.alpha);
                return ACL_SUCCESS;
            default:
                break;
        }
    }
    return gemv_batched_t_bigm_kernel_do(aArray, xArray, yArray, tiling, numBlocks, stream);
}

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
 * \file gemv_batched_splitk_kernel.cpp
 * \brief Ascend C Split-K Trans=N kernels (general and lean small-M) for arch22 aclblasGemvBatched.
 */

#include "gemv_batched_kernel_common.h"

using namespace AscendC;
using namespace gemv_batched_arch22;

namespace {

constexpr uint32_t SK_PTR_X_SLOT = 8U;
constexpr uint32_t SK_PTR_Y_SLOT = 16U;
constexpr uint32_t SK_TINY_M_MAX = 32U;
constexpr uint32_t SK_TINY_M_GATHER_OFF = 3072U;
constexpr uint32_t SK_TINY_M_DELTA_OFF = 1024U;
constexpr uint32_t SK_GENERAL_MAX_COL_TILE = 64U;
constexpr uint32_t SK_SMALL_MAX_M = 256U;
constexpr uint32_t SK_WS_BANK_PAD_MASK = 255U;
constexpr uint32_t SK_COALESCED_RED_MIN_M = 512U;
constexpr uint32_t SK_COALESCED_RED_CHUNK = 64U;
constexpr uint32_t SK_SLOT_ELEMS_F32 = 16384U;

GEMV_INLINE uint32_t SafeModU32(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

GEMV_INLINE uint32_t SplitRangeBound(uint32_t idx, uint32_t total, uint32_t splits)
{
    if (splits == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>((static_cast<uint64_t>(idx) * total) / splits);
}

GEMV_INLINE void TreeFoldRows(LocalTensor<float> buf, uint32_t count, uint32_t rowStride)
{
    uint32_t active = count;
    while (active > 1U) {
        const uint32_t half = (active + 1U) >> 1U;
        const uint32_t fold = active - half;
        Add(buf[0U], buf[0U], buf[half * rowStride], static_cast<int32_t>(fold * rowStride));
        PipeBarrier<PIPE_V>();
        active = half;
    }
}

template <typename TIn, typename TOut>
class SplitKBase {
protected:
    static constexpr uint32_t kSlotElems = std::is_same<TIn, float>::value ? SK_SLOT_ELEMS_F32 : SK_SLOT_ELEMS;

    GEMV_INLINE SplitKBase() {}

    GEMV_INLINE bool InitSplitKState(GM_ADDR workspace, const GemvBatchedTilingData& tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        kSplits_ = tiling.tilesPerBatch;
        m_ = tiling.m;
        n_ = tiling.n;
        if (kSplits_ == 0U || m_ == 0U || n_ == 0U || tiling.batchCount == 0U) {
            return false;
        }
        mAligned16_ = AlignUpU32(m_, BLK_F16_ELEMS);
        wsRowStride_ = ((mAligned16_ & SK_WS_BANK_PAD_MASK) == 0U) ? (mAligned16_ + BLK_F16_ELEMS) : mAligned16_;
        betaZero_ = (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) != 0U;
        geom_.Init(tiling, true);

        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        b_ = SafeDivU32(blockIdx, kSplits_);
        s_ = SafeModU32(blockIdx, kSplits_);

        wsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workspace),
            static_cast<uint64_t>(tiling.batchCount) * kSplits_ * wsRowStride_);
        ev_.InitPingPong(pipe);
        ev_.InitMte3S(pipe);
        return true;
    }

    GEMV_INLINE void InitSplitKMatBufs(
        TPipe* pipe, uint32_t accElems, TBuf<TPosition::VECCALC>& bAIn, TBuf<TPosition::VECCALC>& bA32,
        TBuf<TPosition::VECCALC>& bAcc, TBuf<TPosition::VECCALC>& bXIn, TBuf<TPosition::VECCALC>& bX32)
    {
        pipe->InitBuffer(bAIn, PING_PONG_SLOTS * kSlotElems * sizeof(TIn));
        pipe->InitBuffer(bAcc, accElems * sizeof(float));
        pipe->InitBuffer(bXIn, SK_X_TILE * sizeof(TIn));
        aInAll_ = bAIn.Get<TIn>();
        accUb_ = bAcc.Get<float>();
        xInUb_ = bXIn.Get<TIn>();
        if constexpr (!std::is_same<TIn, float>::value) {
            pipe->InitBuffer(bA32, kSlotElems * sizeof(float));
            pipe->InitBuffer(bX32, SK_X_TILE * sizeof(float));
            a32Ub_ = bA32.Get<float>();
            x32Ub_ = bX32.Get<float>();
        }
    }

    GEMV_INLINE void InitSplitKOutBufs(
        TPipe* pipe, uint32_t yElems, TBuf<TPosition::VECCALC>& bSums, TBuf<TPosition::VECCALC>& bY,
        TBuf<TPosition::VECCALC>& bY32)
    {
        pipe->InitBuffer(bSums, REDUCE_SUMS_BUF_ELEMS * sizeof(float));
        pipe->InitBuffer(bY, yElems * sizeof(float));
        sumsUb_ = bSums.Get<float>();
        yUb_ = bY.Get<TOut>();
        if constexpr (!std::is_same<TOut, float>::value) {
            pipe->InitBuffer(bY32, yElems * sizeof(float));
            y32Ub_ = bY32.Get<float>();
        }
    }

    GEMV_INLINE void InitSplitKAuxBufs(
        TPipe* pipe, TBuf<TPosition::VECCALC>& bWin, TBuf<TPosition::VECCALC>& bOff,
        TBuf<TPosition::VECCALC>& bStoreOff, TBuf<TPosition::VECCALC>& bPtr)
    {
        pipe->InitBuffer(bWin, WIN_BYTES);
        pipe->InitBuffer(bOff, OFF_MAX_ELEMS * sizeof(uint32_t));
        pipe->InitBuffer(bStoreOff, GM_WIN_MAX_SPAN * sizeof(uint32_t));
        pipe->InitBuffer(bPtr, PTR_CHUNK * sizeof(uint64_t));
        winIn_ = bWin.Get<TIn>();
        winOut_ = bWin.Get<TOut>();
        offUb_ = bOff.Get<uint32_t>();
        storeOffUb_ = bStoreOff.Get<uint32_t>();
        ptrUb_ = bPtr.Get<uint64_t>();
    }

    GEMV_INLINE void IssueBatchPtrLoads(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        GlobalTensor<uint64_t> aArrayGm;
        GlobalTensor<uint64_t> xArrayGm;
        GlobalTensor<uint64_t> yArrayGm;
        aArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(aArray), tiling_.batchCount);
        xArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(xArray), tiling_.batchCount);
        yArrayGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(yArray), tiling_.batchCount);

        DataCopyExtParams cpP{1U, static_cast<uint32_t>(sizeof(uint64_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<uint64_t> noPadP{false, 0U, 0U, 0ULL};
        DataCopyPad(ptrUb_[0], aArrayGm[b_], cpP, noPadP);
        DataCopyPad(ptrUb_[SK_PTR_X_SLOT], xArrayGm[b_], cpP, noPadP);
        DataCopyPad(ptrUb_[SK_PTR_Y_SLOT], yArrayGm[b_], cpP, noPadP);
        SetFlag<HardEvent::MTE2_S>(ev_.mte2S);
    }

    GEMV_INLINE void WaitAndBindBatchPtrs()
    {
        WaitFlag<HardEvent::MTE2_S>(ev_.mte2S);
        const uint64_t aPtr = ptrUb_.GetValue(0);
        const uint64_t xPtr = ptrUb_.GetValue(SK_PTR_X_SLOT);
        const uint64_t yPtr = ptrUb_.GetValue(SK_PTR_Y_SLOT);
        SyncHard<HardEvent::S_MTE2>(ev_.sMte2);

        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(aPtr), geom_.spanA);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(xPtr), geom_.spanX);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TOut*>(yPtr), geom_.spanY);
    }

    GEMV_INLINE void FinishSplitKInit(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        IssueBatchPtrLoads(aArray, xArray, yArray);
        // Overlap accUb zeroing with the cold-HBM pointer fetches.
        Duplicate(accUb_, 0.0F, static_cast<int32_t>(mAligned16_));
        PipeBarrier<PIPE_V>();
        WaitAndBindBatchPtrs();
    }

    GEMV_INLINE void LoadBatchPtrs(GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray)
    {
        IssueBatchPtrLoads(aArray, xArray, yArray);
        WaitAndBindBatchPtrs();
    }

    GEMV_INLINE LocalTensor<float> LoadXTile(uint32_t xStart, uint32_t xCnt)
    {
        LoadVecFast<TIn>(
            xGm_, geom_.startOffX, geom_.incx64, xStart, xCnt, xInUb_, winIn_, offUb_, ev_.mte2V2, ev_.vMte22);
        if constexpr (std::is_same<TIn, float>::value) {
            return xInUb_.template ReinterpretCast<float>();
        } else {
            CastToF32<TIn>(x32Ub_, xInUb_, xCnt);
            return x32Ub_;
        }
    }

    GEMV_INLINE void PrefetchNextSlot(
        uint32_t xStart, uint32_t xCnt, uint32_t cOff, uint32_t colTile, uint32_t nextSlot, uint32_t rowStride)
    {
        const uint32_t nextOff = cOff + colTile;
        if (nextOff >= xCnt) {
            return;
        }
        const uint32_t nextCols = (xCnt - nextOff < colTile) ? (xCnt - nextOff) : colTile;
        const event_t nxtMte2V = (nextSlot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t nxtVMte2 = (nextSlot == 0U) ? ev_.vMte20 : ev_.vMte21;
        if (cOff >= colTile) {
            WaitFlag<HardEvent::V_MTE2>(nxtVMte2);
        }
        CopyMatrixTile2D<TIn>(
            aInAll_[nextSlot * kSlotElems], aGm_, static_cast<uint64_t>(xStart + nextOff) * geom_.uLda, m_, nextCols,
            geom_.uLda, rowStride);
        SetFlag<HardEvent::MTE2_V>(nxtMte2V);
    }

    GEMV_INLINE LocalTensor<float> PrepareSlotF32(
        uint32_t slot, uint32_t cCnt, uint32_t xCnt, uint32_t nextOff, uint32_t colTile, uint32_t rowStride)
    {
        const event_t curMte2V = (slot == 0U) ? ev_.mte2V0 : ev_.mte2V1;
        const event_t curVMte2 = (slot == 0U) ? ev_.vMte20 : ev_.vMte21;
        WaitFlag<HardEvent::MTE2_V>(curMte2V);
        LocalTensor<TIn> aSlotIn = aInAll_[slot * kSlotElems];
        if constexpr (std::is_same<TIn, float>::value) {
            return aSlotIn.template ReinterpretCast<float>();
        } else {
            Cast(a32Ub_, aSlotIn, RoundMode::CAST_NONE, cCnt * rowStride);
            PipeBarrier<PIPE_V>();
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>(curVMte2);
            }
            return a32Ub_;
        }
    }

    GEMV_INLINE void ReleaseFloatSlot(uint32_t slot, uint32_t xCnt, uint32_t nextOff, uint32_t colTile)
    {
        if constexpr (std::is_same<TIn, float>::value) {
            if (nextOff + colTile < xCnt) {
                SetFlag<HardEvent::V_MTE2>((slot == 0U) ? ev_.vMte20 : ev_.vMte21);
            }
        }
    }

    GEMV_INLINE void PublishPartialAndComputeReduceRange(uint32_t& rBegin, uint32_t& rEnd)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        SyncHard<HardEvent::V_MTE3>(ev_.vMte30);
        const uint64_t wsOff = static_cast<uint64_t>(b_ * kSplits_ + s_) * wsRowStride_;
        DataCopyParams cpWsOut{1U, static_cast<uint16_t>(mAligned16_ / BLK_F32_ELEMS), 0U, 0U};
        DataCopy(wsGm_[wsOff], accUb_, cpWsOut);
        SyncHard<HardEvent::MTE3_S>(ev_.mte3S);

        SyncAll();

        if (geom_.incy64 == 1LL && m_ >= SK_COALESCED_RED_MIN_M) {
            const uint32_t redCores = SafeDivU32(m_ + SK_COALESCED_RED_CHUNK - 1U, SK_COALESCED_RED_CHUNK);
            if (redCores < kSplits_) {
                if (s_ < redCores) {
                    rBegin = s_ * SK_COALESCED_RED_CHUNK;
                    const uint32_t rawREnd = rBegin + SK_COALESCED_RED_CHUNK;
                    rEnd = (rawREnd < m_) ? rawREnd : m_;
                } else {
                    rBegin = 0U;
                    rEnd = 0U;
                }
                return;
            }
        }
        const uint32_t mGroups = SafeDivU32(m_ + outAlign - 1U, outAlign);
        const uint32_t gStart = SplitRangeBound(s_, mGroups, kSplits_);
        const uint32_t gEnd = SplitRangeBound(s_ + 1U, mGroups, kSplits_);
        rBegin = gStart * outAlign;
        const uint32_t rawREnd = gEnd * outAlign;
        rEnd = (rawREnd < m_) ? rawREnd : m_;
    }

    GemvBatchedTilingData tiling_;
    GemvBatchGeometry geom_;
    GemvCoreEvents ev_;
    uint32_t b_;
    uint32_t s_;
    uint32_t kSplits_;
    uint32_t m_;
    uint32_t n_;
    uint32_t mAligned16_;
    uint32_t wsRowStride_;
    bool betaZero_;

    GlobalTensor<TIn> aGm_;
    GlobalTensor<TIn> xGm_;
    GlobalTensor<TOut> yGm_;
    GlobalTensor<float> wsGm_;

    LocalTensor<TIn> aInAll_;
    LocalTensor<float> a32Ub_;
    LocalTensor<float> accUb_;
    LocalTensor<TIn> xInUb_;
    LocalTensor<float> x32Ub_;
    LocalTensor<float> sumsUb_;
    LocalTensor<TOut> yUb_;
    LocalTensor<float> y32Ub_;
    LocalTensor<TIn> winIn_;
    LocalTensor<TOut> winOut_;
    LocalTensor<uint32_t> offUb_;
    LocalTensor<uint32_t> storeOffUb_;
    LocalTensor<uint64_t> ptrUb_;
};

#define INIT_SPLITK_TBUFS(pipePtr, accE, yE, aArr, xArr, yArr)                \
    TBuf<TPosition::VECCALC> bAIn;                                            \
    TBuf<TPosition::VECCALC> bA32;                                            \
    TBuf<TPosition::VECCALC> bAcc;                                            \
    TBuf<TPosition::VECCALC> bXIn;                                            \
    TBuf<TPosition::VECCALC> bX32;                                            \
    TBuf<TPosition::VECCALC> bSums;                                           \
    TBuf<TPosition::VECCALC> bY;                                              \
    TBuf<TPosition::VECCALC> bY32;                                            \
    TBuf<TPosition::VECCALC> bWin;                                            \
    TBuf<TPosition::VECCALC> bOff;                                            \
    TBuf<TPosition::VECCALC> bStoreOff;                                       \
    TBuf<TPosition::VECCALC> bPtr;                                            \
    this->InitSplitKMatBufs((pipePtr), (accE), bAIn, bA32, bAcc, bXIn, bX32); \
    this->InitSplitKOutBufs((pipePtr), (yE), bSums, bY, bY32);                \
    this->InitSplitKAuxBufs((pipePtr), bWin, bOff, bStoreOff, bPtr);          \
    this->FinishSplitKInit((aArr), (xArr), (yArr))

// ============================================================================
// Kernel 2B: General Split-K for Trans=N (small batchCount, large n, m <= 4096)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSplitKKernel : private SplitKBase<TIn, TOut> {
public:
    GEMV_INLINE GemvBatchedNSplitKKernel() {}

    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, const GemvBatchedTilingData& tiling,
        TPipe* pipe)
    {
        if (!this->InitSplitKState(workspace, tiling, pipe)) {
            return;
        }
        INIT_SPLITK_TBUFS(pipe, SK_MAX_M, SK_RED_TILE, aArray, xArray, yArray);
        const uint32_t cBegin = SplitRangeBound(this->s_, this->n_, this->kSplits_);
        const uint32_t cEnd = SplitRangeBound(this->s_ + 1U, this->n_, this->kSplits_);
        if (cBegin < cEnd) {
            ComputePhase1General(cBegin, cEnd);
        }
        uint32_t rBegin = 0U;
        uint32_t rEnd = 0U;
        this->PublishPartialAndComputeReduceRange(rBegin, rEnd);
        if (rBegin < rEnd) {
            ReducePhase2(rBegin, rEnd);
        }
    }

private:
    GEMV_INLINE void ProcessGeneralXTile(
        LocalTensor<float> x32, uint32_t xStart, uint32_t xCnt, uint32_t colTile, uint32_t rowsAligned)
    {
        const uint32_t rowsPad64 = AlignUpU32(this->m_, VEC_F32_ELEMS);
        const bool padMul = (rowsPad64 <= rowsAligned);
        const uint32_t full64 = padMul ? (rowsPad64 / VEC_F32_ELEMS) : (this->m_ / VEC_F32_ELEMS);
        const uint32_t rem64 = padMul ? 0U : (this->m_ & VEC_F32_MASK);
        const BinaryRepeatParams mulRowP(
            1U, 1U, 0U, static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE), 0U);
        uint32_t slot = 0U;
        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
            const uint32_t nextOff = cOff + colTile;
            const uint32_t nextSlot = 1U - slot;
            this->PrefetchNextSlot(xStart, xCnt, cOff, colTile, nextSlot, rowsAligned);

            const uint32_t xBlk = cOff & ~BLK_F32_MASK;
            const uint32_t xOffInBlk = cOff & BLK_F32_MASK;
            Brcb(
                this->sumsUb_, x32[xBlk], static_cast<uint8_t>((xOffInBlk + cCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
                BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
            PipeBarrier<PIPE_V>();

            LocalTensor<float> aCur = this->PrepareSlotF32(slot, cCnt, xCnt, nextOff, colTile, rowsAligned);
            for (uint32_t c = 0U; c < cCnt; ++c) {
                LocalTensor<float> colPtr = aCur[c * rowsAligned];
                LocalTensor<float> xBrcb = this->sumsUb_[(xOffInBlk + c) * BLK_F32_ELEMS];
                if (full64 > 0U) {
                    Mul(colPtr, colPtr, xBrcb, static_cast<uint64_t>(VEC_F32_ELEMS), static_cast<uint8_t>(full64),
                        mulRowP);
                }
                if (rem64 > 0U) {
                    Mul(colPtr[full64 * VEC_F32_ELEMS], colPtr[full64 * VEC_F32_ELEMS], xBrcb,
                        static_cast<uint64_t>(rem64), 1U, mulRowP);
                }
            }
            PipeBarrier<PIPE_V>();
            TreeFoldRows(aCur, cCnt, rowsAligned);
            Add(this->accUb_, this->accUb_, aCur[0U], static_cast<int32_t>(this->m_));
            PipeBarrier<PIPE_V>();
            this->ReleaseFloatSlot(slot, xCnt, nextOff, colTile);
            slot = nextSlot;
        }
    }

    GEMV_INLINE void ComputePhase1General(uint32_t cBegin, uint32_t cEnd)
    {
        constexpr uint32_t aElems = AlignElems<TIn>();
        const uint32_t rowsAligned = AlignUpU32(this->m_, aElems);
        const uint32_t rawColCap = SafeDivU32(this->kSlotElems, rowsAligned);
        const uint32_t colTile =
            (rawColCap > 0U) ? ((rawColCap < SK_GENERAL_MAX_COL_TILE) ? rawColCap : SK_GENERAL_MAX_COL_TILE) : 1U;

        for (uint32_t xStart = cBegin; xStart < cEnd; xStart += SK_X_TILE) {
            const uint32_t xCnt = (cEnd - xStart < SK_X_TILE) ? (cEnd - xStart) : SK_X_TILE;
            const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
            LocalTensor<float> x32;
            if (this->geom_.incx64 == 1LL) {
                // Queue tiny unit-stride x ahead of A[0] so x completes first and A[1] queues back-to-back.
                const uint64_t xOff = static_cast<uint64_t>(this->geom_.startOffX) + xStart;
                DataCopyExtParams cpX{1U, static_cast<uint32_t>(xCnt * sizeof(TIn)), 0U, 0U, 0U};
                DataCopyPadExtParams<TIn> noPadX{false, 0U, 0U, static_cast<TIn>(0.0F)};
                DataCopyPad(this->xInUb_, this->xGm_[xOff], cpX, noPadX);
                SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V2);
                CopyMatrixTile2D<TIn>(
                    this->aInAll_[0], this->aGm_, static_cast<uint64_t>(xStart) * this->geom_.uLda, this->m_, firstCols,
                    this->geom_.uLda, rowsAligned);
                SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
                WaitFlag<HardEvent::MTE2_V>(this->ev_.mte2V2);
                if constexpr (std::is_same<TIn, float>::value) {
                    x32 = this->xInUb_.template ReinterpretCast<float>();
                } else {
                    CastToF32<TIn>(this->x32Ub_, this->xInUb_, xCnt);
                    x32 = this->x32Ub_;
                }
            } else {
                CopyMatrixTile2D<TIn>(
                    this->aInAll_[0], this->aGm_, static_cast<uint64_t>(xStart) * this->geom_.uLda, this->m_, firstCols,
                    this->geom_.uLda, rowsAligned);
                SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);
                x32 = this->LoadXTile(xStart, xCnt);
            }
            ProcessGeneralXTile(x32, xStart, xCnt, colTile, rowsAligned);
            if (xStart + SK_X_TILE < cEnd) {
                SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
            }
        }
    }

    GEMV_INLINE void LoadWorkspaceChunkGeneral(
        LocalTensor<float> dstBuf, uint64_t wsOff, uint32_t kCnt, uint32_t rStart, uint32_t rCnt, uint32_t rAligned8)
    {
        if (((this->wsRowStride_ - rAligned8) / BLK_F32_ELEMS) < MAX_DATACOPY_STRIDE_BLKS &&
            (rStart % BLK_F32_ELEMS) == 0U) {
            DataCopyParams cpIn{
                static_cast<uint16_t>(kCnt), static_cast<uint16_t>(rAligned8 / BLK_F32_ELEMS),
                static_cast<uint16_t>((this->wsRowStride_ - rAligned8) / BLK_F32_ELEMS), 0U};
            DataCopy(dstBuf, this->wsGm_[wsOff], cpIn);
        } else {
            DataCopyExtParams cpIn{
                static_cast<uint16_t>(kCnt), static_cast<uint32_t>(rCnt * sizeof(float)),
                static_cast<uint32_t>((this->wsRowStride_ - rCnt) * sizeof(float)), 0U, 0U};
            DataCopyPadExtParams<float> noPad{false, 0U, 0U, 0.0F};
            DataCopyPad(dstBuf, this->wsGm_[wsOff], cpIn, noPad);
        }
    }

    GEMV_INLINE void StoreReducedTileGeneral(LocalTensor<float> redDst, uint32_t rStart, uint32_t rCnt)
    {
        if constexpr (std::is_same<TOut, float>::value) {
            if (this->betaZero_ && this->geom_.incy64 == 1LL) {
                if (this->tiling_.alpha != 1.0F) {
                    Muls(redDst, redDst, this->tiling_.alpha, static_cast<int32_t>(rCnt));
                    PipeBarrier<PIPE_V>();
                }
                StoreVecUnit<TOut>(
                    this->yGm_, this->geom_.startOffY, rStart, rCnt, redDst.template ReinterpretCast<TOut>(),
                    this->ev_.vMte30, this->ev_.mte3V0);
                return;
            }
        }
        ScaleAddBetaAndCast<TOut>(
            redDst, this->yGm_, this->geom_.startOffY, this->geom_.incy64, rStart, rCnt, this->tiling_.alpha,
            this->tiling_.beta, this->betaZero_, this->yUb_, this->y32Ub_, this->winOut_, this->offUb_,
            this->ev_.mte2V2, this->ev_.vMte22);
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? redDst.template ReinterpretCast<TOut>() : this->yUb_;
        StoreVecFast<TOut>(
            this->yGm_, this->geom_.startOffY, this->geom_.incy64, rStart, rCnt, storeSrc, this->winOut_, this->offUb_,
            this->storeOffUb_, this->ev_.mte2V2, this->ev_.vMte22, this->ev_.vMte30, this->ev_.mte3V0);
    }

    GEMV_INLINE void ReduceTileGeneral(uint32_t rStart, uint32_t rCnt)
    {
        const uint32_t rAligned8 = AlignUpU32(rCnt, BLK_F32_ELEMS);
        LocalTensor<float> wsBuf = this->aInAll_.template ReinterpretCast<float>();
        constexpr uint32_t wsBufFloats =
            (PING_PONG_SLOTS * SplitKBase<TIn, TOut>::kSlotElems * static_cast<uint32_t>(sizeof(TIn))) / F32_BYTES;
        const uint32_t rawKBatch = SafeDivU32(wsBufFloats, rAligned8);
        const uint32_t maxKBatch = (rawKBatch > 0U) ? rawKBatch : 1U;
        const uint64_t baseBatchWs = static_cast<uint64_t>(this->b_ * this->kSplits_) * this->wsRowStride_ + rStart;
        LocalTensor<float> redDst = this->accUb_;
        if (this->kSplits_ <= maxKBatch) {
            LoadWorkspaceChunkGeneral(wsBuf, baseBatchWs, this->kSplits_, rStart, rCnt, rAligned8);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            TreeFoldRows(wsBuf, this->kSplits_, rAligned8);
            redDst = wsBuf;
        } else {
            Duplicate(this->accUb_, 0.0F, static_cast<int32_t>(rAligned8));
            PipeBarrier<PIPE_V>();
            for (uint32_t k0 = 0U; k0 < this->kSplits_; k0 += maxKBatch) {
                const uint32_t kCnt = (this->kSplits_ - k0 < maxKBatch) ? (this->kSplits_ - k0) : maxKBatch;
                LoadWorkspaceChunkGeneral(
                    wsBuf, baseBatchWs + static_cast<uint64_t>(k0) * this->wsRowStride_, kCnt, rStart, rCnt, rAligned8);
                SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
                TreeFoldRows(wsBuf, kCnt, rAligned8);
                Add(this->accUb_, this->accUb_, wsBuf[0U], static_cast<int32_t>(rCnt));
                PipeBarrier<PIPE_V>();
                if (k0 + maxKBatch < this->kSplits_) {
                    SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
                }
            }
        }
        StoreReducedTileGeneral(redDst, rStart, rCnt);
    }

    GEMV_INLINE void ReducePhase2(uint32_t rBegin, uint32_t rEnd)
    {
        const uint32_t maxRed = (rEnd - rBegin < SK_RED_TILE) ? (rEnd - rBegin) : SK_RED_TILE;
        InitStoreMergeOffsets<TOut>(this->storeOffUb_, this->geom_.incy64, maxRed, this->ev_.vS, this->ev_.sV);
        for (uint32_t rStart = rBegin; rStart < rEnd; rStart += SK_RED_TILE) {
            const uint32_t rCnt = (rEnd - rStart < SK_RED_TILE) ? (rEnd - rStart) : SK_RED_TILE;
            ReduceTileGeneral(rStart, rCnt);
        }
    }
};

// ============================================================================
// Kernel 2B2: Dedicated Lean Split-K for Trans=N (32 < m <= 256, tiny I-cache)
// ============================================================================
template <typename TIn, typename TOut>
class GemvBatchedNSplitKSmallKernel : private SplitKBase<TIn, TOut> {
public:
    GEMV_INLINE GemvBatchedNSplitKSmallKernel() {}

    GEMV_INLINE void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, const GemvBatchedTilingData& tiling,
        TPipe* pipe)
    {
        if (!this->InitSplitKState(workspace, tiling, pipe)) {
            return;
        }
        INIT_SPLITK_TBUFS(pipe, SK_SMALL_MAX_M, SK_SMALL_MAX_M, aArray, xArray, yArray);
        const uint32_t cBegin = SplitRangeBound(this->s_, this->n_, this->kSplits_);
        const uint32_t cEnd = SplitRangeBound(this->s_ + 1U, this->n_, this->kSplits_);
        if (cBegin < cEnd) {
            if (this->m_ <= SK_TINY_M_MAX) {
                ComputePhase1TinyM(cBegin, cEnd);
            } else {
                ComputePhase1Small(cBegin, cEnd);
            }
        }
        uint32_t rBegin = 0U;
        uint32_t rEnd = 0U;
        this->PublishPartialAndComputeReduceRange(rBegin, rEnd);
        if (rBegin < rEnd) {
            ReducePhase2Small(rBegin, rEnd);
        }
    }

private:
    GEMV_INLINE void ComputeTinyMChunk(LocalTensor<float> x32, LocalTensor<float> row32, uint32_t cCnt)
    {
        if (this->m_ == 1U) {
            if constexpr (std::is_same<TIn, float>::value) {
                Mul(row32, this->aInAll_.template ReinterpretCast<float>(), x32, static_cast<int32_t>(cCnt));
            } else {
                CastToF32<TIn>(this->a32Ub_, this->aInAll_, cCnt);
                Mul(row32, this->a32Ub_, x32, static_cast<int32_t>(cCnt));
            }
            PipeBarrier<PIPE_V>();
            FoldVecTo64(this->sumsUb_, row32, cCnt);
            return;
        }
        BuildLinearByteOffsets(this->offUb_, 0, static_cast<int32_t>(this->m_ * sizeof(TIn)), cCnt);
        for (uint32_t r = 0U; r < this->m_; ++r) {
            if constexpr (std::is_same<TIn, float>::value) {
                VecGatherBase<float>(
                    row32, this->aInAll_.template ReinterpretCast<float>(), this->offUb_, r * sizeof(float), cCnt);
            } else {
                LocalTensor<TIn> gathered = this->winIn_[SK_TINY_M_GATHER_OFF];
                VecGatherBase<TIn>(gathered, this->aInAll_, this->offUb_, r * sizeof(TIn), cCnt);
                CastToF32<TIn>(row32, gathered, cCnt);
            }
            Mul(row32, row32, x32, static_cast<int32_t>(cCnt));
            PipeBarrier<PIPE_V>();
            FoldVecTo64(this->sumsUb_[r * VEC_F32_ELEMS], row32, cCnt);
        }
    }

    GEMV_INLINE void ComputePhase1TinyM(uint32_t cBegin, uint32_t cEnd)
    {
        const uint32_t maxColsA = SafeDivU32(PING_PONG_SLOTS * this->kSlotElems, this->m_);
        const uint32_t colChunk = (maxColsA < SK_X_TILE) ? maxColsA : SK_X_TILE;
        const uint32_t safeChunk = (colChunk < OFF_MAX_ELEMS) ? colChunk : OFF_MAX_ELEMS;
        if (safeChunk == 0U) {
            return;
        }
        LocalTensor<float> winF32 = this->winIn_.template ReinterpretCast<float>();
        LocalTensor<float> row32 = winF32[0U];
        LocalTensor<float> deltaUb = winF32[SK_TINY_M_DELTA_OFF];

        for (uint32_t cStart = cBegin; cStart < cEnd; cStart += safeChunk) {
            const uint32_t cCnt = (cEnd - cStart < safeChunk) ? (cEnd - cStart) : safeChunk;
            LocalTensor<float> x32 = this->LoadXTile(cStart, cCnt);
            CopyFlat1D<TIn>(this->aInAll_, this->aGm_, static_cast<uint64_t>(cStart) * this->m_, cCnt * this->m_);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            ComputeTinyMChunk(x32, row32, cCnt);
            WholeReduceSum(
                deltaUb, this->sumsUb_, static_cast<int32_t>(VEC_F32_ELEMS), static_cast<int32_t>(this->m_), 1, 1,
                static_cast<int32_t>(VEC_REPEAT_BLK_STRIDE));
            PipeBarrier<PIPE_V>();
            Add(this->accUb_, this->accUb_, deltaUb, static_cast<int32_t>(this->m_));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
    }

    GEMV_INLINE void ProcessSmallXTile(
        LocalTensor<float> x32, uint32_t xStart, uint32_t xCnt, uint32_t colTile, uint32_t rowsStride)
    {
        const uint8_t repStride = static_cast<uint8_t>(rowsStride / BLK_F32_ELEMS);
        const BinaryRepeatParams mulParams(1U, 1U, 0U, repStride, repStride, 1U);
        const uint32_t rSlices = rowsStride / VEC_F32_ELEMS;

        uint32_t slot = 0U;
        const uint32_t firstCols = (xCnt < colTile) ? xCnt : colTile;
        CopyMatrixTile2D<TIn>(
            this->aInAll_[0], this->aGm_, static_cast<uint64_t>(xStart) * this->geom_.uLda, this->m_, firstCols,
            this->geom_.uLda, rowsStride);
        SetFlag<HardEvent::MTE2_V>(this->ev_.mte2V0);

        for (uint32_t cOff = 0U; cOff < xCnt; cOff += colTile) {
            const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
            const uint32_t nextOff = cOff + colTile;
            const uint32_t nextSlot = 1U - slot;
            this->PrefetchNextSlot(xStart, xCnt, cOff, colTile, nextSlot, rowsStride);

            Brcb(
                this->sumsUb_, x32[cOff], static_cast<uint8_t>((cCnt + BLK_F32_MASK) / BLK_F32_ELEMS),
                BrcbRepeatParams(1U, static_cast<uint16_t>(VEC_REPEAT_BLK_STRIDE)));
            PipeBarrier<PIPE_V>();

            LocalTensor<float> aCur = this->PrepareSlotF32(slot, cCnt, xCnt, nextOff, colTile, rowsStride);
            const uint8_t mulReps = static_cast<uint8_t>(cCnt);
            for (uint32_t sl = 0U; sl < rSlices; ++sl) {
                Mul(aCur[sl * VEC_F32_ELEMS], aCur[sl * VEC_F32_ELEMS], this->sumsUb_,
                    static_cast<uint64_t>(VEC_F32_ELEMS), mulReps, mulParams);
            }
            PipeBarrier<PIPE_V>();
            TreeFoldRows(aCur, cCnt, rowsStride);
            Add(this->accUb_, this->accUb_, aCur[0U], static_cast<int32_t>(this->m_));
            PipeBarrier<PIPE_V>();

            this->ReleaseFloatSlot(slot, xCnt, nextOff, colTile);
            slot = nextSlot;
        }
    }

    GEMV_INLINE void ComputePhase1Small(uint32_t cBegin, uint32_t cEnd)
    {
        const uint32_t rowsStride = AlignUpU32(this->m_, VEC_F32_ELEMS);
        const uint32_t rawColCap = SafeDivU32(this->kSlotElems, rowsStride);
        const uint32_t colCap = (rawColCap < MAX_COL_TILE_REPEAT_ALIGNED) ?
                                    ((rawColCap >= BLK_F32_ELEMS) ? (rawColCap & ~BLK_F32_MASK) : rawColCap) :
                                    MAX_COL_TILE_REPEAT_ALIGNED;
        const uint32_t colTile = (colCap > 0U) ? colCap : 1U;

        for (uint32_t xStart = cBegin; xStart < cEnd; xStart += SK_X_TILE) {
            const uint32_t xCnt = (cEnd - xStart < SK_X_TILE) ? (cEnd - xStart) : SK_X_TILE;
            LocalTensor<float> x32 = this->LoadXTile(xStart, xCnt);
            ProcessSmallXTile(x32, xStart, xCnt, colTile, rowsStride);
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
    }

    GEMV_INLINE void LoadYSmall(uint32_t rBegin, uint32_t rCnt, int64_t basePhysY, uint64_t gapYBytes)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        DataCopyPadExtParams<TOut> noPadY{false, 0U, 0U, static_cast<TOut>(0.0F)};
        if (this->geom_.incy64 == 1LL) {
            DataCopyExtParams cpY1{1U, static_cast<uint32_t>(rCnt * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(this->yUb_, this->yGm_[static_cast<uint64_t>(basePhysY)], cpY1, noPadY);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            return;
        }
        if (gapYBytes <= UINT32_MAX_U64) {
            DataCopyExtParams cpY2{
                static_cast<uint16_t>(rCnt), static_cast<uint32_t>(sizeof(TOut)), static_cast<uint32_t>(gapYBytes), 0U,
                0U};
            DataCopyPad(this->winOut_, this->yGm_[static_cast<uint64_t>(basePhysY)], cpY2, noPadY);
            const int32_t startB = (this->geom_.incy64 > 0LL) ? 0 : static_cast<int32_t>((rCnt - 1U) * ALIGN_BYTES);
            const int32_t stepB =
                (this->geom_.incy64 > 0LL) ? static_cast<int32_t>(ALIGN_BYTES) : -static_cast<int32_t>(ALIGN_BYTES);
            BuildLinearByteOffsets(this->offUb_, startB, stepB, rCnt);
        } else {
            DataCopyExtParams cp1{1U, static_cast<uint32_t>(sizeof(TOut)), 0U, 0U, 0U};
            for (uint32_t i = 0U; i < rCnt; ++i) {
                const int64_t phys = this->geom_.startOffY + static_cast<int64_t>(rBegin + i) * this->geom_.incy64;
                DataCopyPad(this->winOut_[i * outAlign], this->yGm_[static_cast<uint64_t>(phys)], cp1, noPadY);
            }
            BuildLinearByteOffsets(this->offUb_, 0, static_cast<int32_t>(ALIGN_BYTES), rCnt);
        }
        SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
        VecGather<TOut>(this->yUb_, this->winOut_, this->offUb_, rCnt);
    }

    GEMV_INLINE void StoreYSmall(
        uint32_t rBegin, uint32_t rCnt, int64_t basePhysY, uint64_t gapYBytes, LocalTensor<TOut> storeSrc)
    {
        constexpr uint32_t outAlign = AlignElems<TOut>();
        if (this->geom_.incy64 == 1LL) {
            SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
            DataCopyExtParams cpY1{1U, static_cast<uint32_t>(rCnt * sizeof(TOut)), 0U, 0U, 0U};
            DataCopyPad(this->yGm_[static_cast<uint64_t>(basePhysY)], storeSrc, cpY1);
        } else if (gapYBytes <= UINT32_MAX_U64) {
            if (this->geom_.incy64 > 0LL) {
                VecExpandTo32BBlocks<TOut>(this->winOut_, storeSrc, rCnt);
            } else {
                LocalTensor<TOut> revUb = this->winOut_[NEG_LARGE_STRIDE_CHUNK * outAlign];
                ReverseCopyToUb<TOut>(revUb, storeSrc, this->offUb_, rCnt);
                VecExpandTo32BBlocks<TOut>(this->winOut_, revUb, rCnt);
            }
            SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
            DataCopyExtParams cpY2{
                static_cast<uint16_t>(rCnt), static_cast<uint32_t>(sizeof(TOut)), 0U, static_cast<uint32_t>(gapYBytes),
                0U};
            DataCopyPad(this->yGm_[static_cast<uint64_t>(basePhysY)], this->winOut_, cpY2);
        } else {
            VecExpandTo32BBlocks<TOut>(this->winOut_, storeSrc, rCnt);
            SyncHard<HardEvent::V_MTE3>(this->ev_.vMte30);
            DataCopyExtParams cp1{1U, static_cast<uint32_t>(sizeof(TOut)), 0U, 0U, 0U};
            for (uint32_t i = 0U; i < rCnt; ++i) {
                const int64_t phys = this->geom_.startOffY + static_cast<int64_t>(rBegin + i) * this->geom_.incy64;
                DataCopyPad(this->yGm_[static_cast<uint64_t>(phys)], this->winOut_[i * outAlign], cp1);
            }
        }
        SyncHard<HardEvent::MTE3_V>(this->ev_.mte3V0);
    }

    GEMV_INLINE void ApplyAlphaBetaAndStoreSmall(uint32_t rBegin, uint32_t rCnt)
    {
        if (this->tiling_.alpha != 1.0F) {
            Muls(this->accUb_, this->accUb_, this->tiling_.alpha, static_cast<int32_t>(rCnt));
            PipeBarrier<PIPE_V>();
        }
        const uint64_t gapYBytes =
            (this->geom_.absIncy > 0ULL) ? ((this->geom_.absIncy - 1ULL) * static_cast<uint64_t>(sizeof(TOut))) : 0ULL;
        const int64_t basePhysY = CalcStridedBasePhys(this->geom_.startOffY, this->geom_.incy64, rBegin, rCnt);
        if (!this->betaZero_) {
            LoadYSmall(rBegin, rCnt, basePhysY, gapYBytes);
            if constexpr (std::is_same<TOut, float>::value) {
                Axpy(
                    this->accUb_, this->yUb_.template ReinterpretCast<float>(), this->tiling_.beta,
                    static_cast<int32_t>(rCnt));
            } else {
                CastToF32<TOut>(this->y32Ub_, this->yUb_, rCnt);
                Axpy(this->accUb_, this->y32Ub_, this->tiling_.beta, static_cast<int32_t>(rCnt));
            }
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<TOut> storeSrc =
            std::is_same<TOut, float>::value ? this->accUb_.template ReinterpretCast<TOut>() : this->yUb_;
        if constexpr (!std::is_same<TOut, float>::value) {
            CastFromF32<TOut>(this->yUb_, this->accUb_, rCnt);
        }
        StoreYSmall(rBegin, rCnt, basePhysY, gapYBytes, storeSrc);
    }

    GEMV_INLINE void ReducePhase2Small(uint32_t rBegin, uint32_t rEnd)
    {
        const uint32_t rCnt = rEnd - rBegin;
        const uint32_t rAligned8 = AlignUpU32(rCnt, BLK_F32_ELEMS);
        Duplicate(this->accUb_, 0.0F, static_cast<int32_t>(rAligned8));
        PipeBarrier<PIPE_V>();

        const uint32_t rawKBatch = SafeDivU32(REDUCE_SUMS_BUF_ELEMS, rAligned8);
        const uint32_t maxKBatch = (rawKBatch > 0U) ? rawKBatch : 1U;
        const uint64_t baseBatchWs = static_cast<uint64_t>(this->b_ * this->kSplits_) * this->wsRowStride_ + rBegin;
        for (uint32_t k0 = 0U; k0 < this->kSplits_; k0 += maxKBatch) {
            const uint32_t kCnt = (this->kSplits_ - k0 < maxKBatch) ? (this->kSplits_ - k0) : maxKBatch;
            DataCopyParams cpIn{
                static_cast<uint16_t>(kCnt), static_cast<uint16_t>(rAligned8 / BLK_F32_ELEMS),
                static_cast<uint16_t>((this->wsRowStride_ - rAligned8) / BLK_F32_ELEMS), 0U};
            DataCopy(this->sumsUb_, this->wsGm_[baseBatchWs + static_cast<uint64_t>(k0) * this->wsRowStride_], cpIn);
            SyncHard<HardEvent::MTE2_V>(this->ev_.mte2V2);
            TreeFoldRows(this->sumsUb_, kCnt, rAligned8);
            Add(this->accUb_, this->accUb_, this->sumsUb_[0U], static_cast<int32_t>(rCnt));
            PipeBarrier<PIPE_V>();
            SyncHard<HardEvent::V_MTE2>(this->ev_.vMte22);
        }
        ApplyAlphaBetaAndStoreSmall(rBegin, rCnt);
    }
};

// ============================================================================
// Kernel 2B1: Zero-TPipe 1D-Aligned 8-Phase Raw CCE Split-K for Odd Tight FP32
// - Loads A exclusively via 32B-aligned 1D copy_gm_to_ubuf (bypasses slower align_b32 pad engine)
// - Accumulates directly into 8 phase-aligned UB accumulators via vaxpy (zero inner-loop vgather)
// - Single end-of-Phase-1 vgather unshift + hardware FFTS CrossCoreSetFlag/CrossCoreWaitFlag
// ============================================================================
class GemvBatchedNSplitKRaw1DF32Kernel {
public:
    GEMV_INLINE static void Process(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, const GemvBatchedTilingData& tiling)
    {
        if ASCEND_IS_AIV {
            const uint32_t s = static_cast<uint32_t>(get_block_idx());
            const uint32_t kSplits = tiling.tilesPerBatch;
            const uint32_t m = tiling.m;
            const uint32_t n = tiling.n;
            if (s >= kSplits || kSplits < PAIR_FACTOR || m == 0U || m > kMax1DM || n == 0U) {
                return;
            }

            uint64_t aPtr = 0ULL;
            uint64_t xPtr = 0ULL;
            uint64_t yPtr = 0ULL;
            LoadBatchPtrsAndInitOff64(aArray, xArray, yArray, aPtr, xPtr, yPtr);

            const bool accZeroed = RunPhase1Accumulate(s, kSplits, m, n, aPtr, xPtr);
            FinalizePhase1AndSync(s, m, workspace, accZeroed);

            uint32_t rBegin = 0U;
            uint32_t rEnd = 0U;
            ComputeReduceRowRange(s, m, kSplits, rBegin, rEnd);
            if (rBegin >= rEnd) {
                return;
            }

            const uint32_t wsRowStride = ComputeWsRowStride(m);
            RunPhase2ReduceAndStore(
                yPtr, reinterpret_cast<__gm__ float*>(workspace), kSplits, wsRowStride, rBegin, rEnd - rBegin,
                tiling.alpha);
        }
    }

private:
    static constexpr uint32_t kMax1DM = 2048U;
    static constexpr uint32_t kPhaseStride = 2056U;
    static constexpr uintptr_t kPhaseStrideBytes = static_cast<uintptr_t>(kPhaseStride) * F32_BYTES;
    static constexpr uint32_t kRingSlots = 3U;
    static constexpr uint32_t kPreQueue = kRingSlots - 1U;
    static constexpr uint32_t kXTile = 1024U;
    static constexpr uint32_t kMaxColTile = 20U;
    static constexpr uint32_t kAlignPadFloats = 16U;
    static constexpr uint32_t kEvenPeriod4 = 4U;
    static constexpr uint32_t kPtrBytes = static_cast<uint32_t>(sizeof(uint64_t));
    static constexpr uint32_t kPtrRegionBytes = 256U;
    static constexpr uint32_t kRingSlotFloats = 10432U;
    static constexpr uintptr_t kRingSlotBytes = static_cast<uintptr_t>(kRingSlotFloats) * F32_BYTES;
    static constexpr uintptr_t kUbAccP = 0U;
    static constexpr uintptr_t kUbX = kUbAccP + static_cast<uintptr_t>(BLK_F32_ELEMS) * kPhaseStrideBytes;
    static constexpr uintptr_t kUbPtrs = kUbX + static_cast<uintptr_t>(kXTile) * F32_BYTES;
    static constexpr uintptr_t kUbOff64 = kUbPtrs + kPtrRegionBytes;
    static constexpr uintptr_t kUbRing = kUbOff64 + static_cast<uintptr_t>(VEC_F32_ELEMS) * F32_BYTES;
    static constexpr uint16_t kSplitKFftsFlag = 4U;
    static constexpr uint8_t kVecRepBlks = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
    static constexpr uint64_t kMaskAll = 0xFFFFFFFFFFFFFFFFULL;

    struct AccZeroPlan {
        uint32_t fullReps;
        uint32_t rem;
        uint32_t tailOff;
        uint64_t remMask;
    };

    template <typename T>
    GEMV_INLINE static __ubuf__ T* UbPtr(uintptr_t byteOff)
    {
        return reinterpret_cast<__ubuf__ T*>(byteOff);
    }

    GEMV_INLINE static uint32_t ComputeWsRowStride(uint32_t m)
    {
        const uint32_t mAligned16 = AlignUpU32(m, BLK_F16_ELEMS);
        return ((mAligned16 & SK_WS_BANK_PAD_MASK) == 0U) ? (mAligned16 + BLK_F16_ELEMS) : mAligned16;
    }

    GEMV_INLINE static AccZeroPlan BuildAccZeroPlan(uint32_t m)
    {
        const uint32_t accElems = m + BLK_F32_MASK;
        const uint32_t fullReps = accElems / VEC_F32_ELEMS;
        const uint32_t rem = accElems & VEC_F32_MASK;
        const uint64_t remMask = (rem > 0U) ? ((1ULL << rem) - 1ULL) : 0ULL;
        return AccZeroPlan{fullReps, rem, fullReps * VEC_F32_ELEMS, remMask};
    }

    GEMV_INLINE static void LoadBatchPtrsAndInitOff64(
        GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, uint64_t& aPtr, uint64_t& xPtr, uint64_t& yPtr)
    {
        if ASCEND_IS_AIV {
            copy_gm_to_ubuf_align_b32(UbPtr<void>(kUbPtrs), aArray, 0, 1, kPtrBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(UbPtr<void>(kUbPtrs + ALIGN_BYTES), xArray, 0, 1, kPtrBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(
                UbPtr<void>(kUbPtrs + PAIR_FACTOR * ALIGN_BYTES), yArray, 0, 1, kPtrBytes, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

            // Build tiny 64-entry linear gather table (256 B) while pointers arrive (0.15 us, hidden).
            __ubuf__ uint32_t* off64 = UbPtr<uint32_t>(kUbOff64);
#pragma clang loop unroll(disable)
            for (uint32_t i = 0U; i < VEC_F32_ELEMS; ++i) {
                off64[i] = i * F32_BYTES;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);

            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
            aPtr = *UbPtr<uint64_t>(kUbPtrs);
            xPtr = *UbPtr<uint64_t>(kUbPtrs + ALIGN_BYTES);
            yPtr = *UbPtr<uint64_t>(kUbPtrs + PAIR_FACTOR * ALIGN_BYTES);
        }
    }

    GEMV_INLINE static void ZeroAccumulatorsBounded(const AccZeroPlan& plan, uint32_t phaseCount)
    {
        if ASCEND_IS_AIV {
            // Keep writes strictly within kPhaseStride (2056 floats) so p=7 never overlaps kUbX.
            set_mask_norm();
            if (plan.fullReps > 0U) {
                set_vector_mask(0ULL, kMaskAll);
#pragma clang loop unroll(disable)
                for (uint32_t p = 0U; p < phaseCount; ++p) {
                    vector_dup(
                        UbPtr<float>(kUbAccP + p * kPhaseStrideBytes), 0.0F, static_cast<uint8_t>(plan.fullReps), 1, 1,
                        kVecRepBlks, 0);
                }
            }
            if (plan.rem > 0U) {
                set_vector_mask(0ULL, plan.remMask);
#pragma clang loop unroll(disable)
                for (uint32_t p = 0U; p < phaseCount; ++p) {
                    vector_dup(
                        UbPtr<float>(kUbAccP + p * kPhaseStrideBytes) + plan.tailOff, 0.0F, 1, 1, 1, kVecRepBlks, 0);
                }
            }
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        }
    }

    GEMV_INLINE static void RunRingTiles(
        uint64_t aPtr, bool aPtrAln32, uint32_t xStart, uint32_t xCnt, uint32_t nTiles, uint32_t colTile, uint32_t m,
        uint32_t n, uint32_t phasePeriod, const event_t (&mEv)[kRingSlots], uint32_t (&slotMis)[kRingSlots],
        bool (&slotPad)[kRingSlots])
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* xUb = UbPtr<float>(kUbX);
            uint32_t sl = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t ti = 0U; ti < nTiles; ++ti) {
                if (ti + kPreQueue < nTiles) {
                    const uint32_t preTi = ti + kPreQueue;
                    const uint32_t slPre =
                        (sl + kPreQueue >= kRingSlots) ? (sl + kPreQueue - kRingSlots) : (sl + kPreQueue);
                    if (ti >= 1U) {
                        wait_flag(PIPE_V, PIPE_MTE2, mEv[slPre]);
                    }
                    const uint32_t preOff = preTi * colTile;
                    const uint32_t preCols = (xCnt - preOff < colTile) ? (xCnt - preOff) : colTile;
                    IssueATile1D(
                        slPre, aPtr, aPtrAln32, xStart + preOff, preCols, m, n, slotMis[slPre], slotPad[slPre]);
                    set_flag(PIPE_MTE2, PIPE_V, mEv[slPre]);
                }

                const uint32_t cOff = ti * colTile;
                const uint32_t cCnt = (xCnt - cOff < colTile) ? (xCnt - cOff) : colTile;
                wait_flag(PIPE_MTE2, PIPE_V, mEv[sl]);
                __ubuf__ float* aSlot = UbPtr<float>(kUbRing + static_cast<uintptr_t>(sl) * kRingSlotBytes);
                AccumulateTile1D(aSlot, xUb + cOff, cCnt, m, slotMis[sl], slotPad[sl], phasePeriod);
                if (ti + kRingSlots < nTiles) {
                    set_flag(PIPE_V, PIPE_MTE2, mEv[sl]);
                }
                sl = (sl + 1U == kRingSlots) ? 0U : (sl + 1U);
            }
        }
    }

    GEMV_INLINE static bool RunPhase1Accumulate(
        uint32_t s, uint32_t kSplits, uint32_t m, uint32_t n, uint64_t aPtr, uint64_t xPtr)
    {
        bool accZeroed = false;
        if ASCEND_IS_AIV {
            const uint32_t cBegin = SplitRangeBound(s, n, kSplits);
            const uint32_t cEnd = SplitRangeBound(s + 1U, n, kSplits);
            if (cBegin >= cEnd) {
                return false;
            }
            const bool aPtrAln32 = ((aPtr & ALIGN_MASK_U64) == 0ULL);
            const uint32_t rawColCap = SafeDivU32(kRingSlotFloats - kAlignPadFloats, m);
            const uint32_t colTile = (rawColCap > 0U) ? ((rawColCap < kMaxColTile) ? rawColCap : kMaxColTile) : 1U;
            const uint32_t phasePeriod =
                ((m & 1U) != 0U) ? BLK_F32_ELEMS : (((m & PAIR_FACTOR) != 0U) ? kEvenPeriod4 : PAIR_FACTOR);
            const AccZeroPlan zeroPlan = BuildAccZeroPlan(m);
            const event_t mEv[kRingSlots] = {EVENT_ID0, EVENT_ID1, EVENT_ID2};
            uint32_t slotMis[kRingSlots] = {0U, 0U, 0U};
            bool slotPad[kRingSlots] = {false, false, false};

#pragma clang loop unroll(disable)
            for (uint32_t xStart = cBegin; xStart < cEnd; xStart += kXTile) {
                const uint32_t xCnt = (cEnd - xStart < kXTile) ? (cEnd - xStart) : kXTile;
                const uint32_t nTiles = (xCnt + colTile - 1U) / colTile;

                copy_gm_to_ubuf_align_b32(
                    UbPtr<void>(kUbX), reinterpret_cast<__gm__ void*>(xPtr + static_cast<uint64_t>(xStart) * F32_BYTES),
                    0, 1, xCnt * F32_BYTES, 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

#pragma clang loop unroll(disable)
                for (uint32_t p = 0U; p < kPreQueue && p < nTiles; ++p) {
                    const uint32_t pOff = p * colTile;
                    const uint32_t pCols = (xCnt - pOff < colTile) ? (xCnt - pOff) : colTile;
                    IssueATile1D(p, aPtr, aPtrAln32, xStart + pOff, pCols, m, n, slotMis[p], slotPad[p]);
                    set_flag(PIPE_MTE2, PIPE_V, mEv[p]);
                }
                if (!accZeroed) {
                    // Zero all 8 phase accumulators on PIPE_V while initial A/X DMA is in flight.
                    ZeroAccumulatorsBounded(zeroPlan, BLK_F32_ELEMS);
                    accZeroed = true;
                }
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
                RunRingTiles(aPtr, aPtrAln32, xStart, xCnt, nTiles, colTile, m, n, phasePeriod, mEv, slotMis, slotPad);

                if (xStart + kXTile < cEnd) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
                }
            }
        }
        return accZeroed;
    }

    GEMV_INLINE static void UnshiftAndMergePhase(
        __ubuf__ float* acc0, __ubuf__ float* tmp, __ubuf__ uint32_t* offFullU, uint32_t phase, uint32_t full64,
        uint32_t rem64, uint32_t last64, uint64_t remMask)
    {
        if ASCEND_IS_AIV {
            const uint32_t srcBase = static_cast<uint32_t>(kUbAccP + phase * kPhaseStrideBytes + phase * F32_BYTES);
            if (full64 > 0U) {
                set_vector_mask(0ULL, kMaskAll);
                vgather(
                    reinterpret_cast<__ubuf__ uint32_t*>(tmp), offFullU, srcBase, kVecRepBlks,
                    static_cast<uint8_t>(full64));
            }
            if (rem64 > 0U) {
                set_vector_mask(0ULL, remMask);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmp + last64), offFullU + last64, srcBase, kVecRepBlks, 1);
            }
            pipe_barrier(PIPE_V);
            if (full64 > 0U) {
                set_vector_mask(0ULL, kMaskAll);
                vadd(acc0, acc0, tmp, static_cast<uint8_t>(full64), 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
            }
            if (rem64 > 0U) {
                set_vector_mask(0ULL, remMask);
                vadd(acc0 + last64, acc0 + last64, tmp + last64, 1, 1, 1, 1, kVecRepBlks, kVecRepBlks, kVecRepBlks);
            }
            pipe_barrier(PIPE_V);
        }
    }

    GEMV_INLINE static void FinalizePhase1AndSync(uint32_t s, uint32_t m, GM_ADDR workspace, bool accZeroed)
    {
        if ASCEND_IS_AIV {
            __ubuf__ float* acc0 = UbPtr<float>(kUbAccP);
            if (!accZeroed) {
                ZeroAccumulatorsBounded(BuildAccZeroPlan(m), 1U);
            } else {
                // Expand off64 -> off2048 inside kUbRing (+8 KB) in 5 vector vadds (~20 ns),
                // then unshift each accP[1..7] in one 32-repeat vgather.
                __ubuf__ float* tmp = UbPtr<float>(kUbRing);
                __ubuf__ int32_t* offFull = UbPtr<int32_t>(kUbRing + static_cast<uintptr_t>(kMax1DM) * F32_BYTES);
                __ubuf__ uint32_t* offFullU = reinterpret_cast<__ubuf__ uint32_t*>(offFull);
                const uint32_t full64 = m / VEC_F32_ELEMS;
                const uint32_t rem64 = m & VEC_F32_MASK;
                const uint32_t last64 = full64 * VEC_F32_ELEMS;
                const uint64_t remMask = (rem64 > 0U) ? ((1ULL << rem64) - 1ULL) : 0ULL;

                set_vector_mask(0ULL, kMaskAll);
                int32_t zOff = 0;
                vadds(
                    offFull, reinterpret_cast<__ubuf__ int32_t*>(UbPtr<uint32_t>(kUbOff64)), zOff, 1, 1, 1, kVecRepBlks,
                    kVecRepBlks);
                pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
                for (uint32_t built = VEC_F32_ELEMS; built < m; built <<= 1U) {
                    int32_t stepBytes = static_cast<int32_t>(built * F32_BYTES);
                    vadds(
                        offFull + built, offFull, stepBytes, static_cast<uint8_t>(built / VEC_F32_ELEMS), 1, 1,
                        kVecRepBlks, kVecRepBlks);
                    pipe_barrier(PIPE_V);
                }
#pragma clang loop unroll(disable)
                for (uint32_t p = 1U; p < BLK_F32_ELEMS; ++p) {
                    UnshiftAndMergePhase(acc0, tmp, offFullU, p, full64, rem64, last64, remMask);
                }
            }

            const uint32_t mAligned16 = AlignUpU32(m, BLK_F16_ELEMS);
            const uint32_t wsRowStride = ComputeWsRowStride(m);
            __gm__ float* wsGm = reinterpret_cast<__gm__ float*>(workspace);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(
                wsGm + static_cast<uint64_t>(s) * wsRowStride, acc0, 0, 1,
                static_cast<uint16_t>(mAligned16 / BLK_F32_ELEMS), 0, 0);
            CrossCoreSetFlag<0, PIPE_MTE3>(kSplitKFftsFlag);
            CrossCoreWaitFlag<0>(kSplitKFftsFlag);
        }
    }

    GEMV_INLINE static void ComputeReduceRowRange(
        uint32_t s, uint32_t m, uint32_t kSplits, uint32_t& rBegin, uint32_t& rEnd)
    {
        rBegin = 0U;
        rEnd = 0U;
        const uint32_t redCores = SafeDivU32(m + SK_COALESCED_RED_CHUNK - 1U, SK_COALESCED_RED_CHUNK);
        if (m >= SK_COALESCED_RED_MIN_M && redCores < kSplits) {
            if (s < redCores) {
                rBegin = s * SK_COALESCED_RED_CHUNK;
                const uint32_t rawEnd = rBegin + SK_COALESCED_RED_CHUNK;
                rEnd = (rawEnd < m) ? rawEnd : m;
            }
            return;
        }
        const uint32_t mGroups = SafeDivU32(m + BLK_F32_MASK, BLK_F32_ELEMS);
        rBegin = SplitRangeBound(s, mGroups, kSplits) * BLK_F32_ELEMS;
        const uint32_t rawEnd = SplitRangeBound(s + 1U, mGroups, kSplits) * BLK_F32_ELEMS;
        rEnd = (rawEnd < m) ? rawEnd : m;
    }

    GEMV_INLINE static void TreeReduceWsRows(__ubuf__ float* wsBuf, uint32_t kSplits, uint32_t rAln64)
    {
        if ASCEND_IS_AIV {
            set_vector_mask(0ULL, kMaskAll);
            const uint32_t repsPerRow = rAln64 / VEC_F32_ELEMS;
            uint32_t active = kSplits;
#pragma clang loop unroll(disable)
            for (; active > 1U;) {
                const uint32_t half = (active + 1U) >> 1U;
                const uint32_t fold = active - half;
                uint32_t remReps = fold * repsPerRow;
                uint32_t off = 0U;
                while (remReps > 0U) {
                    const uint32_t step = (remReps < MAX_VEC_REPEAT) ? remReps : MAX_VEC_REPEAT;
                    vadd(
                        wsBuf + off, wsBuf + off, wsBuf + half * rAln64 + off, static_cast<uint8_t>(step), 1, 1, 1,
                        kVecRepBlks, kVecRepBlks, kVecRepBlks);
                    off += step * VEC_F32_ELEMS;
                    remReps -= step;
                }
                pipe_barrier(PIPE_V);
                active = half;
            }
        }
    }

    GEMV_INLINE static void RunPhase2ReduceAndStore(
        uint64_t yPtr, __gm__ float* wsGm, uint32_t kSplits, uint32_t wsRowStride, uint32_t rBegin, uint32_t rCnt,
        float alpha)
    {
        if ASCEND_IS_AIV {
            const uint32_t rAln8 = AlignUpU32(rCnt, BLK_F32_ELEMS);
            const uint32_t rAln64 = AlignUpU32(rCnt, VEC_F32_ELEMS);
            const uint16_t rBurstBlks = static_cast<uint16_t>(rAln8 / BLK_F32_ELEMS);
            const uint16_t wsSrcGapBlks = static_cast<uint16_t>((wsRowStride - rAln8) / BLK_F32_ELEMS);
            const uint16_t wsDstGapBlks = static_cast<uint16_t>((rAln64 - rAln8) / BLK_F32_ELEMS);
            __ubuf__ float* wsBuf = UbPtr<float>(kUbRing);

            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            copy_gm_to_ubuf(
                wsBuf, wsGm + rBegin, 0, static_cast<uint16_t>(kSplits), rBurstBlks, wsSrcGapBlks, wsDstGapBlks);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

            TreeReduceWsRows(wsBuf, kSplits, rAln64);
            if (alpha != 1.0F) {
                const uint32_t aFull64 = rCnt / VEC_F32_ELEMS;
                const uint32_t aRem64 = rCnt & VEC_F32_MASK;
                if (aFull64 > 0U) {
                    set_vector_mask(0ULL, kMaskAll);
                    vmuls(wsBuf, wsBuf, alpha, static_cast<uint8_t>(aFull64), 1, 1, kVecRepBlks, kVecRepBlks);
                }
                if (aRem64 > 0U) {
                    set_vector_mask(0ULL, (1ULL << aRem64) - 1ULL);
                    vmuls(
                        wsBuf + aFull64 * VEC_F32_ELEMS, wsBuf + aFull64 * VEC_F32_ELEMS, alpha, 1, 1, 1, kVecRepBlks,
                        kVecRepBlks);
                }
                pipe_barrier(PIPE_V);
            }

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
            const uint64_t yDstAddr = yPtr + static_cast<uint64_t>(rBegin) * F32_BYTES;
            if ((rCnt & BLK_F32_MASK) == 0U && (yDstAddr & ALIGN_MASK_U64) == 0ULL) {
                copy_ubuf_to_gm(
                    reinterpret_cast<__gm__ void*>(yDstAddr), wsBuf, 0, 1, static_cast<uint16_t>(rCnt / BLK_F32_ELEMS),
                    0, 0);
            } else {
                copy_ubuf_to_gm_align_b32(
                    reinterpret_cast<__gm__ void*>(yDstAddr), wsBuf, 0, 1, rCnt * F32_BYTES, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
        }
    }

    GEMV_INLINE static void IssueATile1D(
        uint32_t sl, uint64_t aPtr, bool aPtrAln32, uint32_t colStart, uint32_t cols, uint32_t m, uint32_t n,
        uint32_t& outMis, bool& outPad)
    {
        if ASCEND_IS_AIV {
            __ubuf__ void* dst = UbPtr<void>(kUbRing + static_cast<uintptr_t>(sl) * kRingSlotBytes);
            const uint64_t byteStart = aPtr + static_cast<uint64_t>(colStart) * m * F32_BYTES;
            // Use 32B-aligned 1D copy_gm_to_ubuf for all interior tiles and the aligned prefix of the final tile.
            if (__builtin_expect(aPtrAln32, 1)) {
                const uint64_t alnAddr = byteStart & ~ALIGN_MASK_U64;
                const uint32_t mis = static_cast<uint32_t>((byteStart & ALIGN_MASK_U64) / F32_BYTES);
                const uint32_t totalElems = mis + cols * m;
                if (__builtin_expect(colStart + cols < n, 1)) {
                    const uint16_t nBlks = static_cast<uint16_t>((totalElems + BLK_F32_MASK) / BLK_F32_ELEMS);
                    copy_gm_to_ubuf(dst, reinterpret_cast<__gm__ void*>(alnAddr), 0, 1, nBlks, 0, 0);
                } else {
                    const uint16_t fullBlks = static_cast<uint16_t>(totalElems / BLK_F32_ELEMS);
                    const uint32_t mainBytes = static_cast<uint32_t>(fullBlks) * ALIGN_BYTES;
                    if (fullBlks > 0U) {
                        copy_gm_to_ubuf(dst, reinterpret_cast<__gm__ void*>(alnAddr), 0, 1, fullBlks, 0, 0);
                    }
                    const uint32_t remElems = totalElems - static_cast<uint32_t>(fullBlks) * BLK_F32_ELEMS;
                    if (remElems > 0U) {
                        copy_gm_to_ubuf_align_b32(
                            UbPtr<void>(kUbRing + static_cast<uintptr_t>(sl) * kRingSlotBytes + mainBytes),
                            reinterpret_cast<__gm__ void*>(alnAddr + mainBytes), 0, 1, remElems * F32_BYTES, 0, 0, 0,
                            0);
                    }
                }
                outMis = mis;
                outPad = false;
            } else {
                copy_gm_to_ubuf_align_b32(
                    dst, reinterpret_cast<__gm__ void*>(byteStart), 0, 1, cols * m * F32_BYTES, 0, 0, 0, 0);
                outMis = 0U;
                outPad = true;
            }
        }
    }

    GEMV_INLINE static void AccumulateTile1D(
        __ubuf__ float* aSlot, __ubuf__ float* xCur, uint32_t cCnt, uint32_t m, uint32_t mis, bool usedPad,
        uint32_t phasePeriod)
    {
        if ASCEND_IS_AIV {
            (void)usedPad;
            if (phasePeriod == 0U) {
                return;
            }
#pragma clang loop unroll(disable)
            for (uint32_t c = 0U; c < cCnt; ++c) {
                float xv = xCur[c];
                const uint32_t off = mis + c * m;
                const uint32_t base32 = off & ~BLK_F32_MASK;
                const uint32_t ph = off & BLK_F32_MASK;
                __ubuf__ float* dst = UbPtr<float>(kUbAccP + static_cast<uintptr_t>(ph) * kPhaseStrideBytes);
                __ubuf__ float* src = aSlot + base32;
                VaxpyPhaseAlignedF32Raw(dst, src, xv, ph, m);
                if (((c + 1U) % phasePeriod) == 0U) {
                    pipe_barrier(PIPE_V);
                }
            }
            if ((cCnt % phasePeriod) != 0U) {
                pipe_barrier(PIPE_V);
            }
        }
    }
};

inline bool CanUseSplitKRawF32Host(const uint8_t* workspace, const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kMaxRawSplits = 64U;
    if (workspace == nullptr || ((reinterpret_cast<uintptr_t>(workspace) & ALIGN_MASK_U64) != 0ULL)) {
        return false;
    }
    if (tiling.dtype != GEMV_BATCHED_DTYPE_S || tiling.batchCount != 1U || tiling.incx != 1 || tiling.incy != 1 ||
        (tiling.flags & GEMV_BATCHED_FLAG_BETA_ZERO) == 0U || tiling.m == 0U || tiling.m > SK_MAX_M || tiling.n == 0U ||
        tiling.tilesPerBatch < PAIR_FACTOR || tiling.tilesPerBatch > kMaxRawSplits ||
        tiling.tilesPerBatch != tiling.usedCoreNum || static_cast<uint32_t>(tiling.lda) < tiling.m) {
        return false;
    }
    const uint64_t srcGapBytes = (static_cast<uint64_t>(tiling.lda) - static_cast<uint64_t>(tiling.m)) * F32_BYTES;
    return srcGapBytes <= UINT32_MAX_U64;
}

inline bool CanUseSplitKRaw1DF32Host(const uint8_t* workspace, const GemvBatchedTilingData& tiling)
{
    constexpr uint32_t kMax1DM = 2048U;
    return CanUseSplitKRawF32Host(workspace, tiling) && (tiling.m <= kMax1DM) &&
           (static_cast<uint32_t>(tiling.lda) == tiling.m) && ((tiling.m & BLK_F32_MASK) != 0U);
}

} // namespace

DEFINE_GEMV_BATCHED_5_SPLITK_KERNELS(gemv_batched_n_splitk_base, GemvBatchedNSplitKKernel)
DEFINE_GEMV_BATCHED_5_SPLITK_KERNELS(gemv_batched_n_splitk_small, GemvBatchedNSplitKSmallKernel)

extern "C" __global__ __aicore__ __attribute__((aligned(512))) void gemv_batched_n_splitk_raw1d_s_kernel(
    GM_ADDR aArray, GM_ADDR xArray, GM_ADDR yArray, GM_ADDR workspace, GemvBatchedTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GemvBatchedNSplitKRaw1DF32Kernel::Process(aArray, xArray, yArray, workspace, tiling);
}

aclError gemv_batched_n_splitk_kernel_do(
    uint8_t* aArray, uint8_t* xArray, uint8_t* yArray, uint8_t* workspace, const GemvBatchedTilingData& tiling,
    uint32_t numBlocks, void* stream)
{
    if (CanUseSplitKRaw1DF32Host(workspace, tiling)) {
        constexpr uint32_t kCompactSplits = 32U;
        constexpr uint32_t kCompactMaxM = 1024U;
        if (numBlocks > kCompactSplits && tiling.m >= SK_COALESCED_RED_MIN_M && tiling.m <= kCompactMaxM) {
            GemvBatchedTilingData tCompact = tiling;
            tCompact.tilesPerBatch = kCompactSplits;
            tCompact.usedCoreNum = kCompactSplits;
            gemv_batched_n_splitk_raw1d_s_kernel<<<kCompactSplits, nullptr, stream>>>(
                aArray, xArray, yArray, workspace, tCompact);
            return ACL_SUCCESS;
        }
        gemv_batched_n_splitk_raw1d_s_kernel<<<numBlocks, nullptr, stream>>>(aArray, xArray, yArray, workspace, tiling);
        return ACL_SUCCESS;
    }
    return gemv_batched_n_splitk_base_kernel_do(aArray, xArray, yArray, workspace, tiling, numBlocks, stream);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_strided_batched_ex_device_common.h"

using namespace AscendC;
using namespace matmul;
using namespace gemm_sbe_dev;

namespace {

constexpr MatmulShapeParams kSbeStaticShape0{128, 256, 4096, 128, 256, 64};

__aicore__ constexpr MatmulConfig MakeSbeStaticConfig0()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kSbeStaticShape0, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <typename InT, bool TA, bool TB>
constexpr MatmulApiStaticTiling kSbeStaticTiling0 =
    GetMatmulApiTiling<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<float>, CubeOut<float>>(MakeSbeStaticConfig0());

constexpr MatmulShapeParams kSbeStaticShape3{256, 64, 4096, 256, 64, 64};

__aicore__ constexpr MatmulConfig MakeSbeStaticConfig3()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kSbeStaticShape3, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <typename InT, bool TA, bool TB>
constexpr MatmulApiStaticTiling kSbeStaticTiling3 =
    GetMatmulApiTiling<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<float>, CubeOut<float>>(MakeSbeStaticConfig3());

template <typename InT, bool TA, bool TB, int32_t SH, int32_t SW>
constexpr MatmulApiStaticTiling kSbeStaticTilingT =
    GetMatmulApiTiling<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<float>, CubeOut<float>>(
        MakeSbeStaticConfigT<SH, SW>());

template <typename InT, typename WsT, bool TA, bool TB, bool ALLOW_SWZ, typename MatmulT>
__aicore__ inline void RunMixCubeRingLoop(
    MatmulT& mm, GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, const DirectCubeGrid& g,
    uint64_t myIters)
{
    mm.SetOrgShape(
        TB ? t.ldb : g.cubeM, TA ? static_cast<int64_t>(t.logicalM) : t.lda, TB ? t.logicalK : t.ldb,
        TA ? t.lda : t.logicalK, g.scN);
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<WsT> ring;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ WsT*>(ws));
    const uint64_t ringTileElems = static_cast<uint64_t>(t.prodBatchStride);
    const bool useSwz = ALLOW_SWZ && (t.baseM != 0);
    int32_t prevMs = -1;
    int32_t prevNs = -1;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
        if (iter >= 2ULL) {
            CrossCoreWaitFlag<2>(kMixFlagVecFree);
        }
        const int64_t task =
            static_cast<int64_t>(g.aicIdx) + static_cast<int64_t>(iter) * static_cast<int64_t>(g.aicNum);
        const MixTileCoord tc = ComputeMixTileCoord(task, g, useSwz);
        SetMixTileInputs<TA, TB>(mm, ag, bg, tc, prevMs, prevNs, t);
        mm.IterateAll(ring[static_cast<uint64_t>(g.aicIdx * 2U + slot) * ringTileElems], false);
        CrossCoreSetFlag<2, PIPE_FIX>(kMixFlagCubeDone);
    }
    mm.End();
}

template <typename InT, bool TA, bool TB>
__aicore__ inline void MixCubeProducerStatic0(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint64_t myIters =
        ComputeMixIters(static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks), g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<float>, CubeOut<float>, kSbeStaticTiling0<InT, TA, TB>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    RunMixCubeRingLoop<InT, float, TA, TB, true>(mm, a, b, ws, t, g, myIters);
}

template <typename InT>
__aicore__ inline void MixCubeStatic0DispatchTrans(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const bool ta = t.transA != 0;
    const bool tb = t.transB != 0;
    if (!ta && !tb) {
        MixCubeProducerStatic0<InT, false, false>(a, b, ws, t, pipe);
    } else if (!ta && tb) {
        MixCubeProducerStatic0<InT, false, true>(a, b, ws, t, pipe);
    } else if (ta && !tb) {
        MixCubeProducerStatic0<InT, true, false>(a, b, ws, t, pipe);
    } else {
        MixCubeProducerStatic0<InT, true, true>(a, b, ws, t, pipe);
    }
}

template <typename InT, bool TA, bool TB>
__aicore__ inline void MixCubeProducerStatic3(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint64_t myIters =
        ComputeMixIters(static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks), g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<float>, CubeOut<float>, kSbeStaticTiling3<InT, TA, TB>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    RunMixCubeRingLoop<InT, float, TA, TB, false>(mm, a, b, ws, t, g, myIters);
}

template <typename InT, bool TA, bool TB, int32_t SH, int32_t SW>
__aicore__ inline void MixCubeProducerStaticT(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint64_t myIters =
        ComputeMixIters(static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks), g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<float>, CubeOut<float>, kSbeStaticTilingT<InT, TA, TB, SH, SW>>
        mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    RunMixCubeRingLoop<InT, float, TA, TB, true>(mm, a, b, ws, t, g, myIters);
}

template <typename InT, typename WsT, bool TA, bool TB>
__aicore__ inline void MixCubeProducer(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint64_t myIters =
        ComputeMixIters(static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks), g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<WsT>, CubeOut<WsT>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(reinterpret_cast<const TCubeTiling*>(t.cubeTiling), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    RunMixCubeRingLoop<InT, WsT, TA, TB, false>(mm, a, b, ws, t, g, myIters);
}

template <typename InT, typename WsT>
__aicore__ inline void MixCubeDispatchTrans(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const bool ta = t.transA != 0;
    const bool tb = t.transB != 0;
    if (!ta && !tb) {
        MixCubeProducer<InT, WsT, false, false>(a, b, ws, t, pipe);
    } else if (!ta && tb) {
        MixCubeProducer<InT, WsT, false, true>(a, b, ws, t, pipe);
    } else if (ta && !tb) {
        MixCubeProducer<InT, WsT, true, false>(a, b, ws, t, pipe);
    } else {
        MixCubeProducer<InT, WsT, true, true>(a, b, ws, t, pipe);
    }
}

template <typename T>
__aicore__ inline void Copy2DLoadStrip(
    LocalTensor<T>& dst, GlobalTensor<T>& src, uint64_t srcOff, int64_t lines, int64_t cnt, int64_t stride,
    uint64_t gapBytes)
{
    const uint32_t active = static_cast<uint32_t>(lines * cnt);
    if (lines == 1 || gapBytes == 0ULL) {
        DataCopyPad(dst, src[srcOff], RowCopy(active, sizeof(T)), MakePad<T>());
        return;
    }
    const uint32_t rowBytes = static_cast<uint32_t>(cnt * static_cast<int64_t>(sizeof(T)));
    if (gapBytes <= 0xFFFFFFFFULL) {
        const DataCopyExtParams ext{static_cast<uint16_t>(lines), rowBytes, static_cast<uint32_t>(gapBytes), 0U, 0U};
        DataCopyPad(dst, src[srcOff], ext, MakePad<T>());
        return;
    }
    for (int64_t i = 0; i < lines; ++i) {
        DataCopyPad(
            dst[i * cnt], src[srcOff + static_cast<uint64_t>(i * stride)],
            RowCopy(static_cast<uint32_t>(cnt), sizeof(T)), MakePad<T>());
    }
}

template <typename T>
__aicore__ inline void Copy2DStoreStrip(
    GlobalTensor<T>& dst, int64_t dstOff, LocalTensor<T>& src, int64_t lines, int64_t cnt, int64_t stride,
    uint64_t gapBytes)
{
    const uint32_t active = static_cast<uint32_t>(lines * cnt);
    if (lines == 1 || gapBytes == 0ULL) {
        DataCopyPad(dst[dstOff], src, RowCopy(active, sizeof(T)));
        return;
    }
    const uint32_t rowBytes = static_cast<uint32_t>(cnt * static_cast<int64_t>(sizeof(T)));
    if (gapBytes <= 0xFFFFFFFFULL) {
        const DataCopyExtParams ext{static_cast<uint16_t>(lines), rowBytes, 0U, static_cast<uint32_t>(gapBytes), 0U};
        DataCopyPad(dst[dstOff], src, ext);
        return;
    }
    for (int64_t i = 0; i < lines; ++i) {
        DataCopyPad(dst[dstOff + i * stride], src[i * cnt], RowCopy(static_cast<uint32_t>(cnt), sizeof(T)));
    }
}

template <typename OutT>
__aicore__ inline void MixAivEpilogueFloat(
    GlobalTensor<OutT>& cg, int64_t cOff, int64_t lines, int64_t cnt, int64_t ldc, uint64_t cGap, event_t ev,
    TBuf<TPosition::VECCALC>& prodBuf, TBuf<TPosition::VECCALC>& oldBuf, TBuf<TPosition::VECCALC>& tmpBuf,
    TBuf<TPosition::VECCALC>& outBuf, const GemmStridedBatchedExTilingData& t)
{
    const uint32_t active = static_cast<uint32_t>(lines * cnt);
    auto prod = prodBuf.template Get<float>();
    auto oldRaw = oldBuf.template Get<OutT>();
    auto tmpF = tmpBuf.template Get<float>();
    auto outRaw = outBuf.template Get<OutT>();
    if (t.alpha != 1.0f) {
        Muls(prod, prod, t.alpha, active);
        PipeBarrier<PIPE_V>();
    }
    if (t.hasBeta != 0) {
        if constexpr (IsSameType<OutT, float>::value) {
            if (t.beta == 1.0f) {
                Add(prod, prod, oldRaw, active);
            } else {
                Axpy(prod, oldRaw, t.beta, active);
            }
        } else {
            Cast(tmpF, oldRaw, RoundMode::CAST_NONE, active);
            PipeBarrier<PIPE_V>();
            if (t.beta == 1.0f) {
                Add(prod, prod, tmpF, active);
            } else {
                Axpy(prod, tmpF, t.beta, active);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    if constexpr (IsSameType<OutT, float>::value) {
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        Copy2DStoreStrip(cg, cOff, prod, lines, cnt, ldc, cGap);
    } else {
        Cast(outRaw, prod, RoundMode::CAST_RINT, active);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        Copy2DStoreStrip(cg, cOff, outRaw, lines, cnt, ldc, cGap);
    }
}

template <typename OutT, typename WsT>
__aicore__ inline void MixAivEpilogueAndStore(
    GlobalTensor<OutT>& cg, int64_t cOff, int64_t lines, int64_t cnt, int64_t ldc, uint64_t cGap, event_t ev,
    TBuf<TPosition::VECCALC>& prodBuf, TBuf<TPosition::VECCALC>& oldBuf, TBuf<TPosition::VECCALC>& tmpBuf,
    TBuf<TPosition::VECCALC>& outBuf, const GemmStridedBatchedExTilingData& t)
{
    const uint32_t active = static_cast<uint32_t>(lines * cnt);
    auto prodI = prodBuf.template Get<int32_t>();
    auto oldRaw = oldBuf.template Get<OutT>();
    auto oldI = oldBuf.template Get<int32_t>();
    auto tmpF = tmpBuf.template Get<float>();
    if constexpr (IsSameType<OutT, int32_t>::value) {
        if (t.alphaInt != 1) {
            Muls(prodI, prodI, t.alphaInt, active);
        }
        if (t.hasBeta != 0) {
            if (t.betaInt != 1) {
                Muls(oldI, oldI, t.betaInt, active);
            }
            PipeBarrier<PIPE_V>();
            Add(prodI, prodI, oldI, active);
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        Copy2DStoreStrip(cg, cOff, prodI, lines, cnt, ldc, cGap);
    } else if constexpr (IsSameType<WsT, int32_t>::value) {
        Cast(tmpF, prodI, RoundMode::CAST_NONE, active);
        PipeBarrier<PIPE_V>();
        if (t.alpha != 1.0f) {
            Muls(tmpF, tmpF, t.alpha, active);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBeta != 0) {
            if (t.beta == 1.0f) {
                Add(tmpF, tmpF, oldRaw, active);
            } else {
                Axpy(tmpF, oldRaw, t.beta, active);
            }
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        Copy2DStoreStrip(cg, cOff, tmpF, lines, cnt, ldc, cGap);
    } else {
        MixAivEpilogueFloat<OutT>(cg, cOff, lines, cnt, ldc, cGap, ev, prodBuf, oldBuf, tmpBuf, outBuf, t);
    }
}

template <typename OutT, typename WsT>
__aicore__ inline int64_t ComputeMixStripLines(int64_t cnt)
{
    constexpr int64_t kMaxStrip = 4096;
    const bool can2D =
        ((cnt * static_cast<int64_t>(sizeof(OutT))) % 32 == 0) && ((cnt * static_cast<int64_t>(sizeof(WsT))) % 32 == 0);
    if (!can2D) {
        return 1;
    }
    int64_t stripLines = kMaxStrip / cnt;
    if (stripLines < 1) {
        return 1;
    }
    return stripLines > 128 ? 128 : stripLines;
}

template <typename OutT, typename WsT>
__aicore__ inline void MixAivProcessTile(
    GlobalTensor<WsT>& ring, GlobalTensor<OutT>& cg, uint64_t slotBase, int64_t cBatchBase, int64_t row, int64_t col,
    int64_t curM, int64_t curN, int64_t scN, uint32_t subIdx, TBuf<TPosition::VECCALC> prodBuf[2],
    TBuf<TPosition::VECCALC> oldBuf[2], TBuf<TPosition::VECCALC> tmpBuf[2], TBuf<TPosition::VECCALC> outBuf[2],
    const GemmStridedBatchedExTilingData& t)
{
    constexpr int64_t kMaxStrip = 4096;
    const int64_t halfM = (curM + 1) / 2;
    const int64_t rBegin = (subIdx == 0U) ? 0 : halfM;
    const int64_t rEnd = (subIdx == 0U) ? halfM : curM;
    uint32_t step = 0U;
    for (int64_t c0 = 0; c0 < curN; c0 += kMaxStrip) {
        const int64_t cnt = MinI64(kMaxStrip, curN - c0);
        const int64_t stripLines = ComputeMixStripLines<OutT, WsT>(cnt);
        const uint64_t ringGap = static_cast<uint64_t>(scN - cnt) * sizeof(WsT);
        const uint64_t cGap = static_cast<uint64_t>(t.ldc - cnt) * sizeof(OutT);
        for (int64_t r = rBegin; r < rEnd; r += stripLines) {
            const uint32_t ping = step & 1U;
            const event_t ev = (ping == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (step >= 2U) {
                WaitFlag<HardEvent::MTE3_MTE2>(ev);
                WaitFlag<HardEvent::MTE3_V>(ev);
            }
            const int64_t lines = MinI64(stripLines, rEnd - r);
            auto prod = prodBuf[ping].template Get<WsT>();
            auto oldRaw = oldBuf[ping].template Get<OutT>();
            Copy2DLoadStrip(prod, ring, slotBase + static_cast<uint64_t>(r * scN + c0), lines, cnt, scN, ringGap);
            const int64_t cOff = cBatchBase + (row + r) * t.ldc + (col + c0);
            if (t.hasBeta != 0) {
                Copy2DLoadStrip(oldRaw, cg, static_cast<uint64_t>(cOff), lines, cnt, t.ldc, cGap);
            }
            SetFlag<HardEvent::MTE2_V>(ev);
            WaitFlag<HardEvent::MTE2_V>(ev);
            MixAivEpilogueAndStore<OutT, WsT>(
                cg, cOff, lines, cnt, t.ldc, cGap, ev, prodBuf[ping], oldBuf[ping], tmpBuf[ping], outBuf[ping], t);
            SetFlag<HardEvent::MTE3_MTE2>(ev);
            SetFlag<HardEvent::MTE3_V>(ev);
            ++step;
        }
    }
    if (step >= 1U) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    if (step >= 2U) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }
}

template <typename OutT, typename WsT>
__aicore__ inline void MixAivConsumer(GM_ADDR ws, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint32_t aicIdx = GetBlockIdx() >> 1;
    const uint32_t subIdx = GetSubBlockIdx();
    const uint64_t myIters =
        ComputeMixIters(static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks), aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    constexpr int64_t kMaxStrip = 4096;
    TBuf<TPosition::VECCALC> prodBuf[2];
    TBuf<TPosition::VECCALC> oldBuf[2];
    TBuf<TPosition::VECCALC> tmpBuf[2];
    TBuf<TPosition::VECCALC> outBuf[2];
    for (int32_t i = 0; i < 2; ++i) {
        pipe.InitBuffer(prodBuf[i], kMaxStrip * sizeof(float));
        pipe.InitBuffer(oldBuf[i], kMaxStrip * sizeof(float));
        pipe.InitBuffer(tmpBuf[i], kMaxStrip * sizeof(float));
        pipe.InitBuffer(outBuf[i], kMaxStrip * sizeof(float));
    }
    GlobalTensor<WsT> ring;
    GlobalTensor<OutT> cg;
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ WsT*>(ws));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint64_t ringTileElems = static_cast<uint64_t>(t.prodBatchStride);
    const bool useSwz = (t.useCube == 2 && t.baseM != 0);
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        const uint32_t slot = static_cast<uint32_t>(iter & 1ULL);
        CrossCoreWaitFlag<2>(kMixFlagCubeDone);
        const int64_t task = static_cast<int64_t>(aicIdx) + static_cast<int64_t>(iter) * static_cast<int64_t>(g.aicNum);
        int64_t batch = 0;
        int64_t rowIdx = 0;
        int64_t colIdx = 0;
        MapMixTask(task, g.mB, g.nB, useSwz, batch, rowIdx, colIdx);
        const int64_t row = rowIdx * g.scM;
        const int64_t col = colIdx * g.scN;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + slot) * ringTileElems;
        MixAivProcessTile<OutT, WsT>(
            ring, cg, slotBase, batch * t.strideC, row, col, MinI64(g.scM, g.cubeM - row), MinI64(g.scN, g.cubeN - col),
            g.scN, subIdx, prodBuf, oldBuf, tmpBuf, outBuf, t);
        if (iter + 2ULL < myIters) {
            CrossCoreSetFlag<2, PIPE_MTE3>(kMixFlagVecFree);
        }
    }
}

__aicore__ inline void DispatchMixAivHalfBf16(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR ws, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    TPipe& pipe)
{
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            MixAivConsumer<half, float>(ws, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
        case GEMM_SBE_DTYPE_BF16_FP32:
            MixAivConsumer<float, float>(ws, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            MixAivConsumer<bfloat16_t, float>(ws, c, t, pipe);
            break;
        default:
            break;
    }
}

__aicore__ inline void DispatchMixAivAll(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR ws, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    TPipe& pipe)
{
    if (dtypeCase == GEMM_SBE_DTYPE_FP32_FP32) {
        MixAivConsumer<float, float>(ws, c, t, pipe);
    } else if (dtypeCase == GEMM_SBE_DTYPE_INT8_INT32) {
        MixAivConsumer<int32_t, int32_t>(ws, c, t, pipe);
    } else if (dtypeCase == GEMM_SBE_DTYPE_INT8_FP32) {
        MixAivConsumer<float, int32_t>(ws, c, t, pipe);
    } else {
        DispatchMixAivHalfBf16(dtypeCase, ws, c, t, pipe);
    }
}

} // namespace

extern "C" __global__ __aicore__ void gemm_sbe_fused_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if ASCEND_IS_AIC {
        switch (dtypeCase) {
            case GEMM_SBE_DTYPE_FP16_FP16:
            case GEMM_SBE_DTYPE_FP16_FP16_32F:
            case GEMM_SBE_DTYPE_FP16_FP32:
                MixCubeDispatchTrans<half, float>(a, b, ws, t, pipe);
                break;
            case GEMM_SBE_DTYPE_BF16_BF16:
            case GEMM_SBE_DTYPE_BF16_FP32:
                MixCubeDispatchTrans<bfloat16_t, float>(a, b, ws, t, pipe);
                break;
            case GEMM_SBE_DTYPE_FP32_FP32:
                MixCubeDispatchTrans<float, float>(a, b, ws, t, pipe);
                break;
            case GEMM_SBE_DTYPE_INT8_INT32:
            case GEMM_SBE_DTYPE_INT8_FP32:
                MixCubeDispatchTrans<int8_t, int32_t>(a, b, ws, t, pipe);
                break;
            default:
                break;
        }
    }
    if ASCEND_IS_AIV {
        DispatchMixAivAll(dtypeCase, ws, c, t, pipe);
    }
}

void gemm_strided_batched_ex_fused_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_fused_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, c, tiling);
}

extern "C" __global__ __aicore__ void gemm_sbe_fused_s0_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if ASCEND_IS_AIC {
        if (dtypeCase == GEMM_SBE_DTYPE_BF16_BF16 || dtypeCase == GEMM_SBE_DTYPE_BF16_FP32) {
            MixCubeStatic0DispatchTrans<bfloat16_t>(a, b, ws, t, pipe);
        } else {
            MixCubeStatic0DispatchTrans<half>(a, b, ws, t, pipe);
        }
    }
    if ASCEND_IS_AIV {
        DispatchMixAivHalfBf16(dtypeCase, ws, c, t, pipe);
    }
}

void gemm_strided_batched_ex_fused_s0_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_fused_s0_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, c, tiling);
}

extern "C" __global__ __aicore__ void gemm_sbe_fused_s3_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if ASCEND_IS_AIC {
        if (dtypeCase == GEMM_SBE_DTYPE_BF16_BF16 || dtypeCase == GEMM_SBE_DTYPE_BF16_FP32) {
            MixCubeProducerStatic3<bfloat16_t, false, false>(a, b, ws, t, pipe);
        } else {
            MixCubeProducerStatic3<half, false, false>(a, b, ws, t, pipe);
        }
    }
    if ASCEND_IS_AIV {
        DispatchMixAivHalfBf16(dtypeCase, ws, c, t, pipe);
    }
}

void gemm_strided_batched_ex_fused_s3_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_fused_s3_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, c, tiling);
}

#define DEF_SBE_FUSED_STATIC_KERNEL(SUF, SH, SW, TA_F, TB_F)                                       \
    extern "C" __global__ __aicore__ void gemm_sbe_fused_##SUF##_kernel(                           \
        GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)             \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                         \
        TPipe pipe;                                                                                \
        const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);            \
        if ASCEND_IS_AIC {                                                                         \
            if (dtypeCase == GEMM_SBE_DTYPE_BF16_BF16 || dtypeCase == GEMM_SBE_DTYPE_BF16_FP32) {  \
                MixCubeProducerStaticT<bfloat16_t, TA_F, TB_F, SH, SW>(a, b, ws, t, pipe);         \
            } else {                                                                               \
                MixCubeProducerStaticT<half, TA_F, TB_F, SH, SW>(a, b, ws, t, pipe);               \
            }                                                                                      \
        }                                                                                          \
        if ASCEND_IS_AIV {                                                                         \
            DispatchMixAivHalfBf16(dtypeCase, ws, c, t, pipe);                                     \
        }                                                                                          \
    }                                                                                              \
    void gemm_strided_batched_ex_fused_##SUF##_launch(                                             \
        uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,      \
        const GemmStridedBatchedExTilingData& tiling)                                              \
    {                                                                                              \
        gemm_sbe_fused_##SUF##_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, c, tiling); \
    }

DEF_SBE_FUSED_STATIC_KERNEL(s1, 128, 128, false, false)
DEF_SBE_FUSED_STATIC_KERNEL(s5, 64, 64, false, false)
#undef DEF_SBE_FUSED_STATIC_KERNEL

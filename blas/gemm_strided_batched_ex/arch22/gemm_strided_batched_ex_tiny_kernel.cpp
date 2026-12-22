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

__aicore__ inline void SyncOuterMx1Tail(uint32_t rr, uint32_t rows, uint64_t task, uint64_t totalTasks)
{
    const bool hasNextTask = (task + GetBlockNum() < totalTasks);
    if (rr + kTile < rows || hasNextTask) {
        SyncPipe<HardEvent::MTE3_MTE2>();
        SyncPipe<HardEvent::MTE3_V>();
        if (rr == 0U && hasNextTask) {
            SyncPipe<HardEvent::S_MTE2>();
        }
    }
}

__aicore__ inline void SyncBatchMte3All(int64_t batch, int64_t batchCount)
{
    if (batch + GetBlockNum() < batchCount) {
        SyncPipe<HardEvent::MTE3_MTE2>();
        SyncPipe<HardEvent::MTE3_V>();
        SyncPipe<HardEvent::S_MTE2>();
    }
}

template <typename OutT>
__aicore__ inline void StoreOuterMx1RealOut(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t cnt, LocalTensor<float>& af, LocalTensor<float>& acc,
    LocalTensor<OutT>& oRaw, const GemmStridedBatchedExTilingData& t)
{
    if (t.hasBeta != 0) {
        if constexpr (!IsSameType<OutT, float>::value) {
            Cast(acc, oRaw, RoundMode::CAST_NONE, cnt);
        }
        PipeBarrier<PIPE_V>();
        if (t.beta == 1.0f) {
            Add(af, af, acc, cnt);
        } else {
            Axpy(af, acc, t.beta, cnt);
        }
    }
    PipeBarrier<PIPE_V>();
    if constexpr (IsSameType<OutT, float>::value) {
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], af, RowCopy(cnt, sizeof(float)));
    } else {
        Cast(oRaw, af, RoundMode::CAST_RINT, cnt);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], oRaw, RowCopy(cnt, sizeof(OutT)));
    }
}

template <typename InT, typename OutT>
__aicore__ inline void RunOuterMx1RealChunk(
    GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, GlobalTensor<OutT>& cg, int64_t aOff, int64_t bOff, int64_t cOff,
    uint32_t rr, uint32_t cnt, float& bv, LocalTensor<float>& acc, LocalTensor<float>& af, LocalTensor<InT>& aRaw,
    LocalTensor<OutT>& oRaw, LocalTensor<InT>& sRaw, const GemmStridedBatchedExTilingData& t)
{
    if (rr == 0U) {
        DataCopyPad(sRaw, bg[bOff], RowCopy(1U, sizeof(InT)), MakePad<InT>());
    }
    if constexpr (IsSameType<InT, float>::value) {
        DataCopyPad(af, ag[aOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    } else {
        DataCopyPad(aRaw, ag[aOff], RowCopy(cnt, sizeof(InT)), MakePad<InT>());
    }
    if (t.hasBeta != 0) {
        if constexpr (IsSameType<OutT, float>::value) {
            DataCopyPad(acc, cg[cOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
        } else {
            DataCopyPad(oRaw, cg[cOff], RowCopy(cnt, sizeof(OutT)), MakePad<OutT>());
        }
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (rr == 0U) {
        SyncPipe<HardEvent::MTE2_S>();
        bv = t.alpha * ToFloatScalar<InT>(sRaw.GetValue(0));
    }
    if constexpr (!IsSameType<InT, float>::value) {
        Cast(af, aRaw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
    }
    Muls(af, af, bv, cnt);
    StoreOuterMx1RealOut<OutT>(cg, cOff, cnt, af, acc, oRaw, t);
}

template <typename InT, typename OutT>
__aicore__ inline void RunOuterMx1Real(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    UbStorage st;
    st.InitBase4(pipe);
    pipe.InitBuffer(st.tmpBuf, 64U);
    auto acc = st.accBuf.Get<float>();
    auto af = st.afBuf.Get<float>();
    auto aRaw = st.rawABuf.Get<InT>();
    auto oRaw = st.rawOBuf.Get<OutT>();
    auto sRaw = st.tmpBuf.Get<InT>();
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint64_t spatial = static_cast<uint64_t>(t.mBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t row0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseM);
        const uint32_t rows = MinU32(static_cast<uint32_t>(t.baseM), static_cast<uint32_t>(t.logicalM) - row0);
        float bv = 0.0f;
        for (uint32_t rr = 0; rr < rows; rr += kTile) {
            const uint32_t cnt = MinU32(kTile, rows - rr);
            RunOuterMx1RealChunk<InT, OutT>(
                ag, bg, cg, batch * t.strideA + row0 + rr, batch * t.strideB, batch * t.strideC + row0 + rr, rr, cnt,
                bv, acc, af, aRaw, oRaw, sRaw, t);
            SyncOuterMx1Tail(rr, rows, task, t.totalTasks);
        }
    }
}

template <typename OutT>
__aicore__ inline void StoreOuterMx1IntOut(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t cnt, int32_t bv, LocalTensor<int32_t>& ai, LocalTensor<OutT>& oRaw,
    TBuf<TPosition::VECCALC>& accBuf, const GemmStridedBatchedExTilingData& t)
{
    if constexpr (IsSameType<OutT, int32_t>::value) {
        Muls(ai, ai, bv * t.alphaInt, cnt);
        if (t.hasBeta != 0) {
            if (t.betaInt != 1) {
                Muls(oRaw, oRaw, t.betaInt, cnt);
            }
            PipeBarrier<PIPE_V>();
            Add(ai, ai, oRaw, cnt);
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], ai, RowCopy(cnt, sizeof(int32_t)));
    } else {
        auto af = accBuf.Get<float>();
        Cast(af, ai, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Muls(af, af, static_cast<float>(bv) * t.alpha, cnt);
        if (t.hasBeta != 0) {
            PipeBarrier<PIPE_V>();
            if (t.beta == 1.0f) {
                Add(af, af, oRaw, cnt);
            } else {
                Axpy(af, oRaw, t.beta, cnt);
            }
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], af, RowCopy(cnt, sizeof(float)));
    }
}

template <typename OutT>
__aicore__ inline void RunOuterMx1Int(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    UbStorage st;
    st.InitBase4(pipe);
    pipe.InitBuffer(st.cxABuf, kTile * sizeof(half));
    pipe.InitBuffer(st.tmpBuf, 64U);
    auto ai = st.afBuf.Get<int32_t>();
    auto aRaw = st.rawABuf.Get<int8_t>();
    auto oRaw = st.rawOBuf.Get<OutT>();
    auto aHalf = st.cxABuf.Get<half>();
    auto sRaw = st.tmpBuf.Get<int8_t>();
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint64_t spatial = static_cast<uint64_t>(t.mBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t row0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseM);
        const uint32_t rows = MinU32(static_cast<uint32_t>(t.baseM), static_cast<uint32_t>(t.logicalM) - row0);
        int32_t bv = 0;
        for (uint32_t rr = 0; rr < rows; rr += kTile) {
            const uint32_t cnt = MinU32(kTile, rows - rr);
            if (rr == 0U) {
                DataCopyPad(sRaw, bg[batch * t.strideB], RowCopy(1U, sizeof(int8_t)), MakePad<int8_t>());
            }
            DataCopyPad(aRaw, ag[batch * t.strideA + row0 + rr], RowCopy(cnt, sizeof(int8_t)), MakePad<int8_t>());
            if (t.hasBeta != 0) {
                DataCopyPad(oRaw, cg[batch * t.strideC + row0 + rr], RowCopy(cnt, sizeof(OutT)), MakePad<OutT>());
            }
            SyncPipe<HardEvent::MTE2_V>();
            if (rr == 0U) {
                SyncPipe<HardEvent::MTE2_S>();
                bv = static_cast<int32_t>(sRaw.GetValue(0));
            }
            Cast(aHalf, aRaw, RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();
            Cast(ai, aHalf, RoundMode::CAST_RINT, cnt);
            PipeBarrier<PIPE_V>();
            StoreOuterMx1IntOut<OutT>(cg, batch * t.strideC + row0 + rr, cnt, bv, ai, oRaw, st.accBuf, t);
            SyncOuterMx1Tail(rr, rows, task, t.totalTasks);
        }
    }
}

template <typename InT, typename OutT>
__aicore__ inline void RunTinySquareReal1x1(
    GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, GlobalTensor<OutT>& cg, LocalTensor<InT>& aRaw,
    LocalTensor<InT>& bRaw, LocalTensor<OutT>& cRaw, LocalTensor<float>& aF, LocalTensor<float>& bF,
    LocalTensor<float>& cF, const GemmStridedBatchedExTilingData& t)
{
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        if constexpr (IsSameType<InT, float>::value) {
            DataCopyPad(aF, ag[batch * t.strideA], RowCopy(1U, sizeof(float)), MakePad<float>());
            DataCopyPad(bF, bg[batch * t.strideB], RowCopy(1U, sizeof(float)), MakePad<float>());
        } else {
            DataCopyPad(aRaw, ag[batch * t.strideA], RowCopy(1U, sizeof(InT)), MakePad<InT>());
            DataCopyPad(bRaw, bg[batch * t.strideB], RowCopy(1U, sizeof(InT)), MakePad<InT>());
        }
        if (t.hasBeta != 0) {
            if constexpr (IsSameType<OutT, float>::value) {
                DataCopyPad(cF, cg[batch * t.strideC], RowCopy(1U, sizeof(float)), MakePad<float>());
            } else {
                DataCopyPad(cRaw, cg[batch * t.strideC], RowCopy(1U, sizeof(OutT)), MakePad<OutT>());
            }
        }
        SyncPipe<HardEvent::MTE2_V>();
        if constexpr (!IsSameType<InT, float>::value) {
            Cast(aF, aRaw, RoundMode::CAST_NONE, 1U);
            Cast(bF, bRaw, RoundMode::CAST_NONE, 1U);
        }
        if (t.hasBeta != 0 && !IsSameType<OutT, float>::value) {
            Cast(cF, cRaw, RoundMode::CAST_NONE, 1U);
        }
        SyncPipe<HardEvent::V_S>();
        if constexpr (IsSameType<InT, float>::value || IsSameType<OutT, float>::value) {
            SyncPipe<HardEvent::MTE2_S>();
        }
        float acc = (t.hasBeta != 0) ? (t.beta * cF.GetValue(0)) : 0.0f;
        acc = acc + aF.GetValue(0) * (t.alpha * bF.GetValue(0));
        cF.SetValue(0, acc);
        if constexpr (IsSameType<OutT, float>::value) {
            SyncPipe<HardEvent::S_MTE3>();
            DataCopyPad(cg[batch * t.strideC], cF, RowCopy(1U, sizeof(float)));
        } else {
            SyncPipe<HardEvent::S_V>();
            Cast(cRaw, cF, RoundMode::CAST_RINT, 1U);
            SyncPipe<HardEvent::V_MTE3>();
            DataCopyPad(cg[batch * t.strideC], cRaw, RowCopy(1U, sizeof(OutT)));
        }
        if (batch + GetBlockNum() < t.batchCount) {
            SyncPipe<HardEvent::MTE3_MTE2>();
            SyncPipe<HardEvent::MTE3_V>();
            SyncPipe<HardEvent::MTE3_S>();
        }
    }
}

template <typename InT, typename OutT>
__aicore__ inline void LoadTinySquareRealInputs(
    GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, GlobalTensor<OutT>& cg, int64_t baseA, int64_t baseB, int64_t baseC,
    uint32_t m, uint32_t n, uint32_t k, LocalTensor<InT>& aRaw, LocalTensor<InT>& bRaw, LocalTensor<OutT>& cRaw,
    LocalTensor<float>& aF, LocalTensor<float>& bF, LocalTensor<float>& cF, const GemmStridedBatchedExTilingData& t)
{
    constexpr uint32_t kStride = 16U;
    if constexpr (IsSameType<InT, float>::value) {
        for (uint32_t p = 0; p < k; ++p) {
            DataCopyPad(
                aF[p * kStride], ag[baseA + static_cast<int64_t>(p * m)], RowCopy(m, sizeof(float)), MakePad<float>());
        }
        DataCopyPad(bF, bg[baseB], RowCopy(k * n, sizeof(float)), MakePad<float>());
    } else {
        for (uint32_t p = 0; p < k; ++p) {
            DataCopyPad(
                aRaw[p * kStride], ag[baseA + static_cast<int64_t>(p * m)], RowCopy(m, sizeof(InT)), MakePad<InT>());
        }
        DataCopyPad(bRaw, bg[baseB], RowCopy(k * n, sizeof(InT)), MakePad<InT>());
    }
    if (t.hasBeta != 0) {
        for (uint32_t j = 0; j < n; ++j) {
            if constexpr (IsSameType<OutT, float>::value) {
                DataCopyPad(
                    cF[j * kStride], cg[baseC + static_cast<int64_t>(j * m)], RowCopy(m, sizeof(float)),
                    MakePad<float>());
            } else {
                DataCopyPad(
                    cRaw[j * kStride], cg[baseC + static_cast<int64_t>(j * m)], RowCopy(m, sizeof(OutT)),
                    MakePad<OutT>());
            }
        }
    }
}

template <typename InT, typename OutT>
__aicore__ inline void RunTinySquareRealBatch(
    GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, GlobalTensor<OutT>& cg, int64_t batch, uint32_t m, uint32_t n,
    uint32_t k, LocalTensor<InT>& aRaw, LocalTensor<InT>& bRaw, LocalTensor<OutT>& cRaw, LocalTensor<float>& aF,
    LocalTensor<float>& bF, LocalTensor<float>& cF, const GemmStridedBatchedExTilingData& t)
{
    constexpr uint32_t kStride = 16U;
    const int64_t baseC = batch * t.strideC;
    LoadTinySquareRealInputs<InT, OutT>(
        ag, bg, cg, batch * t.strideA, batch * t.strideB, baseC, m, n, k, aRaw, bRaw, cRaw, aF, bF, cF, t);
    SyncPipe<HardEvent::MTE2_V>();
    if constexpr (IsSameType<InT, float>::value) {
        SyncPipe<HardEvent::MTE2_S>();
    } else {
        Cast(aF, aRaw, RoundMode::CAST_NONE, k * kStride);
        Cast(bF, bRaw, RoundMode::CAST_NONE, k * n);
        SyncPipe<HardEvent::V_S>();
    }
    if (t.hasBeta == 0) {
        Duplicate(cF, 0.0f, n * kStride);
    } else {
        if constexpr (!IsSameType<OutT, float>::value) {
            Cast(cF, cRaw, RoundMode::CAST_NONE, n * kStride);
            PipeBarrier<PIPE_V>();
        }
        if (t.beta != 1.0f) {
            Muls(cF, cF, t.beta, n * kStride);
        }
    }
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        auto aCol = aF[p * kStride];
        for (uint32_t j = 0; j < n; ++j) {
            Axpy(cF[j * kStride], aCol, t.alpha * bF.GetValue(j * k + p), m);
        }
        PipeBarrier<PIPE_V>();
    }
    if constexpr (IsSameType<OutT, float>::value) {
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(cg[baseC + static_cast<int64_t>(j * m)], cF[j * kStride], RowCopy(m, sizeof(float)));
        }
    } else {
        Cast(cRaw, cF, RoundMode::CAST_RINT, n * kStride);
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(cg[baseC + static_cast<int64_t>(j * m)], cRaw[j * kStride], RowCopy(m, sizeof(OutT)));
        }
    }
}

template <typename InT, typename OutT>
__aicore__ inline void RunTinySquareReal(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    constexpr uint32_t kMaxTiny = 256U;
    TBuf<TPosition::VECCALC> bufs[6];
    for (int32_t i = 0; i < 6; ++i) {
        pipe.InitBuffer(bufs[i], kMaxTiny * sizeof(float));
    }
    auto aRaw = bufs[0].Get<InT>();
    auto bRaw = bufs[1].Get<InT>();
    auto cRaw = bufs[2].Get<OutT>();
    auto aF = bufs[3].Get<float>();
    auto bF = bufs[4].Get<float>();
    auto cF = bufs[5].Get<float>();
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    if (m == 1U && n == 1U && k == 1U) {
        RunTinySquareReal1x1<InT, OutT>(ag, bg, cg, aRaw, bRaw, cRaw, aF, bF, cF, t);
        return;
    }
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        RunTinySquareRealBatch<InT, OutT>(ag, bg, cg, batch, m, n, k, aRaw, bRaw, cRaw, aF, bF, cF, t);
        SyncBatchMte3All(batch, t.batchCount);
    }
}

template <typename OutT>
__aicore__ inline void StoreTinySquareIntOut(
    GlobalTensor<OutT>& cg, int64_t baseC, uint32_t m, uint32_t n, LocalTensor<float>& accF, LocalTensor<int32_t>& accI,
    LocalTensor<OutT>& cOld, const GemmStridedBatchedExTilingData& t)
{
    constexpr uint32_t kStride = 32U;
    if constexpr (IsSameType<OutT, int32_t>::value) {
        Cast(accI, accF, RoundMode::CAST_RINT, n * kStride);
        PipeBarrier<PIPE_V>();
        if (t.alphaInt != 1) {
            Muls(accI, accI, t.alphaInt, n * kStride);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBeta != 0) {
            if (t.betaInt != 1) {
                Muls(cOld, cOld, t.betaInt, n * kStride);
                PipeBarrier<PIPE_V>();
            }
            Add(accI, accI, cOld, n * kStride);
        }
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(cg[baseC + static_cast<int64_t>(j * m)], accI[j * kStride], RowCopy(m, sizeof(int32_t)));
        }
    } else {
        if (t.alpha != 1.0f) {
            Muls(accF, accF, t.alpha, n * kStride);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBeta != 0) {
            if (t.beta == 1.0f) {
                Add(accF, accF, cOld, n * kStride);
            } else {
                Axpy(accF, cOld, t.beta, n * kStride);
            }
        }
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(cg[baseC + static_cast<int64_t>(j * m)], accF[j * kStride], RowCopy(m, sizeof(float)));
        }
    }
}

template <typename OutT>
__aicore__ inline void RunTinySquareIntBatch(
    GlobalTensor<int8_t>& ag, GlobalTensor<int8_t>& bg, GlobalTensor<OutT>& cg, int64_t batch, uint32_t m, uint32_t n,
    uint32_t k, LocalTensor<int8_t>& aRaw, LocalTensor<int8_t>& bRaw, LocalTensor<half>& aHalf, LocalTensor<float>& aF,
    LocalTensor<float>& accF, LocalTensor<int32_t>& accI, LocalTensor<OutT>& cOld,
    const GemmStridedBatchedExTilingData& t)
{
    constexpr uint32_t kStride = 32U;
    const int64_t baseC = batch * t.strideC;
    for (uint32_t p = 0; p < k; ++p) {
        DataCopyPad(
            aRaw[p * kStride], ag[batch * t.strideA + static_cast<int64_t>(p * m)], RowCopy(m, sizeof(int8_t)),
            MakePad<int8_t>());
    }
    DataCopyPad(bRaw, bg[batch * t.strideB], RowCopy(k * n, sizeof(int8_t)), MakePad<int8_t>());
    if (t.hasBeta != 0) {
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(
                cOld[j * kStride], cg[baseC + static_cast<int64_t>(j * m)], RowCopy(m, sizeof(OutT)), MakePad<OutT>());
        }
    }
    SyncPipe<HardEvent::MTE2_V>();
    SyncPipe<HardEvent::MTE2_S>();
    Cast(aHalf, aRaw, RoundMode::CAST_NONE, k * kStride);
    PipeBarrier<PIPE_V>();
    Cast(aF, aHalf, RoundMode::CAST_NONE, k * kStride);
    Duplicate(accF, 0.0f, n * kStride);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        auto aCol = aF[p * kStride];
        for (uint32_t j = 0; j < n; ++j) {
            const int32_t bv = static_cast<int32_t>(bRaw.GetValue(j * k + p));
            if (bv != 0) {
                Axpy(accF[j * kStride], aCol, static_cast<float>(bv), m);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    StoreTinySquareIntOut<OutT>(cg, baseC, m, n, accF, accI, cOld, t);
}

template <typename OutT>
__aicore__ inline void RunTinySquareInt(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    constexpr uint32_t kStride = 32U;
    TBuf<TPosition::VECCALC> aRawB;
    TBuf<TPosition::VECCALC> bRawB;
    TBuf<TPosition::VECCALC> aHalfB;
    TBuf<TPosition::VECCALC> aFB;
    TBuf<TPosition::VECCALC> accB;
    TBuf<TPosition::VECCALC> cOldB;
    pipe.InitBuffer(aRawB, 16U * kStride * sizeof(int8_t));
    pipe.InitBuffer(bRawB, 256U * sizeof(int8_t));
    pipe.InitBuffer(aHalfB, 16U * kStride * sizeof(half));
    pipe.InitBuffer(aFB, 16U * kStride * sizeof(float));
    pipe.InitBuffer(accB, 16U * kStride * sizeof(float));
    pipe.InitBuffer(cOldB, 16U * kStride * sizeof(float));
    auto aRaw = aRawB.Get<int8_t>();
    auto bRaw = bRawB.Get<int8_t>();
    auto aHalf = aHalfB.Get<half>();
    auto aF = aFB.Get<float>();
    auto accF = accB.Get<float>();
    auto accI = aFB.Get<int32_t>();
    auto cOld = cOldB.Get<OutT>();
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        RunTinySquareIntBatch<OutT>(ag, bg, cg, batch, m, n, k, aRaw, bRaw, aHalf, aF, accF, accI, cOld, t);
        SyncBatchMte3All(batch, t.batchCount);
    }
}

__aicore__ inline void RunTinyNKIntSmallMTask(
    GlobalTensor<int8_t>& ag, GlobalTensor<int8_t>& bg, GlobalTensor<int32_t>& cg, int64_t batch, uint32_t j,
    uint32_t m, uint32_t k, LocalTensor<int8_t>& aRaw, LocalTensor<int8_t>& bRaw, LocalTensor<half>& aHalf,
    LocalTensor<int32_t>& aInt, LocalTensor<int32_t>& acc, LocalTensor<int32_t>& tmp, LocalTensor<int32_t>& cRaw,
    const GemmStridedBatchedExTilingData& t)
{
    const int64_t baseC = batch * t.strideC + static_cast<int64_t>(j * m);
    DataCopyPad(aRaw, ag[batch * t.strideA], RowCopy(m * k, sizeof(int8_t)), MakePad<int8_t>());
    DataCopyPad(
        bRaw, bg[batch * t.strideB + static_cast<int64_t>(j * k)], RowCopy(k, sizeof(int8_t)), MakePad<int8_t>());
    if (t.hasBeta != 0) {
        DataCopyPad(cRaw, cg[baseC], RowCopy(m, sizeof(int32_t)), MakePad<int32_t>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    SyncPipe<HardEvent::MTE2_S>();
    Cast(aHalf, aRaw, RoundMode::CAST_NONE, m * k);
    PipeBarrier<PIPE_V>();
    Cast(aInt, aHalf, RoundMode::CAST_RINT, m * k);
    PipeBarrier<PIPE_V>();
    Duplicate(acc, static_cast<int32_t>(0), m);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        const int32_t bv = static_cast<int32_t>(bRaw.GetValue(p));
        if (bv != 0) {
            Muls(tmp, aInt[p * m], bv, m);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, tmp, m);
            PipeBarrier<PIPE_V>();
        }
    }
    StoreTinyMKChunkOut(cg, baseC, m, acc, cRaw, t);
}

__aicore__ inline void RunTinyNKIntSmallM(
    GlobalTensor<int8_t>& ag, GlobalTensor<int8_t>& bg, GlobalTensor<int32_t>& cg,
    const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    TBuf<TPosition::VECCALC> aRawB;
    TBuf<TPosition::VECCALC> bRawB;
    TBuf<TPosition::VECCALC> aHalfB;
    TBuf<TPosition::VECCALC> aIntB;
    TBuf<TPosition::VECCALC> accB;
    TBuf<TPosition::VECCALC> tmpB;
    TBuf<TPosition::VECCALC> cRawB;
    pipe.InitBuffer(aRawB, 1024U);
    pipe.InitBuffer(bRawB, 64U);
    pipe.InitBuffer(aHalfB, 2048U);
    pipe.InitBuffer(aIntB, 4096U);
    pipe.InitBuffer(accB, 256U);
    pipe.InitBuffer(tmpB, 256U);
    pipe.InitBuffer(cRawB, 256U);
    auto aRaw = aRawB.Get<int8_t>();
    auto bRaw = bRawB.Get<int8_t>();
    auto aHalf = aHalfB.Get<half>();
    auto aInt = aIntB.Get<int32_t>();
    auto acc = accB.Get<int32_t>();
    auto tmp = tmpB.Get<int32_t>();
    auto cRaw = cRawB.Get<int32_t>();
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    const uint64_t totalTasks = static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(n);
    for (uint64_t task = GetBlockIdx(); task < totalTasks; task += GetBlockNum()) {
        RunTinyNKIntSmallMTask(
            ag, bg, cg, static_cast<int64_t>(task / n), static_cast<uint32_t>(task % n), m, k, aRaw, bRaw, aHalf, aInt,
            acc, tmp, cRaw, t);
        if (task + GetBlockNum() < totalTasks) {
            SyncPipe<HardEvent::S_MTE2>();
        }
    }
}

__aicore__ inline void LoadTinyNKWideTile(
    GlobalTensor<int8_t>& ag, GlobalTensor<int32_t>& cg, int64_t baseA, int64_t baseC, uint32_t m, uint32_t n,
    uint32_t k, uint32_t row0, uint32_t rows, bool fast2D, LocalTensor<int8_t>& aRaw, LocalTensor<int32_t>& cMat,
    const GemmStridedBatchedExTilingData& t)
{
    constexpr uint32_t kRPad = 512U;
    if (fast2D) {
        const DataCopyExtParams aExt{static_cast<uint16_t>(k), rows, static_cast<uint32_t>(m - rows), 0U, 0U};
        DataCopyPad(aRaw, ag[baseA + row0], aExt, MakePad<int8_t>());
        if (t.hasBeta != 0) {
            const DataCopyExtParams cExt{
                static_cast<uint16_t>(n), rows * 4U, static_cast<uint32_t>((m - rows) * 4U), 0U, 0U};
            DataCopyPad(cMat, cg[baseC + row0], cExt, MakePad<int32_t>());
        }
        return;
    }
    for (uint32_t p = 0; p < k; ++p) {
        DataCopyPad(
            aRaw[p * kRPad], ag[baseA + static_cast<int64_t>(p) * m + row0], RowCopy(rows, sizeof(int8_t)),
            MakePad<int8_t>());
    }
    if (t.hasBeta != 0) {
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(
                cMat[j * kRPad], cg[baseC + static_cast<int64_t>(j) * m + row0], RowCopy(rows, sizeof(int32_t)),
                MakePad<int32_t>());
        }
    }
}

__aicore__ inline void ComputeAndStoreTinyNKWide(
    GlobalTensor<int32_t>& cg, int64_t baseC, uint32_t m, uint32_t n, uint32_t k, uint32_t row0, uint32_t rows,
    bool fast2D, const int32_t bMat[256], LocalTensor<int8_t>& aRaw, LocalTensor<half>& aHalf, LocalTensor<float>& aF,
    LocalTensor<float>& outF, LocalTensor<int32_t>& outMat, LocalTensor<int32_t>& cMat,
    const GemmStridedBatchedExTilingData& t)
{
    constexpr uint32_t kRPad = 512U;
    SyncPipe<HardEvent::MTE2_V>();
    Cast(aHalf, aRaw, RoundMode::CAST_NONE, k * kRPad);
    PipeBarrier<PIPE_V>();
    Cast(aF, aHalf, RoundMode::CAST_NONE, k * kRPad);
    Duplicate(outF, 0.0f, n * kRPad);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        auto aCol = aF[p * kRPad];
        for (uint32_t j = 0; j < n; ++j) {
            const int32_t bv = bMat[j * k + p];
            if (bv != 0) {
                Axpy(outF[j * kRPad], aCol, static_cast<float>(bv), rows);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    Cast(outMat, outF, RoundMode::CAST_RINT, n * kRPad);
    PipeBarrier<PIPE_V>();
    if (t.alphaInt != 1) {
        Muls(outMat, outMat, t.alphaInt, n * kRPad);
        PipeBarrier<PIPE_V>();
    }
    if (t.hasBeta != 0) {
        if (t.betaInt != 1) {
            Muls(cMat, cMat, t.betaInt, n * kRPad);
            PipeBarrier<PIPE_V>();
        }
        Add(outMat, outMat, cMat, n * kRPad);
    }
    SyncPipe<HardEvent::V_MTE3>();
    if (fast2D) {
        const DataCopyExtParams sExt{
            static_cast<uint16_t>(n), rows * 4U, 0U, static_cast<uint32_t>((m - rows) * 4U), 0U};
        DataCopyPad(cg[baseC + row0], outMat, sExt);
    } else {
        for (uint32_t j = 0; j < n; ++j) {
            DataCopyPad(
                cg[baseC + static_cast<int64_t>(j) * m + row0], outMat[j * kRPad], RowCopy(rows, sizeof(int32_t)));
        }
    }
}

__aicore__ inline void LoadTinyNKWideB(
    GlobalTensor<int8_t>& bg, LocalTensor<int8_t>& bRaw, int64_t baseB, uint32_t nk, int32_t bMat[256])
{
    DataCopyPad(bRaw, bg[baseB], RowCopy(nk, sizeof(int8_t)), MakePad<int8_t>());
    SyncPipe<HardEvent::MTE2_S>();
    for (uint32_t idx = 0; idx < nk; ++idx) {
        bMat[idx] = static_cast<int32_t>(bRaw.GetValue(idx));
    }
    SyncPipe<HardEvent::S_MTE2>();
}

__aicore__ inline void RunTinyNKIntWide(
    GlobalTensor<int8_t>& ag, GlobalTensor<int8_t>& bg, GlobalTensor<int32_t>& cg,
    const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    constexpr uint32_t kRPad = 512U;
    TBuf<TPosition::VECCALC> aRawB;
    TBuf<TPosition::VECCALC> bRawB;
    TBuf<TPosition::VECCALC> aHalfB;
    TBuf<TPosition::VECCALC> aFB;
    TBuf<TPosition::VECCALC> outFB;
    TBuf<TPosition::VECCALC> cMatB;
    pipe.InitBuffer(aRawB, 16U * kRPad * sizeof(int8_t));
    pipe.InitBuffer(bRawB, 256U * sizeof(int8_t));
    pipe.InitBuffer(aHalfB, 16U * kRPad * sizeof(half));
    pipe.InitBuffer(aFB, 16U * kRPad * sizeof(float));
    pipe.InitBuffer(outFB, 16U * kRPad * sizeof(float));
    pipe.InitBuffer(cMatB, 16U * kRPad * sizeof(int32_t));
    auto aRaw = aRawB.Get<int8_t>();
    auto bRaw = bRawB.Get<int8_t>();
    auto aHalf = aHalfB.Get<half>();
    auto aF = aFB.Get<float>();
    auto outF = outFB.Get<float>();
    auto outMat = aFB.Get<int32_t>();
    auto cMat = cMatB.Get<int32_t>();
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    int32_t bMat[256];
    uint64_t prevBatch = 0xFFFFFFFFFFFFFFFFULL;
    const uint64_t spatial = static_cast<uint64_t>(t.mBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t row0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseM);
        const uint32_t rows = MinU32(static_cast<uint32_t>(t.baseM), m - row0);
        if (batch != prevBatch) {
            LoadTinyNKWideB(bg, bRaw, static_cast<int64_t>(batch) * t.strideB, k * n, bMat);
            prevBatch = batch;
        }
        const bool fast2D = (rows == kRPad) && (static_cast<uint64_t>(m - rows) * 4ULL <= 0xFFFFFFFFULL);
        LoadTinyNKWideTile(
            ag, cg, static_cast<int64_t>(batch) * t.strideA, static_cast<int64_t>(batch) * t.strideC, m, n, k, row0,
            rows, fast2D, aRaw, cMat, t);
        ComputeAndStoreTinyNKWide(
            cg, static_cast<int64_t>(batch) * t.strideC, m, n, k, row0, rows, fast2D, bMat, aRaw, aHalf, aF, outF,
            outMat, cMat, t);
        if (task + GetBlockNum() < t.totalTasks) {
            SyncPipe<HardEvent::MTE3_MTE2>();
            SyncPipe<HardEvent::MTE3_V>();
        }
    }
}

__aicore__ inline void RunTinyNKInt(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<int32_t> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c));
    if (t.logicalM < 64) {
        RunTinyNKIntSmallM(ag, bg, cg, t, pipe);
        return;
    }
    RunTinyNKIntWide(ag, bg, cg, t, pipe);
}

struct TinyC32Bufs {
    static constexpr uint32_t kCap = 256U;
    TBuf<TPosition::VECCALC> aStB;
    TBuf<TPosition::VECCALC> bStB;
    TBuf<TPosition::VECCALC> cStB;
    TBuf<TPosition::VECCALC> aRB;
    TBuf<TPosition::VECCALC> aIB;
    TBuf<TPosition::VECCALC> cCombB;
    TBuf<TPosition::VECCALC> t1B;
    TBuf<TPosition::VECCALC> t2B;
    TBuf<TPosition::VECCALC> ixDB;
    TBuf<TPosition::VECCALC> ixIB;

    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(aStB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(bStB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(cStB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(aRB, kCap * sizeof(float));
        pipe.InitBuffer(aIB, kCap * sizeof(float));
        pipe.InitBuffer(cCombB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(t1B, kCap * sizeof(float));
        pipe.InitBuffer(t2B, kCap * sizeof(float));
        pipe.InitBuffer(ixDB, kCap * sizeof(uint32_t));
        pipe.InitBuffer(ixIB, 2U * kCap * sizeof(uint32_t));
    }
};

__aicore__ inline void ScaleComplexBetaVec(
    LocalTensor<float>& cR, LocalTensor<float>& cI, LocalTensor<float>& t1, LocalTensor<float>& t2, uint32_t cnt,
    const GemmStridedBatchedExTilingData& t)
{
    if (t.beta == 1.0f && t.betaImag == 0.0f) {
        return;
    }
    Muls(t1, cR, t.beta, cnt);
    Muls(t2, cI, t.betaImag, cnt);
    PipeBarrier<PIPE_V>();
    Sub(t1, t1, t2, cnt);
    Muls(t2, cR, t.betaImag, cnt);
    Muls(cI, cI, t.beta, cnt);
    PipeBarrier<PIPE_V>();
    Add(cI, cI, t2, cnt);
    Adds(cR, t1, 0.0f, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void AddComplexBetaFromStage(
    LocalTensor<float>& cR, LocalTensor<float>& cI, LocalTensor<float>& cSt, LocalTensor<float>& tmp1,
    LocalTensor<float>& tmp2, LocalTensor<float>& w1, LocalTensor<float>& w2, LocalTensor<uint32_t>& ixD, uint32_t cnt,
    const GemmStridedBatchedExTilingData& t)
{
    Gather(tmp1, cSt, ixD, 0, cnt);
    Gather(tmp2, cSt, ixD, 4, cnt);
    PipeBarrier<PIPE_V>();
    if (t.beta == 1.0f && t.betaImag == 0.0f) {
        Add(cR, cR, tmp1, cnt);
        Add(cI, cI, tmp2, cnt);
        return;
    }
    Muls(w1, tmp1, t.beta, cnt);
    Muls(w2, tmp2, t.betaImag, cnt);
    PipeBarrier<PIPE_V>();
    Sub(w1, w1, w2, cnt);
    PipeBarrier<PIPE_V>();
    Add(cR, cR, w1, cnt);
    Muls(w1, tmp1, t.betaImag, cnt);
    Muls(w2, tmp2, t.beta, cnt);
    PipeBarrier<PIPE_V>();
    Add(w1, w1, w2, cnt);
    PipeBarrier<PIPE_V>();
    Add(cI, cI, w1, cnt);
}

__aicore__ inline void InitTinyC32M58Indices(
    LocalTensor<int32_t>& ixDi, LocalTensor<int32_t>& ixIi, LocalTensor<int32_t>& ixAriI, LocalTensor<int32_t>& ixLoI,
    uint32_t n8, uint32_t iLen8, uint32_t k16)
{
    for (uint32_t i = 0; i < 8U; ++i) {
        ixDi.SetValue(i, static_cast<int32_t>(i * 8U));
        ixAriI.SetValue(i, static_cast<int32_t>(i * 8U));
        ixAriI.SetValue(8U + i, static_cast<int32_t>(i * 8U + 4U));
        ixLoI.SetValue(i, static_cast<int32_t>(i * 4U));
    }
    for (uint32_t i = 0; i < 4U; ++i) {
        ixIi.SetValue(2U * i, static_cast<int32_t>(i * 4U));
        ixIi.SetValue(2U * i + 1U, static_cast<int32_t>((TinyC32Bufs::kCap + i) * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    for (uint32_t len = 8U; len < n8 || len < iLen8 || len < k16; len <<= 1U) {
        if (len < n8) {
            Adds(ixDi[len], ixDi, static_cast<int32_t>(len * 8U), MinU32(len, n8 - len));
            Adds(ixLoI[len], ixLoI, static_cast<int32_t>((len >> 3U) * 64U), MinU32(len, n8 - len));
        }
        if (len < iLen8) {
            Adds(ixIi[len], ixIi, static_cast<int32_t>((len >> 1U) * 4U), MinU32(len, iLen8 - len));
        }
        if (len >= 16U && len < k16) {
            Adds(ixAriI[len], ixAriI, static_cast<int32_t>((len >> 4U) * 64U), MinU32(len, k16 - len));
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void AccumTinyC32M58KLoop(
    uint32_t n, uint32_t k, LocalTensor<float>& aRiVec, LocalTensor<float>& bSt, LocalTensor<float>& accA,
    LocalTensor<float>& accB, const GemmStridedBatchedExTilingData& t)
{
    const bool alphaOne = (t.alpha == 1.0f && t.alphaImag == 0.0f);
    Duplicate(accA, 0.0f, n * 16U);
    Duplicate(accB, 0.0f, n * 16U);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        auto aVec = aRiVec[p * 16U];
        for (uint32_t j = 0; j < n; ++j) {
            const float br = bSt.GetValue(2U * (j * k + p));
            const float bi = bSt.GetValue(2U * (j * k + p) + 1U);
            const float tr = alphaOne ? br : (t.alpha * br - t.alphaImag * bi);
            const float ti = alphaOne ? bi : (t.alpha * bi + t.alphaImag * br);
            Axpy(accA[j * 16U], aVec, tr, 16U);
            Axpy(accB[j * 16U], aVec, ti, 16U);
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RunTinyC32M58Batch(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, TinyC32Bufs& b,
    LocalTensor<uint32_t>& ixAri, LocalTensor<uint32_t>& ixLo, const DataCopyExtParams& aExt,
    const DataCopyExtParams& cExt, int64_t batch, uint32_t n, uint32_t k, const GemmStridedBatchedExTilingData& t)
{
    auto aSt = b.aStB.Get<float>();
    auto bSt = b.bStB.Get<float>();
    auto cSt = b.cStB.Get<float>();
    auto aRiVec = b.aRB.Get<float>();
    auto accA = b.aIB.Get<float>();
    auto accB = b.t1B.Get<float>();
    auto cComb = b.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyC32Bufs::kCap];
    auto ixD = b.ixDB.Get<uint32_t>();
    auto ixI = b.ixIB.Get<uint32_t>();
    const uint32_t n8 = n * 8U;
    DataCopyPad(aSt, agF[2 * batch * t.strideA], aExt, MakePad<float>());
    DataCopyPad(bSt, bgF[2 * batch * t.strideB], RowCopy(2U * k * n, sizeof(float)), MakePad<float>());
    if (t.hasBeta != 0) {
        DataCopyPad(cSt, cgF[2 * batch * t.strideC], cExt, MakePad<float>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    SyncPipe<HardEvent::MTE2_S>();
    Gather(aRiVec, aSt, ixAri, 0, k * 16U);
    AccumTinyC32M58KLoop(n, k, aRiVec, bSt, accA, accB, t);
    auto tmp1 = aSt;
    auto tmp2 = aSt[TinyC32Bufs::kCap];
    Gather(cR, accA, ixLo, 0, n8);
    Gather(tmp1, accB, ixLo, 32, n8);
    Gather(cI, accB, ixLo, 0, n8);
    Gather(tmp2, accA, ixLo, 32, n8);
    PipeBarrier<PIPE_V>();
    Sub(cR, cR, tmp1, n8);
    Add(cI, cI, tmp2, n8);
    if (t.hasBeta != 0) {
        AddComplexBetaFromStage(cR, cI, cSt, tmp1, tmp2, accA, accB, ixD, n8, t);
    }
    PipeBarrier<PIPE_V>();
    Gather(cSt, cComb, ixI, 0, 2U * n8);
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cgF[2 * batch * t.strideC], cSt, cExt);
}

__aicore__ inline void RunTinyC32M58(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, TinyC32Bufs& b,
    const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    TBuf<TPosition::VECCALC> ixAriB;
    TBuf<TPosition::VECCALC> ixLoB;
    pipe.InitBuffer(ixAriB, TinyC32Bufs::kCap * sizeof(uint32_t));
    pipe.InitBuffer(ixLoB, TinyC32Bufs::kCap * sizeof(uint32_t));
    auto ixDi = b.ixDB.Get<int32_t>();
    auto ixIi = b.ixIB.Get<int32_t>();
    auto ixAriI = ixAriB.Get<int32_t>();
    auto ixLoI = ixLoB.Get<int32_t>();
    InitTinyC32M58Indices(ixDi, ixIi, ixAriI, ixLoI, n * 8U, 16U * n, k * 16U);
    auto ixAri = ixAriB.Get<uint32_t>();
    auto ixLo = ixLoB.Get<uint32_t>();
    const DataCopyExtParams aExt{static_cast<uint16_t>(k), 2U * m * 4U, 0U, 0U, 0U};
    const DataCopyExtParams cExt{static_cast<uint16_t>(n), 2U * m * 4U, 0U, 0U, 0U};
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        RunTinyC32M58Batch(agF, bgF, cgF, b, ixAri, ixLo, aExt, cExt, batch, n, k, t);
        SyncBatchMte3All(batch, t.batchCount);
    }
}

__aicore__ inline void RunTinyC32DualAccumLoop(
    uint32_t m, uint32_t n, uint32_t k, uint32_t stride, bool alphaOne, LocalTensor<float>& aR, LocalTensor<float>& aI,
    LocalTensor<float>& bSt, LocalTensor<float>& cR, LocalTensor<float>& cI, LocalTensor<float>& t1,
    LocalTensor<float>& t2, const GemmStridedBatchedExTilingData& t)
{
    Duplicate(t1, 0.0f, n * stride);
    Duplicate(t2, 0.0f, n * stride);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        auto aRc = aR[p * stride];
        auto aIc = aI[p * stride];
        for (uint32_t j = 0; j < n; ++j) {
            const float br = bSt.GetValue(2U * (j * k + p));
            const float bi = bSt.GetValue(2U * (j * k + p) + 1U);
            const float tr = alphaOne ? br : (t.alpha * br - t.alphaImag * bi);
            const float ti = alphaOne ? bi : (t.alpha * bi + t.alphaImag * br);
            Axpy(cR[j * stride], aRc, tr, m);
            Axpy(cI[j * stride], aRc, ti, m);
            Axpy(t1[j * stride], aIc, -ti, m);
            Axpy(t2[j * stride], aIc, tr, m);
        }
        PipeBarrier<PIPE_V>();
    }
    Add(cR, cR, t1, n * stride);
    Add(cI, cI, t2, n * stride);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void InitTinyC32GenericIndices(
    LocalTensor<int32_t>& ixDi, LocalTensor<int32_t>& ixIi, uint32_t m, uint32_t n, uint32_t k)
{
    constexpr uint32_t kStride = 16U;
    const uint32_t maxKN = (k > n) ? k : n;
    Duplicate(ixDi, static_cast<int32_t>(0), maxKN * kStride);
    SyncPipe<HardEvent::V_S>();
    for (uint32_t col = 0; col < maxKN; ++col) {
        for (uint32_t i = 0; i < m; ++i) {
            ixDi.SetValue(col * kStride + i, static_cast<int32_t>((col * m + i) * 8U));
        }
    }
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t dst = j * m + i;
            const uint32_t src = j * kStride + i;
            ixIi.SetValue(2U * dst, static_cast<int32_t>(src * 4U));
            ixIi.SetValue(2U * dst + 1U, static_cast<int32_t>((TinyC32Bufs::kCap + src) * 4U));
        }
    }
    SyncPipe<HardEvent::S_V>();
}

__aicore__ inline void RunTinyC32BatchedCommon(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, TinyC32Bufs& buf, uint32_t m,
    uint32_t n, uint32_t k, const GemmStridedBatchedExTilingData& t)
{
    auto aSt = buf.aStB.Get<float>();
    auto bSt = buf.bStB.Get<float>();
    auto cSt = buf.cStB.Get<float>();
    auto aR = buf.aRB.Get<float>();
    auto aI = buf.aIB.Get<float>();
    auto cComb = buf.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyC32Bufs::kCap];
    auto t1 = buf.t1B.Get<float>();
    auto t2 = buf.t2B.Get<float>();
    auto ixD = buf.ixDB.Get<uint32_t>();
    auto ixI = buf.ixIB.Get<uint32_t>();
    const bool alphaOne = (t.alpha == 1.0f && t.alphaImag == 0.0f);
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        DataCopyPad(aSt, agF[2 * batch * t.strideA], RowCopy(2U * m * k, sizeof(float)), MakePad<float>());
        DataCopyPad(bSt, bgF[2 * batch * t.strideB], RowCopy(2U * k * n, sizeof(float)), MakePad<float>());
        if (t.hasBeta != 0) {
            DataCopyPad(cSt, cgF[2 * batch * t.strideC], RowCopy(2U * m * n, sizeof(float)), MakePad<float>());
        }
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::MTE2_S>();
        Gather(aR, aSt, ixD, 0, k * 16U);
        Gather(aI, aSt, ixD, 4, k * 16U);
        if (t.hasBeta == 0) {
            Duplicate(cR, 0.0f, n * 16U);
            Duplicate(cI, 0.0f, n * 16U);
        } else {
            Gather(cR, cSt, ixD, 0, n * 16U);
            Gather(cI, cSt, ixD, 4, n * 16U);
            PipeBarrier<PIPE_V>();
            ScaleComplexBetaVec(cR, cI, t1, t2, n * 16U, t);
        }
        RunTinyC32DualAccumLoop(m, n, k, 16U, alphaOne, aR, aI, bSt, cR, cI, t1, t2, t);
        Gather(cSt, cComb, ixI, 0, 2U * m * n);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cgF[2 * batch * t.strideC], cSt, RowCopy(2U * m * n, sizeof(float)));
        SyncBatchMte3All(batch, t.batchCount);
    }
}

__aicore__ inline void RunTinySquareComplex(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    TinyC32Bufs buf;
    buf.Init(pipe);
    GlobalTensor<float> agF;
    GlobalTensor<float> bgF;
    GlobalTensor<float> cgF;
    agF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    if (m >= 5U && m <= 8U) {
        RunTinyC32M58(agF, bgF, cgF, buf, t, pipe);
        return;
    }
    auto ixDi = buf.ixDB.Get<int32_t>();
    auto ixIi = buf.ixIB.Get<int32_t>();
    InitTinyC32GenericIndices(ixDi, ixIi, m, n, k);
    RunTinyC32BatchedCommon(agF, bgF, cgF, buf, m, n, k, t);
}

__aicore__ inline void AccumTinyAlignedC32Col(
    uint32_t k, LocalTensor<float>& aR, LocalTensor<float>& aI, LocalTensor<float>& bSt, LocalTensor<float>& cR,
    LocalTensor<float>& cI, const GemmStridedBatchedExTilingData& t)
{
    for (uint32_t p = 0; p < k; ++p) {
        const float br = bSt.GetValue(2U * p);
        const float bi = bSt.GetValue(2U * p + 1U);
        const float tr = t.alpha * br - t.alphaImag * bi;
        const float ti = t.alpha * bi + t.alphaImag * br;
        Axpy(cR, aR[p * 16U], tr, 16U);
        Axpy(cI, aR[p * 16U], ti, 16U);
        PipeBarrier<PIPE_V>();
        Axpy(cR, aI[p * 16U], -ti, 16U);
        Axpy(cI, aI[p * 16U], tr, 16U);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RunTinyAlignedComplexB1(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, TinyC32Bufs& b, uint32_t k,
    const GemmStridedBatchedExTilingData& t)
{
    auto aSt = b.aStB.Get<float>();
    auto bSt = b.bStB.Get<float>();
    auto cSt = b.cStB.Get<float>();
    auto aR = b.aRB.Get<float>();
    auto aI = b.aIB.Get<float>();
    auto cComb = b.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyC32Bufs::kCap];
    auto t1 = b.t1B.Get<float>();
    auto t2 = b.t2B.Get<float>();
    auto ixD = b.ixDB.Get<uint32_t>();
    auto ixI = b.ixIB.Get<uint32_t>();
    const uint32_t mk = 16U * k;
    for (uint32_t j = GetBlockIdx(); j < 16U; j += GetBlockNum()) {
        DataCopyPad(aSt, agF[0], RowCopy(2U * mk, sizeof(float)), MakePad<float>());
        DataCopyPad(bSt, bgF[2U * j * k], RowCopy(2U * k, sizeof(float)), MakePad<float>());
        if (t.hasBeta != 0) {
            DataCopyPad(cSt, cgF[2U * j * 16U], RowCopy(32U, sizeof(float)), MakePad<float>());
        }
        SyncPipe<HardEvent::MTE2_V>();
        SyncPipe<HardEvent::MTE2_S>();
        Gather(aR, aSt, ixD, 0, mk);
        Gather(aI, aSt, ixD, 4, mk);
        if (t.hasBeta == 0) {
            Duplicate(cR, 0.0f, 16U);
            Duplicate(cI, 0.0f, 16U);
        } else {
            Gather(cR, cSt, ixD, 0, 16U);
            Gather(cI, cSt, ixD, 4, 16U);
            PipeBarrier<PIPE_V>();
            ScaleComplexBetaVec(cR, cI, t1, t2, 16U, t);
        }
        PipeBarrier<PIPE_V>();
        AccumTinyAlignedC32Col(k, aR, aI, bSt, cR, cI, t);
        Gather(cSt, cComb, ixI, 0, 32U);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cgF[2U * j * 16U], cSt, RowCopy(32U, sizeof(float)));
        SyncBatchMte3All(static_cast<int64_t>(j), 16);
    }
}

__aicore__ inline void RunTinyAlignedComplex(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    TinyC32Bufs buf;
    buf.Init(pipe);
    auto ixDi = buf.ixDB.Get<int32_t>();
    auto ixIi = buf.ixIB.Get<int32_t>();
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    const uint32_t iLen = (t.batchCount == 1) ? 32U : 512U;
    const uint32_t dLen = (t.batchCount == 1) ? (16U * k) : 256U;
    for (uint32_t i = 0; i < 8U; ++i) {
        ixDi.SetValue(i, static_cast<int32_t>(i * 8U));
    }
    for (uint32_t i = 0; i < 4U; ++i) {
        ixIi.SetValue(2U * i, static_cast<int32_t>(i * 4U));
        ixIi.SetValue(2U * i + 1U, static_cast<int32_t>((TinyC32Bufs::kCap + i) * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    for (uint32_t len = 8U; len < dLen || len < iLen; len <<= 1U) {
        if (len < dLen) {
            Adds(ixDi[len], ixDi, static_cast<int32_t>(len * 8U), MinU32(len, dLen - len));
        }
        if (len < iLen) {
            Adds(ixIi[len], ixIi, static_cast<int32_t>((len >> 1U) * 4U), MinU32(len, iLen - len));
        }
        PipeBarrier<PIPE_V>();
    }
    GlobalTensor<float> agF;
    GlobalTensor<float> bgF;
    GlobalTensor<float> cgF;
    agF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    if (t.batchCount == 1) {
        RunTinyAlignedComplexB1(agF, bgF, cgF, buf, k, t);
        return;
    }
    RunTinyC32BatchedCommon(agF, bgF, cgF, buf, 16U, 16U, k, t);
}

struct TinyI8F32Bufs {
    TBuf<TPosition::VECCALC> aRawB;
    TBuf<TPosition::VECCALC> bRawB;
    TBuf<TPosition::VECCALC> aHalfB;
    TBuf<TPosition::VECCALC> bHalfB;
    TBuf<TPosition::VECCALC> aFB;
    TBuf<TPosition::VECCALC> bFB;
    TBuf<TPosition::VECCALC> bTB;
    TBuf<TPosition::VECCALC> bAll8B;
    TBuf<TPosition::VECCALC> prod0B;
    TBuf<TPosition::VECCALC> prod1B;
    TBuf<TPosition::VECCALC> accB;
    TBuf<TPosition::VECCALC> cOldB;
    TBuf<TPosition::VECCALC> ixTrB;

    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(aRawB, 256U);
        pipe.InitBuffer(bRawB, 256U);
        pipe.InitBuffer(aHalfB, 512U);
        pipe.InitBuffer(bHalfB, 512U);
        pipe.InitBuffer(aFB, 1024U);
        pipe.InitBuffer(bFB, 1024U);
        pipe.InitBuffer(bTB, 1024U);
        pipe.InitBuffer(bAll8B, 8192U);
        pipe.InitBuffer(prod0B, 1024U);
        pipe.InitBuffer(prod1B, 1024U);
        pipe.InitBuffer(accB, 1024U);
        pipe.InitBuffer(cOldB, 1024U);
        pipe.InitBuffer(ixTrB, 1024U);
    }
};

__aicore__ inline void RunTinyI8F32Batch(
    GlobalTensor<float>& cg, int64_t batch, uint32_t k, TinyI8F32Bufs& b, const GemmStridedBatchedExTilingData& t)
{
    const uint32_t mk = 16U * k;
    const BinaryRepeatParams kBcast{1, 1, 0, 2, 0, 1};
    auto aRaw = b.aRawB.Get<int8_t>();
    auto bRaw = b.bRawB.Get<int8_t>();
    auto aHalf = b.aHalfB.Get<half>();
    auto bHalf = b.bHalfB.Get<half>();
    auto aF = b.aFB.Get<float>();
    auto bF = b.bFB.Get<float>();
    auto bT = b.bTB.Get<float>();
    auto bAll8 = b.bAll8B.Get<float>();
    auto prod0 = b.prod0B.Get<float>();
    auto prod1 = b.prod1B.Get<float>();
    auto accF = b.accB.Get<float>();
    auto cOld = b.cOldB.Get<float>();
    auto ixTr = b.ixTrB.Get<uint32_t>();
    SyncPipe<HardEvent::MTE2_V>();
    Cast(aHalf, aRaw, RoundMode::CAST_NONE, mk);
    Cast(bHalf, bRaw, RoundMode::CAST_NONE, mk);
    PipeBarrier<PIPE_V>();
    Cast(aF, aHalf, RoundMode::CAST_NONE, mk);
    Cast(bF, bHalf, RoundMode::CAST_NONE, mk);
    PipeBarrier<PIPE_V>();
    Gather(bT, bF, ixTr, 0, mk);
    PipeBarrier<PIPE_V>();
    Brcb(bAll8, bT, static_cast<uint8_t>(2U * k), {1, 8});
    PipeBarrier<PIPE_V>();
    Mul(accF, aF[0], bAll8[0], 16U, 16U, kBcast);
    for (uint32_t p = 1U; p < k; ++p) {
        auto& prod = ((p & 1U) != 0U) ? prod1 : prod0;
        Mul(prod, aF[p * 16U], bAll8[p * 128U], 16U, 16U, kBcast);
        PipeBarrier<PIPE_V>();
        Add(accF, accF, prod, 256U);
    }
    PipeBarrier<PIPE_V>();
    if (t.alpha != 1.0f) {
        Muls(accF, accF, t.alpha, 256U);
        PipeBarrier<PIPE_V>();
    }
    if (t.hasBeta != 0) {
        if (t.beta == 1.0f) {
            Add(accF, accF, cOld, 256U);
        } else {
            Axpy(accF, cOld, t.beta, 256U);
        }
    }
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cg[batch * t.strideC], accF, RowCopy(256U, sizeof(float)));
}

__aicore__ inline void RunTinyI8F32Vec256(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    TinyI8F32Bufs buf;
    buf.Init(pipe);
    auto aRaw = buf.aRawB.Get<int8_t>();
    auto bRaw = buf.bRawB.Get<int8_t>();
    auto cOld = buf.cOldB.Get<float>();
    auto ixTrI = buf.ixTrB.Get<int32_t>();
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    const uint32_t mk = 16U * k;
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<float> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    const int64_t batch0 = GetBlockIdx();
    if (batch0 < t.batchCount) {
        DataCopyPad(aRaw, ag[batch0 * t.strideA], RowCopy(mk, sizeof(int8_t)), MakePad<int8_t>());
        DataCopyPad(bRaw, bg[batch0 * t.strideB], RowCopy(mk, sizeof(int8_t)), MakePad<int8_t>());
        if (t.hasBeta != 0) {
            DataCopyPad(cOld, cg[batch0 * t.strideC], RowCopy(256U, sizeof(float)), MakePad<float>());
        }
    }
    for (uint32_t j = 0; j < 16U; ++j) {
        ixTrI.SetValue(j, static_cast<int32_t>(j * k * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    PipeBarrier<PIPE_V>();
    for (uint32_t len = 16U; len < mk; len <<= 1U) {
        Adds(ixTrI[len], ixTrI, static_cast<int32_t>((len >> 4U) * 4U), MinU32(len, mk - len));
        PipeBarrier<PIPE_V>();
    }
    for (int64_t batch = batch0; batch < t.batchCount; batch += GetBlockNum()) {
        if (batch != batch0) {
            DataCopyPad(aRaw, ag[batch * t.strideA], RowCopy(mk, sizeof(int8_t)), MakePad<int8_t>());
            DataCopyPad(bRaw, bg[batch * t.strideB], RowCopy(mk, sizeof(int8_t)), MakePad<int8_t>());
            if (t.hasBeta != 0) {
                DataCopyPad(cOld, cg[batch * t.strideC], RowCopy(256U, sizeof(float)), MakePad<float>());
            }
        }
        RunTinyI8F32Batch(cg, batch, k, buf, t);
        if (batch + GetBlockNum() < t.batchCount) {
            SyncPipe<HardEvent::MTE3_MTE2>();
            SyncPipe<HardEvent::MTE3_V>();
        }
    }
}

struct TinyPairC32Bufs {
    static constexpr uint32_t kCap = 256U;
    TBuf<TPosition::VECCALC> aStB;
    TBuf<TPosition::VECCALC> bStB;
    TBuf<TPosition::VECCALC> cStB;
    TBuf<TPosition::VECCALC> aRB;
    TBuf<TPosition::VECCALC> aIB;
    TBuf<TPosition::VECCALC> bTrRB;
    TBuf<TPosition::VECCALC> bTrIB;
    TBuf<TPosition::VECCALC> bRAll8B;
    TBuf<TPosition::VECCALC> bIAll8B;
    TBuf<TPosition::VECCALC> cCombB;
    TBuf<TPosition::VECCALC> cR1B;
    TBuf<TPosition::VECCALC> cI1B;
    TBuf<TPosition::VECCALC> tmp[8];
    TBuf<TPosition::VECCALC> ixDB;
    TBuf<TPosition::VECCALC> ixIB;
    TBuf<TPosition::VECCALC> ixTrB;

    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(aStB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(bStB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(cStB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(aRB, kCap * sizeof(float));
        pipe.InitBuffer(aIB, kCap * sizeof(float));
        pipe.InitBuffer(bTrRB, kCap * sizeof(float));
        pipe.InitBuffer(bTrIB, kCap * sizeof(float));
        pipe.InitBuffer(bRAll8B, 8U * kCap * sizeof(float));
        pipe.InitBuffer(bIAll8B, 8U * kCap * sizeof(float));
        pipe.InitBuffer(cCombB, 2U * kCap * sizeof(float));
        pipe.InitBuffer(cR1B, kCap * sizeof(float));
        pipe.InitBuffer(cI1B, kCap * sizeof(float));
        for (int32_t i = 0; i < 8; ++i) {
            pipe.InitBuffer(tmp[i], kCap * sizeof(float));
        }
        pipe.InitBuffer(ixDB, kCap * sizeof(uint32_t));
        pipe.InitBuffer(ixIB, 2U * kCap * sizeof(uint32_t));
        pipe.InitBuffer(ixTrB, kCap * sizeof(uint32_t));
    }
};

__aicore__ inline void InitTinyPairC32Indices(TinyPairC32Bufs& b, uint32_t k)
{
    auto ixDi = b.ixDB.Get<int32_t>();
    auto ixIi = b.ixIB.Get<int32_t>();
    auto ixTrI = b.ixTrB.Get<int32_t>();
    const uint32_t mk = 16U * k;
    for (uint32_t i = 0; i < 8U; ++i) {
        ixDi.SetValue(i, static_cast<int32_t>(i * 8U));
    }
    for (uint32_t j = 0; j < 16U; ++j) {
        ixTrI.SetValue(j, static_cast<int32_t>(j * k * 8U));
    }
    for (uint32_t i = 0; i < 4U; ++i) {
        ixIi.SetValue(2U * i, static_cast<int32_t>(i * 4U));
        ixIi.SetValue(2U * i + 1U, static_cast<int32_t>((TinyPairC32Bufs::kCap + i) * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    PipeBarrier<PIPE_V>();
    for (uint32_t len = 8U; len < 512U; len <<= 1U) {
        if (len < 256U) {
            Adds(ixDi[len], ixDi, static_cast<int32_t>(len * 8U), len);
        }
        if (len >= 16U && len < mk) {
            Adds(ixTrI[len], ixTrI, static_cast<int32_t>((len >> 4U) * 8U), MinU32(len, mk - len));
        }
        Adds(ixIi[len], ixIi, static_cast<int32_t>((len >> 1U) * 4U), len);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RunTinyPairC32OddTail(TinyPairC32Bufs& b, uint32_t p)
{
    const BinaryRepeatParams kBcast{1, 1, 0, 2, 0, 1};
    auto aR = b.aRB.Get<float>();
    auto aI = b.aIB.Get<float>();
    auto bRAll8 = b.bRAll8B.Get<float>();
    auto bIAll8 = b.bIAll8B.Get<float>();
    auto cComb = b.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyPairC32Bufs::kCap];
    auto t1 = b.tmp[0].Get<float>();
    auto t2 = b.tmp[1].Get<float>();
    auto t3 = b.tmp[2].Get<float>();
    auto t4 = b.tmp[3].Get<float>();
    Mul(t1, aR[p * 16U], bRAll8[p * 128U], 16U, 16U, kBcast);
    Mul(t2, aI[p * 16U], bIAll8[p * 128U], 16U, 16U, kBcast);
    Mul(t3, aR[p * 16U], bIAll8[p * 128U], 16U, 16U, kBcast);
    Mul(t4, aI[p * 16U], bRAll8[p * 128U], 16U, 16U, kBcast);
    PipeBarrier<PIPE_V>();
    Sub(t1, t1, t2, 256U);
    Add(t3, t3, t4, 256U);
    PipeBarrier<PIPE_V>();
    Add(cR, cR, t1, 256U);
    Add(cI, cI, t3, 256U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RunTinyPairC32Step2(TinyPairC32Bufs& b, uint32_t p)
{
    const BinaryRepeatParams kBcast{1, 1, 0, 2, 0, 1};
    auto aR = b.aRB.Get<float>();
    auto aI = b.aIB.Get<float>();
    auto bRAll8 = b.bRAll8B.Get<float>();
    auto bIAll8 = b.bIAll8B.Get<float>();
    auto cComb = b.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyPairC32Bufs::kCap];
    auto cR1 = b.cR1B.Get<float>();
    auto cI1 = b.cI1B.Get<float>();
    auto t1 = b.tmp[0].Get<float>();
    auto t2 = b.tmp[1].Get<float>();
    auto t3 = b.tmp[2].Get<float>();
    auto t4 = b.tmp[3].Get<float>();
    auto u1 = b.tmp[4].Get<float>();
    auto u2 = b.tmp[5].Get<float>();
    auto u3 = b.tmp[6].Get<float>();
    auto u4 = b.tmp[7].Get<float>();
    Mul(t1, aR[p * 16U], bRAll8[p * 128U], 16U, 16U, kBcast);
    Mul(t2, aI[p * 16U], bIAll8[p * 128U], 16U, 16U, kBcast);
    Mul(t3, aR[p * 16U], bIAll8[p * 128U], 16U, 16U, kBcast);
    Mul(t4, aI[p * 16U], bRAll8[p * 128U], 16U, 16U, kBcast);
    Mul(u1, aR[(p + 1U) * 16U], bRAll8[(p + 1U) * 128U], 16U, 16U, kBcast);
    Mul(u2, aI[(p + 1U) * 16U], bIAll8[(p + 1U) * 128U], 16U, 16U, kBcast);
    Mul(u3, aR[(p + 1U) * 16U], bIAll8[(p + 1U) * 128U], 16U, 16U, kBcast);
    Mul(u4, aI[(p + 1U) * 16U], bRAll8[(p + 1U) * 128U], 16U, 16U, kBcast);
    PipeBarrier<PIPE_V>();
    if (p == 0U) {
        Sub(cR, t1, t2, 256U);
        Add(cI, t3, t4, 256U);
        Sub(cR1, u1, u2, 256U);
        Add(cI1, u3, u4, 256U);
    } else {
        Sub(t1, t1, t2, 256U);
        Add(t3, t3, t4, 256U);
        Sub(u1, u1, u2, 256U);
        Add(u3, u3, u4, 256U);
        PipeBarrier<PIPE_V>();
        Add(cR, cR, t1, 256U);
        Add(cI, cI, t3, 256U);
        Add(cR1, cR1, u1, 256U);
        Add(cI1, cI1, u3, 256U);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RunTinyPairC32KLoop(TinyPairC32Bufs& b, uint32_t k)
{
    auto cComb = b.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyPairC32Bufs::kCap];
    auto cR1 = b.cR1B.Get<float>();
    auto cI1 = b.cI1B.Get<float>();
    uint32_t p = 0;
    for (; p + 1U < k; p += 2U) {
        RunTinyPairC32Step2(b, p);
    }
    if (p == 0U) {
        Duplicate(cR, 0.0f, 256U);
        Duplicate(cI, 0.0f, 256U);
    } else {
        Add(cR, cR, cR1, 256U);
        Add(cI, cI, cI1, 256U);
    }
    PipeBarrier<PIPE_V>();
    if (p < k) {
        RunTinyPairC32OddTail(b, p);
    }
}

__aicore__ inline void ApplyTinyPairC32EpilogueAndStore(
    GlobalTensor<float>& cgF, int64_t baseC, TinyPairC32Bufs& b, const GemmStridedBatchedExTilingData& t)
{
    auto cSt = b.cStB.Get<float>();
    auto cComb = b.cCombB.Get<float>();
    auto cR = cComb;
    auto cI = cComb[TinyPairC32Bufs::kCap];
    auto t1 = b.tmp[0].Get<float>();
    auto t2 = b.tmp[1].Get<float>();
    auto t3 = b.tmp[2].Get<float>();
    auto t4 = b.tmp[3].Get<float>();
    auto ixD = b.ixDB.Get<uint32_t>();
    auto ixI = b.ixIB.Get<uint32_t>();
    if (!(t.alpha == 1.0f && t.alphaImag == 0.0f)) {
        Muls(t1, cR, t.alpha, 256U);
        Muls(t2, cI, t.alphaImag, 256U);
        Muls(t3, cR, t.alphaImag, 256U);
        Muls(t4, cI, t.alpha, 256U);
        PipeBarrier<PIPE_V>();
        Sub(cR, t1, t2, 256U);
        Add(cI, t3, t4, 256U);
        PipeBarrier<PIPE_V>();
    }
    if (t.hasBeta != 0) {
        AddComplexBetaFromStage(cR, cI, cSt, t1, t2, t3, t4, ixD, 256U, t);
        PipeBarrier<PIPE_V>();
    }
    Gather(cSt, cComb, ixI, 0, 512U);
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cgF[baseC], cSt, RowCopy(512U, sizeof(float)));
}

__aicore__ inline void LoadTinyPairC32Batch(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, TinyPairC32Bufs& buf, int64_t batch,
    uint32_t mk, const GemmStridedBatchedExTilingData& t)
{
    auto aSt = buf.aStB.Get<float>();
    auto bSt = buf.bStB.Get<float>();
    auto cSt = buf.cStB.Get<float>();
    DataCopyPad(aSt, agF[2 * batch * t.strideA], RowCopy(2U * mk, sizeof(float)), MakePad<float>());
    DataCopyPad(bSt, bgF[2 * batch * t.strideB], RowCopy(2U * mk, sizeof(float)), MakePad<float>());
    if (t.hasBeta != 0) {
        DataCopyPad(cSt, cgF[2 * batch * t.strideC], RowCopy(512U, sizeof(float)), MakePad<float>());
    }
}

__aicore__ inline void RunTinyBatchedC32PairAxpy(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    TinyPairC32Bufs buf;
    buf.Init(pipe);
    auto aSt = buf.aStB.Get<float>();
    auto bSt = buf.bStB.Get<float>();
    auto aR = buf.aRB.Get<float>();
    auto aI = buf.aIB.Get<float>();
    auto bTrR = buf.bTrRB.Get<float>();
    auto bTrI = buf.bTrIB.Get<float>();
    auto bRAll8 = buf.bRAll8B.Get<float>();
    auto bIAll8 = buf.bIAll8B.Get<float>();
    auto ixD = buf.ixDB.Get<uint32_t>();
    auto ixTr = buf.ixTrB.Get<uint32_t>();
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    const uint32_t mk = 16U * k;
    GlobalTensor<float> agF;
    GlobalTensor<float> bgF;
    GlobalTensor<float> cgF;
    agF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    const int64_t batch0 = GetBlockIdx();
    if (batch0 < t.batchCount) {
        LoadTinyPairC32Batch(agF, bgF, cgF, buf, batch0, mk, t);
    }
    InitTinyPairC32Indices(buf, k);
    for (int64_t batch = batch0; batch < t.batchCount; batch += GetBlockNum()) {
        if (batch != batch0) {
            LoadTinyPairC32Batch(agF, bgF, cgF, buf, batch, mk, t);
        }
        SyncPipe<HardEvent::MTE2_V>();
        Gather(aR, aSt, ixD, 0, mk);
        Gather(aI, aSt, ixD, 4, mk);
        Gather(bTrR, bSt, ixTr, 0, mk);
        Gather(bTrI, bSt, ixTr, 4, mk);
        PipeBarrier<PIPE_V>();
        Brcb(bRAll8, bTrR, static_cast<uint8_t>(2U * k), {1, 8});
        Brcb(bIAll8, bTrI, static_cast<uint8_t>(2U * k), {1, 8});
        PipeBarrier<PIPE_V>();
        RunTinyPairC32KLoop(buf, k);
        ApplyTinyPairC32EpilogueAndStore(cgF, 2 * batch * t.strideC, buf, t);
        if (batch + GetBlockNum() < t.batchCount) {
            SyncPipe<HardEvent::MTE3_MTE2>();
            SyncPipe<HardEvent::MTE3_V>();
        }
    }
}

__aicore__ inline void DispatchTinySquareRealByDtype(
    GemmStridedBatchedExDtypeCase dc, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    TPipe& pipe)
{
    switch (dc) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            RunTinySquareReal<half, half>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
            RunTinySquareReal<half, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            RunTinySquareReal<bfloat16_t, bfloat16_t>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            RunTinySquareReal<bfloat16_t, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP32_FP32:
            RunTinySquareReal<float, float>(a, b, c, t, pipe);
            break;
        default:
            break;
    }
}

__aicore__ inline void DispatchOuterMx1ByDtype(
    GemmStridedBatchedExDtypeCase dc, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    TPipe& pipe)
{
    switch (dc) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            RunOuterMx1Real<half, half>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
            RunOuterMx1Real<half, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            RunOuterMx1Real<bfloat16_t, bfloat16_t>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            RunOuterMx1Real<bfloat16_t, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP32_FP32:
            RunOuterMx1Real<float, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
            RunOuterMx1Int<int32_t>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_INT8_FP32:
            RunOuterMx1Int<float>(a, b, c, t, pipe);
            break;
        default:
            break;
    }
}

} // namespace

extern "C" __global__ __aicore__ __vector__ void gemm_sbe_tiny_c32_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    if (t.useCube == 9) {
        RunTinyBatchedC32PairAxpy(a, b, c, t, pipe);
        return;
    }
    if (t.useCube == 7) {
        RunTinyI8F32Vec256(a, b, c, t, pipe);
        return;
    }
    RunTinySquareComplex(a, b, c, t, pipe);
}

void gemm_strided_batched_ex_tiny_c32_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_tiny_c32_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ __vector__ void gemm_sbe_tiny_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    const auto dc = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if (t.useCube == 8) {
        RunTinyAlignedComplex(a, b, c, t, pipe);
        return;
    }
    if (t.useCube == 5) {
        RunTinyNKInt(a, b, c, t, pipe);
        return;
    }
    if (t.useCube == 4) {
        if (dc == GEMM_SBE_DTYPE_INT8_INT32) {
            RunTinySquareInt<int32_t>(a, b, c, t, pipe);
        } else if (dc == GEMM_SBE_DTYPE_INT8_FP32) {
            RunTinySquareInt<float>(a, b, c, t, pipe);
        }
        return;
    }
    if (t.useCube == 3) {
        UbStorage store;
        store.InitAll(pipe, true);
        UbCtx ub = store.MakeCtx();
        RunTinyMKInt(a, b, c, t, ub);
        return;
    }
    if (t.useCube == 1) {
        DispatchTinySquareRealByDtype(dc, a, b, c, t, pipe);
        return;
    }
    DispatchOuterMx1ByDtype(dc, a, b, c, t, pipe);
}

void gemm_strided_batched_ex_tiny_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_tiny_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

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

template <typename OutT>
__aicore__ inline void LoadColumnFloatBeta(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t rows, LocalTensor<float>& acc, LocalTensor<OutT>& oRaw,
    const GemmStridedBatchedExTilingData& t)
{
    if (t.hasBeta == 0) {
        Duplicate(acc, 0.0f, rows);
        PipeBarrier<PIPE_V>();
        return;
    }
    if constexpr (IsSameType<OutT, float>::value) {
        DataCopyPad(acc, cg[cOff], RowCopy(rows, sizeof(float)), MakePad<float>());
        SyncPipe<HardEvent::MTE2_V>();
    } else {
        DataCopyPad(oRaw, cg[cOff], RowCopy(rows, sizeof(OutT)), MakePad<OutT>());
        SyncPipe<HardEvent::MTE2_V>();
        Cast(acc, oRaw, RoundMode::CAST_NONE, rows);
        PipeBarrier<PIPE_V>();
    }
    if (t.beta != 1.0f) {
        Muls(acc, acc, t.beta, rows);
        PipeBarrier<PIPE_V>();
    }
}

template <typename InT>
__aicore__ inline void LoadColumnFloatA(
    GlobalTensor<InT>& ag, int64_t baseA, int32_t lda, int32_t transA, uint32_t rowStart, uint32_t rows, int32_t p,
    LocalTensor<float>& af, LocalTensor<InT>& aRaw)
{
    if (transA == 0) {
        const int64_t aOff = baseA + static_cast<int64_t>(p) * lda + rowStart;
        if constexpr (IsSameType<InT, float>::value) {
            DataCopyPad(af, ag[aOff], RowCopy(rows, sizeof(float)), MakePad<float>());
            SyncPipe<HardEvent::MTE2_V>();
        } else {
            DataCopyPad(aRaw, ag[aOff], RowCopy(rows, sizeof(InT)), MakePad<InT>());
            SyncPipe<HardEvent::MTE2_V>();
            Cast(af, aRaw, RoundMode::CAST_NONE, rows);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        af.SetValue(i, ToFloatScalar<InT>(ag.GetValue(baseA + static_cast<int64_t>(rowStart + i) * lda + p)));
    }
    SyncPipe<HardEvent::S_V>();
}

template <typename OutT>
__aicore__ inline void StoreColumnFloat(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t rows, LocalTensor<float>& acc, LocalTensor<OutT>& oRaw)
{
    if constexpr (IsSameType<OutT, float>::value) {
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], acc, RowCopy(rows, sizeof(float)));
    } else {
        Cast(oRaw, acc, RoundMode::CAST_RINT, rows);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], oRaw, RowCopy(rows, sizeof(OutT)));
    }
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
}

template <typename InT, typename OutT>
__aicore__ inline void ComputeColumnFloat(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub, uint64_t batch,
    uint32_t rowStart, uint32_t rows, uint32_t col)
{
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    auto acc = ub.acc.template Get<float>();
    auto af = ub.af.template Get<float>();
    auto tmp = ub.tmp.template Get<float>();
    auto aRaw = ub.rawA.template Get<InT>();
    auto oRaw = ub.rawO.template Get<OutT>();
    const int64_t baseA = batch * t.strideA;
    const int64_t baseB = batch * t.strideB;
    const int64_t cOff = batch * t.strideC + static_cast<int64_t>(col) * t.ldc + rowStart;
    LoadColumnFloatBeta<OutT>(cg, cOff, rows, acc, oRaw, t);
    for (int32_t p = 0; p < t.logicalK; ++p) {
        const int64_t bIdx = (t.transB == 0) ? (baseB + static_cast<int64_t>(col) * t.ldb + p) :
                                               (baseB + static_cast<int64_t>(p) * t.ldb + col);
        const float temp = t.alpha * ToFloatScalar<InT>(bg.GetValue(bIdx));
        LoadColumnFloatA<InT>(ag, baseA, t.lda, t.transA, rowStart, rows, p, af, aRaw);
        Muls(tmp, af, temp, rows);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, tmp, rows);
        if (t.transA == 0) {
            SyncPipe<HardEvent::V_MTE2>();
        } else {
            SyncPipe<HardEvent::V_S>();
        }
    }
    StoreColumnFloat<OutT>(cg, cOff, rows, acc, oRaw);
}

__aicore__ inline void LoadColumnIntA(
    GlobalTensor<int8_t>& ag, int64_t baseA, int32_t lda, int32_t transA, uint32_t rowStart, uint32_t rows, int32_t p,
    LocalTensor<int32_t>& ai, LocalTensor<int8_t>& aRaw, LocalTensor<half>& aHalf)
{
    if (transA == 0) {
        DataCopyPad(
            aRaw, ag[baseA + static_cast<int64_t>(p) * lda + rowStart], RowCopy(rows, sizeof(int8_t)),
            MakePad<int8_t>());
        SyncPipe<HardEvent::MTE2_V>();
        Cast(aHalf, aRaw, RoundMode::CAST_NONE, rows);
        PipeBarrier<PIPE_V>();
        Cast(ai, aHalf, RoundMode::CAST_RINT, rows);
        PipeBarrier<PIPE_V>();
        return;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        ai.SetValue(i, static_cast<int32_t>(ag.GetValue(baseA + static_cast<int64_t>(rowStart + i) * lda + p)));
    }
    SyncPipe<HardEvent::S_V>();
}

template <typename OutT>
__aicore__ inline void EpilogueAndStoreColumnInt(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t rows, LocalTensor<int32_t>& iacc, LocalTensor<OutT>& oRaw, UbCtx& ub,
    const GemmStridedBatchedExTilingData& t)
{
    if constexpr (IsSameType<OutT, int32_t>::value) {
        if (t.alphaInt != 1) {
            Muls(iacc, iacc, t.alphaInt, rows);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBeta != 0) {
            DataCopyPad(oRaw, cg[cOff], RowCopy(rows, sizeof(int32_t)), MakePad<int32_t>());
            SyncPipe<HardEvent::MTE2_V>();
            if (t.betaInt != 1) {
                Muls(oRaw, oRaw, t.betaInt, rows);
                PipeBarrier<PIPE_V>();
            }
            Add(iacc, iacc, oRaw, rows);
            PipeBarrier<PIPE_V>();
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], iacc, RowCopy(rows, sizeof(int32_t)));
    } else {
        auto accF = ub.af.template Get<float>();
        Cast(accF, iacc, RoundMode::CAST_NONE, rows);
        PipeBarrier<PIPE_V>();
        if (t.alpha != 1.0f) {
            Muls(accF, accF, t.alpha, rows);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBeta != 0) {
            DataCopyPad(oRaw, cg[cOff], RowCopy(rows, sizeof(float)), MakePad<float>());
            SyncPipe<HardEvent::MTE2_V>();
            if (t.beta == 1.0f) {
                Add(accF, accF, oRaw, rows);
            } else {
                Axpy(accF, oRaw, t.beta, rows);
            }
            PipeBarrier<PIPE_V>();
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], accF, RowCopy(rows, sizeof(float)));
    }
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
}

template <typename OutT>
__aicore__ inline void ComputeColumnInt(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub, uint64_t batch,
    uint32_t rowStart, uint32_t rows, uint32_t col)
{
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    auto iacc = ub.acc.template Get<int32_t>();
    auto ai = ub.af.template Get<int32_t>();
    auto tmpI = ub.tmp.template Get<int32_t>();
    auto aRaw = ub.rawA.template Get<int8_t>();
    auto oRaw = ub.rawO.template Get<OutT>();
    auto aHalf = ub.cxA.template Get<half>();
    const int64_t baseA = batch * t.strideA;
    const int64_t baseB = batch * t.strideB;
    const int64_t cOff = batch * t.strideC + static_cast<int64_t>(col) * t.ldc + rowStart;
    Duplicate(iacc, static_cast<int32_t>(0), rows);
    PipeBarrier<PIPE_V>();
    for (int32_t p = 0; p < t.logicalK; ++p) {
        const int64_t bIdx = (t.transB == 0) ? (baseB + static_cast<int64_t>(col) * t.ldb + p) :
                                               (baseB + static_cast<int64_t>(p) * t.ldb + col);
        const int32_t bv = static_cast<int32_t>(bg.GetValue(bIdx));
        LoadColumnIntA(ag, baseA, t.lda, t.transA, rowStart, rows, p, ai, aRaw, aHalf);
        Muls(tmpI, ai, bv, rows);
        PipeBarrier<PIPE_V>();
        Add(iacc, iacc, tmpI, rows);
        if (t.transA == 0) {
            SyncPipe<HardEvent::V_MTE2>();
        } else {
            SyncPipe<HardEvent::V_S>();
        }
    }
    EpilogueAndStoreColumnInt<OutT>(cg, cOff, rows, iacc, oRaw, ub, t);
}

__aicore__ inline void TwoProdF(float av, float bv, float& hi, float& lo)
{
    constexpr float kSplit = 4097.0f;
    const volatile float p = av * bv;
    const float pVal = p;
    const volatile float ca = kSplit * av;
    const volatile float da = ca - av;
    const float aHi = ca - da;
    const float aLo = av - aHi;
    const volatile float cb = kSplit * bv;
    const volatile float db = cb - bv;
    const float bHi = cb - db;
    const float bLo = bv - bHi;
    const volatile float e1 = aHi * bHi - pVal;
    const volatile float e2 = e1 + aHi * bLo;
    const volatile float e3 = e2 + aLo * bHi;
    hi = pVal;
    lo = e3 + aLo * bLo;
}

__aicore__ inline void DfAddF(float& sHi, float& sLo, float aHi, float aLo)
{
    const volatile float t1v = sHi + aHi;
    const float t1 = t1v;
    const volatile float ev = t1 - sHi;
    const float e = ev;
    const volatile float d1 = aHi - e;
    const volatile float d2 = t1 - e;
    const volatile float d3 = sHi - d2;
    const float t2 = (d1 + d3) + (sLo + aLo);
    const volatile float rHiV = t1 + t2;
    const float rHi = rHiV;
    const volatile float rDiff = rHi - t1;
    sHi = rHi;
    sLo = t2 - rDiff;
}

__aicore__ inline bool IsExtremeF32(float v) { return (v >= 1e18f) || (v <= -1e18f); }

__aicore__ inline void DfComplexMulAccum(
    float ar, float ai, float br, float bi, float& srH, float& srL, float& siH, float& siL)
{
    float h1 = 0.0f;
    float l1 = 0.0f;
    float h2 = 0.0f;
    float l2 = 0.0f;
    TwoProdF(ar, br, h1, l1);
    TwoProdF(ai, bi, h2, l2);
    DfAddF(srH, srL, h1, l1);
    DfAddF(srH, srL, -h2, -l2);
    TwoProdF(ar, bi, h1, l1);
    TwoProdF(ai, br, h2, l2);
    DfAddF(siH, siL, h1, l1);
    DfAddF(siH, siL, h2, l2);
}

__aicore__ inline bool DfComputeComplexRowDot(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, int64_t baseA, int64_t baseB, uint32_t row, uint32_t col,
    const GemmStridedBatchedExTilingData& t, float& srH, float& srL, float& siH, float& siL)
{
    srH = 0.0f;
    srL = 0.0f;
    siH = 0.0f;
    siL = 0.0f;
    for (int32_t p = 0; p < t.logicalK; ++p) {
        const int64_t bElem = (t.transB == 0) ? (baseB + static_cast<int64_t>(col) * t.ldb + p) :
                                                (baseB + static_cast<int64_t>(p) * t.ldb + col);
        const float brF = bgF.GetValue(2 * bElem);
        const float biF = (t.transB == 2) ? -bgF.GetValue(2 * bElem + 1) : bgF.GetValue(2 * bElem + 1);
        const int64_t aElem = (t.transA == 0) ? (baseA + static_cast<int64_t>(p) * t.lda + row) :
                                                (baseA + static_cast<int64_t>(row) * t.lda + p);
        const float arF = agF.GetValue(2 * aElem);
        const float aiF = (t.transA == 2) ? -agF.GetValue(2 * aElem + 1) : agF.GetValue(2 * aElem + 1);
        if (IsExtremeF32(brF) || IsExtremeF32(biF) || IsExtremeF32(arF) || IsExtremeF32(aiF)) {
            return false;
        }
        DfComplexMulAccum(arF, aiF, brF, biF, srH, srL, siH, siL);
    }
    return true;
}

__aicore__ inline bool DfApplyComplexAlphaBeta(
    GlobalTensor<float>& cgF, int64_t cOff, uint32_t i, float srH, float srL, float siH, float siL,
    const GemmStridedBatchedExTilingData& t, LocalTensor<float>& outStage)
{
    float resRH = 0.0f;
    float resRL = 0.0f;
    float resIH = 0.0f;
    float resIL = 0.0f;
    float pH = 0.0f;
    float pL = 0.0f;
    TwoProdF(t.alpha, srH, pH, pL);
    DfAddF(resRH, resRL, pH, pL + t.alpha * srL);
    TwoProdF(t.alphaImag, siH, pH, pL);
    DfAddF(resRH, resRL, -pH, -(pL + t.alphaImag * siL));
    TwoProdF(t.alpha, siH, pH, pL);
    DfAddF(resIH, resIL, pH, pL + t.alpha * siL);
    TwoProdF(t.alphaImag, srH, pH, pL);
    DfAddF(resIH, resIL, pH, pL + t.alphaImag * srL);
    if (t.hasBeta != 0) {
        const float cr = cgF.GetValue(cOff + 2 * i);
        const float ci = cgF.GetValue(cOff + 2 * i + 1);
        if (IsExtremeF32(cr) || IsExtremeF32(ci)) {
            return false;
        }
        DfComplexMulAccum(t.beta, t.betaImag, cr, ci, resRH, resRL, resIH, resIL);
    }
    outStage.SetValue(2 * i, resRH + resRL);
    outStage.SetValue(2 * i + 1, resIH + resIL);
    return true;
}

__aicore__ inline bool TryComputeColumnComplexDF(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, int64_t baseA, int64_t baseB,
    int64_t cOff, uint32_t rowStart, uint32_t rows, uint32_t col, const GemmStridedBatchedExTilingData& t,
    LocalTensor<float>& outStage)
{
    if (IsExtremeF32(t.alpha) || IsExtremeF32(t.alphaImag) || IsExtremeF32(t.beta) || IsExtremeF32(t.betaImag)) {
        return false;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        float srH = 0.0f;
        float srL = 0.0f;
        float siH = 0.0f;
        float siL = 0.0f;
        if (!DfComputeComplexRowDot(agF, bgF, baseA, baseB, rowStart + i, col, t, srH, srL, siH, siL)) {
            return false;
        }
        if (!DfApplyComplexAlphaBeta(cgF, cOff, i, srH, srL, siH, siL, t, outStage)) {
            return false;
        }
    }
    SyncPipe<HardEvent::S_MTE3>();
    DataCopyPad(cgF[cOff], outStage, RowCopy(2 * rows, sizeof(float)));
    SyncPipe<HardEvent::MTE3_S>();
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
    return true;
}

__aicore__ inline void InitColumnComplexAcc(
    GlobalTensor<float>& cgF, int64_t cOff, uint32_t rows, const GemmStridedBatchedExTilingData& t,
    LocalTensor<float>& outStage, LocalTensor<float>& arVec, LocalTensor<float>& aiVec, LocalTensor<float>& t1,
    LocalTensor<float>& t2, LocalTensor<float>& accR, LocalTensor<float>& accI, LocalTensor<uint32_t>& ixD)
{
    if (t.hasBeta == 0) {
        Duplicate(accR, 0.0f, rows);
        Duplicate(accI, 0.0f, rows);
        PipeBarrier<PIPE_V>();
        return;
    }
    DataCopyPad(outStage, cgF[cOff], RowCopy(2 * rows, sizeof(float)), MakePad<float>());
    SyncPipe<HardEvent::MTE2_V>();
    Gather(arVec, outStage, ixD, 0, rows);
    Gather(aiVec, outStage, ixD, 4, rows);
    PipeBarrier<PIPE_V>();
    if (t.beta == 1.0f && t.betaImag == 0.0f) {
        Adds(accR, arVec, 0.0f, rows);
        Adds(accI, aiVec, 0.0f, rows);
    } else {
        Muls(t1, arVec, t.beta, rows);
        Muls(t2, aiVec, t.betaImag, rows);
        PipeBarrier<PIPE_V>();
        Sub(accR, t1, t2, rows);
        Muls(t1, arVec, t.betaImag, rows);
        Muls(t2, aiVec, t.beta, rows);
        PipeBarrier<PIPE_V>();
        Add(accI, t1, t2, rows);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void LoadColumnComplexA(
    GlobalTensor<float>& agF, int64_t baseA, int32_t lda, int32_t transA, uint32_t rowStart, uint32_t rows, int32_t p,
    LocalTensor<float>& aStage, LocalTensor<float>& arVec, LocalTensor<float>& aiVec, LocalTensor<uint32_t>& ixD)
{
    if (transA == 0) {
        DataCopyPad(
            aStage, agF[2 * (baseA + static_cast<int64_t>(p) * lda + rowStart)], RowCopy(2 * rows, sizeof(float)),
            MakePad<float>());
        SyncPipe<HardEvent::MTE2_V>();
        Gather(arVec, aStage, ixD, 0, rows);
        Gather(aiVec, aStage, ixD, 4, rows);
        PipeBarrier<PIPE_V>();
        return;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        const int64_t aElem = baseA + static_cast<int64_t>(rowStart + i) * lda + p;
        arVec.SetValue(i, agF.GetValue(2 * aElem));
        const float ai = agF.GetValue(2 * aElem + 1);
        aiVec.SetValue(i, (transA == 2) ? -ai : ai);
    }
    SyncPipe<HardEvent::S_V>();
}

__aicore__ inline void AccumColumnComplexStep(
    uint32_t rows, float tr, float ti, LocalTensor<float>& arVec, LocalTensor<float>& aiVec, LocalTensor<float>& t1,
    LocalTensor<float>& t2, LocalTensor<float>& accR, LocalTensor<float>& accI)
{
    Muls(t1, arVec, tr, rows);
    Muls(t2, aiVec, ti, rows);
    PipeBarrier<PIPE_V>();
    Sub(t1, t1, t2, rows);
    PipeBarrier<PIPE_V>();
    Add(accR, accR, t1, rows);
    PipeBarrier<PIPE_V>();
    Muls(t1, arVec, ti, rows);
    Muls(t2, aiVec, tr, rows);
    PipeBarrier<PIPE_V>();
    Add(t1, t1, t2, rows);
    PipeBarrier<PIPE_V>();
    Add(accI, accI, t1, rows);
}

__aicore__ inline void ComputeColumnComplex(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub, uint64_t batch,
    uint32_t rowStart, uint32_t rows, uint32_t col)
{
    GlobalTensor<float> agF;
    GlobalTensor<float> bgF;
    GlobalTensor<float> cgF;
    agF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    auto arVec = ub.acc.template Get<float>();
    auto aiVec = ub.af.template Get<float>();
    auto t1 = ub.tmp.template Get<float>();
    auto t2 = ub.rawA.template Get<float>();
    auto aStage = ub.cxA.template Get<float>();
    auto outStage = ub.cxB.template Get<float>();
    auto comb = ub.cxC.template Get<float>();
    auto accR = comb;
    auto accI = comb[kTile];
    auto ixD = ub.ixD.template Get<uint32_t>();
    auto ixI = ub.ixI.template Get<uint32_t>();
    const int64_t baseA = batch * t.strideA;
    const int64_t baseB = batch * t.strideB;
    const int64_t cOff = 2 * (batch * t.strideC + static_cast<int64_t>(col) * t.ldc + rowStart);
    if (t.logicalM <= 64 && t.logicalN <= 64 && t.logicalK >= 256 &&
        TryComputeColumnComplexDF(agF, bgF, cgF, baseA, baseB, cOff, rowStart, rows, col, t, outStage)) {
        return;
    }
    InitColumnComplexAcc(cgF, cOff, rows, t, outStage, arVec, aiVec, t1, t2, accR, accI, ixD);
    for (int32_t p = 0; p < t.logicalK; ++p) {
        const int64_t bElem = (t.transB == 0) ? (baseB + static_cast<int64_t>(col) * t.ldb + p) :
                                                (baseB + static_cast<int64_t>(p) * t.ldb + col);
        const float br = bgF.GetValue(2 * bElem);
        const float bi = (t.transB == 2) ? -bgF.GetValue(2 * bElem + 1) : bgF.GetValue(2 * bElem + 1);
        const float tr = t.alpha * br - t.alphaImag * bi;
        const float ti = t.alpha * bi + t.alphaImag * br;
        LoadColumnComplexA(agF, baseA, t.lda, t.transA, rowStart, rows, p, aStage, arVec, aiVec, ixD);
        AccumColumnComplexStep(rows, tr, ti, arVec, aiVec, t1, t2, accR, accI);
        if (t.transA == 0) {
            SyncPipe<HardEvent::V_MTE2>();
        } else {
            SyncPipe<HardEvent::V_S>();
        }
    }
    PipeBarrier<PIPE_V>();
    Gather(outStage, comb, ixI, 0, 2 * rows);
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cgF[cOff], outStage, RowCopy(2 * rows, sizeof(float)));
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
}

__aicore__ inline void SyncOuter1xNTail(uint32_t cc, uint32_t cols, uint64_t task, uint64_t totalTasks)
{
    const bool hasNextTask = (task + GetBlockNum() < totalTasks);
    if (cc + kTile < cols || hasNextTask) {
        SyncPipe<HardEvent::MTE3_MTE2>();
        SyncPipe<HardEvent::MTE3_V>();
        if (cc == 0U && hasNextTask) {
            SyncPipe<HardEvent::S_MTE2>();
        }
    }
}

template <typename OutT>
__aicore__ inline void StoreOuter1xNRealOut(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t cnt, LocalTensor<float>& bf, LocalTensor<float>& acc,
    LocalTensor<OutT>& oRaw, const GemmStridedBatchedExTilingData& t)
{
    if (t.hasBeta != 0) {
        if constexpr (!IsSameType<OutT, float>::value) {
            Cast(acc, oRaw, RoundMode::CAST_NONE, cnt);
        }
        PipeBarrier<PIPE_V>();
        if (t.beta == 1.0f) {
            Add(bf, bf, acc, cnt);
        } else {
            Axpy(bf, acc, t.beta, cnt);
        }
    }
    PipeBarrier<PIPE_V>();
    if constexpr (IsSameType<OutT, float>::value) {
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], bf, RowCopy(cnt, sizeof(float)));
    } else {
        Cast(oRaw, bf, RoundMode::CAST_RINT, cnt);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], oRaw, RowCopy(cnt, sizeof(OutT)));
    }
}

template <typename InT, typename OutT>
__aicore__ inline void RunOuter1xNRealChunk(
    GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, GlobalTensor<OutT>& cg, int64_t aOff, int64_t bOff, int64_t cOff,
    uint32_t cc, uint32_t cnt, float& av, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    auto acc = ub.acc.template Get<float>();
    auto bf = ub.af.template Get<float>();
    auto bRaw = ub.rawA.template Get<InT>();
    auto oRaw = ub.rawO.template Get<OutT>();
    auto sRaw = ub.tmp.template Get<InT>();
    if (cc == 0U) {
        DataCopyPad(sRaw, ag[aOff], RowCopy(1U, sizeof(InT)), MakePad<InT>());
    }
    if constexpr (IsSameType<InT, float>::value) {
        DataCopyPad(bf, bg[bOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    } else {
        DataCopyPad(bRaw, bg[bOff], RowCopy(cnt, sizeof(InT)), MakePad<InT>());
    }
    if (t.hasBeta != 0) {
        if constexpr (IsSameType<OutT, float>::value) {
            DataCopyPad(acc, cg[cOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
        } else {
            DataCopyPad(oRaw, cg[cOff], RowCopy(cnt, sizeof(OutT)), MakePad<OutT>());
        }
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (cc == 0U) {
        SyncPipe<HardEvent::MTE2_S>();
        av = t.alpha * ToFloatScalar<InT>(sRaw.GetValue(0));
    }
    if constexpr (!IsSameType<InT, float>::value) {
        Cast(bf, bRaw, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
    }
    Muls(bf, bf, av, cnt);
    StoreOuter1xNRealOut<OutT>(cg, cOff, cnt, bf, acc, oRaw, t);
}

template <typename InT, typename OutT>
__aicore__ inline void RunOuter1xNReal(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint64_t spatial = static_cast<uint64_t>(t.nBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t col0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseN);
        const uint32_t cols = MinU32(static_cast<uint32_t>(t.baseN), static_cast<uint32_t>(t.logicalN) - col0);
        float av = 0.0f;
        for (uint32_t cc = 0; cc < cols; cc += kTile) {
            const uint32_t cnt = MinU32(kTile, cols - cc);
            RunOuter1xNRealChunk<InT, OutT>(
                ag, bg, cg, batch * t.strideA, batch * t.strideB + col0 + cc, batch * t.strideC + col0 + cc, cc, cnt,
                av, t, ub);
            SyncOuter1xNTail(cc, cols, task, t.totalTasks);
        }
    }
}

template <typename OutT>
__aicore__ inline void StoreOuter1xNIntOut(
    GlobalTensor<OutT>& cg, int64_t cOff, uint32_t cnt, int32_t av, LocalTensor<int32_t>& bi, LocalTensor<OutT>& oRaw,
    UbCtx& ub, const GemmStridedBatchedExTilingData& t)
{
    if constexpr (IsSameType<OutT, int32_t>::value) {
        Muls(bi, bi, av * t.alphaInt, cnt);
        if (t.hasBeta != 0) {
            if (t.betaInt != 1) {
                Muls(oRaw, oRaw, t.betaInt, cnt);
            }
            PipeBarrier<PIPE_V>();
            Add(bi, bi, oRaw, cnt);
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], bi, RowCopy(cnt, sizeof(int32_t)));
    } else {
        auto bf = ub.acc.template Get<float>();
        Cast(bf, bi, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Muls(bf, bf, static_cast<float>(av) * t.alpha, cnt);
        if (t.hasBeta != 0) {
            PipeBarrier<PIPE_V>();
            if (t.beta == 1.0f) {
                Add(bf, bf, oRaw, cnt);
            } else {
                Axpy(bf, oRaw, t.beta, cnt);
            }
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[cOff], bf, RowCopy(cnt, sizeof(float)));
    }
}

template <typename OutT>
__aicore__ inline void RunOuter1xNIntChunk(
    GlobalTensor<int8_t>& ag, GlobalTensor<int8_t>& bg, GlobalTensor<OutT>& cg, int64_t aOff, int64_t bOff,
    int64_t cOff, uint32_t cc, uint32_t cnt, int32_t& av, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    auto bi = ub.af.template Get<int32_t>();
    auto bRaw = ub.rawA.template Get<int8_t>();
    auto oRaw = ub.rawO.template Get<OutT>();
    auto bHalf = ub.cxA.template Get<half>();
    auto sRaw = ub.tmp.template Get<int8_t>();
    if (cc == 0U) {
        DataCopyPad(sRaw, ag[aOff], RowCopy(1U, sizeof(int8_t)), MakePad<int8_t>());
    }
    DataCopyPad(bRaw, bg[bOff], RowCopy(cnt, sizeof(int8_t)), MakePad<int8_t>());
    if (t.hasBeta != 0) {
        DataCopyPad(oRaw, cg[cOff], RowCopy(cnt, sizeof(OutT)), MakePad<OutT>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (cc == 0U) {
        SyncPipe<HardEvent::MTE2_S>();
        av = static_cast<int32_t>(sRaw.GetValue(0));
    }
    Cast(bHalf, bRaw, RoundMode::CAST_NONE, cnt);
    PipeBarrier<PIPE_V>();
    Cast(bi, bHalf, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
    StoreOuter1xNIntOut<OutT>(cg, cOff, cnt, av, bi, oRaw, ub, t);
}

template <typename OutT>
__aicore__ inline void RunOuter1xNInt(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint64_t spatial = static_cast<uint64_t>(t.nBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t col0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseN);
        const uint32_t cols = MinU32(static_cast<uint32_t>(t.baseN), static_cast<uint32_t>(t.logicalN) - col0);
        int32_t av = 0;
        for (uint32_t cc = 0; cc < cols; cc += kTile) {
            const uint32_t cnt = MinU32(kTile, cols - cc);
            RunOuter1xNIntChunk<OutT>(
                ag, bg, cg, batch * t.strideA, batch * t.strideB + col0 + cc, batch * t.strideC + col0 + cc, cc, cnt,
                av, t, ub);
            SyncOuter1xNTail(cc, cols, task, t.totalTasks);
        }
    }
}

__aicore__ inline void ApplyOuter1xNComplexBeta(
    uint32_t cnt, const GemmStridedBatchedExTilingData& t, LocalTensor<float>& cStage, LocalTensor<float>& brVec,
    LocalTensor<float>& biVec, LocalTensor<float>& t1, LocalTensor<float>& t2, LocalTensor<float>& oR,
    LocalTensor<float>& oI, LocalTensor<uint32_t>& ixD)
{
    Gather(brVec, cStage, ixD, 0, cnt);
    Gather(biVec, cStage, ixD, 4, cnt);
    PipeBarrier<PIPE_V>();
    if (t.beta == 1.0f && t.betaImag == 0.0f) {
        Add(oR, oR, brVec, cnt);
        Add(oI, oI, biVec, cnt);
        return;
    }
    Muls(t1, brVec, t.beta, cnt);
    Muls(t2, biVec, t.betaImag, cnt);
    PipeBarrier<PIPE_V>();
    Sub(t1, t1, t2, cnt);
    PipeBarrier<PIPE_V>();
    Add(oR, oR, t1, cnt);
    PipeBarrier<PIPE_V>();
    Muls(t1, brVec, t.betaImag, cnt);
    Muls(t2, biVec, t.beta, cnt);
    PipeBarrier<PIPE_V>();
    Add(t1, t1, t2, cnt);
    PipeBarrier<PIPE_V>();
    Add(oI, oI, t1, cnt);
}

__aicore__ inline void MulOuter1xNComplexB(
    uint32_t cnt, float tr, float ti, int32_t transB, LocalTensor<float>& bStage, LocalTensor<float>& brVec,
    LocalTensor<float>& biVec, LocalTensor<float>& t1, LocalTensor<float>& t2, LocalTensor<float>& oR,
    LocalTensor<float>& oI, LocalTensor<uint32_t>& ixD)
{
    Gather(brVec, bStage, ixD, 0, cnt);
    Gather(biVec, bStage, ixD, 4, cnt);
    PipeBarrier<PIPE_V>();
    if (transB == 2) {
        Muls(biVec, biVec, -1.0f, cnt);
        PipeBarrier<PIPE_V>();
    }
    Muls(t1, brVec, tr, cnt);
    Muls(t2, biVec, ti, cnt);
    PipeBarrier<PIPE_V>();
    Sub(oR, t1, t2, cnt);
    PipeBarrier<PIPE_V>();
    Muls(t1, brVec, ti, cnt);
    Muls(t2, biVec, tr, cnt);
    PipeBarrier<PIPE_V>();
    Add(oI, t1, t2, cnt);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RunOuter1xNComplexChunk(
    GlobalTensor<float>& agF, GlobalTensor<float>& bgF, GlobalTensor<float>& cgF, int64_t aIdx, int64_t bOff,
    int64_t cOff, uint32_t cc, uint32_t cnt, float& tr, float& ti, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    auto brVec = ub.acc.template Get<float>();
    auto biVec = ub.af.template Get<float>();
    auto t1 = ub.tmp.template Get<float>();
    auto t2 = ub.rawA.template Get<float>();
    auto bStage = ub.cxA.template Get<float>();
    auto cStage = ub.cxB.template Get<float>();
    auto comb = ub.cxC.template Get<float>();
    auto oR = comb;
    auto oI = comb[kTile];
    auto ixD = ub.ixD.template Get<uint32_t>();
    auto ixI = ub.ixI.template Get<uint32_t>();
    if (cc == 0U) {
        DataCopyPad(t1, agF[aIdx], RowCopy(2U, sizeof(float)), MakePad<float>());
    }
    DataCopyPad(bStage, bgF[bOff], RowCopy(2 * cnt, sizeof(float)), MakePad<float>());
    if (t.hasBeta != 0) {
        DataCopyPad(cStage, cgF[cOff], RowCopy(2 * cnt, sizeof(float)), MakePad<float>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (cc == 0U) {
        SyncPipe<HardEvent::MTE2_S>();
        const float ar0 = t1.GetValue(0);
        const float ai0 = (t.transA == 2) ? -t1.GetValue(1) : t1.GetValue(1);
        SyncPipe<HardEvent::S_V>();
        tr = t.alpha * ar0 - t.alphaImag * ai0;
        ti = t.alpha * ai0 + t.alphaImag * ar0;
    }
    MulOuter1xNComplexB(cnt, tr, ti, t.transB, bStage, brVec, biVec, t1, t2, oR, oI, ixD);
    if (t.hasBeta != 0) {
        ApplyOuter1xNComplexBeta(cnt, t, cStage, brVec, biVec, t1, t2, oR, oI, ixD);
    }
    PipeBarrier<PIPE_V>();
    Gather(cStage, comb, ixI, 0, 2 * cnt);
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cgF[cOff], cStage, RowCopy(2 * cnt, sizeof(float)));
}

__aicore__ inline void RunOuter1xNComplex(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    GlobalTensor<float> agF;
    GlobalTensor<float> bgF;
    GlobalTensor<float> cgF;
    agF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    const uint64_t spatial = static_cast<uint64_t>(t.nBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t col0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseN);
        const uint32_t cols = MinU32(static_cast<uint32_t>(t.baseN), static_cast<uint32_t>(t.logicalN) - col0);
        float tr = 0.0f;
        float ti = 0.0f;
        for (uint32_t cc = 0; cc < cols; cc += kTile) {
            const uint32_t cnt = MinU32(kTile, cols - cc);
            RunOuter1xNComplexChunk(
                agF, bgF, cgF, 2 * (batch * t.strideA), 2 * (batch * t.strideB + col0 + cc),
                2 * (batch * t.strideC + col0 + cc), cc, cnt, tr, ti, t, ub);
            SyncOuter1xNTail(cc, cols, task, t.totalTasks);
        }
    }
}

template <typename OutT>
__aicore__ inline void ComputeScaleFloat(
    GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub, uint64_t batch, uint32_t rowStart, uint32_t rows,
    uint32_t col)
{
    GlobalTensor<OutT> cg;
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    auto oRaw = ub.rawO.template Get<OutT>();
    const int64_t off = batch * t.strideC + static_cast<int64_t>(col) * t.ldc + rowStart;
    if (t.hasBeta == 0) {
        for (uint32_t i = 0; i < rows; ++i) {
            oRaw.SetValue(i, FromFloatScalar<OutT>(0.0f));
        }
    } else {
        DataCopyPad(oRaw, cg[off], RowCopy(rows, sizeof(OutT)), MakePad<OutT>());
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < rows; ++i) {
            oRaw.SetValue(i, FromFloatScalar<OutT>(ToFloatScalar<OutT>(oRaw.GetValue(i)) * t.beta));
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(cg[off], oRaw, RowCopy(rows, sizeof(OutT)));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ComputeScaleInt(
    GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub, uint64_t batch, uint32_t rowStart, uint32_t rows,
    uint32_t col)
{
    GlobalTensor<int32_t> cg;
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c));
    auto oRaw = ub.rawO.template Get<int32_t>();
    const int64_t off = batch * t.strideC + static_cast<int64_t>(col) * t.ldc + rowStart;
    if (t.hasBeta == 0) {
        for (uint32_t i = 0; i < rows; ++i) {
            oRaw.SetValue(i, 0);
        }
    } else {
        DataCopyPad(oRaw, cg[off], RowCopy(rows, sizeof(int32_t)), MakePad<int32_t>());
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < rows; ++i) {
            oRaw.SetValue(i, oRaw.GetValue(i) * t.betaInt);
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(cg[off], oRaw, RowCopy(rows, sizeof(int32_t)));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ComputeScaleComplex(
    GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub, uint64_t batch, uint32_t rowStart, uint32_t rows,
    uint32_t col)
{
    GlobalTensor<float> cgF;
    cgF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    auto stage = ub.cxC.template Get<float>();
    const int64_t off = 2 * (batch * t.strideC + static_cast<int64_t>(col) * t.ldc + rowStart);
    if (t.hasBeta == 0) {
        for (uint32_t i = 0; i < 2 * rows; ++i) {
            stage.SetValue(i, 0.0f);
        }
    } else {
        DataCopyPad(stage, cgF[off], RowCopy(2 * rows, sizeof(float)), MakePad<float>());
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < rows; ++i) {
            const float oldR = stage.GetValue(2 * i);
            const float oldI = stage.GetValue(2 * i + 1);
            stage.SetValue(2 * i, t.beta * oldR - t.betaImag * oldI);
            stage.SetValue(2 * i + 1, t.beta * oldI + t.betaImag * oldR);
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(cgF[off], stage, RowCopy(2 * rows, sizeof(float)));
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ComputeScaleByDtype(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub,
    uint64_t batch, uint32_t rr, uint32_t cnt, uint32_t col)
{
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            ComputeScaleFloat<half>(c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
        case GEMM_SBE_DTYPE_FP32_FP32:
        case GEMM_SBE_DTYPE_INT8_FP32:
        case GEMM_SBE_DTYPE_BF16_FP32:
            ComputeScaleFloat<float>(c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            ComputeScaleFloat<bfloat16_t>(c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
            ComputeScaleInt(c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_COMPLEX64:
            ComputeScaleComplex(c, t, ub, batch, rr, cnt, col);
            break;
        default:
            break;
    }
}

__aicore__ inline void DispatchScaleOnly(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    for (uint64_t batch = GetBlockIdx(); batch < static_cast<uint64_t>(t.batchCount); batch += GetBlockNum()) {
        for (uint32_t col = 0; col < static_cast<uint32_t>(t.logicalN); ++col) {
            for (uint32_t rr = 0; rr < static_cast<uint32_t>(t.logicalM); rr += kTile) {
                ComputeScaleByDtype(
                    dtypeCase, c, t, ub, batch, rr, MinU32(kTile, static_cast<uint32_t>(t.logicalM) - rr), col);
            }
        }
    }
}

__aicore__ inline void DispatchOuter1xN(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    UbCtx& ub)
{
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            RunOuter1xNReal<half, half>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
            RunOuter1xNReal<half, float>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            RunOuter1xNReal<bfloat16_t, bfloat16_t>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            RunOuter1xNReal<bfloat16_t, float>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_FP32_FP32:
            RunOuter1xNReal<float, float>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_INT8_FP32:
            RunOuter1xNInt<float>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
            RunOuter1xNInt<int32_t>(a, b, c, t, ub);
            break;
        case GEMM_SBE_DTYPE_COMPLEX64:
            RunOuter1xNComplex(a, b, c, t, ub);
            break;
        default:
            break;
    }
}

__aicore__ inline void ComputeColumnByDtype(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    UbCtx& ub, uint64_t batch, uint32_t rr, uint32_t cnt, uint32_t col)
{
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            ComputeColumnFloat<half, half>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
            ComputeColumnFloat<half, float>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            ComputeColumnFloat<bfloat16_t, bfloat16_t>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            ComputeColumnFloat<bfloat16_t, float>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_FP32_FP32:
            ComputeColumnFloat<float, float>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_INT8_FP32:
            ComputeColumnInt<float>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
            ComputeColumnInt<int32_t>(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        case GEMM_SBE_DTYPE_COMPLEX64:
            ComputeColumnComplex(a, b, c, t, ub, batch, rr, cnt, col);
            break;
        default:
            break;
    }
}

__aicore__ inline void DispatchGenericColumn(
    GemmStridedBatchedExDtypeCase dtypeCase, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t,
    UbCtx& ub)
{
    const uint64_t spatial = static_cast<uint64_t>(t.mBlocks) * static_cast<uint64_t>(t.nBlocks);
    if (spatial == 0U) {
        return;
    }
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint64_t rem = task % spatial;
        const uint32_t row0 =
            static_cast<uint32_t>(rem / static_cast<uint64_t>(t.nBlocks)) * static_cast<uint32_t>(t.baseM);
        const uint32_t col0 =
            static_cast<uint32_t>(rem % static_cast<uint64_t>(t.nBlocks)) * static_cast<uint32_t>(t.baseN);
        const uint32_t rows = MinU32(static_cast<uint32_t>(t.baseM), t.logicalM - row0);
        const uint32_t cols = MinU32(static_cast<uint32_t>(t.baseN), t.logicalN - col0);
        for (uint32_t cc = 0; cc < cols; ++cc) {
            for (uint32_t rr = row0; rr < row0 + rows; rr += kTile) {
                ComputeColumnByDtype(dtypeCase, a, b, c, t, ub, batch, rr, MinU32(kTile, row0 + rows - rr), col0 + cc);
            }
        }
    }
}

__aicore__ inline void Dispatch(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if (t.scaleOnly != 0) {
        DispatchScaleOnly(dtypeCase, c, t, ub);
        return;
    }
    if (t.logicalM == 1 && t.logicalK == 1 && t.ldc == 1 && t.ldb == 1) {
        DispatchOuter1xN(dtypeCase, a, b, c, t, ub);
        return;
    }
    if (dtypeCase == GEMM_SBE_DTYPE_INT8_INT32 && t.transA == 0 && t.transB == 0 && t.logicalM <= 16 &&
        t.logicalK <= 16 && t.logicalN >= 256 && t.lda == t.logicalM && t.ldb == t.logicalK && t.ldc == t.logicalM) {
        RunTinyMKInt(a, b, c, t, ub);
        return;
    }
    DispatchGenericColumn(dtypeCase, a, b, c, t, ub);
}

__aicore__ inline void InitOuter1xNComplexBuffers(
    TPipe& pipe, UbStorage& store, const GemmStridedBatchedExTilingData& t)
{
    pipe.InitBuffer(store.tmpBuf, kTile * sizeof(float));
    pipe.InitBuffer(store.cxABuf, 2 * kTile * sizeof(float));
    pipe.InitBuffer(store.cxBBuf, 2 * kTile * sizeof(float));
    pipe.InitBuffer(store.cxCBuf, 2 * kTile * sizeof(float));
    pipe.InitBuffer(store.ixDBuf, kTile * sizeof(uint32_t));
    pipe.InitBuffer(store.ixIBuf, 2 * kTile * sizeof(uint32_t));
    auto ixDi = store.ixDBuf.Get<int32_t>();
    auto ixIi = store.ixIBuf.Get<int32_t>();
    const uint32_t ixInit = MinU32(kTile, t.baseN > 0 ? static_cast<uint32_t>(t.baseN) : 1U);
    const uint32_t seedD = MinU32(8U, ixInit);
    for (uint32_t i = 0; i < seedD; ++i) {
        ixDi.SetValue(i, static_cast<int32_t>(i * 8U));
    }
    const uint32_t seedPairs = MinU32(4U, ixInit);
    for (uint32_t i = 0; i < seedPairs; ++i) {
        ixIi.SetValue(2U * i, static_cast<int32_t>(i * 4U));
        ixIi.SetValue(2U * i + 1U, static_cast<int32_t>((kTile + i) * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    for (uint32_t len = 8U; len < ixInit; len <<= 1U) {
        Adds(ixDi[len], ixDi, static_cast<int32_t>(len * 8U), MinU32(len, ixInit - len));
        PipeBarrier<PIPE_V>();
    }
    for (uint32_t len = 8U; len < 2U * ixInit; len <<= 1U) {
        Adds(ixIi[len], ixIi, static_cast<int32_t>((len >> 1U) * 4U), MinU32(len, 2U * ixInit - len));
        PipeBarrier<PIPE_V>();
    }
}

} // namespace

extern "C" __global__ __aicore__ __vector__ void gemm_strided_batched_ex_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    UbStorage store;
    store.InitAll(pipe);
    if (static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase) == GEMM_SBE_DTYPE_COMPLEX64) {
        auto ixD = store.ixDBuf.Get<uint32_t>();
        auto ixI = store.ixIBuf.Get<uint32_t>();
        const uint32_t maxDim = static_cast<uint32_t>(t.logicalM > t.logicalN ? t.logicalM : t.logicalN);
        const uint32_t ixInit = MinU32(kTile, maxDim > 0U ? maxDim : 1U);
        for (uint32_t i = 0; i < ixInit; ++i) {
            ixD.SetValue(i, i * 8U);
            ixI.SetValue(2U * i, i * 4U);
            ixI.SetValue(2U * i + 1U, (kTile + i) * 4U);
        }
        PipeBarrier<PIPE_ALL>();
    }
    UbCtx ub = store.MakeCtx();
    Dispatch(a, b, c, t, ub);
}

void gemm_strided_batched_ex_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_strided_batched_ex_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ __vector__ void gemm_sbe_outer1xn_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    UbStorage store;
    store.InitBase4(pipe);
    const auto dc = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if (dc == GEMM_SBE_DTYPE_INT8_INT32 || dc == GEMM_SBE_DTYPE_INT8_FP32) {
        pipe.InitBuffer(store.tmpBuf, 64U);
        pipe.InitBuffer(store.cxABuf, 2 * kTile * sizeof(float));
    } else if (dc == GEMM_SBE_DTYPE_COMPLEX64) {
        InitOuter1xNComplexBuffers(pipe, store, t);
    } else {
        pipe.InitBuffer(store.tmpBuf, 64U);
    }
    UbCtx ub = store.MakeCtx();
    DispatchOuter1xN(dc, a, b, c, t, ub);
}

void gemm_strided_batched_ex_outer1xn_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_outer1xn_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

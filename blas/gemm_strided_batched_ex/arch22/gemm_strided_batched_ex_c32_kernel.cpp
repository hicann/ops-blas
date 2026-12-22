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

template <typename InT>
__aicore__ inline void PackReal(GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t)
{
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    __gm__ InT* pa = reinterpret_cast<__gm__ InT*>(ws + t.packAOffsetBytes);
    __gm__ InT* pb = reinterpret_cast<__gm__ InT*>(ws + t.packBOffsetBytes);
    const int64_t nkP = t.nPad * t.kPad;
    const int64_t kmP = t.kPad * t.mPad;
    const int64_t planeBytes = t.nPad * t.mPad * static_cast<int64_t>(sizeof(float));
    const bool ta = t.transA != 0;
    const bool tb = t.transB != 0;
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        __gm__ InT* dstA = pa + batch * nkP;
        __gm__ InT* dstB = pb + batch * kmP;
        for (int64_t idx = 0; idx < nkP; ++idx) {
            dstA[idx] = static_cast<InT>(0);
        }
        for (int64_t idx = 0; idx < kmP; ++idx) {
            dstB[idx] = static_cast<InT>(0);
        }
        __gm__ uint8_t* prodBase = ws + t.productOffsetBytes + batch * planeBytes;
        for (int64_t z = 0; z < planeBytes; ++z) {
            prodBase[z] = 0;
        }
        for (int64_t i = 0; i < t.logicalN; ++i) {
            for (int64_t p = 0; p < t.logicalK; ++p) {
                dstA[i * t.kPad + p] = tb ? bg.GetValue(batch * t.strideB + i + p * t.ldb) :
                                            bg.GetValue(batch * t.strideB + p + i * t.ldb);
            }
        }
        for (int64_t p = 0; p < t.logicalK; ++p) {
            for (int64_t j = 0; j < t.logicalM; ++j) {
                dstB[p * t.mPad + j] = ta ? ag.GetValue(batch * t.strideA + p + j * t.lda) :
                                            ag.GetValue(batch * t.strideA + j + p * t.lda);
            }
        }
    }
}

template <typename InT>
__aicore__ inline void PackRealVecBatch(
    GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, GlobalTensor<InT>& gA, GlobalTensor<InT>& gB, LocalTensor<InT>& rb,
    LocalTensor<InT>& rb2, int64_t batch, bool db, const GemmStridedBatchedExTilingData& t)
{
    const int64_t elemSz = static_cast<int64_t>(sizeof(InT));
    const DataCopyExtParams bLoad{
        static_cast<uint16_t>(t.logicalN), static_cast<uint32_t>(t.logicalK * elemSz),
        static_cast<uint32_t>((t.ldb - t.logicalK) * elemSz), 0U, 0U};
    const DataCopyExtParams bStore{
        static_cast<uint16_t>(t.logicalN), static_cast<uint32_t>(t.logicalK * elemSz), 0U,
        static_cast<uint32_t>((t.kPad - t.logicalK) * elemSz), 0U};
    const DataCopyExtParams aLoad{
        static_cast<uint16_t>(t.logicalK), static_cast<uint32_t>(t.logicalM * elemSz),
        static_cast<uint32_t>((t.lda - t.logicalM) * elemSz), 0U, 0U};
    const DataCopyExtParams aStore{
        static_cast<uint16_t>(t.logicalK), static_cast<uint32_t>(t.logicalM * elemSz), 0U,
        static_cast<uint32_t>((t.mPad - t.logicalM) * elemSz), 0U};
    const int64_t nkP = t.nPad * t.kPad;
    const int64_t kmP = t.kPad * t.mPad;
    if (db) {
        DataCopyPad(rb, bg[batch * t.strideB], bLoad, MakePad<InT>());
        DataCopyPad(rb2, ag[batch * t.strideA], aLoad, MakePad<InT>());
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gB[batch * nkP], rb, bStore);
        DataCopyPad(gA[batch * kmP], rb2, aStore);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    DataCopyPad(rb, bg[batch * t.strideB], bLoad, MakePad<InT>());
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(gB[batch * nkP], rb, bStore);
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(rb, ag[batch * t.strideA], aLoad, MakePad<InT>());
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(gA[batch * kmP], rb, aStore);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline int64_t AlignUp32I64(int64_t v) { return ((v + 31) / 32) * 32; }

template <typename InT>
__aicore__ inline void PackRealVec(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TBuf<TPosition::VECCALC>& rowBuf,
    TBuf<TPosition::VECCALC>& rowBuf2)
{
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<InT> gA;
    GlobalTensor<InT> gB;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(ws + t.packAOffsetBytes));
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(ws + t.packBOffsetBytes));
    auto rb = rowBuf.template Get<InT>();
    auto rb2 = rowBuf2.template Get<InT>();
    constexpr int64_t elemSz = static_cast<int64_t>(sizeof(InT));
    const int64_t ubBBytes = t.logicalN * AlignUp32I64(t.logicalK * elemSz);
    const int64_t ubABytes = t.logicalK * AlignUp32I64(t.logicalM * elemSz);
    const bool db = (ubBBytes <= 32768 * 4) && (ubABytes <= 32768 * 2);
    for (int64_t batch = GetBlockIdx(); batch < t.batchCount; batch += GetBlockNum()) {
        PackRealVecBatch<InT>(ag, bg, gA, gB, rb, rb2, batch, db, t);
    }
}

template <typename OutT>
__aicore__ inline void EpilogueChunkFloat(
    GlobalTensor<float>& pg, GlobalTensor<OutT>& cg, int64_t srcOff, int64_t dstOff, uint32_t cnt,
    LocalTensor<float>& prod, LocalTensor<OutT>& oldRaw, LocalTensor<float>& tmpF,
    const GemmStridedBatchedExTilingData& t)
{
    DataCopyPad(prod, pg[srcOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    if (t.hasBeta != 0) {
        DataCopyPad(oldRaw, cg[dstOff], RowCopy(cnt, sizeof(OutT)), MakePad<OutT>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (t.alpha != 1.0f) {
        Muls(prod, prod, t.alpha, cnt);
        PipeBarrier<PIPE_V>();
    }
    if (t.hasBeta != 0) {
        if constexpr (IsSameType<OutT, float>::value) {
            if (t.beta == 1.0f) {
                Add(prod, prod, oldRaw, cnt);
            } else {
                Axpy(prod, oldRaw, t.beta, cnt);
            }
        } else {
            Cast(tmpF, oldRaw, RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();
            if (t.beta == 1.0f) {
                Add(prod, prod, tmpF, cnt);
            } else {
                Axpy(prod, tmpF, t.beta, cnt);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    if constexpr (IsSameType<OutT, float>::value) {
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[dstOff], prod, RowCopy(cnt, sizeof(float)));
    } else {
        Cast(oldRaw, prod, RoundMode::CAST_RINT, cnt);
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[dstOff], oldRaw, RowCopy(cnt, sizeof(OutT)));
    }
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
}

template <typename OutT, typename WsT>
__aicore__ inline void EpilogueChunkDispatch(
    GlobalTensor<WsT>& pg, GlobalTensor<OutT>& cg, int64_t srcOff, int64_t dstOff, uint32_t cnt,
    TBuf<TPosition::VECCALC>& b0, TBuf<TPosition::VECCALC>& b1, TBuf<TPosition::VECCALC>& b2,
    const GemmStridedBatchedExTilingData& t)
{
    auto prodI = b0.template Get<int32_t>();
    auto oldRaw = b1.template Get<OutT>();
    auto oldI = b1.template Get<int32_t>();
    auto tmpF = b2.template Get<float>();
    if constexpr (IsSameType<OutT, int32_t>::value) {
        DataCopyPad(prodI, pg[srcOff], RowCopy(cnt, sizeof(int32_t)), MakePad<int32_t>());
        if (t.hasBeta != 0) {
            DataCopyPad(oldI, cg[dstOff], RowCopy(cnt, sizeof(int32_t)), MakePad<int32_t>());
        }
        SyncPipe<HardEvent::MTE2_V>();
        StoreTinyMKChunkOut(cg, dstOff, cnt, prodI, oldI, t);
    } else if constexpr (IsSameType<WsT, int32_t>::value) {
        DataCopyPad(prodI, pg[srcOff], RowCopy(cnt, sizeof(int32_t)), MakePad<int32_t>());
        if (t.hasBeta != 0) {
            DataCopyPad(oldRaw, cg[dstOff], RowCopy(cnt, sizeof(OutT)), MakePad<OutT>());
        }
        SyncPipe<HardEvent::MTE2_V>();
        Cast(tmpF, prodI, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        if (t.alpha != 1.0f) {
            Muls(tmpF, tmpF, t.alpha, cnt);
            PipeBarrier<PIPE_V>();
        }
        if (t.hasBeta != 0) {
            if (t.beta == 1.0f) {
                Add(tmpF, tmpF, oldRaw, cnt);
            } else {
                Axpy(tmpF, oldRaw, t.beta, cnt);
            }
        }
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(cg[dstOff], tmpF, RowCopy(cnt, sizeof(float)));
        SyncPipe<HardEvent::MTE3_MTE2>();
        SyncPipe<HardEvent::MTE3_V>();
    } else {
        auto prod = b0.template Get<float>();
        EpilogueChunkFloat<OutT>(pg, cg, srcOff, dstOff, cnt, prod, oldRaw, tmpF, t);
    }
}

template <typename OutT, typename WsT>
__aicore__ inline void EpilogueTile(
    TBuf<TPosition::VECCALC>& b0, TBuf<TPosition::VECCALC>& b1, TBuf<TPosition::VECCALC>& b2, GM_ADDR ws, GM_ADDR c,
    const GemmStridedBatchedExTilingData& t)
{
    GlobalTensor<WsT> pg;
    GlobalTensor<OutT> cg;
    pg.SetGlobalBuffer(reinterpret_cast<__gm__ WsT*>(ws + t.productOffsetBytes));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    constexpr int64_t kRow = 1024;
    const int64_t planeP = t.nPad * t.mPad;
    const int64_t tasks = static_cast<int64_t>(t.batchCount) * t.logicalN;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t batch = task / t.logicalN;
        const int64_t col = task % t.logicalN;
        const int64_t srcCol = batch * planeP + col * t.mPad;
        const int64_t dstCol = batch * t.strideC + col * t.ldc;
        for (int64_t r0 = 0; r0 < t.logicalM; r0 += kRow) {
            const uint32_t cnt = static_cast<uint32_t>(MinI64(kRow, t.logicalM - r0));
            EpilogueChunkDispatch<OutT, WsT>(pg, cg, srcCol + r0, dstCol + r0, cnt, b0, b1, b2, t);
        }
    }
}

__aicore__ inline void PackComplexScalarMatrix(
    GlobalTensor<float>& srcG, int64_t baseOff, int64_t outerDim, int64_t innerDim, int64_t innerPad, int64_t ld,
    int trans, __gm__ float* dstR, __gm__ float* dstI)
{
    for (int64_t o = 0; o < outerDim; ++o) {
        for (int64_t i = 0; i < innerDim; ++i) {
            const int64_t pos = (trans == 0) ? (baseOff + i + o * ld) : (baseOff + o + i * ld);
            const float fr = srcG.GetValue(2 * pos);
            const float fi = (trans == 2) ? -srcG.GetValue(2 * pos + 1) : srcG.GetValue(2 * pos + 1);
            dstR[o * innerPad + i] = fr;
            dstI[o * innerPad + i] = fi;
        }
    }
}

__aicore__ inline void ComplexPack(GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t)
{
    GlobalTensor<float> ag;
    GlobalTensor<float> bg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    __gm__ float* base = reinterpret_cast<__gm__ float*>(ws + t.packAOffsetBytes);
    const int64_t nkP = t.nPad * t.kPad;
    const int64_t kmP = t.kPad * t.mPad;
    const int64_t ct = t.batchCount;
    for (int64_t batch = GetBlockIdx(); batch < ct; batch += GetBlockNum()) {
        __gm__ float* Br = base + batch * nkP;
        __gm__ float* Bi = base + ct * nkP + batch * nkP;
        __gm__ float* Ar = base + 2 * ct * nkP + batch * kmP;
        __gm__ float* Ai = base + 2 * ct * nkP + ct * kmP + batch * kmP;
        if (t.logicalN < t.nPad || t.logicalK < t.kPad) {
            for (int64_t idx = 0; idx < nkP; ++idx) {
                Br[idx] = 0.0f;
                Bi[idx] = 0.0f;
            }
        }
        if (t.logicalK < t.kPad || t.logicalM < t.mPad) {
            for (int64_t idx = 0; idx < kmP; ++idx) {
                Ar[idx] = 0.0f;
                Ai[idx] = 0.0f;
            }
        }
        PackComplexScalarMatrix(bg, batch * t.strideB, t.logicalN, t.logicalK, t.kPad, t.ldb, t.transB, Br, Bi);
        PackComplexScalarMatrix(ag, batch * t.strideA, t.logicalK, t.logicalM, t.mPad, t.lda, t.transA, Ar, Ai);
    }
}

__aicore__ inline void PackComplexTransTile(
    GlobalTensor<float>& srcG, int64_t srcElemOff, int64_t srcRows, int64_t srcCols, int64_t ld, int trans,
    __gm__ float* dstRBase, __gm__ float* dstIBase, int64_t dstElemOff, int64_t dstStride, int& cfgR, int& cfgC,
    LocalTensor<float>& src, LocalTensor<float>& re, LocalTensor<float>& im, LocalTensor<int32_t>& ixt)
{
    const int64_t L = srcRows * srcCols;
    GlobalTensor<float> gR;
    GlobalTensor<float> gI;
    gR.SetGlobalBuffer(dstRBase);
    gI.SetGlobalBuffer(dstIBase);
    DataCopyPad(
        src, srcG[2 * srcElemOff],
        DataCopyExtParams{
            static_cast<uint16_t>(srcRows), static_cast<uint32_t>(2 * srcCols * 4),
            static_cast<uint32_t>((ld - srcCols) * 8), 0U, 0U},
        MakePad<float>());
    if (static_cast<int>(srcRows) != cfgR || static_cast<int>(srcCols) != cfgC) {
        if (cfgR != -1) {
            SyncPipe<HardEvent::V_S>();
        }
        const int64_t rowFloats = AlignUp32I64(srcCols * 8) / 4;
        for (int64_t c = 0; c < srcCols; ++c) {
            for (int64_t r = 0; r < srcRows; ++r) {
                ixt.SetValue(c * srcRows + r, static_cast<int32_t>((r * rowFloats + 2 * c) * 4));
            }
        }
        cfgR = static_cast<int>(srcRows);
        cfgC = static_cast<int>(srcCols);
        SyncPipe<HardEvent::S_V>();
    }
    SyncPipe<HardEvent::MTE2_V>();
    Gather(re, src, ixt.ReinterpretCast<uint32_t>(), 0, static_cast<uint32_t>(L));
    Gather(im, src, ixt.ReinterpretCast<uint32_t>(), 4, static_cast<uint32_t>(L));
    if (trans == 2) {
        PipeBarrier<PIPE_V>();
        Muls(im, im, -1.0f, static_cast<uint32_t>(L));
    }
    SyncPipe<HardEvent::V_MTE3>();
    const DataCopyExtParams stExt{
        static_cast<uint16_t>(srcCols), static_cast<uint32_t>(srcRows * 4), 0U,
        static_cast<uint32_t>((dstStride - srcRows) * 4), 0U};
    DataCopyPad(gR[dstElemOff], re, stExt);
    DataCopyPad(gI[dstElemOff], im, stExt);
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
}

__aicore__ inline void PackComplexTransPar(
    GlobalTensor<float>& srcG, int64_t stride, int64_t batchCount, int64_t outDim, int64_t inDim, int64_t ld, int trans,
    bool isB, __gm__ float* rAll, __gm__ float* iAll, int64_t planeElems, LocalTensor<float>& src,
    LocalTensor<float>& re, LocalTensor<float>& im, LocalTensor<int32_t>& ixt, int64_t blockNum)
{
    constexpr int64_t kMaxG = 4096;
    const int64_t pB = (inDim < 64) ? (inDim > 0 ? inDim : 1) : 64;
    const int64_t maxRowBytes = isB ? (kMaxG * 8 / pB) : AlignUp32I64(pB * 8);
    const int64_t oBByUb = isB ? ((32768 / pB - 24) / 8) : (32768 / maxRowBytes);
    const int64_t oBCap = MinI64((kMaxG / pB > 0) ? (kMaxG / pB) : 1, oBByUb > 0 ? oBByUb : 1);
    const int64_t oB = MinI64(outDim, oBCap > 0 ? oBCap : 1);
    const int64_t oBt = (outDim + oB - 1) / oB;
    const int64_t tiles = ((inDim + pB - 1) / pB) * oBt;
    int cfgR = -1;
    int cfgC = -1;
    for (int64_t task = GetBlockIdx(); task < batchCount * tiles; task += blockNum) {
        const int64_t batch = task / tiles;
        const int64_t tl = task % tiles;
        const int64_t p0 = (tl / oBt) * pB;
        const int64_t o0 = (tl % oBt) * oB;
        const int64_t pCnt = MinI64(pB, inDim - p0);
        const int64_t oCnt = MinI64(oB, outDim - o0);
        const int64_t srcOff = isB ? (batch * stride + o0 + p0 * ld) : (batch * stride + p0 + o0 * ld);
        const int64_t dstOff = isB ? (o0 * inDim + p0) : (p0 * outDim + o0);
        const int64_t srcRows = isB ? pCnt : oCnt;
        const int64_t srcCols = isB ? oCnt : pCnt;
        const int64_t dstStride = isB ? inDim : outDim;
        PackComplexTransTile(
            srcG, srcOff, srcRows, srcCols, ld, trans, rAll + batch * planeElems, iAll + batch * planeElems, dstOff,
            dstStride, cfgR, cfgC, src, re, im, ixt);
    }
}

__aicore__ inline void PackComplexContigPar(
    GlobalTensor<float>& srcG, int64_t stride, int64_t batchCount, int64_t outerDim, int64_t innerDim, int64_t chunk,
    __gm__ float* rAll, __gm__ float* iAll, int64_t planeElems, LocalTensor<float>& src, LocalTensor<float>& re,
    LocalTensor<float>& im, LocalTensor<int32_t>& ix, int64_t blockNum)
{
    const int64_t oBt = (outerDim + chunk - 1) / chunk;
    for (int64_t task = GetBlockIdx(); task < batchCount * oBt; task += blockNum) {
        const int64_t batch = task / oBt;
        const int64_t o0 = (task % oBt) * chunk;
        const int64_t cnt = MinI64(chunk, outerDim - o0);
        const int64_t L = innerDim * cnt;
        GlobalTensor<float> gR;
        GlobalTensor<float> gI;
        gR.SetGlobalBuffer(rAll + batch * planeElems);
        gI.SetGlobalBuffer(iAll + batch * planeElems);
        DataCopyPad(
            src, srcG[2 * (batch * stride + o0 * innerDim)], RowCopy(static_cast<uint32_t>(2 * L), sizeof(float)),
            MakePad<float>());
        SyncPipe<HardEvent::MTE2_V>();
        Gather(re, src, ix.ReinterpretCast<uint32_t>(), 0, static_cast<uint32_t>(L));
        Gather(im, src, ix.ReinterpretCast<uint32_t>(), 4, static_cast<uint32_t>(L));
        SyncPipe<HardEvent::V_MTE3>();
        DataCopyPad(gR[o0 * innerDim], re, RowCopy(static_cast<uint32_t>(L), sizeof(float)));
        DataCopyPad(gI[o0 * innerDim], im, RowCopy(static_cast<uint32_t>(L), sizeof(float)));
        SyncPipe<HardEvent::MTE3_MTE2>();
        SyncPipe<HardEvent::MTE3_V>();
    }
}

__aicore__ inline void InitComplexDeintIdx(LocalTensor<int32_t>& ix, uint32_t ixInitU)
{
    const uint32_t seedIx = MinU32(8U, ixInitU);
    for (uint32_t i = 0; i < seedIx; ++i) {
        ix.SetValue(i, static_cast<int32_t>(i * 8U));
    }
    SyncPipe<HardEvent::S_V>();
    for (uint32_t len = 8U; len < ixInitU; len <<= 1U) {
        Adds(ix[len], ix, static_cast<int32_t>(len * 8U), MinU32(len, ixInitU - len));
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void PackComplexOneSide(
    GlobalTensor<float>& srcG, int64_t stride, int64_t batchCount, int64_t outerDim, int64_t innerDim, int64_t ld,
    int trans, bool isB, int64_t chunk, __gm__ float* rAll, __gm__ float* iAll, int64_t planeElems,
    LocalTensor<float>& src, LocalTensor<float>& re, LocalTensor<float>& im, LocalTensor<int32_t>& ix,
    LocalTensor<int32_t>& ixt, int64_t blockNum)
{
    if (trans == 0 && ld == innerDim) {
        PackComplexContigPar(
            srcG, stride, batchCount, outerDim, innerDim, chunk, rAll, iAll, planeElems, src, re, im, ix, blockNum);
        return;
    }
    const int64_t transOut = isB ? outerDim : innerDim;
    const int64_t transIn = isB ? innerDim : outerDim;
    if (trans != 0 && ld >= transOut) {
        PackComplexTransPar(
            srcG, stride, batchCount, transOut, transIn, ld, trans, isB, rAll, iAll, planeElems, src, re, im, ixt,
            blockNum);
        return;
    }
    for (int64_t batch = GetBlockIdx(); batch < batchCount; batch += blockNum) {
        PackComplexScalarMatrix(
            srcG, batch * stride, outerDim, innerDim, innerDim, ld, trans, rAll + batch * planeElems,
            iAll + batch * planeElems);
    }
}

__aicore__ inline void ComputeComplexPackChunks(
    const GemmStridedBatchedExTilingData& t, int64_t blockNum, int64_t& Cb, int64_t& Ca)
{
    constexpr int64_t kMaxG = 4096;
    Cb = (t.logicalK > 0 && kMaxG / t.logicalK > 0) ? (kMaxG / t.logicalK) : 1;
    Ca = (t.logicalM > 0 && kMaxG / t.logicalM > 0) ? (kMaxG / t.logicalM) : 1;
    if (t.batchCount >= 16 && t.logicalN <= Cb && t.logicalK <= Ca) {
        Cb = t.logicalN;
        Ca = t.logicalK;
        return;
    }
    const int64_t safeBlocks = (blockNum > 0) ? blockNum : 1;
    const int64_t targetCb = (t.batchCount * t.logicalN + safeBlocks - 1) / safeBlocks;
    const int64_t targetCa = (t.batchCount * t.logicalK + safeBlocks - 1) / safeBlocks;
    Cb = (targetCb > 0 && targetCb < Cb) ? targetCb : Cb;
    Ca = (targetCa > 0 && targetCa < Ca) ? targetCa : Ca;
}

__aicore__ inline void ComplexPackVec(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe,
    int64_t blockNumOverride = 0)
{
    constexpr int64_t kMaxG = 4096;
    if (t.logicalN != t.nPad || t.logicalM != t.mPad || t.logicalK != t.kPad || t.logicalK > kMaxG ||
        t.logicalM > kMaxG) {
        ComplexPack(a, b, ws, t);
        return;
    }
    TBuf<TPosition::VECCALC> srcB;
    TBuf<TPosition::VECCALC> reB;
    TBuf<TPosition::VECCALC> imB;
    TBuf<TPosition::VECCALC> ixB;
    TBuf<TPosition::VECCALC> ixtB;
    pipe.InitBuffer(srcB, 2 * kMaxG * sizeof(float));
    pipe.InitBuffer(reB, kMaxG * sizeof(float));
    pipe.InitBuffer(imB, kMaxG * sizeof(float));
    pipe.InitBuffer(ixB, kMaxG * sizeof(int32_t));
    pipe.InitBuffer(ixtB, kMaxG * sizeof(int32_t));
    auto src = srcB.Get<float>();
    auto re = reB.Get<float>();
    auto im = imB.Get<float>();
    auto ix = ixB.Get<int32_t>();
    auto ixt = ixtB.Get<int32_t>();
    GlobalTensor<float> ag;
    GlobalTensor<float> bg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    __gm__ float* base = reinterpret_cast<__gm__ float*>(ws + t.packAOffsetBytes);
    const int64_t ct = t.batchCount;
    const int64_t nkP = t.logicalN * t.logicalK;
    const int64_t kmP = t.logicalK * t.logicalM;
    const int64_t blockNum = blockNumOverride > 0 ? blockNumOverride : GetBlockNum();
    int64_t Cb = 1;
    int64_t Ca = 1;
    ComputeComplexPackChunks(t, blockNum, Cb, Ca);
    const int64_t maxChunk = (Cb * t.logicalK > Ca * t.logicalM) ? (Cb * t.logicalK) : (Ca * t.logicalM);
    InitComplexDeintIdx(ix, static_cast<uint32_t>(MinI64(kMaxG, maxChunk > 0 ? maxChunk : 1)));
    PackComplexOneSide(
        bg, t.strideB, ct, t.logicalN, t.logicalK, t.ldb, t.transB, true, Cb, base, base + ct * nkP, nkP, src, re, im,
        ix, ixt, blockNum);
    PackComplexOneSide(
        ag, t.strideA, ct, t.logicalK, t.logicalM, t.lda, t.transA, false, Ca, base + 2 * ct * nkP,
        base + 2 * ct * nkP + ct * kmP, kmP, src, re, im, ix, ixt, blockNum);
}

struct ComplexEpiBufs {
    static constexpr int64_t kCh = 1024;
    TBuf<TPosition::VECCALC> p1b;
    TBuf<TPosition::VECCALC> p2b;
    TBuf<TPosition::VECCALC> p3b;
    TBuf<TPosition::VECCALC> p4b;
    TBuf<TPosition::VECCALC> t1b;
    TBuf<TPosition::VECCALC> t2b;
    TBuf<TPosition::VECCALC> oldRb;
    TBuf<TPosition::VECCALC> oldIb;
    TBuf<TPosition::VECCALC> oldRawb;
    TBuf<TPosition::VECCALC> combb;
    TBuf<TPosition::VECCALC> outb;
    TBuf<TPosition::VECCALC> ixDb;
    TBuf<TPosition::VECCALC> ixIb;

    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(p1b, kCh * 4);
        pipe.InitBuffer(p2b, kCh * 4);
        pipe.InitBuffer(p3b, kCh * 4);
        pipe.InitBuffer(p4b, kCh * 4);
        pipe.InitBuffer(t1b, kCh * 4);
        pipe.InitBuffer(t2b, kCh * 4);
        pipe.InitBuffer(oldRb, kCh * 4);
        pipe.InitBuffer(oldIb, kCh * 4);
        pipe.InitBuffer(oldRawb, 2 * kCh * 4);
        pipe.InitBuffer(combb, 2 * kCh * 4);
        pipe.InitBuffer(outb, 2 * kCh * 4);
        pipe.InitBuffer(ixDb, kCh * 4);
        pipe.InitBuffer(ixIb, 2 * kCh * 4);
    }
};

__aicore__ inline void InitComplexEpiIndices(ComplexEpiBufs& b, uint32_t chInit)
{
    auto ixD = b.ixDb.Get<int32_t>();
    auto ixI = b.ixIb.Get<int32_t>();
    const uint32_t seedD = MinU32(8U, chInit);
    for (uint32_t i = 0; i < seedD; ++i) {
        ixD.SetValue(i, static_cast<int32_t>(i * 8U));
    }
    const uint32_t seedP = MinU32(4U, chInit);
    for (uint32_t i = 0; i < seedP; ++i) {
        ixI.SetValue(2U * i, static_cast<int32_t>(i * 4U));
        ixI.SetValue(2U * i + 1U, static_cast<int32_t>((static_cast<uint32_t>(ComplexEpiBufs::kCh) + i) * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    for (uint32_t len = 8U; len < chInit || len < 2U * chInit; len <<= 1U) {
        if (len < chInit) {
            Adds(ixD[len], ixD, static_cast<int32_t>(len * 8U), MinU32(len, chInit - len));
        }
        if (len < 2U * chInit) {
            Adds(ixI[len], ixI, static_cast<int32_t>((len >> 1U) * 4U), MinU32(len, 2U * chInit - len));
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void ApplyComplexEpiBeta(ComplexEpiBufs& b, uint32_t cnt, const GemmStridedBatchedExTilingData& t)
{
    auto p1 = b.p1b.Get<float>();
    auto p2 = b.p2b.Get<float>();
    auto oldR = b.oldRb.Get<float>();
    auto oldI = b.oldIb.Get<float>();
    auto oldRaw = b.oldRawb.Get<float>();
    auto comb = b.combb.Get<float>();
    auto oR = comb;
    auto oI = comb[ComplexEpiBufs::kCh];
    auto ixD = b.ixDb.Get<uint32_t>();
    Gather(oldR, oldRaw, ixD, 0, cnt);
    Gather(oldI, oldRaw, ixD, 4, cnt);
    PipeBarrier<PIPE_V>();
    if (t.beta == 1.0f && t.betaImag == 0.0f) {
        Add(oR, oR, oldR, cnt);
        Add(oI, oI, oldI, cnt);
        return;
    }
    Muls(p1, oldR, t.beta, cnt);
    Muls(p2, oldI, t.betaImag, cnt);
    PipeBarrier<PIPE_V>();
    Sub(p1, p1, p2, cnt);
    PipeBarrier<PIPE_V>();
    Add(oR, oR, p1, cnt);
    PipeBarrier<PIPE_V>();
    Muls(p1, oldI, t.beta, cnt);
    Muls(p2, oldR, t.betaImag, cnt);
    PipeBarrier<PIPE_V>();
    Add(p1, p1, p2, cnt);
    PipeBarrier<PIPE_V>();
    Add(oI, oI, p1, cnt);
}

__aicore__ inline void RunComplexEpiChunk(
    GlobalTensor<float>& gp, GlobalTensor<float>& cg, int64_t srcOff, int64_t dstOff, int64_t planeP, uint32_t cnt,
    ComplexEpiBufs& b, const GemmStridedBatchedExTilingData& t)
{
    auto p1 = b.p1b.Get<float>();
    auto p2 = b.p2b.Get<float>();
    auto p3 = b.p3b.Get<float>();
    auto p4 = b.p4b.Get<float>();
    auto t1 = b.t1b.Get<float>();
    auto t2 = b.t2b.Get<float>();
    auto oldRaw = b.oldRawb.Get<float>();
    auto comb = b.combb.Get<float>();
    auto outRaw = b.outb.Get<float>();
    auto ixI = b.ixIb.Get<uint32_t>();
    auto oR = comb;
    auto oI = comb[ComplexEpiBufs::kCh];
    DataCopyPad(p1, gp[srcOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    DataCopyPad(p2, gp[planeP + srcOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    DataCopyPad(p3, gp[2 * planeP + srcOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    DataCopyPad(p4, gp[3 * planeP + srcOff], RowCopy(cnt, sizeof(float)), MakePad<float>());
    if (t.hasBeta != 0) {
        DataCopyPad(oldRaw, cg[2 * dstOff], RowCopy(2 * cnt, sizeof(float)), MakePad<float>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    if (t.alpha == 1.0f && t.alphaImag == 0.0f) {
        Sub(oR, p1, p2, cnt);
        Add(oI, p3, p4, cnt);
    } else {
        Sub(t1, p1, p2, cnt);
        Add(t2, p3, p4, cnt);
        PipeBarrier<PIPE_V>();
        Muls(oR, t1, t.alpha, cnt);
        Muls(p1, t2, t.alphaImag, cnt);
        PipeBarrier<PIPE_V>();
        Sub(oR, oR, p1, cnt);
        Muls(oI, t2, t.alpha, cnt);
        Muls(p3, t1, t.alphaImag, cnt);
        PipeBarrier<PIPE_V>();
        Add(oI, oI, p3, cnt);
    }
    if (t.hasBeta != 0) {
        ApplyComplexEpiBeta(b, cnt, t);
    }
    PipeBarrier<PIPE_V>();
    Gather(outRaw, comb, ixI, 0, 2 * cnt);
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cg[2 * dstOff], outRaw, RowCopy(2 * cnt, sizeof(float)));
}

__aicore__ inline void ComplexEpilogue(
    GM_ADDR ws, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe, int64_t blockNumOverride = 0)
{
    constexpr int64_t kCh = ComplexEpiBufs::kCh;
    __gm__ float* obase = reinterpret_cast<__gm__ float*>(ws + t.productOffsetBytes);
    GlobalTensor<float> cg;
    GlobalTensor<float> gp;
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
    ComplexEpiBufs buf;
    buf.Init(pipe);
    const int64_t planeP = t.nPad * t.mPad;
    const bool compactFlat = (t.ldc == t.logicalM && t.logicalM == t.mPad && t.logicalN == t.nPad && planeP > 0);
    InitComplexEpiIndices(buf, static_cast<uint32_t>(MinI64(kCh, compactFlat ? planeP : t.logicalM)));
    const int64_t blockNum = blockNumOverride > 0 ? blockNumOverride : GetBlockNum();
    if (compactFlat) {
        const int64_t chunksPerBatch = (planeP + kCh - 1) / kCh;
        const int64_t totalTasks = static_cast<int64_t>(t.batchCount) * chunksPerBatch;
        for (int64_t task = GetBlockIdx(); task < totalTasks; task += blockNum) {
            const int64_t batch = task / chunksPerBatch;
            const int64_t off = (task % chunksPerBatch) * kCh;
            gp.SetGlobalBuffer(obase + batch * 4 * planeP);
            RunComplexEpiChunk(
                gp, cg, off, batch * t.strideC + off, planeP, static_cast<uint32_t>(MinI64(kCh, planeP - off)), buf, t);
            if (task + blockNum < totalTasks) {
                SyncPipe<HardEvent::MTE3_MTE2>();
                SyncPipe<HardEvent::MTE3_V>();
            }
        }
        return;
    }
    const int64_t tasks = static_cast<int64_t>(t.batchCount) * t.logicalN;
    for (int64_t task = GetBlockIdx(); task < tasks; task += blockNum) {
        const int64_t batch = task / t.logicalN;
        const int64_t col = task % t.logicalN;
        gp.SetGlobalBuffer(obase + batch * 4 * planeP + col * t.mPad);
        const int64_t dstCol = batch * t.strideC + col * t.ldc;
        for (int64_t r0 = 0; r0 < t.logicalM; r0 += kCh) {
            RunComplexEpiChunk(
                gp, cg, r0, dstCol + r0, planeP, static_cast<uint32_t>(MinI64(kCh, t.logicalM - r0)), buf, t);
            SyncPipe<HardEvent::MTE3_MTE2>();
            SyncPipe<HardEvent::MTE3_V>();
        }
    }
}

constexpr MatmulShapeParams kSbeC32Shape128{128, 128, 4096, 128, 128, 64};

__aicore__ constexpr MatmulConfig MakeSbeC32StaticConfig128()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kSbeC32Shape128, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

constexpr MatmulApiStaticTiling kSbeC32StaticTiling128 =
    GetMatmulApiTiling<CubeIn<float, false>, CubeIn<float, false>, CubeOut<float>, CubeOut<float>>(
        MakeSbeC32StaticConfig128());

constexpr MatmulShapeParams kSbeC32Shape{64, 64, 4096, 64, 64, 64};

__aicore__ constexpr MatmulConfig MakeSbeC32StaticConfig()
{
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(kSbeC32Shape, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

constexpr MatmulApiStaticTiling kSbeC32StaticTiling =
    GetMatmulApiTiling<CubeIn<float, false>, CubeIn<float, false>, CubeOut<float>, CubeOut<float>>(
        MakeSbeC32StaticConfig());

template <const MatmulApiStaticTiling& Tiling>
__aicore__ inline void ComplexCubeStaticT(GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    MatmulImpl<CubeIn<float, false>, CubeIn<float, false>, CubeOut<float>, CubeOut<float>, Tiling> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    RunComplexCubeLoop(mm, ws, t);
}

template <const MatmulApiStaticTiling& Tiling>
__aicore__ inline void RunC32MixKernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, const GemmStridedBatchedExTilingData& t)
{
    TPipe pipe;
    if ASCEND_IS_AIV {
        const int64_t aivNum = static_cast<int64_t>(GetBlockNum()) * 2;
        ComplexPackVec(a, b, ws, t, pipe, aivNum);
        CrossCoreSetFlag<0, PIPE_MTE3>(7U);
        CrossCoreWaitFlag<0>(7U);
        CrossCoreSetFlag<2, PIPE_MTE3>(10U);
        PipeBarrier<PIPE_ALL>();
        pipe.Reset();
        CrossCoreWaitFlag<2>(11U);
        ComplexEpilogue(ws, c, t, pipe, aivNum);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2>(10U);
        ComplexCubeStaticT<Tiling>(ws, t, pipe);
        CrossCoreSetFlag<0, PIPE_FIX>(8U);
        CrossCoreWaitFlag<0>(8U);
        CrossCoreSetFlag<2, PIPE_FIX>(11U);
    }
}

template <typename InT>
__aicore__ inline void DispatchPackRealType(
    bool nnVecBase, GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t,
    TBuf<TPosition::VECCALC>& rowBuf, TBuf<TPosition::VECCALC>& rowBuf2)
{
    constexpr int64_t elemSz = static_cast<int64_t>(sizeof(InT));
    const bool ubFits = (t.logicalN * AlignUp32I64(t.logicalK * elemSz) <= 32768 * 4) &&
                        (t.logicalK * AlignUp32I64(t.logicalM * elemSz) <= 32768 * 4);
    if (nnVecBase && ubFits) {
        PackRealVec<InT>(a, b, ws, t, rowBuf, rowBuf2);
    } else {
        PackReal<InT>(a, b, ws, t);
    }
}

} // namespace

extern "C" __global__ __aicore__ __vector__ void gemm_sbe_pack_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GemmStridedBatchedExTilingData t)
{
    const auto dc = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if (dc == GEMM_SBE_DTYPE_COMPLEX64) {
        TPipe pipe;
        ComplexPackVec(a, b, ws, t, pipe);
        return;
    }
    const bool nnVec =
        (t.transA == 0 && t.transB == 0 && t.logicalN <= 4096 && t.logicalM <= 4096 && t.logicalK <= 4096 &&
         t.logicalN * t.logicalK <= 32768 && t.logicalK * t.logicalM <= 32768);
    TPipe pipe;
    TBuf<TPosition::VECCALC> rowBuf;
    TBuf<TPosition::VECCALC> rowBuf2;
    pipe.InitBuffer(rowBuf, 32768 * 4);
    pipe.InitBuffer(rowBuf2, 32768 * 2);
    switch (dc) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
        case GEMM_SBE_DTYPE_FP16_FP32:
            DispatchPackRealType<half>(nnVec, a, b, ws, t, rowBuf, rowBuf2);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
        case GEMM_SBE_DTYPE_BF16_FP32:
            DispatchPackRealType<bfloat16_t>(nnVec, a, b, ws, t, rowBuf, rowBuf2);
            break;
        case GEMM_SBE_DTYPE_FP32_FP32:
            DispatchPackRealType<float>(nnVec, a, b, ws, t, rowBuf, rowBuf2);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
        case GEMM_SBE_DTYPE_INT8_FP32:
            DispatchPackRealType<int8_t>(nnVec, a, b, ws, t, rowBuf, rowBuf2);
            break;
        default:
            break;
    }
}

extern "C" __global__ __aicore__ __vector__ void gemm_sbe_epilogue_kernel(
    GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> b0;
    TBuf<TPosition::VECCALC> b1;
    TBuf<TPosition::VECCALC> b2;
    pipe.InitBuffer(b0, 1024 * sizeof(float));
    pipe.InitBuffer(b1, 1024 * sizeof(float));
    pipe.InitBuffer(b2, 1024 * sizeof(float));
    switch (static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase)) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            EpilogueTile<half, float>(b0, b1, b2, ws, c, t);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
        case GEMM_SBE_DTYPE_BF16_FP32:
        case GEMM_SBE_DTYPE_FP32_FP32:
            EpilogueTile<float, float>(b0, b1, b2, ws, c, t);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            EpilogueTile<bfloat16_t, float>(b0, b1, b2, ws, c, t);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
            EpilogueTile<int32_t, int32_t>(b0, b1, b2, ws, c, t);
            break;
        case GEMM_SBE_DTYPE_INT8_FP32:
            EpilogueTile<float, int32_t>(b0, b1, b2, ws, c, t);
            break;
        case GEMM_SBE_DTYPE_COMPLEX64:
            ComplexEpilogue(ws, c, t, pipe);
            break;
        default:
            break;
    }
}

void gemm_strided_batched_ex_pack_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_pack_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, tiling);
}

void gemm_strided_batched_ex_epilogue_launch(
    uint32_t numBlocks, void* stream, GM_ADDR workspace, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_epilogue_kernel<<<numBlocks, nullptr, stream>>>(workspace, c, tiling);
}

extern "C" __global__ __aicore__ void gemm_sbe_c32_mix_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunC32MixKernel<kSbeC32StaticTiling>(a, b, ws, c, t);
}

void gemm_strided_batched_ex_c32_mix_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_c32_mix_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, c, tiling);
}

extern "C" __global__ __aicore__ void gemm_sbe_c32_mix128_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunC32MixKernel<kSbeC32StaticTiling128>(a, b, ws, c, t);
}

void gemm_strided_batched_ex_c32_mix128_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_c32_mix128_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, c, tiling);
}

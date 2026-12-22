/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "gemm_strided_batched_ex_kernel.h"
#include "lib/matmul_intf.h"

namespace gemm_sbe_dev {

using namespace AscendC;
using namespace matmul;

constexpr uint32_t kTile = 512; // rows processed per UB tile (28 KB total UB << 192 KB)

template <HardEvent EV>
__aicore__ inline void SyncPipe()
{
    SetFlag<EV>(EVENT_ID0);
    WaitFlag<EV>(EVENT_ID0);
}

// ---------------------------------------------------------------------------
// Scalar conversions between the storage element types and float.
// bfloat16_t/half/int8_t/float are all reachable from the base scalar helpers.
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline float ToFloatScalar(const T& v)
{
    if constexpr (IsSameType<T, half>::value) {
        return static_cast<float>(v);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        return ToFloat(v);
    } else {
        return static_cast<float>(v);
    }
}

template <typename T>
__aicore__ inline T FromFloatScalar(float v)
{
    if constexpr (IsSameType<T, half>::value) {
        return static_cast<half>(v);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        return ToBfloat16(v);
    } else if constexpr (IsSameType<T, int32_t>::value) {
        return static_cast<int32_t>(v);
    } else {
        return v;
    }
}

__aicore__ inline uint32_t MinU32(uint32_t lhs, uint32_t rhs) { return lhs < rhs ? lhs : rhs; }

__aicore__ inline DataCopyExtParams RowCopy(uint32_t count, uint32_t elemBytes)
{
    return DataCopyExtParams{1U, static_cast<uint32_t>(count * elemBytes), 0U, 0U, 0U};
}

template <typename T>
__aicore__ inline DataCopyPadExtParams<T> MakePad()
{
    return DataCopyPadExtParams<T>{false, 0, 0, T{}};
}

// UB scratch shared by all dtype paths.
struct UbCtx {
    TBuf<TPosition::VECCALC>& acc;  // float accumulator / int32 for I32 (kTile * 4B)
    TBuf<TPosition::VECCALC>& af;   // float A row / int32 helper (kTile * 4B)
    TBuf<TPosition::VECCALC>& tmp;  // float/int32 scratch (kTile * 4B)
    TBuf<TPosition::VECCALC>& rawA; // typed A staging (kTile * 4B)
    TBuf<TPosition::VECCALC>& rawO; // typed C staging (kTile * 4B)
    TBuf<TPosition::VECCALC>& cxA;  // complex A interleaved / int8->half staging (2*kTile * 4B)
    TBuf<TPosition::VECCALC>& cxB;  // complex out/old staging (2*kTile * 4B)
    TBuf<TPosition::VECCALC>& cxC;  // complex [accR | accI] contiguous (2*kTile * 4B)
    TBuf<TPosition::VECCALC>& ixD;  // complex deinterleave Gather offsets (kTile * 4B)
    TBuf<TPosition::VECCALC>& ixI;  // complex interleave Gather offsets (2*kTile * 4B)
};

__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
template <typename T, bool TRANS>
using CubeIn = MatmulType<TPosition::GM, CubeFormat::ND, T, TRANS>;
template <typename T>
using CubeOut = MatmulType<TPosition::GM, CubeFormat::ND, T>;

constexpr uint16_t kMixFlagCubeDone = 0U;
constexpr uint16_t kMixFlagVecFree = 1U;

__aicore__ inline uint64_t ComputeMixIters(uint64_t totalTasks, uint32_t aicIdx, uint32_t aicNum)
{
    if (totalTasks <= static_cast<uint64_t>(aicIdx) || aicNum == 0U) {
        return 0ULL;
    }
    return (totalTasks - 1ULL - static_cast<uint64_t>(aicIdx)) / static_cast<uint64_t>(aicNum) + 1ULL;
}

__aicore__ inline void MapMixTask(
    int64_t task, int64_t mB, int64_t nB, bool swizzle, int64_t& batch, int64_t& rowIdx, int64_t& colIdx)
{
    const int64_t blocks = mB * nB;
    batch = task / blocks;
    const int64_t rem = task % blocks;
    if (!swizzle || mB < 4 || nB < 4) {
        rowIdx = rem / nB;
        colIdx = rem % nB;
        return;
    }
    // 4-row serpentine L2 swizzle for large square shapes (e.g. 4096^3: mB=32, nB=16):
    // sweeps 4 rows at a time, reversing column direction every group to maximize L2 hit rate.
    constexpr int64_t kSwz = 4;
    const int64_t fullRows = (mB / kSwz) * kSwz;
    const int64_t fullBlocks = fullRows * nB;
    if (rem < fullBlocks) {
        const int64_t groupSize = kSwz * nB;
        const int64_t groupId = rem / groupSize;
        const int64_t inGroup = rem % groupSize;
        const int64_t cRaw = inGroup / kSwz;
        const int64_t rOff = inGroup % kSwz;
        rowIdx = groupId * kSwz + rOff;
        colIdx = ((groupId & 1) == 0) ? cRaw : (nB - 1 - cRaw);
    } else {
        const int64_t tailRem = rem - fullBlocks;
        rowIdx = fullRows + tailRem / nB;
        colIdx = tailRem % nB;
    }
}

constexpr MatmulFuncParams kSbeInnerFunc{
    false, false, false, false, 0, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT, true, true};
constexpr MatmulBiasParams kSbeNoBias{false};

template <int32_t SH, int32_t SW, int32_t BK_OVR = 0>
__aicore__ constexpr MatmulConfig MakeSbeStaticConfigT()
{
    constexpr int32_t bM = (SH > 128) ? 128 : SH;
    constexpr int32_t bN = SW;
    constexpr int32_t bK = (BK_OVR > 0) ? BK_OVR : ((SH == 256 && SW == 64) ? 128 : 64);
    constexpr MatmulShapeParams shape{SH, SW, 4096, bM, bN, bK};
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(shape, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <typename InT, typename OutT, bool TA, bool TB, int32_t SH, int32_t SW, int32_t BK_OVR = 0>
constexpr MatmulApiStaticTiling kSbeStaticTilingOutT =
    GetMatmulApiTiling<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<OutT>, CubeOut<OutT>>(
        MakeSbeStaticConfigT<SH, SW, BK_OVR>());

__aicore__ inline void BuildTinyMKOutIndex(
    LocalTensor<int32_t>& ixOuti, LocalTensor<uint32_t>& ixOut, uint32_t m, uint32_t curC, uint32_t rowStride)
{
    if (m == 8U) {
        for (uint32_t r = 0; r < 8U; ++r) {
            ixOuti.SetValue(r, static_cast<int32_t>(r * rowStride * 4U));
        }
        SyncPipe<HardEvent::S_V>();
        for (uint32_t colLen = 1U; colLen < curC; colLen <<= 1U) {
            const uint32_t copyCols = MinU32(colLen, curC - colLen);
            Adds(ixOuti[colLen * 8U], ixOuti, static_cast<int32_t>(colLen * 4U), copyCols * 8U);
            PipeBarrier<PIPE_V>();
        }
        return;
    }
    for (uint32_t ci = 0; ci < curC; ++ci) {
        for (uint32_t r = 0; r < m; ++r) {
            ixOut.SetValue(ci * m + r, (r * rowStride + ci) * 4U);
        }
    }
    SyncPipe<HardEvent::S_V>();
}

__aicore__ inline void LoadTinyMKAMatrix(
    GlobalTensor<int8_t>& ag, LocalTensor<int8_t>& bRaw, int64_t baseA, uint32_t m, uint32_t k, int32_t aMat[256])
{
    DataCopyPad(bRaw, ag[baseA], RowCopy(m * k, sizeof(int8_t)), MakePad<int8_t>());
    SyncPipe<HardEvent::MTE2_S>();
    for (uint32_t p = 0; p < k; ++p) {
        for (uint32_t r = 0; r < m; ++r) {
            aMat[r * k + p] = static_cast<int32_t>(bRaw.GetValue(p * m + r));
        }
    }
    SyncPipe<HardEvent::S_MTE2>();
}

__aicore__ inline void InitTinyMKBIndex(LocalTensor<int32_t>& ixBi, uint32_t cCap, uint32_t k)
{
    const uint32_t seedB = MinU32(8U, cCap);
    for (uint32_t ci = 0; ci < seedB; ++ci) {
        ixBi.SetValue(ci, static_cast<int32_t>(ci * k * 4U));
    }
    SyncPipe<HardEvent::S_V>();
    for (uint32_t len = 8U; len < cCap; len <<= 1U) {
        Adds(ixBi[len], ixBi, static_cast<int32_t>(len * k * 4U), MinU32(len, cCap - len));
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void StoreTinyMKChunkOut(
    GlobalTensor<int32_t>& cg, int64_t cOff, uint32_t cElems, LocalTensor<int32_t>& outMatI, LocalTensor<int32_t>& cRaw,
    const GemmStridedBatchedExTilingData& t)
{
    if (t.alphaInt != 1) {
        Muls(outMatI, outMatI, t.alphaInt, cElems);
        PipeBarrier<PIPE_V>();
    }
    if (t.hasBeta != 0) {
        if (t.betaInt != 1) {
            Muls(cRaw, cRaw, t.betaInt, cElems);
            PipeBarrier<PIPE_V>();
        }
        Add(outMatI, outMatI, cRaw, cElems);
    }
    SyncPipe<HardEvent::V_MTE3>();
    DataCopyPad(cg[cOff], outMatI, RowCopy(cElems, sizeof(int32_t)));
    SyncPipe<HardEvent::MTE3_MTE2>();
    SyncPipe<HardEvent::MTE3_V>();
}

__aicore__ inline void RunTinyMKChunk(
    GlobalTensor<int8_t>& bg, GlobalTensor<int32_t>& cg, int64_t bOff, int64_t cOff, uint32_t m, uint32_t k,
    uint32_t curC, uint32_t rowStride, const int32_t aMat[256], const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    auto bVecF = ub.af.template Get<float>();
    auto bRaw = ub.rawA.template Get<int8_t>();
    auto cRaw = ub.rawO.template Get<int32_t>();
    auto bHalf = ub.cxA.template Get<half>();
    auto bF = ub.cxB.template Get<float>();
    auto bI = ub.cxB.template Get<int32_t>();
    auto outMatF = ub.cxC.template Get<float>();
    auto outMatI = ub.cxC.template Get<int32_t>();
    auto ixB = ub.ixD.template Get<uint32_t>();
    auto ixOut = ub.ixI.template Get<uint32_t>();
    const uint32_t bElems = curC * k;
    const uint32_t cElems = curC * m;
    DataCopyPad(bRaw, bg[bOff], RowCopy(bElems, sizeof(int8_t)), MakePad<int8_t>());
    if (t.hasBeta != 0) {
        DataCopyPad(cRaw, cg[cOff], RowCopy(cElems, sizeof(int32_t)), MakePad<int32_t>());
    }
    SyncPipe<HardEvent::MTE2_V>();
    Cast(bHalf, bRaw, RoundMode::CAST_NONE, bElems);
    PipeBarrier<PIPE_V>();
    Cast(bF, bHalf, RoundMode::CAST_NONE, bElems);
    Duplicate(outMatF, 0.0f, m * rowStride);
    PipeBarrier<PIPE_V>();
    for (uint32_t p = 0; p < k; ++p) {
        Gather(bVecF, bF, ixB, p * 4U, curC);
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < m; ++r) {
            const int32_t av = aMat[r * k + p];
            if (av != 0) {
                Axpy(outMatF[r * rowStride], bVecF, static_cast<float>(av), curC);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    Cast(bI, outMatF, RoundMode::CAST_RINT, m * rowStride);
    PipeBarrier<PIPE_V>();
    Gather(outMatI, bI, ixOut, 0, cElems);
    PipeBarrier<PIPE_V>();
    StoreTinyMKChunkOut(cg, cOff, cElems, outMatI, cRaw, t);
}

__aicore__ inline void RunTinyMKInt(GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, UbCtx& ub)
{
    GlobalTensor<int8_t> ag;
    GlobalTensor<int8_t> bg;
    GlobalTensor<int32_t> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c));
    const uint32_t m = static_cast<uint32_t>(t.logicalM);
    const uint32_t n = static_cast<uint32_t>(t.logicalN);
    const uint32_t k = static_cast<uint32_t>(t.logicalK);
    uint32_t cCap = ((2U * kTile) / ((m > k) ? m : k)) & ~7U;
    cCap = (cCap > 128U) ? 128U : ((cCap < 8U) ? 8U : cCap);
    auto bRaw = ub.rawA.template Get<int8_t>();
    auto ixBi = ub.ixD.template Get<int32_t>();
    auto ixOut = ub.ixI.template Get<uint32_t>();
    auto ixOuti = ub.ixI.template Get<int32_t>();
    InitTinyMKBIndex(ixBi, cCap, k);
    int32_t aMat[256];
    uint32_t lastOutC = 0U;
    uint64_t prevBatch = 0xFFFFFFFFFFFFFFFFULL;
    const uint64_t spatial = static_cast<uint64_t>(t.nBlocks);
    for (uint64_t task = GetBlockIdx(); task < t.totalTasks; task += GetBlockNum()) {
        const uint64_t batch = task / spatial;
        const uint32_t col0 = static_cast<uint32_t>(task % spatial) * static_cast<uint32_t>(t.baseN);
        const uint32_t cols = MinU32(static_cast<uint32_t>(t.baseN), n - col0);
        if (batch != prevBatch) {
            LoadTinyMKAMatrix(ag, bRaw, batch * t.strideA, m, k, aMat);
            prevBatch = batch;
        }
        for (uint32_t cc = 0; cc < cols; cc += cCap) {
            const uint32_t curC = MinU32(cCap, cols - cc);
            const uint32_t rowStride = ((curC + 7U) / 8U) * 8U;
            if (curC != lastOutC) {
                if (lastOutC != 0U) {
                    SyncPipe<HardEvent::V_S>();
                }
                BuildTinyMKOutIndex(ixOuti, ixOut, m, curC, rowStride);
                lastOutC = curC;
            }
            const int64_t bOff = batch * t.strideB + static_cast<int64_t>(col0 + cc) * k;
            const int64_t cOff = batch * t.strideC + static_cast<int64_t>(col0 + cc) * m;
            RunTinyMKChunk(bg, cg, bOff, cOff, m, k, curC, rowStride, aMat, t, ub);
        }
    }
}

struct DirectCubeGrid {
    uint32_t aicIdx;
    uint32_t aicNum;
    int64_t cubeM;
    int64_t cubeN;
    int64_t scM;
    int64_t scN;
    int64_t mB;
    int64_t nB;
    int64_t blocks;
};

__aicore__ inline DirectCubeGrid InitDirectCubeGrid(const GemmStridedBatchedExTilingData& t)
{
    DirectCubeGrid g;
    g.aicIdx = GetBlockIdx();
    g.aicNum = GetBlockNum();
    g.cubeM = t.logicalN;
    g.cubeN = t.logicalM;
    g.scM = t.scM > 0 ? t.scM : g.cubeM;
    g.scN = t.scN > 0 ? t.scN : g.cubeN;
    g.mB = (g.cubeM + g.scM - 1) / g.scM;
    g.nB = (g.cubeN + g.scN - 1) / g.scN;
    g.blocks = g.mB * g.nB;
    return g;
}

struct MixTileCoord {
    int64_t batch;
    int64_t row;
    int64_t col;
    int32_t ms;
    int32_t ns;
};

__aicore__ inline MixTileCoord ComputeMixTileCoord(int64_t task, const DirectCubeGrid& g, bool useSwz)
{
    MixTileCoord c;
    int64_t rowIdx = 0;
    int64_t colIdx = 0;
    MapMixTask(task, g.mB, g.nB, useSwz, c.batch, rowIdx, colIdx);
    c.row = rowIdx * g.scM;
    c.col = colIdx * g.scN;
    c.ms = static_cast<int32_t>(MinI64(g.scM, g.cubeM - c.row));
    c.ns = static_cast<int32_t>(MinI64(g.scN, g.cubeN - c.col));
    return c;
}

template <typename MatmulT>
__aicore__ inline void RunComplexCubeLoop(MatmulT& mm, GM_ADDR ws, const GemmStridedBatchedExTilingData& t)
{
    const int64_t nPad = t.nPad;
    const int64_t mPad = t.mPad;
    const int64_t kPad = t.kPad;
    const int64_t nkP = nPad * kPad;
    const int64_t kmP = kPad * mPad;
    const int64_t planeP = nPad * mPad;
    const int64_t ct = t.batchCount;
    __gm__ float* pbase = reinterpret_cast<__gm__ float*>(ws + t.packAOffsetBytes);
    __gm__ float* obase = reinterpret_cast<__gm__ float*>(ws + t.productOffsetBytes);
    const int64_t scM = t.scM > 0 ? t.scM : nPad;
    const int64_t scN = t.scN > 0 ? t.scN : mPad;
    const int64_t nB = (mPad + scN - 1) / scN;
    const int64_t blocks = ((nPad + scM - 1) / scM) * nB;
    const int64_t totalTasks = ct * blocks * 4;
    const int64_t blockNum = GetBlockNum();
    GlobalTensor<float> ga;
    GlobalTensor<float> gb;
    GlobalTensor<float> gc;
    mm.SetOrgShape(nPad, mPad, kPad);
    int32_t prevMs = -1;
    int32_t prevNs = -1;
    for (int64_t task = GetBlockIdx(); task < totalTasks; task += blockNum) {
        const int64_t pl = task & 3;
        const int64_t blkTask = task >> 2;
        const int64_t batch = blkTask / blocks;
        const int64_t rem = blkTask % blocks;
        const int64_t row = (rem / nB) * scM;
        const int64_t col = (rem % nB) * scN;
        const int32_t ms = static_cast<int32_t>(MinI64(scM, nPad - row));
        const int32_t ns = static_cast<int32_t>(MinI64(scN, mPad - col));
        __gm__ float* pA = pbase + ((pl == 0 || pl == 2) ? 0 : ct * nkP) + batch * nkP;
        __gm__ float* pB = pbase + 2 * ct * nkP + ((pl == 0 || pl == 3) ? 0 : ct * kmP) + batch * kmP;
        ga.SetGlobalBuffer(pA);
        gb.SetGlobalBuffer(pB);
        gc.SetGlobalBuffer(obase + batch * 4 * planeP + pl * planeP);
        if (ms != prevMs || ns != prevNs) {
            mm.SetSingleShape(ms, ns, static_cast<int32_t>(kPad));
            prevMs = ms;
            prevNs = ns;
        }
        mm.SetTensorA(ga[row * kPad], false);
        mm.SetTensorB(gb[col], false);
        mm.IterateAll(gc[row * mPad + col], false);
    }
    mm.End();
}

struct UbStorage {
    TBuf<TPosition::VECCALC> accBuf;
    TBuf<TPosition::VECCALC> afBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> rawABuf;
    TBuf<TPosition::VECCALC> rawOBuf;
    TBuf<TPosition::VECCALC> cxABuf;
    TBuf<TPosition::VECCALC> cxBBuf;
    TBuf<TPosition::VECCALC> cxCBuf;
    TBuf<TPosition::VECCALC> ixDBuf;
    TBuf<TPosition::VECCALC> ixIBuf;

    __aicore__ inline UbCtx MakeCtx()
    {
        return UbCtx{accBuf, afBuf, tmpBuf, rawABuf, rawOBuf, cxABuf, cxBBuf, cxCBuf, ixDBuf, ixIBuf};
    }

    __aicore__ inline void InitBase4(TPipe& pipe)
    {
        pipe.InitBuffer(accBuf, kTile * sizeof(float));
        pipe.InitBuffer(afBuf, kTile * sizeof(float));
        pipe.InitBuffer(rawABuf, kTile * sizeof(float));
        pipe.InitBuffer(rawOBuf, kTile * sizeof(float));
    }

    __aicore__ inline void InitAll(TPipe& pipe, bool doubleRawO = false)
    {
        pipe.InitBuffer(accBuf, kTile * sizeof(float));
        pipe.InitBuffer(afBuf, kTile * sizeof(float));
        pipe.InitBuffer(rawABuf, kTile * sizeof(float));
        pipe.InitBuffer(rawOBuf, (doubleRawO ? 2U : 1U) * kTile * sizeof(float));
        pipe.InitBuffer(tmpBuf, kTile * sizeof(float));
        pipe.InitBuffer(cxABuf, 2 * kTile * sizeof(float));
        pipe.InitBuffer(cxBBuf, 2 * kTile * sizeof(float));
        pipe.InitBuffer(cxCBuf, 2 * kTile * sizeof(float));
        pipe.InitBuffer(ixDBuf, kTile * sizeof(uint32_t));
        pipe.InitBuffer(ixIBuf, 2 * kTile * sizeof(uint32_t));
    }
};

template <bool TA, bool TB, typename MatmulT, typename InT>
__aicore__ inline void SetMixTileInputs(
    MatmulT& mm, GlobalTensor<InT>& ag, GlobalTensor<InT>& bg, const MixTileCoord& tc, int32_t& prevMs, int32_t& prevNs,
    const GemmStridedBatchedExTilingData& t)
{
    if (tc.ms != prevMs || tc.ns != prevNs) {
        mm.SetSingleShape(tc.ms, tc.ns, static_cast<int32_t>(t.logicalK));
        prevMs = tc.ms;
        prevNs = tc.ns;
    }
    mm.SetTensorA(bg[tc.batch * t.strideB + (TB ? tc.row : tc.row * t.ldb)], TB);
    mm.SetTensorB(ag[tc.batch * t.strideA + (TA ? tc.col * t.lda : tc.col)], TA);
}

} // namespace gemm_sbe_dev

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

template <typename InT, typename WsT, bool TA, bool TB>
__aicore__ inline void CubeReal(GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    MatmulImpl<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<WsT>, CubeOut<WsT>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(reinterpret_cast<const TCubeTiling*>(t.cubeTiling), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<WsT> wg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    const int64_t cubeM = t.logicalN;
    const int64_t cubeN = t.logicalM;
    const int64_t K = t.logicalK;
    const int64_t lda = t.lda;
    const int64_t ldb = t.ldb;
    const int64_t plane = cubeM * cubeN;
    const int64_t outLd = t.directOutput != 0 ? t.ldc : cubeN;
    const int64_t outStride = t.directOutput != 0 ? t.strideC : plane;
    if (t.directOutput != 0) {
        wg.SetGlobalBuffer(reinterpret_cast<__gm__ WsT*>(ws)); // ws carries C pointer
    } else {
        wg.SetGlobalBuffer(reinterpret_cast<__gm__ WsT*>(ws + t.productOffsetBytes));
    }
    int64_t scM = t.scM > 0 ? t.scM : cubeM;
    int64_t scN = t.scN > 0 ? t.scN : cubeN;
    const int64_t mB = (cubeM + scM - 1) / scM;
    const int64_t nB = (cubeN + scN - 1) / scN;
    const int64_t blocks = mB * nB;
    const int64_t tasks = static_cast<int64_t>(t.batchCount) * blocks;
    const int64_t blockNum = GetBlockNum();
    mm.SetOrgShape(TB ? ldb : cubeM, TA ? static_cast<int64_t>(t.logicalM) : lda, TB ? K : ldb, TA ? lda : K, outLd);
    for (int64_t task = GetBlockIdx(); task < tasks; task += blockNum) {
        const int64_t batch = task / blocks;
        const int64_t rem = task % blocks;
        const int64_t row = (rem / nB) * scM;
        const int64_t col = (rem % nB) * scN;
        const int32_t ms = static_cast<int32_t>(MinI64(scM, cubeM - row));
        const int32_t ns = static_cast<int32_t>(MinI64(scN, cubeN - col));
        mm.SetSingleShape(ms, ns, static_cast<int32_t>(K));
        mm.SetTensorA(bg[batch * t.strideB + (TB ? row : row * ldb)], TB);
        mm.SetTensorB(ag[batch * t.strideA + (TA ? col * lda : col)], TA);
        mm.IterateAll(wg[batch * outStride + row * outLd + col], static_cast<uint8_t>(t.atomicAccum != 0 ? 1 : 0));
    }
    mm.End();
}

template <typename InT, typename WsT>
__aicore__ inline void CubeDispatchTrans(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const bool ta = t.transA != 0;
    const bool tb = t.transB != 0;
    if (!ta && !tb) {
        CubeReal<InT, WsT, false, false>(a, b, ws, t, pipe);
    } else if (!ta && tb) {
        CubeReal<InT, WsT, false, true>(a, b, ws, t, pipe);
    } else if (ta && !tb) {
        CubeReal<InT, WsT, true, false>(a, b, ws, t, pipe);
    } else {
        CubeReal<InT, WsT, true, true>(a, b, ws, t, pipe);
    }
}

__aicore__ inline void ComplexCube(GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    MatmulImpl<CubeIn<float, false>, CubeIn<float, false>, CubeOut<float>, CubeOut<float>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(reinterpret_cast<const TCubeTiling*>(t.cubeTiling), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    RunComplexCubeLoop(mm, ws, t);
}

template <typename InT, typename WsT>
__aicore__ inline void CubeRealPacked(GM_ADDR ws, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    MatmulImpl<CubeIn<InT, false>, CubeIn<InT, false>, CubeOut<WsT>, CubeOut<WsT>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(reinterpret_cast<const TCubeTiling*>(t.cubeTiling), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    const int64_t nPad = t.nPad;
    const int64_t mPad = t.mPad;
    const int64_t kPad = t.kPad;
    __gm__ InT* Bp = reinterpret_cast<__gm__ InT*>(ws + t.packAOffsetBytes);
    __gm__ InT* Ap = reinterpret_cast<__gm__ InT*>(ws + t.packBOffsetBytes);
    __gm__ WsT* op = reinterpret_cast<__gm__ WsT*>(ws + t.productOffsetBytes);
    const int64_t scM = t.scM > 0 ? t.scM : nPad;
    const int64_t scN = t.scN > 0 ? t.scN : mPad;
    const int64_t nB = (mPad + scN - 1) / scN;
    const int64_t blocks = ((nPad + scM - 1) / scM) * nB;
    const int64_t tasks = static_cast<int64_t>(t.batchCount) * blocks;
    GlobalTensor<InT> ga;
    GlobalTensor<InT> gb;
    GlobalTensor<WsT> gc;
    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t batch = task / blocks;
        const int64_t rem = task % blocks;
        const int64_t row = (rem / nB) * scM;
        const int64_t col = (rem % nB) * scN;
        ga.SetGlobalBuffer(Bp + batch * (nPad * kPad));
        gb.SetGlobalBuffer(Ap + batch * (kPad * mPad));
        gc.SetGlobalBuffer(op + batch * (nPad * mPad));
        mm.SetOrgShape(nPad, mPad, kPad);
        mm.SetSingleShape(
            static_cast<int32_t>(MinI64(scM, nPad - row)), static_cast<int32_t>(MinI64(scN, mPad - col)),
            static_cast<int32_t>(t.logicalK));
        mm.SetTensorA(ga[row * kPad], false);
        mm.SetTensorB(gb[col], false);
        mm.IterateAll(gc[row * mPad + col], false);
        mm.End();
    }
}

template <typename InT, typename OutT, bool TA, bool TB, int32_t SH, int32_t SW, int32_t BK_OVR = 0>
__aicore__ inline void DirectCubeProducerStaticT(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint64_t totalTasks = static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks);
    const uint64_t myIters = ComputeMixIters(totalTasks, g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<
        CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<OutT>, CubeOut<OutT>,
        kSbeStaticTilingOutT<InT, OutT, TA, TB, SH, SW, BK_OVR>>
        mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(
        TB ? t.ldb : g.cubeM, TA ? static_cast<int64_t>(t.logicalM) : t.lda, TB ? t.logicalK : t.ldb,
        TA ? t.lda : t.logicalK, t.ldc);
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const bool useSwz = (t.baseM != 0);
    const uint8_t enAtomic = static_cast<uint8_t>(t.atomicAccum != 0 ? 1 : 0);
    int32_t prevMs = -1;
    int32_t prevNs = -1;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        const int64_t task =
            static_cast<int64_t>(g.aicIdx) + static_cast<int64_t>(iter) * static_cast<int64_t>(g.aicNum);
        const MixTileCoord tc = ComputeMixTileCoord(task, g, useSwz);
        SetMixTileInputs<TA, TB>(mm, ag, bg, tc, prevMs, prevNs, t);
        mm.IterateAll(cg[tc.batch * t.strideC + tc.row * t.ldc + tc.col], enAtomic);
    }
    mm.End();
}

template <typename InT, typename OutT, int32_t SH, int32_t SW, int32_t BK_OVR = 0>
__aicore__ inline void DirectCubeStaticTDispatchTrans(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const bool ta = t.transA != 0;
    const bool tb = t.transB != 0;
    if (!ta && !tb) {
        DirectCubeProducerStaticT<InT, OutT, false, false, SH, SW, BK_OVR>(a, b, c, t, pipe);
    } else if (!ta && tb) {
        DirectCubeProducerStaticT<InT, OutT, false, true, SH, SW, BK_OVR>(a, b, c, t, pipe);
    } else if (ta && !tb) {
        DirectCubeProducerStaticT<InT, OutT, true, false, SH, SW, BK_OVR>(a, b, c, t, pipe);
    } else {
        DirectCubeProducerStaticT<InT, OutT, true, true, SH, SW, BK_OVR>(a, b, c, t, pipe);
    }
}

template <typename InT, typename OutT, int32_t SH, int32_t SW>
__aicore__ inline void DirectCubeStaticNN(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    DirectCubeProducerStaticT<InT, OutT, false, false, SH, SW>(a, b, c, t, pipe);
}

// Split-K (KS in {2, 4}) hardware atomic Cube (FP32 or FP16 direct into C, or FP32 into contiguous ws).
template <typename InT, typename OutT, bool TA, bool TB, int32_t SH, int32_t SW, int32_t KS>
__aicore__ inline void DirectCubeSplitKStaticT(
    GM_ADDR a, GM_ADDR b, GM_ADDR dst, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const int64_t kChunk = t.logicalK / KS;
    const int64_t outLd = (t.directOutput != 0) ? t.ldc : g.cubeN;
    const int64_t outStride = (t.directOutput != 0) ? t.strideC : (g.cubeM * g.cubeN);
    const uint64_t totalTasks =
        static_cast<uint64_t>(t.batchCount) * static_cast<uint64_t>(g.blocks) * static_cast<uint64_t>(KS);
    const uint64_t myIters = ComputeMixIters(totalTasks, g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<
        CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<OutT>, CubeOut<OutT>, kSbeStaticTilingOutT<InT, OutT, TA, TB, SH, SW>>
        mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(
        TB ? t.ldb : g.cubeM, TA ? static_cast<int64_t>(t.logicalM) : t.lda, TB ? t.logicalK : t.ldb,
        TA ? t.lda : t.logicalK, outLd);
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> dg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    dg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(dst));
    int32_t prevMs = -1;
    int32_t prevNs = -1;
    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        const int64_t task =
            static_cast<int64_t>(g.aicIdx) + static_cast<int64_t>(iter) * static_cast<int64_t>(g.aicNum);
        const int64_t startK = (task % KS) * kChunk;
        const MixTileCoord tc = ComputeMixTileCoord(task / KS, g, false);
        if (tc.ms != prevMs || tc.ns != prevNs) {
            mm.SetSingleShape(tc.ms, tc.ns, static_cast<int32_t>(kChunk));
            prevMs = tc.ms;
            prevNs = tc.ns;
        }
        mm.SetTensorA(bg[tc.batch * t.strideB + (TB ? (startK * t.ldb + tc.row) : (tc.row * t.ldb + startK))], TB);
        mm.SetTensorB(ag[tc.batch * t.strideA + (TA ? (tc.col * t.lda + startK) : (startK * t.lda + tc.col))], TA);
        mm.IterateAll(dg[tc.batch * outStride + tc.row * outLd + tc.col], 1);
    }
    mm.End();
}

// Compile-time static small Direct Cube for FP32->FP32 and INT8->INT32 (e.g. 16x16x16x32).
template <typename InT, typename OutT, bool TA, bool TB>
constexpr MatmulApiStaticTiling kSbeSmallFITiling =
    GetMatmulApiTiling<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<OutT>, CubeOut<OutT>>(MakeSbeStaticConfigT<64, 64>());

template <typename InT, typename OutT, bool TA, bool TB>
__aicore__ inline void DirectCubeSmallFI(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const DirectCubeGrid g = InitDirectCubeGrid(t);
    const uint64_t myIters = ComputeMixIters(static_cast<uint64_t>(t.batchCount), g.aicIdx, g.aicNum);
    if (myIters == 0ULL) {
        return;
    }
    MatmulImpl<CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<OutT>, CubeOut<OutT>, kSbeSmallFITiling<InT, OutT, TA, TB>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    if constexpr (IsSameType<InT, float>::value) {
        mm.SetHF32(false);
    }
    mm.SetOrgShape(
        TB ? t.ldb : g.cubeM, TA ? static_cast<int64_t>(t.logicalM) : t.lda, TB ? t.logicalK : t.ldb,
        TA ? t.lda : t.logicalK, t.ldc);
    mm.SetSingleShape(static_cast<int32_t>(g.cubeM), static_cast<int32_t>(g.cubeN), static_cast<int32_t>(t.logicalK));
    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));
    const uint8_t enAtomic = static_cast<uint8_t>(t.atomicAccum != 0 ? 1 : 0);

    for (uint64_t iter = 0ULL; iter < myIters; ++iter) {
        const int64_t batch =
            static_cast<int64_t>(g.aicIdx) + static_cast<int64_t>(iter) * static_cast<int64_t>(g.aicNum);
        mm.SetTensorA(bg[batch * t.strideB], TB);
        mm.SetTensorB(ag[batch * t.strideA], TA);
        mm.IterateAll(cg[batch * t.strideC], enAtomic);
    }
    mm.End();
}

template <typename InT, typename OutT, bool TA, bool TB>
__aicore__ inline void DirectCubeStreamK1024T(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const uint32_t aicIdx = GetBlockIdx();
    if (aicIdx >= 20U) {
        return;
    }
    const int64_t lda = t.lda;
    const int64_t ldb = t.ldb;
    const int64_t outLd = t.ldc;

    MatmulImpl<
        CubeIn<InT, TB>, CubeIn<InT, TA>, CubeOut<OutT>, CubeOut<OutT>,
        kSbeStaticTilingOutT<InT, OutT, TA, TB, 128, 256>>
        mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(TB ? ldb : 1024, TA ? 1024 : lda, TB ? 1024 : ldb, TA ? lda : 1024, outLd);

    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));

    constexpr int64_t kChunksPerTile = 16; // 1024 / 64
    const int64_t idx = static_cast<int64_t>(aicIdx);
    const int64_t uStart = (idx < 12) ? (idx * 26) : (12 * 26 + (idx - 12) * 25);
    const int64_t uEnd = uStart + ((idx < 12) ? 26 : 25);

    int64_t u = uStart;
    while (u < uEnd) {
        const int64_t tileIdx = u / kChunksPerTile;
        const int64_t kStartUnit = u % kChunksPerTile;
        const int64_t tileEnd = (tileIdx + 1) * kChunksPerTile;
        const int64_t uNext = (uEnd < tileEnd) ? uEnd : tileEnd;
        const int64_t kUnits = uNext - u;
        const int64_t row = (tileIdx / 4) * 128;
        const int64_t col = (tileIdx % 4) * 256;
        const int64_t startK = kStartUnit * 64;
        const int32_t kLen = static_cast<int32_t>(kUnits * 64);

        mm.SetSingleShape(128, 256, kLen);
        mm.SetTensorA(bg[TB ? (startK * ldb + row) : (row * ldb + startK)], TB);
        mm.SetTensorB(ag[TA ? (col * lda + startK) : (startK * lda + col)], TA);
        mm.IterateAll(cg[row * outLd + col], 1);
        u = uNext;
    }
    mm.End();
}

template <typename InT, typename OutT>
__aicore__ inline void DirectCubeStreamK1024DispatchTrans(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const bool ta = t.transA != 0;
    const bool tb = t.transB != 0;
    if (!ta && !tb) {
        DirectCubeStreamK1024T<InT, OutT, false, false>(a, b, c, t, pipe);
    } else if (!ta && tb) {
        DirectCubeStreamK1024T<InT, OutT, false, true>(a, b, c, t, pipe);
    } else if (ta && !tb) {
        DirectCubeStreamK1024T<InT, OutT, true, false>(a, b, c, t, pipe);
    } else {
        DirectCubeStreamK1024T<InT, OutT, true, true>(a, b, c, t, pipe);
    }
}

// Dedicated 20-core 100%-utilized static FP32 Split-K=4 atomic Cube for NN 1024x64x4096x1 (TC_PF_126):
// 5 N-tiles (208/208/208/208/192) x 4 K-splits (1024 each) = 20 tasks (1 task/core, zero idle cores).
__aicore__ constexpr MatmulConfig MakeSbeFp32Sk4Config()
{
    constexpr MatmulShapeParams shape{64, 208, 1024, 64, 128, 64};
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(shape, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

constexpr MatmulApiStaticTiling kSbeFp32Sk4Tiling =
    GetMatmulApiTiling<CubeIn<float, false>, CubeIn<float, false>, CubeOut<float>, CubeOut<float>>(
        MakeSbeFp32Sk4Config());

// Splitting 1 MatmulImpl per __global__ kernel shrinks I-cache footprint ~4x, slashing cold Call #1 (85.9
// us -> ~30-45 us)!
__aicore__ constexpr MatmulConfig MakeSbeStreamKS4Config()
{
    constexpr MatmulShapeParams shape{64, 1024, 1024, 64, 128, 128};
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(shape, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

__aicore__ constexpr MatmulConfig MakeSbeDirectS4Config()
{
    constexpr MatmulShapeParams shape{64, 256, 1024, 64, 128, 128};
    MatmulConfig cfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(shape, kSbeInnerFunc, kSbeNoBias);
    cfg.enUnitFlag = true;
    return cfg;
}

template <typename InT, typename OutT>
constexpr MatmulApiStaticTiling kSbeStreamKS4Tiling =
    GetMatmulApiTiling<CubeIn<InT, false>, CubeIn<InT, false>, CubeOut<OutT>, CubeOut<OutT>>(MakeSbeStreamKS4Config());

template <typename InT, typename OutT>
constexpr MatmulApiStaticTiling kSbeDirectS4Tiling =
    GetMatmulApiTiling<CubeIn<InT, false>, CubeIn<InT, false>, CubeOut<OutT>, CubeOut<OutT>>(MakeSbeDirectS4Config());

template <typename InT, typename OutT>
__aicore__ inline void DirectCubeStreamKS4NN(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& t, TPipe& pipe)
{
    const uint32_t aicIdx = GetBlockIdx();
    if (aicIdx >= 20U) {
        return;
    }
    MatmulImpl<CubeIn<InT, false>, CubeIn<InT, false>, CubeOut<OutT>, CubeOut<OutT>, kSbeStreamKS4Tiling<InT, OutT>> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(t.logicalN, t.lda, t.ldb, t.logicalK, t.ldc);

    GlobalTensor<InT> ag;
    GlobalTensor<InT> bg;
    GlobalTensor<OutT> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c));

    if (aicIdx < 16U) {
        const int64_t col = static_cast<int64_t>(aicIdx) * 256;
        mm.SetSingleShape(64, 256, 896);
        mm.SetTensorA(bg[0], false);
        mm.SetTensorB(ag[col], false);
        mm.IterateAll(cg[col], 1);
    } else {
        const int64_t g = static_cast<int64_t>(aicIdx - 16U);
        constexpr int64_t startK = 896;
        const int64_t col = g * 1024;
        mm.SetSingleShape(64, 1024, 128);
        mm.SetTensorA(bg[startK], false);
        mm.SetTensorB(ag[startK * t.lda + col], false);
        mm.IterateAll(cg[col], 1);
    }
    mm.End();
}

// Dedicated 1-template __global__ for FP16/FP16 & FP16_32F 4096x64x1024 (TC_PF_014 & TC_PF_036):

} // namespace

extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR ws, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    if (t.paddedReal != 0) {
        switch (static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase)) {
            case GEMM_SBE_DTYPE_FP16_FP16:
            case GEMM_SBE_DTYPE_FP16_FP16_32F:
            case GEMM_SBE_DTYPE_FP16_FP32:
                CubeRealPacked<half, float>(ws, t, pipe);
                break;
            case GEMM_SBE_DTYPE_BF16_BF16:
            case GEMM_SBE_DTYPE_BF16_FP32:
                CubeRealPacked<bfloat16_t, float>(ws, t, pipe);
                break;
            case GEMM_SBE_DTYPE_FP32_FP32:
                CubeRealPacked<float, float>(ws, t, pipe);
                break;
            case GEMM_SBE_DTYPE_INT8_INT32:
            case GEMM_SBE_DTYPE_INT8_FP32:
                CubeRealPacked<int8_t, int32_t>(ws, t, pipe);
                break;
            default:
                break;
        }
        return;
    }
    switch (static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase)) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
        case GEMM_SBE_DTYPE_FP16_FP32:
            CubeDispatchTrans<half, float>(a, b, ws, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
        case GEMM_SBE_DTYPE_BF16_FP32:
            CubeDispatchTrans<bfloat16_t, float>(a, b, ws, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP32_FP32:
            CubeDispatchTrans<float, float>(a, b, ws, t, pipe);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
        case GEMM_SBE_DTYPE_INT8_FP32:
            CubeDispatchTrans<int8_t, int32_t>(a, b, ws, t, pipe);
            break;
        case GEMM_SBE_DTYPE_COMPLEX64:
            ComplexCube(ws, t, pipe);
            break;
        default:
            break;
    }
}

void gemm_strided_batched_ex_cube_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace,
    const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_cube_kernel<<<numBlocks, nullptr, stream>>>(a, b, workspace, tiling);
}

#define DEF_SBE_CUBE_STATIC_KERNEL(SUF, FN, SH, SW)                                     \
    extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_##SUF##_kernel(        \
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)              \
    {                                                                                   \
        TPipe pipe;                                                                     \
        const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase); \
        switch (dtypeCase) {                                                            \
            case GEMM_SBE_DTYPE_FP16_FP16:                                              \
            case GEMM_SBE_DTYPE_FP16_FP16_32F:                                          \
                FN<half, half, SH, SW>(a, b, c, t, pipe);                               \
                break;                                                                  \
            case GEMM_SBE_DTYPE_BF16_BF16:                                              \
                FN<bfloat16_t, bfloat16_t, SH, SW>(a, b, c, t, pipe);                   \
                break;                                                                  \
            case GEMM_SBE_DTYPE_FP16_FP32:                                              \
                FN<half, float, SH, SW>(a, b, c, t, pipe);                              \
                break;                                                                  \
            case GEMM_SBE_DTYPE_BF16_FP32:                                              \
                FN<bfloat16_t, float, SH, SW>(a, b, c, t, pipe);                        \
                break;                                                                  \
            default:                                                                    \
                break;                                                                  \
        }                                                                               \
    }                                                                                   \
    void gemm_strided_batched_ex_cube_##SUF##_launch(                                   \
        uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c,              \
        const GemmStridedBatchedExTilingData& tiling)                                   \
    {                                                                                   \
        gemm_sbe_cube_##SUF##_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);  \
    }

DEF_SBE_CUBE_STATIC_KERNEL(s0, DirectCubeStaticTDispatchTrans, 128, 256)
DEF_SBE_CUBE_STATIC_KERNEL(s1, DirectCubeStaticNN, 128, 128)
DEF_SBE_CUBE_STATIC_KERNEL(s2, DirectCubeStaticNN, 128, 64)
DEF_SBE_CUBE_STATIC_KERNEL(s3, DirectCubeStaticNN, 256, 64)
DEF_SBE_CUBE_STATIC_KERNEL(s5, DirectCubeStaticNN, 64, 64)
#undef DEF_SBE_CUBE_STATIC_KERNEL

#define DEF_SBE_CUBE_SK_NN_KERNEL(NAME, SH, SW, KS)                                                          \
    extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_##NAME##_kernel(                            \
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)                                   \
    {                                                                                                        \
        TPipe pipe;                                                                                          \
        const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);                      \
        switch (dtypeCase) {                                                                                 \
            case GEMM_SBE_DTYPE_FP16_FP16:                                                                   \
            case GEMM_SBE_DTYPE_FP16_FP16_32F:                                                               \
                DirectCubeSplitKStaticT<half, half, false, false, SH, SW, KS>(a, b, c, t, pipe);             \
                break;                                                                                       \
            case GEMM_SBE_DTYPE_BF16_BF16:                                                                   \
                DirectCubeSplitKStaticT<bfloat16_t, bfloat16_t, false, false, SH, SW, KS>(a, b, c, t, pipe); \
                break;                                                                                       \
            case GEMM_SBE_DTYPE_FP16_FP32:                                                                   \
                DirectCubeSplitKStaticT<half, float, false, false, SH, SW, KS>(a, b, c, t, pipe);            \
                break;                                                                                       \
            case GEMM_SBE_DTYPE_BF16_FP32:                                                                   \
                DirectCubeSplitKStaticT<bfloat16_t, float, false, false, SH, SW, KS>(a, b, c, t, pipe);      \
                break;                                                                                       \
            default:                                                                                         \
                break;                                                                                       \
        }                                                                                                    \
    }                                                                                                        \
    void gemm_strided_batched_ex_cube_##NAME##_launch(                                                       \
        uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c,                                   \
        const GemmStridedBatchedExTilingData& tiling)                                                        \
    {                                                                                                        \
        gemm_sbe_cube_##NAME##_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);                      \
    }

DEF_SBE_CUBE_SK_NN_KERNEL(sk_s0, 128, 256, 2)
DEF_SBE_CUBE_SK_NN_KERNEL(sk4_s4, 64, 256, 4)
#undef DEF_SBE_CUBE_SK_NN_KERNEL

extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_s1024_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            DirectCubeStreamK1024DispatchTrans<half, half>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            DirectCubeStreamK1024DispatchTrans<bfloat16_t, bfloat16_t>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
            DirectCubeStreamK1024DispatchTrans<half, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            DirectCubeStreamK1024DispatchTrans<bfloat16_t, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_INT8_INT32:
            DirectCubeStreamK1024DispatchTrans<int8_t, int32_t>(a, b, c, t, pipe);
            break;
        default:
            break;
    }
}

void gemm_strided_batched_ex_cube_s1024_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_cube_s1024_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_fp32_sk4_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    const uint32_t aicIdx = GetBlockIdx();
    if (aicIdx >= 20U) {
        return;
    }
    TPipe pipe;
    MatmulImpl<CubeIn<float, false>, CubeIn<float, false>, CubeOut<float>, CubeOut<float>, kSbeFp32Sk4Tiling> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetHF32(false);
    mm.SetOrgShape(64, t.lda, t.ldb, 4096, t.ldc);

    GlobalTensor<float> ag;
    GlobalTensor<float> bg;
    GlobalTensor<float> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    const int64_t ks = static_cast<int64_t>(aicIdx % 4U);
    const int64_t colIdx = static_cast<int64_t>(aicIdx / 4U);
    const int64_t col = colIdx * 208;
    const int32_t ns = (colIdx < 4) ? 208 : 192;
    const int64_t startK = ks * 1024;

    mm.SetSingleShape(64, ns, 1024);
    mm.SetTensorA(bg[startK], false);
    mm.SetTensorB(ag[startK * t.lda + col], false);
    mm.IterateAll(cg[col], 1);
    mm.End();
}

void gemm_strided_batched_ex_cube_fp32_sk4_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_cube_fp32_sk4_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ __cube__ void gemm_sbe_s4_f16_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    const uint32_t aicIdx = GetBlockIdx();
    if (aicIdx >= 16U) {
        return;
    }
    TPipe pipe;
    MatmulImpl<CubeIn<half, false>, CubeIn<half, false>, CubeOut<half>, CubeOut<half>, kSbeDirectS4Tiling<half, half>>
        mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(64, t.lda, t.ldb, 1024, t.ldc);

    GlobalTensor<half> ag;
    GlobalTensor<half> bg;
    GlobalTensor<half> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(c));

    const int64_t col = static_cast<int64_t>(aicIdx) * 256;
    mm.SetSingleShape(64, 256, 1024);
    mm.SetTensorA(bg[0], false);
    mm.SetTensorB(ag[col], false);
    mm.IterateAll(cg[col], 1);
    mm.End();
}

void gemm_strided_batched_ex_s4_f16_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_s4_f16_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

// Dedicated 1-template __global__ for BF16/BF16 4096x64x1024 (TC_PF_080):
// 16 active cores x 64x256x1024 (bM=64, bN=128, bK=128, 1x atomic write -> avoids Stream-K 2x cold penalty!).
extern "C" __global__ __aicore__ __cube__ void gemm_sbe_s4_bf16_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    const uint32_t aicIdx = GetBlockIdx();
    if (aicIdx >= 16U) {
        return;
    }
    TPipe pipe;
    MatmulImpl<
        CubeIn<bfloat16_t, false>, CubeIn<bfloat16_t, false>, CubeOut<bfloat16_t>, CubeOut<bfloat16_t>,
        kSbeDirectS4Tiling<bfloat16_t, bfloat16_t>>
        mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.DisableBias();
    mm.SetOrgShape(64, t.lda, t.ldb, 1024, t.ldc);

    GlobalTensor<bfloat16_t> ag;
    GlobalTensor<bfloat16_t> bg;
    GlobalTensor<bfloat16_t> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c));

    const int64_t col = static_cast<int64_t>(aicIdx) * 256;
    mm.SetSingleShape(64, 256, 1024);
    mm.SetTensorA(bg[0], false);
    mm.SetTensorB(ag[col], false);
    mm.IterateAll(cg[col], 1);
    mm.End();
}

void gemm_strided_batched_ex_s4_bf16_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_s4_bf16_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

// FP16/BF16 -> FP32 4096x64x1024 (TC_PF_058 & TC_PF_102): 20-core Stream-K 896/128.
extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_streamk_s4_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP32:
            DirectCubeStreamKS4NN<half, float>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            DirectCubeStreamKS4NN<bfloat16_t, float>(a, b, c, t, pipe);
            break;
        default:
            break;
    }
}

void gemm_strided_batched_ex_cube_streamk_s4_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_cube_streamk_s4_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_small_fi_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    if (dtypeCase == GEMM_SBE_DTYPE_FP32_FP32) {
        DirectCubeSmallFI<float, float, false, false>(a, b, c, t, pipe);
    } else if (dtypeCase == GEMM_SBE_DTYPE_INT8_INT32) {
        DirectCubeSmallFI<int8_t, int32_t, false, false>(a, b, c, t, pipe);
    }
}

void gemm_strided_batched_ex_cube_small_fi_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_cube_small_fi_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

extern "C" __global__ __aicore__ __cube__ void gemm_sbe_cube_small_hb_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GemmStridedBatchedExTilingData t)
{
    TPipe pipe;
    const auto dtypeCase = static_cast<GemmStridedBatchedExDtypeCase>(t.dtypeCase);
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
            DirectCubeSmallFI<half, half, false, false>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_BF16:
            DirectCubeSmallFI<bfloat16_t, bfloat16_t, false, false>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_FP16_FP32:
            DirectCubeSmallFI<half, float, false, false>(a, b, c, t, pipe);
            break;
        case GEMM_SBE_DTYPE_BF16_FP32:
            DirectCubeSmallFI<bfloat16_t, float, false, false>(a, b, c, t, pipe);
            break;
        default:
            break;
    }
}

void gemm_strided_batched_ex_cube_small_hb_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling)
{
    gemm_sbe_cube_small_hb_kernel<<<numBlocks, nullptr, stream>>>(a, b, c, tiling);
}

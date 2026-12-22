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
 * \file gemm_strided_batched_ex_tiling_data.h
 * \brief Host/kernel contract for aclblasGemmStridedBatchedEx on arch22 (Atlas A2/A3).
 *
 * The logical computation is column-major
 *   C_i = alpha * op(A_i) * op(B_i) + beta * C_i,   i = 0 .. batchCount-1,
 * where op(A_i) is m x k, op(B_i) is k x n and C_i is m x n, and the i-th batch
 * starts at A + i*strideA, B + i*strideB and C + i*strideC (units of elements,
 * strides may be negative).
 */

#pragma once

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif

/*!
 * \brief Concrete dtype combinations supported on arch22.
 *
 * These map onto the seven families required by the task's section 2.1 table:
 *   H16, H32, B32, S32, I32, I8F, C32. Families whose Ctype may be either the
 * narrow or FP32 output type (H32, B32) are split into two values so the kernel
 * can pick the correct output/accumulation path. Any other combination (FP8,
 * FP64, Complex-FP64, A/B mismatch, Ctype/computeType mismatch, ...) is rejected
 * by the host as GEMM_SBE_DTYPE_INVALID and returned as ACLBLAS_STATUS_NOT_SUPPORTED.
 */
enum GemmStridedBatchedExDtypeCase : int32_t {
    GEMM_SBE_DTYPE_INVALID = -1,
    GEMM_SBE_DTYPE_FP16_FP16 = 0,     // H16:  A/B/C = FP16,                compute 16F
    GEMM_SBE_DTYPE_FP16_FP16_32F = 1, // H32:  A/B = FP16, C = FP16,        compute 32F
    GEMM_SBE_DTYPE_FP16_FP32 = 2,     // H32:  A/B = FP16, C = FP32,        compute 32F
    GEMM_SBE_DTYPE_BF16_BF16 = 3,     // B32:  A/B = BF16, C = BF16,        compute 32F
    GEMM_SBE_DTYPE_BF16_FP32 = 4,     // B32:  A/B = BF16, C = FP32,        compute 32F
    GEMM_SBE_DTYPE_FP32_FP32 = 5,     // S32:  A/B/C = FP32,                compute 32F
    GEMM_SBE_DTYPE_INT8_INT32 = 6,    // I32:  A/B = INT8, C = INT32,       compute 32I
    GEMM_SBE_DTYPE_INT8_FP32 = 7,     // I8F:  A/B = INT8, C = FP32,        compute 32F
    GEMM_SBE_DTYPE_COMPLEX64 = 8,     // C32:  A/B/C = COMPLEX64,           compute 32F
};

/*!
 * \brief On-host storage kind of the alpha/beta scalars.
 */
enum GemmStridedBatchedExScalarKind : int32_t {
    GEMM_SBE_SCALAR_F16 = 0,     // uint16_t half (H16)
    GEMM_SBE_SCALAR_F32 = 1,     // float (compute 32F families)
    GEMM_SBE_SCALAR_I32 = 2,     // int32_t (I32)
    GEMM_SBE_SCALAR_COMPLEX = 3, // aclblasComplex {real, imag} (C32)
};

/*!
 * \brief Host-computed tiling consumed by the arch22 kernel.
 */
struct GemmStridedBatchedExTilingData {
    // ---- Logical column-major problem ----
    int32_t logicalM; // m: rows of op(A) and C
    int32_t logicalN; // n: cols of op(B) and C
    int32_t logicalK; // k: cols of op(A), rows of op(B)
    int32_t lda;
    int32_t ldb;
    int32_t ldc;

    // ---- Operation / batch / dtype descriptors ----
    int32_t transA; // 0 = N, 1 = T, 2 = C (real: T == C; complex: C conjugates)
    int32_t transB; // 0 = N, 1 = T, 2 = C
    int32_t batchCount;
    int32_t dtypeCase;  // GemmStridedBatchedExDtypeCase
    int32_t scalarKind; // GemmStridedBatchedExScalarKind
    int32_t hasBeta;    // 1 when beta != 0 (C old value participates), else 0
    int32_t scaleOnly;  // 1 when k == 0 or alpha == 0: only C = beta * C, no A/B read

    // ---- Hybrid Cube path (aligned real shapes): pack -> Cube(dynamic tiling) -> epilogue ----
    int32_t useCube;
    int32_t directOutput;
    int32_t atomicAccum;
    int32_t paddedReal;
    int32_t nPad;
    int32_t mPad;
    int32_t kPad;
    int32_t scM; // multi-core singleCoreM (cube M = n)
    int32_t scN; // multi-core singleCoreN (cube N = m)
    int32_t cubeTiling[64];
    int64_t packAOffsetBytes;
    int64_t packBOffsetBytes;
    int64_t productOffsetBytes;
    int64_t prodBatchStride; // complex: product plane batch stride in elements (4*plane)

    // ---- Multi-core dispatch ----
    // The fused logical grid is batchCount * mBlocks * nBlocks tasks,
    //   task = batch * (mBlocks * nBlocks) + blockM * nBlocks + blockN.
    // Task t is handled by cores t, t + usedCoreNum, ... so batchCount itself is
    // spread over cores; when batchCount < usedCoreNum the remaining cores pick up
    // the m/n tile tasks. batchPerCore documents the contiguous batch partition.
    int32_t usedCoreNum;
    int32_t batchPerCore;
    uint64_t totalTasks;
    int32_t mBlocks;
    int32_t nBlocks;
    int32_t kBlocks;

    // ---- Per-direction logical block sizes (m, n, k tiling) ----
    int32_t baseM;
    int32_t baseN;
    int32_t baseK;
    int32_t c0Size;
    int32_t singleCoreM;
    int32_t singleCoreN;

    // ---- Batch strides in elements (may be negative) ----
    int64_t strideA;
    int64_t strideB;
    int64_t strideC;

    // ---- Host scalars: only the fields selected by scalarKind are meaningful ----
    float alpha;
    float beta;
    float alphaImag;
    float betaImag;
    int32_t alphaInt;
    int32_t betaInt;
};

/*!
 * \brief Kernel entry point.
 *
 * Computes every batch directly into C. When tiling.scaleOnly != 0 the kernel
 * only applies C_i = beta * C_i and must not read A/B (which may be null).
 * \param numBlocks number of cores to launch (tiling.usedCoreNum).
 * \param stream    stream bound to the handle.
 */
void gemm_strided_batched_ex_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_pack_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_epilogue_launch(
    uint32_t numBlocks, void* stream, GM_ADDR workspace, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_fused_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_pgemm_launch(
    uint32_t numBlocks, void* stream, GM_ADDR pa, GM_ADDR pb, GM_ADDR pc, const GemmStridedBatchedExTilingData& tiling);

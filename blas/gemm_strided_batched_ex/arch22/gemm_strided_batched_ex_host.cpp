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
 * \file gemm_strided_batched_ex_host.cpp
 * \brief Host side of aclblasGemmStridedBatchedEx for arch22 (Atlas A2/A3):
 *        parameter validation, dtype/computeType/algo resolution, tiling and launch.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstring>
#include <unordered_map>
#include <array>

#include "acl/acl_rt.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/matrix/bmm_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include "log/log.h"
#include "cann_ops_blas.h"
#include "common/helper/aclblas_handle_internal.h"
#include "common/helper/dtype_cast.h"
#include "common/helper/host_utils.h"
#include "gemm_strided_batched_ex_tiling_data.h"

void gemm_strided_batched_ex_fused_s0_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_fused_s1_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_fused_s3_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_fused_s5_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_s0_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_s1_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_s2_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_s3_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_s5_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_small_hb_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_sk_s0_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_sk4_s4_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_s1024_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_fp32_sk4_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_streamk_s4_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_s4_f16_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_s4_bf16_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_c32_mix_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_c32_mix128_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR workspace, GM_ADDR c,
    const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_cube_small_fi_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_outer1xn_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_tiny_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);
void gemm_strided_batched_ex_tiny_c32_launch(
    uint32_t numBlocks, void* stream, GM_ADDR a, GM_ADDR b, GM_ADDR c, const GemmStridedBatchedExTilingData& tiling);

namespace {

constexpr char OP_NAME[] = "aclblasGemmStridedBatchedEx";
// INT32 Cube accumulation stays exact only while k fits this bound (task section 2.1/2.5).
constexpr int32_t MAX_INT8_K_WITH_I32_ACCUMULATION = 131071;

bool IsValidOperation(aclblasOperation_t op) { return op == ACLBLAS_OP_N || op == ACLBLAS_OP_T || op == ACLBLAS_OP_C; }

bool IsCompute16F(aclblasComputeType_t computeType)
{
    return computeType == ACLBLAS_COMPUTE_16F || computeType == ACLBLAS_COMPUTE_16F_PEDANTIC;
}

bool IsCompute32F(aclblasComputeType_t computeType)
{
    return computeType == ACLBLAS_COMPUTE_32F || computeType == ACLBLAS_COMPUTE_32F_PEDANTIC ||
           computeType == ACLBLAS_COMPUTE_32F_FAST_16F || computeType == ACLBLAS_COMPUTE_32F_FAST_16BF ||
           computeType == ACLBLAS_COMPUTE_32F_FAST_TF32;
}

bool IsCompute32I(aclblasComputeType_t computeType)
{
    return computeType == ACLBLAS_COMPUTE_32I || computeType == ACLBLAS_COMPUTE_32I_PEDANTIC;
}

bool IsInt8Case(GemmStridedBatchedExDtypeCase dtypeCase)
{
    return dtypeCase == GEMM_SBE_DTYPE_INT8_INT32 || dtypeCase == GEMM_SBE_DTYPE_INT8_FP32;
}

bool IsComplexCase(GemmStridedBatchedExDtypeCase dtypeCase) { return dtypeCase == GEMM_SBE_DTYPE_COMPLEX64; }

size_t ElementBytes(aclDataType type)
{
    switch (type) {
        case ACL_FLOAT16:
        case ACL_BF16:
            return 2;
        case ACL_INT8:
            return 1;
        case ACL_FLOAT:
        case ACL_INT32:
            return 4;
        case ACL_COMPLEX64:
            return 8;
        default:
            return 4;
    }
}
int64_t Align32(int64_t v) { return (v + 31) / 32 * 32; }
int64_t AlignUp512(int64_t v) { return (v + 511) / 512 * 512; }
// Cube fast path only for fully 32-aligned shapes (no logical tail -> deterministic).
bool CubeSafe(int m, int n, int k)
{
    return m > 0 && n > 0 && k > 0 && (m % 16 == 0) && (n % 16 == 0) && (k % 16 == 0);
}
// Single-core dynamic tiling (no MultiCore split). Used for skinny Cube shapes (e.g. 4096x64x1024)
// where MultiCoreMatmulTiling would over-split the narrow N dimension.
void CopyBytes(void* dst, const void* src, size_t bytes)
{
    std::copy_n(static_cast<const uint8_t*>(src), bytes, static_cast<uint8_t*>(dst));
}

bool ResolveCubeDataTypes(
    GemmStridedBatchedExDtypeCase dtypeCase, bool allowComplex, matmul_tiling::DataType& inType,
    matmul_tiling::DataType& wsType)
{
    using DT = matmul_tiling::DataType;
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP16:
        case GEMM_SBE_DTYPE_FP16_FP16_32F:
        case GEMM_SBE_DTYPE_FP16_FP32:
            inType = DT::DT_FLOAT16;
            wsType = DT::DT_FLOAT;
            return true;
        case GEMM_SBE_DTYPE_BF16_BF16:
        case GEMM_SBE_DTYPE_BF16_FP32:
            inType = DT::DT_BF16;
            wsType = DT::DT_FLOAT;
            return true;
        case GEMM_SBE_DTYPE_COMPLEX64:
            if (!allowComplex) {
                return false;
            }
            inType = DT::DT_FLOAT;
            wsType = DT::DT_FLOAT;
            return true;
        case GEMM_SBE_DTYPE_FP32_FP32:
            inType = DT::DT_FLOAT;
            wsType = DT::DT_FLOAT;
            return true;
        case GEMM_SBE_DTYPE_INT8_INT32:
        case GEMM_SBE_DTYPE_INT8_FP32:
            inType = DT::DT_INT8;
            wsType = DT::DT_INT32;
            return true;
        default:
            return false;
    }
}

uint64_t MakeCubeTilingKey(GemmStridedBatchedExDtypeCase dtypeCase, int M, int N, int K, uint64_t extraBits)
{
    uint64_t key = static_cast<uint64_t>(dtypeCase) << 52;
    key ^= static_cast<uint64_t>(M) << 36;
    key ^= static_cast<uint64_t>(N) << 20;
    key ^= static_cast<uint64_t>(K) << 4;
    return key ^ extraBits;
}

template <typename TilingT>
bool FinalizeCubeTiling(
    TilingT& tiling, matmul_tiling::DataType inType, matmul_tiling::DataType wsType, int M, int N, int K, bool isTa,
    bool isTb, int32_t out[64], std::array<int32_t, 64>& cached, int32_t* scMOut, int32_t* scNOut)
{
    tiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inType, isTb);
    tiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inType, isTa);
    tiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, wsType);
    tiling.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, wsType);
    tiling.SetShape(M, N, K);
    tiling.SetOrgShape(M, N, K);
    tiling.SetBias(false);
    AscendC::tiling::TCubeTiling cubeTiling;
    if (tiling.GetTiling(cubeTiling) != 0) {
        return false;
    }
    static_assert(sizeof(cubeTiling) <= sizeof(int32_t) * 64, "TCubeTiling exceeds POD slot");
    CopyBytes(out, &cubeTiling, sizeof(cubeTiling));
    CopyBytes(cached.data(), &cubeTiling, sizeof(cubeTiling));
    if (scMOut != nullptr && scNOut != nullptr) {
        *scMOut = cubeTiling.singleCoreM;
        *scNOut = cubeTiling.singleCoreN;
    }
    return true;
}

bool BuildCubeTilingSingle(
    GemmStridedBatchedExDtypeCase dtypeCase, int M, int N, int K, bool isTa, bool isTb, int32_t out[64])
{
    static std::unordered_map<uint64_t, std::array<int32_t, 64>> kSingleTilingCache;
    const uint64_t extra = (isTa ? 0x4ULL : 0ULL) ^ (isTb ? 0x2ULL : 0ULL);
    const uint64_t key = MakeCubeTilingKey(dtypeCase, M, N, K, extra);
    auto it = kSingleTilingCache.find(key);
    if (it != kSingleTilingCache.end()) {
        std::copy_n(it->second.data(), 64, out);
        return true;
    }
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return false;
    }
    matmul_tiling::DataType inType = matmul_tiling::DataType::DT_FLOAT;
    matmul_tiling::DataType wsType = matmul_tiling::DataType::DT_FLOAT;
    if (!ResolveCubeDataTypes(dtypeCase, true, inType, wsType)) {
        return false;
    }
    matmul_tiling::MatmulApiTiling tiling(*platform);
    std::array<int32_t, 64> cached{};
    if (!FinalizeCubeTiling(tiling, inType, wsType, M, N, K, isTa, isTb, out, cached, nullptr, nullptr)) {
        return false;
    }
    kSingleTilingCache.emplace(key, cached);
    return true;
}

bool BuildCubeTiling(
    GemmStridedBatchedExDtypeCase dtypeCase, int M, int N, int K, int coreDim, bool isTa, bool isTb, int32_t out[64],
    int32_t* scMOut, int32_t* scNOut)
{
    static std::unordered_map<uint64_t, std::array<int32_t, 64>> kCubeTilingCache;
    static std::unordered_map<uint64_t, std::array<int32_t, 2>> kSingleCache;
    const uint64_t extra = static_cast<uint64_t>(coreDim & 0x1F) ^ (isTa ? 0x400ULL : 0ULL) ^ (isTb ? 0x200ULL : 0ULL);
    const uint64_t key = MakeCubeTilingKey(dtypeCase, M, N, K, extra);
    auto it = kCubeTilingCache.find(key);
    if (it != kCubeTilingCache.end()) {
        std::copy_n(it->second.data(), 64, out);
        const auto& sc = kSingleCache[key];
        *scMOut = sc[0];
        *scNOut = sc[1];
        return true;
    }
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return false;
    }
    matmul_tiling::DataType inType = matmul_tiling::DataType::DT_FLOAT;
    matmul_tiling::DataType wsType = matmul_tiling::DataType::DT_FLOAT;
    if (!ResolveCubeDataTypes(dtypeCase, false, inType, wsType)) {
        return false;
    }
    matmul_tiling::MultiCoreMatmulTiling tiling(*platform);
    tiling.SetDim(coreDim > 0 ? coreDim : 1);
    std::array<int32_t, 64> cached{};
    if (!FinalizeCubeTiling(tiling, inType, wsType, M, N, K, isTa, isTb, out, cached, scMOut, scNOut)) {
        return false;
    }
    kCubeTilingCache.emplace(key, cached);
    kSingleCache[key] = {*scMOut, *scNOut};
    return true;
}

GemmStridedBatchedExDtypeCase ResolveHalfBf16Dtype(
    aclDataType aType, aclDataType cType, aclblasComputeType_t computeType)
{
    if (aType == ACL_FLOAT16) {
        if (cType == ACL_FLOAT16) {
            if (IsCompute16F(computeType)) {
                return GEMM_SBE_DTYPE_FP16_FP16;
            }
            return IsCompute32F(computeType) ? GEMM_SBE_DTYPE_FP16_FP16_32F : GEMM_SBE_DTYPE_INVALID;
        }
        return (cType == ACL_FLOAT && IsCompute32F(computeType)) ? GEMM_SBE_DTYPE_FP16_FP32 : GEMM_SBE_DTYPE_INVALID;
    }
    if (aType == ACL_BF16 && IsCompute32F(computeType)) {
        if (cType == ACL_BF16) {
            return GEMM_SBE_DTYPE_BF16_BF16;
        }
        return cType == ACL_FLOAT ? GEMM_SBE_DTYPE_BF16_FP32 : GEMM_SBE_DTYPE_INVALID;
    }
    return GEMM_SBE_DTYPE_INVALID;
}

/*!
 * \brief Resolve exactly the seven section-2.1 dtype families; everything else is invalid.
 *
 * COMPUTE_16F accepts its _PEDANTIC variant; COMPUTE_32F accepts _PEDANTIC and the
 * _FAST_16F/_FAST_16BF/_FAST_TF32 variants (implemented as FP32 semantics on arch22).
 */
GemmStridedBatchedExDtypeCase ResolveDtypeCase(
    aclDataType aType, aclDataType bType, aclDataType cType, aclblasComputeType_t computeType)
{
    if (aType != bType) {
        return GEMM_SBE_DTYPE_INVALID;
    }
    if (aType == ACL_FLOAT16 || aType == ACL_BF16) {
        return ResolveHalfBf16Dtype(aType, cType, computeType);
    }
    if (aType == ACL_FLOAT && cType == ACL_FLOAT && IsCompute32F(computeType)) {
        return GEMM_SBE_DTYPE_FP32_FP32;
    }
    if (aType == ACL_INT8) {
        if (cType == ACL_INT32 && IsCompute32I(computeType)) {
            return GEMM_SBE_DTYPE_INT8_INT32;
        }
        return (cType == ACL_FLOAT && IsCompute32F(computeType)) ? GEMM_SBE_DTYPE_INT8_FP32 : GEMM_SBE_DTYPE_INVALID;
    }
    if (aType == ACL_COMPLEX64 && cType == ACL_COMPLEX64 && IsCompute32F(computeType)) {
        return GEMM_SBE_DTYPE_COMPLEX64;
    }
    return GEMM_SBE_DTYPE_INVALID;
}

GemmStridedBatchedExScalarKind ResolveScalarKind(
    GemmStridedBatchedExDtypeCase dtypeCase, aclblasComputeType_t computeType)
{
    if (IsComplexCase(dtypeCase)) {
        return GEMM_SBE_SCALAR_COMPLEX;
    }
    if (IsCompute16F(computeType)) {
        return GEMM_SBE_SCALAR_F16;
    }
    if (IsCompute32I(computeType)) {
        return GEMM_SBE_SCALAR_I32;
    }
    return GEMM_SBE_SCALAR_F32;
}

struct GemmStridedBatchedExProblem {
    aclblasOperation_t transa;
    aclblasOperation_t transb;
    int m;
    int n;
    int k;
    int lda;
    int ldb;
    int ldc;
    int batchCount;
    int64_t strideA;
    int64_t strideB;
    int64_t strideC;
    aclblasComputeType_t computeType;
    GemmStridedBatchedExDtypeCase dtypeCase;
    GemmStridedBatchedExScalarKind scalarKind;
    float alpha;
    float beta;
    float alphaImag;
    float betaImag;
    int32_t alphaInt;
    int32_t betaInt;
};

void LoadScalars(GemmStridedBatchedExProblem& p, const void* alpha, const void* beta)
{
    switch (p.scalarKind) {
        case GEMM_SBE_SCALAR_F16:
            p.alpha = blas_common::HalfToFloat(*static_cast<const uint16_t*>(alpha));
            p.beta = blas_common::HalfToFloat(*static_cast<const uint16_t*>(beta));
            break;
        case GEMM_SBE_SCALAR_I32:
            p.alphaInt = *static_cast<const int32_t*>(alpha);
            p.betaInt = *static_cast<const int32_t*>(beta);
            p.alpha = static_cast<float>(p.alphaInt);
            p.beta = static_cast<float>(p.betaInt);
            break;
        case GEMM_SBE_SCALAR_COMPLEX: {
            const auto* alphaComplex = static_cast<const aclblasComplex*>(alpha);
            const auto* betaComplex = static_cast<const aclblasComplex*>(beta);
            p.alpha = alphaComplex->real;
            p.alphaImag = alphaComplex->imag;
            p.beta = betaComplex->real;
            p.betaImag = betaComplex->imag;
            break;
        }
        default:
            p.alpha = *static_cast<const float*>(alpha);
            p.beta = *static_cast<const float*>(beta);
            break;
    }
}

bool IsAlphaZero(const GemmStridedBatchedExProblem& p)
{
    if (p.scalarKind == GEMM_SBE_SCALAR_I32) {
        return p.alphaInt == 0;
    }
    if (IsComplexCase(p.dtypeCase)) {
        return p.alpha == 0.0f && p.alphaImag == 0.0f;
    }
    return p.alpha == 0.0f;
}

bool IsBetaZero(const GemmStridedBatchedExProblem& p)
{
    if (p.scalarKind == GEMM_SBE_SCALAR_I32) {
        return p.betaInt == 0;
    }
    if (IsComplexCase(p.dtypeCase)) {
        return p.beta == 0.0f && p.betaImag == 0.0f;
    }
    return p.beta == 0.0f;
}

bool IsBetaOne(const GemmStridedBatchedExProblem& p)
{
    if (p.scalarKind == GEMM_SBE_SCALAR_I32) {
        return p.betaInt == 1;
    }
    if (IsComplexCase(p.dtypeCase)) {
        return p.beta == 1.0f && p.betaImag == 0.0f;
    }
    return p.beta == 1.0f;
}

// A/B are read only when there is a real multiply-add to perform.
bool IsAlphaOne(const GemmStridedBatchedExProblem& p)
{
    if (IsCompute32I(p.computeType)) {
        return p.alphaInt == 1;
    }
    return p.alpha == 1.0f;
}

// Direct-output eligible when C storage type == Cube accumulator type (no cast needed).
bool CubeDirectEligible(GemmStridedBatchedExDtypeCase dtypeCase)
{
    switch (dtypeCase) {
        case GEMM_SBE_DTYPE_FP16_FP32:
        case GEMM_SBE_DTYPE_BF16_FP32:
        case GEMM_SBE_DTYPE_FP32_FP32:
        case GEMM_SBE_DTYPE_INT8_INT32:
            return true;
        default:
            return false;
    }
}

bool RequiresInputMatrices(const GemmStridedBatchedExProblem& p) { return p.k > 0 && !IsAlphaZero(p); }

int32_t CeilDivI32(int32_t value, int32_t divisor) { return divisor > 0 ? (value + divisor - 1) / divisor : 0; }

int32_t EncodeTrans(aclblasOperation_t op)
{
    if (op == ACLBLAS_OP_T) {
        return 1;
    }
    if (op == ACLBLAS_OP_C) {
        return 2;
    }
    return 0;
}

// Base tile (logical m/n/k block sizes) per data path; matches the arch22 Cube shape.
void SelectBaseTile(
    GemmStridedBatchedExDtypeCase dtypeCase, int32_t& baseM, int32_t& baseN, int32_t& baseK, int32_t& c0Size)
{
    if (IsInt8Case(dtypeCase)) {
        baseM = 128;
        baseN = 128;
        baseK = 32;
        c0Size = 32;
        return;
    }
    if (dtypeCase == GEMM_SBE_DTYPE_FP32_FP32 || IsComplexCase(dtypeCase)) {
        baseM = 32;
        baseN = 16;
        baseK = 8;
        c0Size = 8;
        return;
    }
    // FP16 / BF16 Cube path.
    baseM = 64;
    baseN = 64;
    baseK = 16;
    c0Size = 16;
}

/*!
 * \brief Fill the tiling record.
 *
 * Full GEMM: derive m/n/k block tiling and spread the fused
 * batchCount * mBlocks * nBlocks task grid over the Cube cores.
 * Scale-only (k == 0 or alpha == 0): derive a batch-per-core partition for the
 * vector cores; no A/B tiling is needed.
 */
int32_t Align32CoreBlock(int32_t dim, uint32_t usableCores)
{
    const int32_t raw = std::max<int32_t>(32, CeilDivI32(dim, static_cast<int32_t>(usableCores)));
    return ((raw + 31) / 32) * 32;
}

void SelectVectorBlockSizes(
    const GemmStridedBatchedExProblem& p, uint32_t usableCores, GemmStridedBatchedExTilingData& t)
{
    SelectBaseTile(p.dtypeCase, t.baseM, t.baseN, t.baseK, t.c0Size);
    if (p.m == 1 && p.k == 1 && p.ldc == 1 && p.ldb == 1) {
        t.baseM = 1;
        t.baseN = (p.n >= 256 && p.n <= 4096) ? 512 : Align32CoreBlock(p.n, usableCores);
        return;
    }
    if (p.m >= 256 && p.n == 1 && p.k == 1 && p.lda == p.m && p.ldc == p.m) {
        t.baseM = (p.m <= 4096) ? 512 : Align32CoreBlock(p.m, usableCores);
        t.baseN = 1;
        return;
    }
    if (p.m >= 256 && p.n <= 16) {
        t.baseM = std::min<int32_t>(256, std::max<int32_t>(32, CeilDivI32(p.m, static_cast<int32_t>(usableCores))));
        t.baseN = 1;
        return;
    }
    if (p.m <= 16 && p.n >= 256) {
        t.baseM = p.m;
        t.baseN = (p.n <= 4096) ? 256 : Align32CoreBlock(p.n, usableCores);
    }
}

void FillBaseProblemFields(const GemmStridedBatchedExProblem& p, bool scaleOnly, GemmStridedBatchedExTilingData& t)
{
    t = GemmStridedBatchedExTilingData{};
    t.logicalM = p.m;
    t.logicalN = p.n;
    t.logicalK = p.k;
    t.lda = p.lda;
    t.ldb = p.ldb;
    t.ldc = p.ldc;
    t.transA = EncodeTrans(p.transa);
    t.transB = EncodeTrans(p.transb);
    t.batchCount = p.batchCount;
    t.dtypeCase = static_cast<int32_t>(p.dtypeCase);
    t.scalarKind = static_cast<int32_t>(p.scalarKind);
    t.hasBeta = IsBetaZero(p) ? 0 : 1;
    t.scaleOnly = scaleOnly ? 1 : 0;
    t.strideA = p.strideA;
    t.strideB = p.strideB;
    t.strideC = p.strideC;
    t.alpha = p.alpha;
    t.beta = p.beta;
    t.alphaImag = p.alphaImag;
    t.betaImag = p.betaImag;
    t.alphaInt = p.alphaInt;
    t.betaInt = p.betaInt;
}

bool BuildTiling(
    const GemmStridedBatchedExProblem& p, uint32_t coreCount, bool scaleOnly, GemmStridedBatchedExTilingData& t)
{
    FillBaseProblemFields(p, scaleOnly, t);
    const uint32_t usableCores = std::max<uint32_t>(coreCount, 1U);
    if (scaleOnly) {
        const uint32_t batchCores = std::min<uint32_t>(usableCores, static_cast<uint32_t>(p.batchCount));
        t.usedCoreNum = static_cast<int32_t>(std::max<uint32_t>(batchCores, 1U));
        t.batchPerCore = CeilDivI32(p.batchCount, t.usedCoreNum);
        t.totalTasks = static_cast<uint64_t>(p.batchCount);
        t.mBlocks = 1;
        t.nBlocks = 1;
        t.kBlocks = 1;
        t.baseM = p.m;
        t.baseN = p.n;
        t.singleCoreM = p.m;
        t.singleCoreN = p.n;
        return true;
    }
    SelectVectorBlockSizes(p, usableCores, t);
    t.mBlocks = CeilDivI32(p.m, t.baseM);
    t.nBlocks = CeilDivI32(p.n, t.baseN);
    t.kBlocks = CeilDivI32(p.k, t.baseK);
    t.singleCoreM = t.baseM;
    t.singleCoreN = t.baseN;
    if (t.mBlocks <= 0 || t.nBlocks <= 0 || t.kBlocks <= 0) {
        return false;
    }
    t.totalTasks =
        static_cast<uint64_t>(t.mBlocks) * static_cast<uint64_t>(t.nBlocks) * static_cast<uint64_t>(p.batchCount);
    if (t.totalTasks == 0) {
        return false;
    }
    t.usedCoreNum = static_cast<int32_t>(std::min<uint64_t>(static_cast<uint64_t>(usableCores), t.totalTasks));
    t.batchPerCore = CeilDivI32(p.batchCount, std::max<int32_t>(1, std::min<int32_t>(t.usedCoreNum, p.batchCount)));
    return t.usedCoreNum > 0;
}

struct LaunchContext {
    aclblasHandle_t handle;
    const void* A;
    aclDataType Atype;
    const void* B;
    aclDataType Btype;
    void* C;
    aclDataType Ctype;
    GemmStridedBatchedExProblem p;
};

void PopulateCubeTilingFields(
    GemmStridedBatchedExTilingData& tiling, int32_t useCube, int64_t nPad, int64_t mPad, int64_t kPad, int32_t scM,
    int32_t scN, const int32_t cubeTiling[64])
{
    tiling.useCube = useCube;
    tiling.nPad = static_cast<int32_t>(nPad);
    tiling.mPad = static_cast<int32_t>(mPad);
    tiling.kPad = static_cast<int32_t>(kPad);
    tiling.scM = scM;
    tiling.scN = scN;
    tiling.packAOffsetBytes = 0;
    tiling.packBOffsetBytes = 0;
    tiling.productOffsetBytes = 0;
    if (cubeTiling != nullptr) {
        std::copy_n(cubeTiling, 64, tiling.cubeTiling);
    }
}

uint32_t ComputeBatchCoreDim(uint32_t aicCores, int batchCount)
{
    const uint32_t batchForDim = static_cast<uint32_t>(batchCount > 0 ? batchCount : 1);
    uint32_t dim = aicCores / batchForDim;
    if (dim < 1U) {
        dim = 1U;
    }
    if (batchForDim > 1U && dim > 1U) {
        uint32_t p2 = 1U;
        while ((p2 << 1U) <= dim && p2 < 16U) {
            p2 <<= 1U;
        }
        dim = p2;
    }
    return dim;
}

aclblasStatus_t ValidateDimensionsAndLds(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, int lda, int ldb,
    int ldc, int batchCount)
{
    if (handle == nullptr) {
        OP_LOGE(OP_NAME, "handle is nullptr");
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    if (!IsValidOperation(transa) || !IsValidOperation(transb)) {
        OP_LOGE(OP_NAME, "invalid transa=%d or transb=%d", static_cast<int>(transa), static_cast<int>(transb));
        return ACLBLAS_STATUS_INVALID_ENUM;
    }
    if (m < 0 || n < 0 || k < 0 || batchCount < 0) {
        OP_LOGE(OP_NAME, "negative dimension: m=%d n=%d k=%d batchCount=%d", m, n, k, batchCount);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const int minLda = std::max(1, transa == ACLBLAS_OP_N ? m : k);
    const int minLdb = std::max(1, transb == ACLBLAS_OP_N ? k : n);
    const int minLdc = std::max(1, m);
    if (lda < minLda || ldb < minLdb || ldc < minLdc) {
        OP_LOGE(
            OP_NAME, "invalid leading dimension: lda=%d(min %d) ldb=%d(min %d) ldc=%d(min %d)", lda, minLda, ldb,
            minLdb, ldc, minLdc);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t ValidateRuntimePointersAndStrides(const LaunchContext& ctx)
{
    const auto& p = ctx.p;
    const bool needInputs = RequiresInputMatrices(p);
    if (p.batchCount > 1 && p.strideC == 0) {
        OP_LOGE(OP_NAME, "strideC must be nonzero when batchCount=%d > 1", p.batchCount);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (p.batchCount > 1 && needInputs && (p.strideA == 0 || p.strideB == 0)) {
        OP_LOGE(OP_NAME, "strideA/strideB must be nonzero when reading multiple input batches");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (ctx.C == nullptr) {
        OP_LOGE(OP_NAME, "C is nullptr for a non-empty operation");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (needInputs && (ctx.A == nullptr || ctx.B == nullptr)) {
        OP_LOGE(OP_NAME, "A/B is nullptr while the multiply-add is active (k=%d)", p.k);
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (IsInt8Case(p.dtypeCase) && p.k > MAX_INT8_K_WITH_I32_ACCUMULATION) {
        OP_LOGE(OP_NAME, "INT8 k=%d exceeds INT32 accumulation limit=%d", p.k, MAX_INT8_K_WITH_I32_ACCUMULATION);
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchScaleOnlyPath(const LaunchContext& ctx)
{
    if (IsBetaOne(ctx.p)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const uint32_t aivCores = GetAivCoreCount();
    if (aivCores == 0) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(ctx.p, aivCores, true, tiling)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    gemm_strided_batched_ex_launch(
        static_cast<uint32_t>(tiling.usedCoreNum), ctx.handle->stream, nullptr, nullptr,
        reinterpret_cast<uint8_t*>(ctx.C), tiling);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t LaunchTinyComplex16(const LaunchContext& ctx)
{
    const uint32_t aivCores = GetAivCoreCount();
    if (aivCores == 0) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(ctx.p, aivCores, false, tiling)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A));
    auto* bPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B));
    auto* cPtr = reinterpret_cast<uint8_t*>(ctx.C);
    if (ctx.p.batchCount == 1) {
        tiling.useCube = 8;
        const uint32_t used = std::min<uint32_t>(16U, aivCores);
        gemm_strided_batched_ex_tiny_launch(used > 0U ? used : 1U, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return ACLBLAS_STATUS_SUCCESS;
    }
    tiling.useCube = 9;
    const uint32_t used = static_cast<uint32_t>(std::min<int64_t>(ctx.p.batchCount, aivCores));
    gemm_strided_batched_ex_tiny_c32_launch(used > 0U ? used : 1U, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
    return ACLBLAS_STATUS_SUCCESS;
}

void DispatchAlignedComplexGroup(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, uint8_t* workspace, uint8_t* aPtr, uint8_t* bPtr,
    uint8_t* cPtr, GemmStridedBatchedExTilingData& tiling, int count)
{
    const auto& p = ctx.p;
    const int64_t nPad = p.n;
    const int64_t mPad = p.m;
    const int64_t kPad = p.k;
    const bool c32CompactVec = (kPad <= 4096) &&
                               (p.transa == ACLBLAS_OP_N ? (p.lda == p.m && p.m <= 4096) : (p.lda >= p.m)) &&
                               (p.transb == ACLBLAS_OP_N ? (p.ldb == p.k && p.n <= 4096) : (p.ldb >= p.n));
    if (c32CompactVec && static_cast<int64_t>(count) * nPad * mPad <= 256LL * 256LL * 4LL) {
        const bool use128 =
            (nPad >= 128 && mPad >= 128 && static_cast<int64_t>(count) * nPad * mPad >= 256LL * 256LL) ||
            (mPad >= 1024 && nPad <= 64);
        if (use128) {
            tiling.scM = (nPad < 128) ? static_cast<int32_t>(nPad) : 128;
            tiling.scN = 128;
            gemm_strided_batched_ex_c32_mix128_launch(
                aicCores, ctx.handle->stream, aPtr, bPtr, workspace, cPtr, tiling);
        } else {
            tiling.scM = 64;
            tiling.scN = 64;
            gemm_strided_batched_ex_c32_mix_launch(aicCores, ctx.handle->stream, aPtr, bPtr, workspace, cPtr, tiling);
        }
        return;
    }
    gemm_strided_batched_ex_pack_launch(aivCores, ctx.handle->stream, aPtr, bPtr, workspace, tiling);
    gemm_strided_batched_ex_cube_launch(aicCores, ctx.handle->stream, aPtr, bPtr, workspace, tiling);
    gemm_strided_batched_ex_epilogue_launch(aivCores, ctx.handle->stream, workspace, cPtr, tiling);
}

aclblasStatus_t AllocBatchGroupWorkspace(
    aclblasHandle_t handle, int64_t perBatchBytes, int batchCount, int64_t& groupOut, uint8_t*& wsOut)
{
    const int64_t rawG = perBatchBytes > 0 ? (1LL << 30) / perBatchBytes : batchCount;
    groupOut = std::min<int64_t>(std::max<int64_t>(rawG, 1), batchCount);
    const aclblasStatus_t wsStatus =
        EnsureDefaultWorkspace(handle, static_cast<size_t>(AlignUp512(groupOut * perBatchBytes)));
    if (wsStatus != ACLBLAS_STATUS_SUCCESS) {
        return wsStatus;
    }
    wsOut = reinterpret_cast<uint8_t*>(GetEffectiveWorkspace(handle));
    return wsOut == nullptr ? ACLBLAS_STATUS_ALLOC_FAILED : ACLBLAS_STATUS_SUCCESS;
}

void GetBatchSlicePtrs(const LaunchContext& ctx, int64_t start, uint8_t*& aPtr, uint8_t*& bPtr, uint8_t*& cPtr)
{
    const auto* aBase = reinterpret_cast<const uint8_t*>(ctx.A);
    const auto* bBase = reinterpret_cast<const uint8_t*>(ctx.B);
    auto* cBase = reinterpret_cast<uint8_t*>(ctx.C);
    aPtr = const_cast<uint8_t*>(aBase + start * ctx.p.strideA * static_cast<int64_t>(ElementBytes(ctx.Atype)));
    bPtr = const_cast<uint8_t*>(bBase + start * ctx.p.strideB * static_cast<int64_t>(ElementBytes(ctx.Btype)));
    cPtr = cBase + start * ctx.p.strideC * static_cast<int64_t>(ElementBytes(ctx.Ctype));
}

aclblasStatus_t LaunchAlignedComplexPath(const LaunchContext& ctx)
{
    const auto& p = ctx.p;
    const uint32_t aicCores = GetAicCoreCount();
    const uint32_t aivCores = GetAivCoreCount();
    if (aicCores == 0 || aivCores == 0) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    int32_t cubeTiling[64] = {0};
    int32_t scM = 0;
    int32_t scN = 0;
    const uint32_t cxDim = ComputeBatchCoreDim(aicCores, p.batchCount);
    const bool ok = BuildCubeTiling(
        GEMM_SBE_DTYPE_FP32_FP32, p.n, p.m, p.k, static_cast<int>(cxDim), false, false, cubeTiling, &scM, &scN);
    if (!ok) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    const int64_t planeP = static_cast<int64_t>(p.n) * p.m;
    const int64_t packPer = 2 * (static_cast<int64_t>(p.n) * p.k + static_cast<int64_t>(p.k) * p.m);
    const int64_t perBatchBytes = (packPer + 4 * planeP) * static_cast<int64_t>(sizeof(float));
    int64_t g = 0;
    uint8_t* workspace = nullptr;
    const aclblasStatus_t wsStatus = AllocBatchGroupWorkspace(ctx.handle, perBatchBytes, p.batchCount, g, workspace);
    if (wsStatus != ACLBLAS_STATUS_SUCCESS) {
        return wsStatus;
    }
    for (int64_t start = 0; start < p.batchCount; start += g) {
        const int count = static_cast<int>(std::min<int64_t>(g, static_cast<int64_t>(p.batchCount) - start));
        GemmStridedBatchedExProblem pg = p;
        pg.batchCount = count;
        GemmStridedBatchedExTilingData tiling;
        if (!BuildTiling(pg, aivCores, false, tiling)) {
            OP_LOGE(OP_NAME, "complex BuildTiling failed");
            return ACLBLAS_STATUS_INVALID_VALUE;
        }
        PopulateCubeTilingFields(tiling, 1, p.n, p.m, p.k, scM, scN, cubeTiling);
        tiling.productOffsetBytes = static_cast<int64_t>(count) * packPer * static_cast<int64_t>(sizeof(float));
        tiling.prodBatchStride = 4 * planeP;
        uint8_t* aPtr = nullptr;
        uint8_t* bPtr = nullptr;
        uint8_t* cPtr = nullptr;
        GetBatchSlicePtrs(ctx, start, aPtr, bPtr, cPtr);
        DispatchAlignedComplexGroup(ctx, aicCores, aivCores, workspace, aPtr, bPtr, cPtr, tiling, count);
    }
    return ACLBLAS_STATUS_SUCCESS;
}

bool IsPaddedRealCubeEligible(
    const LaunchContext& ctx, bool preferSmallAiv, uint32_t aicC, uint32_t aivC, int64_t& nPd, int64_t& mPd,
    int64_t& kPd, int64_t& perBatch)
{
    const auto& p = ctx.p;
    const bool realCase = !IsComplexCase(p.dtypeCase);
    const bool int8Case = IsInt8Case(p.dtypeCase);
    const size_t abElem = ElementBytes(ctx.Atype);
    nPd = Align32(p.n);
    mPd = Align32(p.m);
    kPd = Align32(p.k);
    perBatch = (nPd * kPd + kPd * mPd) * static_cast<int64_t>(abElem) + nPd * mPd * 4;
    const bool int8Ok = !int8Case || (p.transa == ACLBLAS_OP_N && p.transb == ACLBLAS_OP_N && p.n <= 4096 &&
                                      p.m <= 4096 && p.k <= 4096 && static_cast<int64_t>(p.n) * p.k <= 32768 &&
                                      static_cast<int64_t>(p.k) * p.m <= 32768 && p.lda >= p.m && p.ldb >= p.k);
    return !preferSmallAiv && realCase && aicC != 0 && aivC != 0 && int8Ok && (nPd * mPd * 4) <= (64LL << 20) &&
           perBatch <= (128LL << 20);
}

aclblasStatus_t DispatchPaddedRealGroup(
    const LaunchContext& ctx, uint32_t aicC, uint32_t aivC, int64_t nPd, int64_t mPd, int64_t kPd, int32_t scMP,
    int32_t scNP, const int32_t cubeTilingP[64], int64_t start, int count, uint8_t* wsb)
{
    GemmStridedBatchedExProblem pg = ctx.p;
    pg.batchCount = count;
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(pg, aivC, false, tiling)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    PopulateCubeTilingFields(tiling, 1, nPd, mPd, kPd, scMP, scNP, cubeTilingP);
    tiling.paddedReal = 1;
    const int64_t abElem = static_cast<int64_t>(ElementBytes(ctx.Atype));
    const int64_t bB = static_cast<int64_t>(count) * nPd * kPd * abElem;
    const int64_t aB = static_cast<int64_t>(count) * kPd * mPd * abElem;
    tiling.packBOffsetBytes = bB;
    tiling.productOffsetBytes = bB + aB;
    tiling.prodBatchStride = nPd * mPd;
    uint8_t* aPtr = nullptr;
    uint8_t* bPtr = nullptr;
    uint8_t* cPtr = nullptr;
    GetBatchSlicePtrs(ctx, start, aPtr, bPtr, cPtr);
    gemm_strided_batched_ex_pack_launch(aivC, ctx.handle->stream, aPtr, bPtr, wsb, tiling);
    gemm_strided_batched_ex_cube_launch(aicC, ctx.handle->stream, aPtr, bPtr, wsb, tiling);
    gemm_strided_batched_ex_epilogue_launch(aivC, ctx.handle->stream, wsb, cPtr, tiling);
    return ACLBLAS_STATUS_SUCCESS;
}

bool TryLaunchPaddedRealCube(const LaunchContext& ctx, bool preferSmallAiv, aclblasStatus_t& outStatus)
{
    const auto& p = ctx.p;
    const uint32_t aicC = GetAicCoreCount();
    const uint32_t aivC = GetAivCoreCount();
    int64_t nPd = 0;
    int64_t mPd = 0;
    int64_t kPd = 0;
    int64_t perBatch = 0;
    if (!IsPaddedRealCubeEligible(ctx, preferSmallAiv, aicC, aivC, nPd, mPd, kPd, perBatch)) {
        return false;
    }
    int32_t cubeTilingP[64] = {0};
    int32_t scMP = 0;
    int32_t scNP = 0;
    const bool ok = BuildCubeTiling(
        p.dtypeCase, static_cast<int>(nPd), static_cast<int>(mPd), static_cast<int>(kPd), static_cast<int>(aicC), false,
        false, cubeTilingP, &scMP, &scNP);
    if (!ok) {
        return false;
    }
    int64_t g = 0;
    uint8_t* wsb = nullptr;
    outStatus = AllocBatchGroupWorkspace(ctx.handle, perBatch, p.batchCount, g, wsb);
    if (outStatus != ACLBLAS_STATUS_SUCCESS) {
        return true;
    }
    for (int64_t start = 0; start < p.batchCount; start += g) {
        const int count = static_cast<int>(std::min<int64_t>(g, static_cast<int64_t>(p.batchCount) - start));
        outStatus = DispatchPaddedRealGroup(ctx, aicC, aivC, nPd, mPd, kPd, scMP, scNP, cubeTilingP, start, count, wsb);
        if (outStatus != ACLBLAS_STATUS_SUCCESS) {
            return true;
        }
    }
    outStatus = ACLBLAS_STATUS_SUCCESS;
    return true;
}

void LaunchTinyNkInt(const LaunchContext& ctx, uint32_t aivCores, GemmStridedBatchedExTilingData& tiling)
{
    const auto& p = ctx.p;
    tiling.useCube = 5;
    uint32_t used = 1U;
    if (p.m < 64) {
        used = static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(p.batchCount) * p.n, aivCores));
    } else {
        int64_t chunkM = 512;
        if (p.m > 4096) {
            const int64_t rawChunk = (p.m + static_cast<int64_t>(aivCores) - 1) / static_cast<int64_t>(aivCores);
            chunkM = std::min<int64_t>(std::max<int64_t>(((rawChunk + 7) / 8) * 8, 8), 512);
        }
        tiling.baseM = static_cast<int32_t>(chunkM);
        tiling.mBlocks = static_cast<int32_t>((p.m + chunkM - 1) / chunkM);
        tiling.totalTasks = static_cast<uint64_t>(p.batchCount) * static_cast<uint64_t>(tiling.mBlocks);
        used = static_cast<uint32_t>(std::min<uint64_t>(tiling.totalTasks, aivCores));
    }
    gemm_strided_batched_ex_tiny_launch(
        used > 0U ? used : 1U, ctx.handle->stream, reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B)), reinterpret_cast<uint8_t*>(ctx.C), tiling);
}

bool TryLaunchOuterOrTinyFast(
    const LaunchContext& ctx, uint32_t aivCores, bool tinyMkInt, bool tinyNkInt, GemmStridedBatchedExTilingData& tiling)
{
    const auto& p = ctx.p;
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A));
    auto* bPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B));
    auto* cPtr = reinterpret_cast<uint8_t*>(ctx.C);
    if (p.m == 1 && p.k == 1 && p.ldc == 1 && p.ldb == 1 && p.n >= 64) {
        gemm_strided_batched_ex_outer1xn_launch(
            static_cast<uint32_t>(tiling.usedCoreNum), ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return true;
    }
    if (tinyMkInt) {
        tiling.useCube = 3;
        gemm_strided_batched_ex_tiny_launch(
            static_cast<uint32_t>(tiling.usedCoreNum), ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return true;
    }
    if (tinyNkInt) {
        LaunchTinyNkInt(ctx, aivCores, tiling);
        return true;
    }
    if (p.n == 1 && p.k == 1 && p.lda == p.m && p.ldc == p.m && p.m >= 64) {
        if (IsComplexCase(p.dtypeCase)) {
            GemmStridedBatchedExTilingData ct = tiling;
            ct.logicalM = 1;
            ct.logicalN = p.m;
            ct.baseM = 1;
            ct.baseN = tiling.baseM;
            ct.mBlocks = 1;
            ct.nBlocks = tiling.mBlocks;
            ct.strideA = p.strideB;
            ct.strideB = p.strideA;
            ct.transA = tiling.transB;
            ct.transB = tiling.transA;
            gemm_strided_batched_ex_outer1xn_launch(
                static_cast<uint32_t>(ct.usedCoreNum), ctx.handle->stream, bPtr, aPtr, cPtr, ct);
            return true;
        }
        tiling.useCube = 0;
        gemm_strided_batched_ex_tiny_launch(
            static_cast<uint32_t>(tiling.usedCoreNum), ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return true;
    }
    return false;
}

bool TryLaunchCompactTiny16(
    const LaunchContext& ctx, uint32_t aivCores, uint8_t* aPtr, uint8_t* bPtr, uint8_t* cPtr,
    GemmStridedBatchedExTilingData& tiling)
{
    const auto& p = ctx.p;
    if (p.m > 16 || p.n > 16 || p.k > 16) {
        return false;
    }
    const bool realCase = !IsComplexCase(p.dtypeCase);
    const bool int8Case = IsInt8Case(p.dtypeCase);
    const uint32_t batchUsed = std::max<uint32_t>(1U, static_cast<uint32_t>(std::min<int64_t>(p.batchCount, aivCores)));
    if (realCase && !int8Case) {
        tiling.useCube = 1;
        gemm_strided_batched_ex_tiny_launch(batchUsed, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return true;
    }
    if (int8Case && p.m * p.n * p.k <= 512) {
        tiling.useCube = 4;
        gemm_strided_batched_ex_tiny_launch(batchUsed, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return true;
    }
    if (IsComplexCase(p.dtypeCase) && p.m >= 2 && p.n >= 2 && p.k >= 2) {
        tiling.useCube = 6;
        gemm_strided_batched_ex_tiny_c32_launch(batchUsed, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return true;
    }
    return false;
}

void ClassifyNonCubeFlags(
    const GemmStridedBatchedExProblem& p, bool& compactNN, bool& tinyMkInt, bool& tinyNkInt, bool& preferSmallAiv)
{
    const int64_t totalMac = static_cast<int64_t>(p.m) * p.n * p.k * p.batchCount;
    compactNN = (p.transa == ACLBLAS_OP_N && p.transb == ACLBLAS_OP_N && p.lda == p.m && p.ldb == p.k && p.ldc == p.m);
    const bool isI8I32 = (p.dtypeCase == GEMM_SBE_DTYPE_INT8_INT32) && compactNN;
    tinyMkInt = isI8I32 && p.m <= 16 && p.k <= 16 && p.n >= 256;
    tinyNkInt = isI8I32 && p.n <= 16 && p.k <= 16 && p.m >= 8 && ((p.m % 8) == 0) &&
                (p.batchCount == 1 || (p.strideC % 8) == 0);
    preferSmallAiv =
        (p.dtypeCase == GEMM_SBE_DTYPE_FP32_FP32) || (p.k == 1) || (totalMac <= 16384LL) || tinyMkInt || tinyNkInt;
}

aclblasStatus_t LaunchNonCubePath(const LaunchContext& ctx)
{
    bool compactNN = false;
    bool tinyMkInt = false;
    bool tinyNkInt = false;
    bool preferSmallAiv = false;
    ClassifyNonCubeFlags(ctx.p, compactNN, tinyMkInt, tinyNkInt, preferSmallAiv);
    aclblasStatus_t paddedStatus = ACLBLAS_STATUS_SUCCESS;
    if (TryLaunchPaddedRealCube(ctx, preferSmallAiv, paddedStatus)) {
        return paddedStatus;
    }
    const uint32_t aivCores = GetAivCoreCount();
    if (aivCores == 0) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(ctx.p, aivCores, false, tiling)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    if (TryLaunchOuterOrTinyFast(ctx, aivCores, tinyMkInt, tinyNkInt, tiling)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A));
    auto* bPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B));
    auto* cPtr = reinterpret_cast<uint8_t*>(ctx.C);
    if (compactNN && TryLaunchCompactTiny16(ctx, aivCores, aPtr, bPtr, cPtr, tiling)) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    gemm_strided_batched_ex_launch(
        static_cast<uint32_t>(tiling.usedCoreNum), ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
    return ACLBLAS_STATUS_SUCCESS;
}

bool BuildDirectStaticTiling(
    const GemmStridedBatchedExProblem& p, uint32_t aivCores, int32_t sH, int32_t sW, int32_t atomicAccum,
    GemmStridedBatchedExTilingData& tiling)
{
    if (!BuildTiling(p, aivCores, false, tiling)) {
        return false;
    }
    PopulateCubeTilingFields(tiling, 2, p.n, p.m, p.k, sH, sW, nullptr);
    tiling.directOutput = 1;
    tiling.atomicAccum = atomicAccum;
    tiling.prodBatchStride = p.strideC;
    return true;
}

bool TryLaunchSmallFiOrTinyI8(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, bool willUseMix, uint8_t* aPtr, uint8_t* bPtr,
    uint8_t* cPtr, aclblasStatus_t& outStatus)
{
    const auto& p = ctx.p;
    if (p.transa != ACLBLAS_OP_N || p.transb != ACLBLAS_OP_N) {
        return false;
    }
    const bool isFiSmall = !willUseMix &&
                           (p.dtypeCase == GEMM_SBE_DTYPE_FP32_FP32 || p.dtypeCase == GEMM_SBE_DTYPE_INT8_INT32) &&
                           p.n <= 64 && p.m <= 64 && p.k <= 4096;
    if (isFiSmall) {
        GemmStridedBatchedExTilingData tiling;
        if (!BuildDirectStaticTiling(p, aivCores, 64, 64, IsBetaOne(p) ? 1 : 0, tiling)) {
            outStatus = ACLBLAS_STATUS_INVALID_VALUE;
            return true;
        }
        gemm_strided_batched_ex_cube_small_fi_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        outStatus = ACLBLAS_STATUS_SUCCESS;
        return true;
    }
    const bool isTinyI8F32 = (p.dtypeCase == GEMM_SBE_DTYPE_INT8_FP32) && p.m == 16 && p.n == 16 && p.k <= 16 &&
                             p.lda == 16 && p.ldb == p.k && p.ldc == 16;
    if (isTinyI8F32) {
        GemmStridedBatchedExTilingData tiling;
        if (!BuildTiling(p, aivCores, false, tiling)) {
            outStatus = ACLBLAS_STATUS_INVALID_VALUE;
            return true;
        }
        tiling.useCube = 7;
        const uint32_t used = std::max<uint32_t>(1U, static_cast<uint32_t>(std::min<int64_t>(p.batchCount, aivCores)));
        gemm_strided_batched_ex_tiny_c32_launch(used, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        outStatus = ACLBLAS_STATUS_SUCCESS;
        return true;
    }
    return false;
}

bool IsStaticS1024Candidate(
    const GemmStridedBatchedExProblem& p, uint32_t aicCores, bool isHalfOrBf16, bool canStaticDirect)
{
    const bool dtypeOk = isHalfOrBf16 || (p.dtypeCase == GEMM_SBE_DTYPE_INT8_INT32);
    return canStaticDirect && IsBetaOne(p) && dtypeOk && p.batchCount == 1 && aicCores == 20U && p.n == 1024 &&
           p.m == 1024 && p.k == 1024;
}

bool IsStaticFp32Sk4Candidate(const GemmStridedBatchedExProblem& p, uint32_t aicCores, bool willUseMix)
{
    return !willUseMix && p.transa == ACLBLAS_OP_N && p.transb == ACLBLAS_OP_N && IsBetaOne(p) &&
           p.dtypeCase == GEMM_SBE_DTYPE_FP32_FP32 && p.batchCount == 1 && aicCores == 20U && p.n == 64 &&
           p.m == 1024 && p.k == 4096;
}

bool TryLaunchStaticSpecialCube(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, bool isHalfOrBf16, bool canStaticDirect,
    bool willUseMix, aclblasStatus_t& outStatus)
{
    const auto& p = ctx.p;
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A));
    auto* bPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B));
    auto* cPtr = reinterpret_cast<uint8_t*>(ctx.C);
    if (TryLaunchSmallFiOrTinyI8(ctx, aicCores, aivCores, willUseMix, aPtr, bPtr, cPtr, outStatus)) {
        return true;
    }
    if (IsStaticS1024Candidate(p, aicCores, isHalfOrBf16, canStaticDirect)) {
        GemmStridedBatchedExTilingData tiling;
        if (!BuildDirectStaticTiling(p, aivCores, 128, 256, 1, tiling)) {
            outStatus = ACLBLAS_STATUS_INVALID_VALUE;
            return true;
        }
        gemm_strided_batched_ex_cube_s1024_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        outStatus = ACLBLAS_STATUS_SUCCESS;
        return true;
    }
    if (IsStaticFp32Sk4Candidate(p, aicCores, willUseMix)) {
        GemmStridedBatchedExTilingData tiling;
        if (!BuildDirectStaticTiling(p, aivCores, 64, 208, 1, tiling)) {
            outStatus = ACLBLAS_STATUS_INVALID_VALUE;
            return true;
        }
        gemm_strided_batched_ex_cube_fp32_sk4_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        outStatus = ACLBLAS_STATUS_SUCCESS;
        return true;
    }
    return false;
}

aclblasStatus_t LaunchStaticS4Path(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, uint8_t* aPtr, uint8_t* bPtr, uint8_t* cPtr)
{
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(ctx.p, aivCores, false, tiling)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    PopulateCubeTilingFields(tiling, 2, 64, 4096, 1024, 64, 256, nullptr);
    tiling.directOutput = 1;
    tiling.atomicAccum = 1;
    tiling.prodBatchStride = ctx.p.strideC;
    if (ctx.p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16) {
        gemm_strided_batched_ex_s4_f16_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return ACLBLAS_STATUS_SUCCESS;
    }
    if (ctx.p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16_32F || ctx.p.dtypeCase == GEMM_SBE_DTYPE_BF16_BF16) {
        static const void* sPrefetchedC = nullptr;
        if (ctx.p.ldc == 4096 && ctx.C != sPrefetchedC) {
            const size_t cBytes = static_cast<size_t>(64LL * 4096LL * 2LL);
            if (EnsureDefaultWorkspace(ctx.handle, cBytes) == ACLBLAS_STATUS_SUCCESS) {
                void* ws = GetEffectiveWorkspace(ctx.handle);
                if (ws != nullptr) {
                    (void)aclrtMemcpyAsync(ws, cBytes, ctx.C, cBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.handle->stream);
                }
            }
            sPrefetchedC = ctx.C;
        }
        if (ctx.p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16_32F) {
            gemm_strided_batched_ex_s4_f16_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        } else {
            gemm_strided_batched_ex_s4_bf16_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        }
        return ACLBLAS_STATUS_SUCCESS;
    }
    gemm_strided_batched_ex_cube_streamk_s4_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
    return ACLBLAS_STATUS_SUCCESS;
}

bool IsStaticProfile5Shape(const GemmStridedBatchedExProblem& p)
{
    const bool tallNarrow = (p.n <= 64 && p.m >= 512 && p.m < 2048);
    const bool medSquare = (p.n >= 256 && p.m >= 256);
    const bool smallSquare = (p.n <= 128 && p.m <= 128);
    return tallNarrow || medSquare || smallSquare;
}

bool SelectStaticHalfBf16Profile(
    const GemmStridedBatchedExProblem& p, bool isNN, bool canStaticDirect, int32_t& prof, int32_t& sH, int32_t& sW)
{
    if (p.n >= 1024 && p.m >= 1024) {
        prof = 0;
        sH = 128;
        sW = 256;
        return true;
    }
    if (!isNN) {
        return false;
    }
    if (p.n >= 2048 && p.m <= 64) {
        prof = 3;
        sH = 256;
        sW = 64;
        return true;
    }
    if ((p.n >= 512 && p.m >= 512) || (p.n >= 256 && p.m >= 256 && p.batchCount >= 4)) {
        prof = 1;
        sH = 128;
        sW = 128;
        return true;
    }
    if (canStaticDirect && p.n == 128 && p.m == 128 && p.batchCount >= 4) {
        prof = 2;
        sH = 128;
        sW = 64;
        return true;
    }
    if (IsStaticProfile5Shape(p)) {
        prof = 5;
        sH = 64;
        sW = 64;
        return true;
    }
    return false;
}

void LaunchStaticCubeByProfile(
    int32_t prof, uint32_t aicCores, aclrtStream stream, uint8_t* aPtr, uint8_t* bPtr, uint8_t* cPtr,
    const GemmStridedBatchedExTilingData& tiling)
{
    if (prof == 0) {
        gemm_strided_batched_ex_cube_s0_launch(aicCores, stream, aPtr, bPtr, cPtr, tiling);
    } else if (prof == 1) {
        gemm_strided_batched_ex_cube_s1_launch(aicCores, stream, aPtr, bPtr, cPtr, tiling);
    } else if (prof == 2) {
        gemm_strided_batched_ex_cube_s2_launch(aicCores, stream, aPtr, bPtr, cPtr, tiling);
    } else if (prof == 3) {
        gemm_strided_batched_ex_cube_s3_launch(aicCores, stream, aPtr, bPtr, cPtr, tiling);
    } else {
        gemm_strided_batched_ex_cube_s5_launch(aicCores, stream, aPtr, bPtr, cPtr, tiling);
    }
}

void LaunchStaticFusedByProfile(
    int32_t prof, uint32_t aicCores, aclrtStream stream, uint8_t* aPtr, uint8_t* bPtr, uint8_t* workspace,
    uint8_t* cPtr, const GemmStridedBatchedExTilingData& tiling)
{
    if (prof == 0) {
        gemm_strided_batched_ex_fused_s0_launch(aicCores, stream, aPtr, bPtr, workspace, cPtr, tiling);
    } else if (prof == 1) {
        gemm_strided_batched_ex_fused_s1_launch(aicCores, stream, aPtr, bPtr, workspace, cPtr, tiling);
    } else if (prof == 3) {
        gemm_strided_batched_ex_fused_s3_launch(aicCores, stream, aPtr, bPtr, workspace, cPtr, tiling);
    } else {
        gemm_strided_batched_ex_fused_s5_launch(aicCores, stream, aPtr, bPtr, workspace, cPtr, tiling);
    }
}

bool TryLaunchStaticSplitK(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, uint8_t* aPtr, uint8_t* bPtr, uint8_t* cPtr,
    aclblasStatus_t& outStatus)
{
    const auto& p = ctx.p;
    int32_t skProf = -1;
    int32_t sH = 0;
    int32_t sW = 0;
    const bool isFp16Family =
        (p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16 || p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16_32F ||
         p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP32);
    if (p.n == 512 && p.m == 512 && p.k >= 512) {
        skProf = 0;
        sH = 128;
        sW = 256;
    } else if (p.n == 2048 && p.m == 2048 && p.k == 2048 && isFp16Family) {
        skProf = 0;
        sH = 128;
        sW = 256;
    } else if (p.n <= 64 && p.m >= 1024 && p.k >= 2048) {
        skProf = 4;
        sH = 64;
        sW = 256;
    }
    if (skProf < 0) {
        return false;
    }
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(p, aivCores, false, tiling)) {
        outStatus = ACLBLAS_STATUS_INVALID_VALUE;
        return true;
    }
    PopulateCubeTilingFields(tiling, 2, p.n, p.m, p.k, sH, sW, nullptr);
    tiling.directOutput = 1;
    tiling.atomicAccum = 1;
    tiling.prodBatchStride = p.strideC;
    if (skProf == 0) {
        gemm_strided_batched_ex_cube_sk_s0_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
    } else {
        gemm_strided_batched_ex_cube_sk4_s4_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
    }
    outStatus = ACLBLAS_STATUS_SUCCESS;
    return true;
}

aclblasStatus_t LaunchStaticHalfBf16Profile(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, bool canStaticDirect, int32_t prof, int32_t sH,
    int32_t sW, uint8_t* aPtr, uint8_t* bPtr, uint8_t* cPtr)
{
    const auto& p = ctx.p;
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(p, aivCores, false, tiling)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    PopulateCubeTilingFields(tiling, 2, p.n, p.m, p.k, sH, sW, nullptr);
    tiling.baseM = (prof == 0 && p.n >= 2048 && p.m >= 2048) ? 1 : 0;
    if (canStaticDirect) {
        tiling.directOutput = 1;
        tiling.atomicAccum = IsBetaOne(p) ? 1 : 0;
        tiling.prodBatchStride = p.strideC;
        LaunchStaticCubeByProfile(prof, aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return ACLBLAS_STATUS_SUCCESS;
    }
    const int64_t ringTileElems = static_cast<int64_t>(sH) * static_cast<int64_t>(sW);
    const int64_t ringWsBytes =
        AlignUp512(static_cast<int64_t>(aicCores) * 2LL * ringTileElems * static_cast<int64_t>(sizeof(float)));
    const aclblasStatus_t wsStatus = EnsureDefaultWorkspace(ctx.handle, static_cast<size_t>(ringWsBytes));
    if (wsStatus != ACLBLAS_STATUS_SUCCESS) {
        return wsStatus;
    }
    uint8_t* workspace = reinterpret_cast<uint8_t*>(GetEffectiveWorkspace(ctx.handle));
    if (workspace == nullptr) {
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    tiling.prodBatchStride = ringTileElems;
    LaunchStaticFusedByProfile(prof, aicCores, ctx.handle->stream, aPtr, bPtr, workspace, cPtr, tiling);
    return ACLBLAS_STATUS_SUCCESS;
}

bool IsStaticS4Candidate(const GemmStridedBatchedExProblem& p, uint32_t aicCores, bool canDirectNN)
{
    return canDirectNN && IsBetaOne(p) && p.batchCount == 1 && aicCores == 20U && p.n == 64 && p.m == 4096 &&
           p.k == 1024;
}

bool TryLaunchStaticHalfBf16Path(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, bool canStaticDirect, aclblasStatus_t& outStatus)
{
    const auto& p = ctx.p;
    const bool isNN = (p.transa == ACLBLAS_OP_N && p.transb == ACLBLAS_OP_N);
    const bool canDirectNN = canStaticDirect && isNN;
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A));
    auto* bPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B));
    auto* cPtr = reinterpret_cast<uint8_t*>(ctx.C);
    if (canDirectNN && p.n <= 64 && p.m <= 64) {
        GemmStridedBatchedExTilingData tiling;
        if (!BuildDirectStaticTiling(p, aivCores, 64, 64, IsBetaOne(p) ? 1 : 0, tiling)) {
            outStatus = ACLBLAS_STATUS_INVALID_VALUE;
            return true;
        }
        gemm_strided_batched_ex_cube_small_hb_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        outStatus = ACLBLAS_STATUS_SUCCESS;
        return true;
    }
    if (IsStaticS4Candidate(p, aicCores, canDirectNN)) {
        outStatus = LaunchStaticS4Path(ctx, aicCores, aivCores, aPtr, bPtr, cPtr);
        return true;
    }
    if (canDirectNN && IsBetaOne(p) && p.batchCount == 1 && (p.k % 256 == 0) &&
        TryLaunchStaticSplitK(ctx, aicCores, aivCores, aPtr, bPtr, cPtr, outStatus)) {
        return true;
    }
    int32_t prof = -1;
    int32_t sH = 0;
    int32_t sW = 0;
    if (!SelectStaticHalfBf16Profile(p, isNN, canStaticDirect, prof, sH, sW)) {
        return false;
    }
    outStatus = LaunchStaticHalfBf16Profile(ctx, aicCores, aivCores, canStaticDirect, prof, sH, sW, aPtr, bPtr, cPtr);
    return true;
}

bool ComputeDynamicCubeTiling(
    const GemmStridedBatchedExProblem& p, uint32_t aicCores, bool willUseMix, int32_t cubeTiling[64],
    int32_t& singleCoreM, int32_t& singleCoreN)
{
    uint32_t coreDim = ComputeBatchCoreDim(aicCores, p.batchCount);
    if (willUseMix && p.batchCount == 1 && p.n >= 512 && p.m >= 512 && p.n <= 2048 && p.m <= 2048) {
        coreDim = aicCores * 2U;
    }
    const bool isTa = (p.transa != ACLBLAS_OP_N);
    const bool isTb = (p.transb != ACLBLAS_OP_N);
    if (p.n >= 512 && p.m <= 128 && aicCores > 1U) {
        const int64_t div = static_cast<int64_t>(p.batchCount == 1 ? aicCores : coreDim);
        const int32_t candScM = std::max<int32_t>(128, static_cast<int32_t>((p.n / div / 128) * 128));
        const int32_t clampedScM = static_cast<int32_t>(std::min<int64_t>(candScM, p.n));
        const bool ok = BuildCubeTilingSingle(p.dtypeCase, clampedScM, p.m, p.k, isTa, isTb, cubeTiling);
        if (ok) {
            singleCoreM = clampedScM;
            singleCoreN = p.m;
            return true;
        }
    }
    if (p.dtypeCase == GEMM_SBE_DTYPE_INT8_FP32 && p.n == 128 && p.m == 128 && p.k == 128 && p.batchCount == 1) {
        const bool ok = BuildCubeTilingSingle(p.dtypeCase, 64, 64, 128, isTa, isTb, cubeTiling);
        if (ok) {
            singleCoreM = 64;
            singleCoreN = 64;
            return true;
        }
    }
    return BuildCubeTiling(
        p.dtypeCase, p.n, p.m, p.k, static_cast<int>(coreDim), isTa, isTb, cubeTiling, &singleCoreM, &singleCoreN);
}

aclblasStatus_t LaunchGenericCubeTwoStage(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, int32_t singleCoreM, int32_t singleCoreN,
    const int32_t cubeTiling[64])
{
    const auto& p = ctx.p;
    const int64_t prodPerBatch = static_cast<int64_t>(p.n) * p.m * static_cast<int64_t>(sizeof(float));
    int64_t g = 0;
    uint8_t* workspace = nullptr;
    const aclblasStatus_t wsStatus = AllocBatchGroupWorkspace(ctx.handle, prodPerBatch, p.batchCount, g, workspace);
    if (wsStatus != ACLBLAS_STATUS_SUCCESS) {
        return wsStatus;
    }
    for (int64_t start = 0; start < p.batchCount; start += g) {
        const int count = static_cast<int>(std::min<int64_t>(g, static_cast<int64_t>(p.batchCount) - start));
        GemmStridedBatchedExProblem pg = p;
        pg.batchCount = count;
        GemmStridedBatchedExTilingData tiling;
        if (!BuildTiling(pg, aivCores, false, tiling)) {
            return ACLBLAS_STATUS_INVALID_VALUE;
        }
        PopulateCubeTilingFields(tiling, 1, p.n, p.m, p.k, singleCoreM, singleCoreN, cubeTiling);
        uint8_t* aPtr = nullptr;
        uint8_t* bPtr = nullptr;
        uint8_t* cPtr = nullptr;
        GetBatchSlicePtrs(ctx, start, aPtr, bPtr, cPtr);
        gemm_strided_batched_ex_cube_launch(aicCores, ctx.handle->stream, aPtr, bPtr, workspace, tiling);
        gemm_strided_batched_ex_epilogue_launch(aivCores, ctx.handle->stream, workspace, cPtr, tiling);
    }
    return ACLBLAS_STATUS_SUCCESS;
}

bool TryLaunchGenericFusedRing(
    const LaunchContext& ctx, uint32_t aicCores, uint32_t aivCores, int32_t singleCoreM, int32_t singleCoreN,
    const int32_t cubeTiling[64], uint8_t* aPtr, uint8_t* bPtr, uint8_t* cPtr, aclblasStatus_t& outStatus)
{
    const auto& p = ctx.p;
    const int64_t ringScM = singleCoreM > 0 ? singleCoreM : p.n;
    const int64_t ringScN = singleCoreN > 0 ? singleCoreN : p.m;
    const int64_t ringTileElems = ((ringScM * ringScN + 127LL) / 128LL) * 128LL;
    const int64_t ringWsBytes =
        AlignUp512(static_cast<int64_t>(aicCores) * 2LL * ringTileElems * static_cast<int64_t>(sizeof(float)));
    if (ringTileElems <= 0 || ringWsBytes > (512LL << 20)) {
        return false;
    }
    outStatus = EnsureDefaultWorkspace(ctx.handle, static_cast<size_t>(ringWsBytes));
    if (outStatus != ACLBLAS_STATUS_SUCCESS) {
        return true;
    }
    uint8_t* workspace = reinterpret_cast<uint8_t*>(GetEffectiveWorkspace(ctx.handle));
    if (workspace == nullptr) {
        outStatus = ACLBLAS_STATUS_ALLOC_FAILED;
        return true;
    }
    GemmStridedBatchedExTilingData tiling;
    if (!BuildTiling(p, aivCores, false, tiling)) {
        outStatus = ACLBLAS_STATUS_INVALID_VALUE;
        return true;
    }
    PopulateCubeTilingFields(
        tiling, 1, p.n, p.m, p.k, static_cast<int32_t>(ringScM), static_cast<int32_t>(ringScN), cubeTiling);
    tiling.prodBatchStride = ringTileElems;
    gemm_strided_batched_ex_fused_launch(aicCores, ctx.handle->stream, aPtr, bPtr, workspace, cPtr, tiling);
    outStatus = ACLBLAS_STATUS_SUCCESS;
    return true;
}

void ComputeGenericCubeFlags(const LaunchContext& ctx, bool& isHalfOrBf16, bool& willUseMix, bool& canStaticDirect)
{
    const auto& p = ctx.p;
    const bool isFp16OrBf16Out = (p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16) ||
                                 (p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP16_32F) ||
                                 (p.dtypeCase == GEMM_SBE_DTYPE_BF16_BF16);
    isHalfOrBf16 =
        isFp16OrBf16Out || (p.dtypeCase == GEMM_SBE_DTYPE_FP16_FP32) || (p.dtypeCase == GEMM_SBE_DTYPE_BF16_FP32);
    const bool ldcDirectAligned =
        ((static_cast<int64_t>(p.ldc) * static_cast<int64_t>(ElementBytes(ctx.Ctype))) % 16 == 0);
    const bool simpleAlphaBeta = IsAlphaOne(p) && (IsBetaZero(p) || IsBetaOne(p));
    willUseMix = !(ldcDirectAligned && CubeDirectEligible(p.dtypeCase) && simpleAlphaBeta);
    canStaticDirect = ldcDirectAligned && (CubeDirectEligible(p.dtypeCase) || isFp16OrBf16Out) && simpleAlphaBeta;
}

aclblasStatus_t LaunchGenericCubePath(const LaunchContext& ctx)
{
    const auto& p = ctx.p;
    const uint32_t aicCores = GetAicCoreCount();
    const uint32_t aivCores = GetAivCoreCount();
    if (aicCores == 0 || aivCores == 0) {
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    bool isHalfOrBf16 = false;
    bool willUseMix = false;
    bool canStaticDirect = false;
    ComputeGenericCubeFlags(ctx, isHalfOrBf16, willUseMix, canStaticDirect);
    aclblasStatus_t status = ACLBLAS_STATUS_SUCCESS;
    if (TryLaunchStaticSpecialCube(ctx, aicCores, aivCores, isHalfOrBf16, canStaticDirect, willUseMix, status)) {
        return status;
    }
    if (isHalfOrBf16 && p.k <= 4096 && TryLaunchStaticHalfBf16Path(ctx, aicCores, aivCores, canStaticDirect, status)) {
        return status;
    }
    int32_t cubeTiling[64] = {0};
    int32_t singleCoreM = 0;
    int32_t singleCoreN = 0;
    if (!ComputeDynamicCubeTiling(p, aicCores, willUseMix, cubeTiling, singleCoreM, singleCoreN)) {
        return ACLBLAS_STATUS_INVALID_VALUE;
    }
    auto* aPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.A));
    auto* bPtr = reinterpret_cast<uint8_t*>(const_cast<void*>(ctx.B));
    auto* cPtr = reinterpret_cast<uint8_t*>(ctx.C);
    if (!willUseMix) {
        GemmStridedBatchedExTilingData tiling;
        if (!BuildTiling(p, aivCores, false, tiling)) {
            return ACLBLAS_STATUS_INVALID_VALUE;
        }
        PopulateCubeTilingFields(tiling, 1, p.n, p.m, p.k, singleCoreM, singleCoreN, cubeTiling);
        tiling.directOutput = 1;
        tiling.atomicAccum = IsBetaOne(p) ? 1 : 0;
        gemm_strided_batched_ex_cube_launch(aicCores, ctx.handle->stream, aPtr, bPtr, cPtr, tiling);
        return ACLBLAS_STATUS_SUCCESS;
    }
    const bool launchedFused = TryLaunchGenericFusedRing(
        ctx, aicCores, aivCores, singleCoreM, singleCoreN, cubeTiling, aPtr, bPtr, cPtr, status);
    if (launchedFused) {
        return status;
    }
    return LaunchGenericCubeTwoStage(ctx, aicCores, aivCores, singleCoreM, singleCoreN, cubeTiling);
}

aclblasStatus_t ValidateDtypeAlgoAndScalars(
    LaunchContext& ctx, const void* alpha, const void* beta, aclblasGemmAlgo_t algo)
{
    ctx.p.dtypeCase = ResolveDtypeCase(ctx.Atype, ctx.Btype, ctx.Ctype, ctx.p.computeType);
    if (ctx.p.dtypeCase == GEMM_SBE_DTYPE_INVALID) {
        OP_LOGE(
            OP_NAME, "unsupported dtype/computeType A=%d B=%d C=%d compute=%d", static_cast<int>(ctx.Atype),
            static_cast<int>(ctx.Btype), static_cast<int>(ctx.Ctype), static_cast<int>(ctx.p.computeType));
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    ctx.p.scalarKind = ResolveScalarKind(ctx.p.dtypeCase, ctx.p.computeType);
    if (algo != ACLBLAS_GEMM_DEFAULT && algo != ACLBLAS_GEMM_ALGO0) {
        OP_LOGE(OP_NAME, "unsupported algo=%d", static_cast<int>(algo));
        return ACLBLAS_STATUS_NOT_SUPPORTED;
    }
    if (alpha == nullptr || beta == nullptr) {
        OP_LOGE(OP_NAME, "alpha or beta is nullptr");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    // alpha/beta pointer location (issue #1936): both are host memory per the API contract
    // (README); Device pointers must not be dereferenced on the host, so they are rejected
    // before LoadScalars reads them (same guard as sspr/sspmv/ssymm arch22).
    bool alphaIsDevice = false;
    bool betaIsDevice = false;
    const aclblasStatus_t alphaLocSt = CheckPtrLocation(alpha, &alphaIsDevice);
    if (alphaLocSt != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_NAME, "alpha/beta pointer location query failed, st=%d", static_cast<int>(alphaLocSt));
        return alphaLocSt;
    }
    const aclblasStatus_t betaLocSt = CheckPtrLocation(beta, &betaIsDevice);
    if (betaLocSt != ACLBLAS_STATUS_SUCCESS) {
        OP_LOGE(OP_NAME, "alpha/beta pointer location query failed, st=%d", static_cast<int>(betaLocSt));
        return betaLocSt;
    }
    if (alphaIsDevice || betaIsDevice) {
        OP_LOGE(OP_NAME, "arch22 alpha/beta support host pointer only");
        return ACLBLAS_STATUS_INVALID_VALUE;
    }

    LoadScalars(ctx.p, alpha, beta);
    return ACLBLAS_STATUS_SUCCESS;
}

aclblasStatus_t DispatchGemmExecution(const LaunchContext& ctx)
{
    const auto& p = ctx.p;
    if (p.k == 0 || IsAlphaZero(p)) {
        return LaunchScaleOnlyPath(ctx);
    }
    const bool isComplex = IsComplexCase(p.dtypeCase);
    const bool isTinyC16 = isComplex && p.transa == ACLBLAS_OP_N && p.transb == ACLBLAS_OP_N && p.m == 16 &&
                           p.n == 16 && p.k <= 16 && p.lda == 16 && p.ldb == p.k && p.ldc == 16;
    if (isTinyC16) {
        return LaunchTinyComplex16(ctx);
    }
    const bool cubeSafe = CubeSafe(p.m, p.n, p.k);
    if (isComplex && cubeSafe && p.ldc == p.m) {
        return LaunchAlignedComplexPath(ctx);
    }
    if (isComplex || !cubeSafe) {
        return LaunchNonCubePath(ctx);
    }
    return LaunchGenericCubePath(ctx);
}

} // namespace

aclblasStatus_t aclblasGemmStridedBatchedEx(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k,
    const void* alpha, const void* A, aclDataType Atype, int lda, int64_t strideA, const void* B, aclDataType Btype,
    int ldb, int64_t strideB, const void* beta, void* C, aclDataType Ctype, int ldc, int64_t strideC, int batchCount,
    aclblasComputeType_t computeType, aclblasGemmAlgo_t algo)
{
    const aclblasStatus_t dimStatus =
        ValidateDimensionsAndLds(handle, transa, transb, m, n, k, lda, ldb, ldc, batchCount);
    if (dimStatus != ACLBLAS_STATUS_SUCCESS) {
        return dimStatus;
    }
    LaunchContext ctx{handle, A, Atype, B, Btype, C, Ctype, GemmStridedBatchedExProblem{}};
    ctx.p.transa = transa;
    ctx.p.transb = transb;
    ctx.p.m = m;
    ctx.p.n = n;
    ctx.p.k = k;
    ctx.p.lda = lda;
    ctx.p.ldb = ldb;
    ctx.p.ldc = ldc;
    ctx.p.batchCount = batchCount;
    ctx.p.strideA = strideA;
    ctx.p.strideB = strideB;
    ctx.p.strideC = strideC;
    ctx.p.computeType = computeType;
    const aclblasStatus_t metaStatus = ValidateDtypeAlgoAndScalars(ctx, alpha, beta, algo);
    if (metaStatus != ACLBLAS_STATUS_SUCCESS) {
        return metaStatus;
    }
    if (m == 0 || n == 0 || batchCount == 0) {
        return ACLBLAS_STATUS_SUCCESS;
    }
    const aclblasStatus_t rtStatus = ValidateRuntimePointersAndStrides(ctx);
    if (rtStatus != ACLBLAS_STATUS_SUCCESS) {
        return rtStatus;
    }
    return DispatchGemmExecution(ctx);
}

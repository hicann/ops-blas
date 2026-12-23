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
 * \file gemm_strided_batched_ex_test.cpp
 * \brief CSV-driven GTest for aclblasGemmStridedBatchedEx on arch22 (Atlas A2/A3).
 *
 * Loads the task-shipped case CSV (columns: transa/transb/m/n/k/alpha_re/alpha_im/.../
 * nullAlpha/nullA/nullB/nullC/...) and also tolerates the in-repo schema
 * (transA/alpha/alpha_null/...). Each row instantiates one parameterized test.
 *
 * - Accuracy rows: generate batched host data, run the API through the NPU wrapper,
 *   compute the reference with the CBLAS (double for INT8, float for FP16/BF16/FP32,
 *   complex for COMPLEX64) and check the mixed tolerance + guard/padding bytes.
 * - Performance rows (TC_PF_*): warm up 5 times, then time 10 enqueues with
 *   aclrtEvent and print `[PERF] case=<name> ... avg_us=<value>` so
 *   verify_performance.py can parse the per-case event timing.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "blas_test.h"
#include "cann_ops_blas.h"
#include "cblas_compat.h"
#include "csv_loader.h"
#include "dtype_utils.h"
#include "fill.h"
#include "gemm_strided_batched_ex_npu_wrapper.h"

namespace {

// ── dtype / compute helpers ────────────────────────────────────────────────────
bool IsCompute16F(aclblasComputeType_t t) { return t == ACLBLAS_COMPUTE_16F || t == ACLBLAS_COMPUTE_16F_PEDANTIC; }
bool IsCompute32I(aclblasComputeType_t t) { return t == ACLBLAS_COMPUTE_32I || t == ACLBLAS_COMPUTE_32I_PEDANTIC; }
bool IsComplexDtype(aclDataType t) { return t == ACL_COMPLEX64; }
size_t ElemSize(aclDataType t) { return aclDataTypeSize(t); }
int64_t AbsI64(int64_t v) { return v < 0 ? -v : v; }

int PhysRows(int logicalRows, int logicalCols, aclblasOperation_t trans)
{
    return trans == ACLBLAS_OP_N ? logicalRows : logicalCols;
}
int PhysCols(int logicalRows, int logicalCols, aclblasOperation_t trans)
{
    return trans == ACLBLAS_OP_N ? logicalCols : logicalRows;
}

aclDataType ParseDtype(const std::string& s)
{
    static const std::unordered_map<std::string, aclDataType> m = {
        {"FP16", ACL_FLOAT16},
        {"ACL_FLOAT16", ACL_FLOAT16},
        {"BF16", ACL_BF16},
        {"ACL_BF16", ACL_BF16},
        {"FP32", ACL_FLOAT},
        {"ACL_FLOAT", ACL_FLOAT},
        {"INT8", ACL_INT8},
        {"ACL_INT8", ACL_INT8},
        {"INT32", ACL_INT32},
        {"ACL_INT32", ACL_INT32},
        {"COMPLEX64", ACL_COMPLEX64},
        {"ACL_COMPLEX64", ACL_COMPLEX64},
        {"FP8_E4M3", ACL_FLOAT8_E4M3FN},
        {"FP8_E4M3_FN", ACL_FLOAT8_E4M3FN},
        {"FP8_E4M3FN", ACL_FLOAT8_E4M3FN},
        {"ACL_FLOAT8_E4M3FN", ACL_FLOAT8_E4M3FN},
        {"FP8_E5M2", ACL_FLOAT8_E5M2},
        {"ACL_FLOAT8_E5M2", ACL_FLOAT8_E5M2},
        {"FP64", ACL_DOUBLE},
        {"DOUBLE", ACL_DOUBLE},
        {"ACL_DOUBLE", ACL_DOUBLE},
        {"COMPLEX128", ACL_COMPLEX128},
        {"ACL_COMPLEX128", ACL_COMPLEX128}};
    auto it = m.find(s);
    if (it != m.end()) {
        return it->second;
    }
    std::cout << "[gemm_strided_batched_ex] unknown dtype token '" << s << "', treated as unsupported\n";
    return ACL_DOUBLE;
}

aclblasGemmAlgo_t ParseAlgo(const std::string& s)
{
    static const std::unordered_map<std::string, aclblasGemmAlgo_t> m = {
        {"ACLBLAS_GEMM_DEFAULT", ACLBLAS_GEMM_DEFAULT}, {"DEFAULT", ACLBLAS_GEMM_DEFAULT},
        {"ACLBLAS_GEMM_ALGO0", ACLBLAS_GEMM_ALGO0},     {"ALGO0", ACLBLAS_GEMM_ALGO0},
        {"ACLBLAS_GEMM_ALGO1", ACLBLAS_GEMM_ALGO1},     {"ALGO1", ACLBLAS_GEMM_ALGO1},
        {"ACLBLAS_GEMM_ALGO2", ACLBLAS_GEMM_ALGO2},     {"ALGO2", ACLBLAS_GEMM_ALGO2},
        {"ACLBLAS_GEMM_ALGO3", ACLBLAS_GEMM_ALGO3},     {"ALGO3", ACLBLAS_GEMM_ALGO3},
        {"ACLBLAS_GEMM_ALGO4", ACLBLAS_GEMM_ALGO4},     {"ALGO4", ACLBLAS_GEMM_ALGO4},
        {"ACLBLAS_GEMM_ALGO5", ACLBLAS_GEMM_ALGO5},     {"ALGO5", ACLBLAS_GEMM_ALGO5},
        {"ACLBLAS_GEMM_ALGO6", ACLBLAS_GEMM_ALGO6},     {"ALGO6", ACLBLAS_GEMM_ALGO6},
        {"ACLBLAS_GEMM_ALGO7", ACLBLAS_GEMM_ALGO7},     {"ALGO7", ACLBLAS_GEMM_ALGO7},
        {"INVALID", static_cast<aclblasGemmAlgo_t>(99)}};
    auto it = m.find(s);
    if (it != m.end()) {
        return it->second;
    }
    try {
        return static_cast<aclblasGemmAlgo_t>(std::stoi(s));
    } catch (...) {
        return ACLBLAS_GEMM_DEFAULT;
    }
}

// The task CSV uses distribution tokens such as RANDOM_GAUSS_1E3 / RANDOM_NORM_5.
// BlasFillMode expects "GAUSS_<val1>[_<val2>]" for the gaussian variant, so map the
// RANDOM_GAUSS_* prefix before delegating.
BlasFillMode ParseTaskFill(const std::string& token)
{
    if (token.empty()) {
        return parseFill("RANDOM");
    }
    const std::string prefix = "RANDOM_GAUSS";
    if (token.compare(0, prefix.size(), prefix) == 0) {
        std::string suffix = token.substr(prefix.size());
        if (!suffix.empty() && suffix[0] == '_') {
            suffix = suffix.substr(1);
        }
        return parseFill("GAUSS_" + suffix);
    }
    return parseFill(token);
}

int64_t ParseStride(const std::string& value, int64_t defaultValue)
{
    if (value.empty()) {
        return defaultValue;
    }
    try {
        return std::stoll(value);
    } catch (...) {
        return defaultValue;
    }
}

bool ReadFlag(const csv_map& m, const char* primary, const char* fallback)
{
    const std::string v = ReadMap(m, primary, ReadMap(m, fallback, std::string()));
    return v == "1" || v == "true" || v == "TRUE" || v == "True";
}

// ── Parameter ─────────────────────────────────────────────────────────────────
struct GemmStridedBatchedExParam22 : public BlasTestParamBase {
    aclblasOperation_t transA = ACLBLAS_OP_N;
    aclblasOperation_t transB = ACLBLAS_OP_N;
    int m = 0;
    int n = 0;
    int k = 0;
    float alphaRe = 1.0f;
    float alphaIm = 0.0f;
    float betaRe = 0.0f;
    float betaIm = 0.0f;
    aclDataType Atype = ACL_FLOAT16;
    aclDataType Btype = ACL_FLOAT16;
    aclDataType Ctype = ACL_FLOAT16;
    int lda = 0;
    int ldb = 0;
    int ldc = 0;
    int64_t strideA = 0;
    int64_t strideB = 0;
    int64_t strideC = 0;
    int batchCount = 1;
    aclblasComputeType_t computeType = ACLBLAS_COMPUTE_32F;
    aclblasGemmAlgo_t algo = ACLBLAS_GEMM_DEFAULT;
    BlasFillMode aFill = parseFill("RANDOM");
    BlasFillMode bFill = parseFill("RANDOM");
    BlasFillMode cFill = parseFill("RANDOM");
    bool nullAlpha = false;
    bool nullBeta = false;
    bool nullA = false;
    bool nullB = false;
    bool nullC = false;

    explicit GemmStridedBatchedExParam22(const csv_map& map) : BlasTestParamBase(map)
    {
        transA = parseOpTrans(ReadMap(map, "transa", ReadMap(map, "transA", "N")));
        transB = parseOpTrans(ReadMap(map, "transb", ReadMap(map, "transB", "N")));
        m = parseInt(ReadMap(map, "m", "0"));
        n = parseInt(ReadMap(map, "n", "0"));
        k = parseInt(ReadMap(map, "k", "0"));

        if (map.count("alpha_re") != 0 || map.count("alpha_im") != 0) {
            alphaRe = parseFloat(ReadMap(map, "alpha_re", "1.0"));
            alphaIm = parseFloat(ReadMap(map, "alpha_im", "0.0"));
        } else {
            alphaRe = parseFloat(ReadMap(map, "alpha", "1.0"));
        }
        if (map.count("beta_re") != 0 || map.count("beta_im") != 0) {
            betaRe = parseFloat(ReadMap(map, "beta_re", "0.0"));
            betaIm = parseFloat(ReadMap(map, "beta_im", "0.0"));
        } else {
            betaRe = parseFloat(ReadMap(map, "beta", "0.0"));
        }

        Atype = ParseDtype(ReadMap(map, "Atype", "FP16"));
        Btype = ParseDtype(ReadMap(map, "Btype", "FP16"));
        Ctype = ParseDtype(ReadMap(map, "Ctype", "FP16"));
        computeType = parseComputeType(ReadMap(map, "computeType", "COMPUTE_32F"));
        algo = ParseAlgo(ReadMap(map, "algo", "DEFAULT"));

        const int physRowsA = PhysRows(m, k, transA);
        const int physRowsB = PhysRows(k, n, transB);
        lda = parseInt(ReadMap(map, "lda", std::to_string(std::max(1, physRowsA))));
        ldb = parseInt(ReadMap(map, "ldb", std::to_string(std::max(1, physRowsB))));
        ldc = parseInt(ReadMap(map, "ldc", std::to_string(std::max(1, m))));

        batchCount = parseInt(ReadMap(map, "batchCount", "1"));

        const int64_t aFoot = static_cast<int64_t>(std::max(1, lda)) * std::max(1, PhysCols(m, k, transA));
        const int64_t bFoot = static_cast<int64_t>(std::max(1, ldb)) * std::max(1, PhysCols(k, n, transB));
        const int64_t cFoot = static_cast<int64_t>(std::max(1, ldc)) * std::max(1, n);
        strideA = ParseStride(ReadMap(map, "strideA", std::string()), aFoot);
        strideB = ParseStride(ReadMap(map, "strideB", std::string()), bFoot);
        strideC = ParseStride(ReadMap(map, "strideC", std::string()), cFoot);

        aFill = ParseTaskFill(ReadMap(map, "a_fill", "RANDOM"));
        bFill = ParseTaskFill(ReadMap(map, "b_fill", "RANDOM"));
        cFill = ParseTaskFill(ReadMap(map, "c_fill", "RANDOM"));

        nullAlpha = ReadFlag(map, "nullAlpha", "alpha_null");
        nullBeta = ReadFlag(map, "nullBeta", "beta_null");
        nullA = ReadFlag(map, "nullA", "aarray_null");
        nullB = ReadFlag(map, "nullB", "barray_null");
        nullC = ReadFlag(map, "nullC", "carray_null");
    }

    bool IsPerf() const { return caseName.rfind("TC_PF_", 0) == 0; }
};

// ── Typed alpha/beta storage that matches the API-expected scalar type ────────
struct ScalarStorage {
    float alphaF;
    float betaF;
    uint16_t alphaH;
    uint16_t betaH;
    int32_t alphaI;
    int32_t betaI;
    aclblasComplex alphaC;
    aclblasComplex betaC;

    explicit ScalarStorage(const GemmStridedBatchedExParam22& p)
        : alphaF(p.alphaRe),
          betaF(p.betaRe),
          alphaH(blas_common::FloatToHalf(p.alphaRe)),
          betaH(blas_common::FloatToHalf(p.betaRe)),
          alphaI(static_cast<int32_t>(std::llround(p.alphaRe))),
          betaI(static_cast<int32_t>(std::llround(p.betaRe))),
          alphaC{p.alphaRe, p.alphaIm},
          betaC{p.betaRe, p.betaIm}
    {}

    const void* Alpha(const GemmStridedBatchedExParam22& p) const
    {
        if (p.nullAlpha) {
            return nullptr;
        }
        if (IsComplexDtype(p.Ctype)) {
            return &alphaC;
        }
        if (IsCompute16F(p.computeType)) {
            return &alphaH;
        }
        if (IsCompute32I(p.computeType)) {
            return &alphaI;
        }
        return &alphaF;
    }

    const void* Beta(const GemmStridedBatchedExParam22& p) const
    {
        if (p.nullBeta) {
            return nullptr;
        }
        if (IsComplexDtype(p.Ctype)) {
            return &betaC;
        }
        if (IsCompute16F(p.computeType)) {
            return &betaH;
        }
        if (IsCompute32I(p.computeType)) {
            return &betaI;
        }
        return &betaF;
    }

    // Effective float scalar after the type narrowing the host performs.
    float AlphaEff(const GemmStridedBatchedExParam22& p) const
    {
        if (IsCompute16F(p.computeType)) {
            return blas_common::HalfToFloat(alphaH);
        }
        if (IsCompute32I(p.computeType)) {
            return static_cast<float>(alphaI);
        }
        return alphaF;
    }
    float BetaEff(const GemmStridedBatchedExParam22& p) const
    {
        if (IsCompute16F(p.computeType)) {
            return blas_common::HalfToFloat(betaH);
        }
        if (IsCompute32I(p.computeType)) {
            return static_cast<float>(betaI);
        }
        return betaF;
    }
};

bool IsAlphaZero(const GemmStridedBatchedExParam22& p)
{
    if (IsComplexDtype(p.Ctype)) {
        return p.alphaRe == 0.0f && p.alphaIm == 0.0f;
    }
    return p.alphaRe == 0.0f;
}
bool IsBetaZero(const GemmStridedBatchedExParam22& p)
{
    if (IsComplexDtype(p.Ctype)) {
        return p.betaRe == 0.0f && p.betaIm == 0.0f;
    }
    return p.betaRe == 0.0f;
}

// ── Strided host data ─────────────────────────────────────────────────────────
struct ExData {
    std::vector<uint8_t> aBytes;
    std::vector<uint8_t> bBytes;
    std::vector<uint8_t> cBytes;
    std::vector<uint8_t> cBefore;

    std::vector<float> cGoldenF;           // real / I8F golden over the C span
    std::vector<int32_t> cGoldenI;         // I32 golden over the C span
    std::vector<aclblasComplex> cGoldenCx; // COMPLEX64 golden over the C span

    int64_t aAlloc = 1;
    int64_t bAlloc = 1;
    int64_t cAlloc = 1;
    int64_t aBase = 0;
    int64_t bBase = 0;
    int64_t cBase = 0;
    size_t aElems = 0;
    size_t bElems = 0;
    size_t cElems = 0;
};

int64_t MatrixFootprint(int ld, int cols) { return static_cast<int64_t>(std::max(1, ld)) * std::max(1, cols); }

size_t SpanElements(int batchCount, int64_t allocStride, int64_t footprint)
{
    if (batchCount <= 0) {
        return static_cast<size_t>(std::max<int64_t>(footprint, 1));
    }
    return static_cast<size_t>((static_cast<int64_t>(batchCount) - 1) * allocStride + footprint);
}

void CopyBytes(void* dst, const void* src, size_t bytes)
{
    std::copy_n(static_cast<const uint8_t*>(src), bytes, static_cast<uint8_t*>(dst));
}

void FillMatrixBytes(
    std::vector<uint8_t>& dst, int64_t elementOffset, aclDataType dtype, int rows, int cols, int ld,
    const BlasFillMode& fill, uint32_t seed, bool isNull)
{
    if (isNull || rows <= 0 || cols <= 0) {
        return;
    }
    if (dtype == ACL_COMPLEX64) {
        std::vector<aclblasComplex> matrix = makeBlasComplexMatrix(rows, cols, ld, fill, seed);
        if (!matrix.empty()) {
            const size_t bytes = matrix.size() * sizeof(aclblasComplex);
            const size_t offset = static_cast<size_t>(elementOffset) * sizeof(aclblasComplex);
            if (offset + bytes <= dst.size()) {
                CopyBytes(dst.data() + offset, matrix.data(), bytes);
            }
        }
        return;
    }
    std::vector<float> matrix = makeBlasMatrix(rows, cols, ld, fill, seed);
    std::vector<uint8_t> bytes = QuantizeMatrix(matrix, fill, dtype, isNull);
    if (!bytes.empty()) {
        const size_t elemSize = ElemSize(dtype);
        const size_t offset = static_cast<size_t>(elementOffset) * elemSize;
        if (offset + bytes.size() <= dst.size()) {
            CopyBytes(dst.data() + offset, bytes.data(), bytes.size());
        }
    }
}

ExData PrepareData(const GemmStridedBatchedExParam22& p)
{
    ExData d;
    const int aRows = PhysRows(p.m, p.k, p.transA);
    const int aCols = PhysCols(p.m, p.k, p.transA);
    const int bRows = PhysRows(p.k, p.n, p.transB);
    const int bCols = PhysCols(p.k, p.n, p.transB);
    const int64_t aFoot = MatrixFootprint(p.lda, aCols);
    const int64_t bFoot = MatrixFootprint(p.ldb, bCols);
    const int64_t cFoot = MatrixFootprint(p.ldc, p.n);

    d.aAlloc = std::max(aFoot, AbsI64(p.strideA));
    d.bAlloc = std::max(bFoot, AbsI64(p.strideB));
    d.cAlloc = std::max(cFoot, AbsI64(p.strideC));
    const int safeBatch = std::max(0, p.batchCount);
    d.aBase = (p.strideA < 0 && safeBatch > 0) ? (safeBatch - 1) * d.aAlloc : 0;
    d.bBase = (p.strideB < 0 && safeBatch > 0) ? (safeBatch - 1) * d.bAlloc : 0;
    d.cBase = (p.strideC < 0 && safeBatch > 0) ? (safeBatch - 1) * d.cAlloc : 0;

    d.aElems = SpanElements(safeBatch, d.aAlloc, aFoot);
    d.bElems = SpanElements(safeBatch, d.bAlloc, bFoot);
    d.cElems = SpanElements(safeBatch, d.cAlloc, cFoot);

    d.aBytes.assign(d.aElems * ElemSize(p.Atype), 0x5a);
    d.bBytes.assign(d.bElems * ElemSize(p.Btype), 0x5a);
    d.cBytes.assign(d.cElems * ElemSize(p.Ctype), 0x5a);

    for (int batch = 0; batch < safeBatch; ++batch) {
        const uint32_t seed = p.randomSeed + static_cast<uint32_t>(batch * 3);
        FillMatrixBytes(
            d.aBytes, d.aBase + static_cast<int64_t>(batch) * p.strideA, p.Atype, aRows, aCols, p.lda, p.aFill, seed,
            p.nullA);
        FillMatrixBytes(
            d.bBytes, d.bBase + static_cast<int64_t>(batch) * p.strideB, p.Btype, bRows, bCols, p.ldb, p.bFill,
            seed + 1U, p.nullB);
        FillMatrixBytes(
            d.cBytes, d.cBase + static_cast<int64_t>(batch) * p.strideC, p.Ctype, p.m, p.n, p.ldc, p.cFill, seed + 2U,
            p.nullC);
    }
    d.cBefore = d.cBytes;
    return d;
}

// ── Golden computation ────────────────────────────────────────────────────────
std::vector<double> DequantizeToDouble(const std::vector<uint8_t>& bytes, aclDataType dtype, size_t count)
{
    std::vector<double> out(count, 0.0);
    for (size_t i = 0; i < count; ++i) {
        switch (dtype) {
            case ACL_INT8: {
                int8_t v = 0;
                CopyBytes(&v, &bytes[i], sizeof(v));
                out[i] = static_cast<double>(v);
                break;
            }
            case ACL_INT32: {
                int32_t v = 0;
                CopyBytes(&v, &bytes[i * sizeof(int32_t)], sizeof(v));
                out[i] = static_cast<double>(v);
                break;
            }
            case ACL_FLOAT: {
                float v = 0.0f;
                CopyBytes(&v, &bytes[i * sizeof(float)], sizeof(v));
                out[i] = static_cast<double>(v);
                break;
            }
            case ACL_FLOAT16: {
                uint16_t v = 0;
                CopyBytes(&v, &bytes[i * sizeof(uint16_t)], sizeof(v));
                out[i] = static_cast<double>(blas_common::HalfToFloat(v));
                break;
            }
            case ACL_BF16: {
                uint16_t v = 0;
                CopyBytes(&v, &bytes[i * sizeof(uint16_t)], sizeof(v));
                out[i] = static_cast<double>(blas_common::Bf16ToFloat(v));
                break;
            }
            default:
                break;
        }
    }
    return out;
}

std::vector<aclblasComplex> BytesToComplex(const std::vector<uint8_t>& bytes, size_t count)
{
    std::vector<aclblasComplex> out(count);
    if (count != 0) {
        CopyBytes(out.data(), bytes.data(), count * sizeof(aclblasComplex));
    }
    return out;
}

float RoundToCtype(aclDataType dtype, float value)
{
    switch (dtype) {
        case ACL_FLOAT16:
            return blas_common::HalfToFloat(blas_common::FloatToHalf(value));
        case ACL_BF16:
            return blas_common::Bf16ToFloat(blas_common::FloatToBf16(value));
        default:
            return value;
    }
}

int64_t CElementOffset(const GemmStridedBatchedExParam22& p, const ExData& d, int batch, int col, int row)
{
    return d.cBase + static_cast<int64_t>(batch) * p.strideC + static_cast<int64_t>(col) * p.ldc + row;
}

void GoldenScaleOnlyComplex(const GemmStridedBatchedExParam22& p, ExData& d)
{
    d.cGoldenCx.assign(d.cElems, aclblasComplex{0.0f, 0.0f});
    std::vector<aclblasComplex> old = BytesToComplex(d.cBefore, d.cElems);
    const bool zeroBeta = IsBetaZero(p);
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                d.cGoldenCx[idx] = zeroBeta ? aclblasComplex{0.0f, 0.0f} :
                                              aclblasComplex{
                                                  p.betaRe * old[idx].real - p.betaIm * old[idx].imag,
                                                  p.betaRe * old[idx].imag + p.betaIm * old[idx].real};
            }
        }
    }
}

void GoldenScaleOnlyInt(const GemmStridedBatchedExParam22& p, ExData& d)
{
    d.cGoldenI.assign(d.cElems, 0);
    std::vector<double> old = DequantizeToDouble(d.cBefore, p.Ctype, d.cElems);
    const int32_t beta = static_cast<int32_t>(std::llround(p.betaRe));
    const bool zeroBeta = IsBetaZero(p);
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                d.cGoldenI[idx] = zeroBeta ? 0 : static_cast<int32_t>(beta * old[idx]);
            }
        }
    }
}

// Scale-only (k == 0 or alpha == 0): every family does C = beta * C without A/B.
void GoldenScaleOnly(const GemmStridedBatchedExParam22& p, ExData& d)
{
    if (IsComplexDtype(p.Ctype)) {
        GoldenScaleOnlyComplex(p, d);
        return;
    }
    if (IsCompute32I(p.computeType)) {
        GoldenScaleOnlyInt(p, d);
        return;
    }
    d.cGoldenF.assign(d.cElems, 0.0f);
    std::vector<float> old = dequantizeFromBytes(d.cBefore, p.Ctype, d.cElems);
    const float beta = IsComplexDtype(p.Ctype) ? p.betaRe : RoundToCtype(p.Ctype, p.betaRe);
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                const float value = IsBetaZero(p) ? 0.0f : beta * old[idx];
                d.cGoldenF[idx] = RoundToCtype(p.Ctype, value);
            }
        }
    }
}

// Alternating fills (P_ALTER) without EXTREME overflow stress catastrophic float cancellation;
// use float64 / complex128 reference (task §3.2) instead of single-precision CBLAS FMA drift.
bool IsAdversarialFill(const GemmStridedBatchedExParam22& p)
{
    auto isAlter = [](const BlasFillMode& m) { return m.pattern == BlasFillMode::P_ALTER; };
    auto isExt = [](const BlasFillMode& m) { return m.pattern == BlasFillMode::P_EXTREME; };
    if (isExt(p.aFill) || isExt(p.bFill) || isExt(p.cFill)) {
        return false;
    }
    return isAlter(p.aFill) || isAlter(p.bFill) || isAlter(p.cFill);
}

constexpr long long kDoubleGoldenWork = 64ll * 1024 * 1024;

void GoldenReal(const GemmStridedBatchedExParam22& p, ExData& d, const ScalarStorage& sc)
{
    const long long work = static_cast<long long>(p.m) * p.n * p.k * std::max(1, p.batchCount);
    if (work <= kDoubleGoldenWork && IsAdversarialFill(p)) {
        std::vector<double> aD = DequantizeToDouble(d.aBytes, p.Atype, d.aElems);
        std::vector<double> bD = DequantizeToDouble(d.bBytes, p.Btype, d.bElems);
        std::vector<double> cD = DequantizeToDouble(d.cBefore, p.Ctype, d.cElems);
        const double alpha = static_cast<double>(sc.AlphaEff(p));
        const double beta = static_cast<double>(sc.BetaEff(p));
        for (int batch = 0; batch < p.batchCount; ++batch) {
            const int64_t offA = d.aBase + static_cast<int64_t>(batch) * p.strideA;
            const int64_t offB = d.bBase + static_cast<int64_t>(batch) * p.strideB;
            const int64_t offC = d.cBase + static_cast<int64_t>(batch) * p.strideC;
            cblas_dgemm(
                CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, alpha, aD.data() + offA, p.lda,
                bD.data() + offB, p.ldb, beta, cD.data() + offC, p.ldc);
        }
        d.cGoldenF.assign(d.cElems, 0.0f);
        for (int batch = 0; batch < p.batchCount; ++batch) {
            for (int col = 0; col < p.n; ++col) {
                for (int row = 0; row < p.m; ++row) {
                    const int64_t idx = CElementOffset(p, d, batch, col, row);
                    d.cGoldenF[idx] = RoundToCtype(p.Ctype, static_cast<float>(cD[idx]));
                }
            }
        }
        return;
    }
    std::vector<float> aF = dequantizeFromBytes(d.aBytes, p.Atype, d.aElems);
    std::vector<float> bF = dequantizeFromBytes(d.bBytes, p.Btype, d.bElems);
    d.cGoldenF = dequantizeFromBytes(d.cBefore, p.Ctype, d.cElems);
    const float alpha = sc.AlphaEff(p);
    const float beta = sc.BetaEff(p);
    for (int batch = 0; batch < p.batchCount; ++batch) {
        const int64_t offA = d.aBase + static_cast<int64_t>(batch) * p.strideA;
        const int64_t offB = d.bBase + static_cast<int64_t>(batch) * p.strideB;
        const int64_t offC = d.cBase + static_cast<int64_t>(batch) * p.strideC;
        cblas_sgemm(
            CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, alpha, aF.data() + offA, p.lda,
            bF.data() + offB, p.ldb, beta, d.cGoldenF.data() + offC, p.ldc);
    }
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                d.cGoldenF[idx] = RoundToCtype(p.Ctype, d.cGoldenF[idx]);
            }
        }
    }
}

void GoldenInt8(const GemmStridedBatchedExParam22& p, ExData& d, const ScalarStorage& sc)
{
    std::vector<double> aD = DequantizeToDouble(d.aBytes, p.Atype, d.aElems);
    std::vector<double> bD = DequantizeToDouble(d.bBytes, p.Btype, d.bElems);
    std::vector<double> cD = DequantizeToDouble(d.cBefore, p.Ctype, d.cElems);
    const bool isInt = IsCompute32I(p.computeType);
    const double alpha = isInt ? static_cast<double>(sc.alphaI) : static_cast<double>(sc.AlphaEff(p));
    const double beta = isInt ? static_cast<double>(sc.betaI) : static_cast<double>(sc.BetaEff(p));
    for (int batch = 0; batch < p.batchCount; ++batch) {
        const int64_t offA = d.aBase + static_cast<int64_t>(batch) * p.strideA;
        const int64_t offB = d.bBase + static_cast<int64_t>(batch) * p.strideB;
        const int64_t offC = d.cBase + static_cast<int64_t>(batch) * p.strideC;
        cblas_dgemm(
            CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, alpha, aD.data() + offA, p.lda,
            bD.data() + offB, p.ldb, beta, cD.data() + offC, p.ldc);
    }
    if (isInt) {
        d.cGoldenI.assign(d.cElems, 0);
        for (int batch = 0; batch < p.batchCount; ++batch) {
            for (int col = 0; col < p.n; ++col) {
                for (int row = 0; row < p.m; ++row) {
                    const int64_t idx = CElementOffset(p, d, batch, col, row);
                    // Operator accumulates in int32 (mod 2^32); replicate the wrap.
                    const double wrapped = std::fmod(std::nearbyint(cD[idx]), 4294967296.0);
                    const uint32_t u = static_cast<uint32_t>(wrapped < 0.0 ? wrapped + 4294967296.0 : wrapped);
                    d.cGoldenI[idx] = static_cast<int32_t>(u);
                }
            }
        }
    } else {
        d.cGoldenF.assign(d.cElems, 0.0f);
        for (int batch = 0; batch < p.batchCount; ++batch) {
            for (int col = 0; col < p.n; ++col) {
                for (int row = 0; row < p.m; ++row) {
                    const int64_t idx = CElementOffset(p, d, batch, col, row);
                    d.cGoldenF[idx] = static_cast<float>(cD[idx]);
                }
            }
        }
    }
}

void GoldenComplexDouble(
    const GemmStridedBatchedExParam22& p, ExData& d, const ScalarStorage& sc, const std::vector<aclblasComplex>& aCx,
    const std::vector<aclblasComplex>& bCx)
{
    auto widen = [](const std::vector<aclblasComplex>& src) {
        std::vector<double> out(src.size() * 2);
        for (size_t i = 0; i < src.size(); ++i) {
            out[2 * i] = src[i].real;
            out[2 * i + 1] = src[i].imag;
        }
        return out;
    };
    std::vector<double> aD = widen(aCx);
    std::vector<double> bD = widen(bCx);
    std::vector<double> cD = widen(BytesToComplex(d.cBefore, d.cElems));
    const double alpha[2] = {sc.alphaC.real, sc.alphaC.imag};
    const double beta[2] = {sc.betaC.real, sc.betaC.imag};
    for (int batch = 0; batch < p.batchCount; ++batch) {
        const int64_t offA = 2 * (d.aBase + static_cast<int64_t>(batch) * p.strideA);
        const int64_t offB = 2 * (d.bBase + static_cast<int64_t>(batch) * p.strideB);
        const int64_t offC = 2 * (d.cBase + static_cast<int64_t>(batch) * p.strideC);
        cblas_zgemm(
            CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, alpha, aD.data() + offA, p.lda,
            bD.data() + offB, p.ldb, beta, cD.data() + offC, p.ldc);
    }
    d.cGoldenCx.assign(d.cElems, aclblasComplex{0.0f, 0.0f});
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                d.cGoldenCx[idx] = aclblasComplex{static_cast<float>(cD[2 * idx]), static_cast<float>(cD[2 * idx + 1])};
            }
        }
    }
}

void GoldenComplex(const GemmStridedBatchedExParam22& p, ExData& d, const ScalarStorage& sc)
{
    std::vector<aclblasComplex> aCx = BytesToComplex(d.aBytes, d.aElems);
    std::vector<aclblasComplex> bCx = BytesToComplex(d.bBytes, d.bElems);
    const long long work = static_cast<long long>(p.m) * p.n * p.k * std::max(1, p.batchCount);
    if (work <= kDoubleGoldenWork && IsAdversarialFill(p)) {
        GoldenComplexDouble(p, d, sc, aCx, bCx);
        return;
    }
    d.cGoldenCx = BytesToComplex(d.cBefore, d.cElems);
    for (int batch = 0; batch < p.batchCount; ++batch) {
        const int64_t offA = d.aBase + static_cast<int64_t>(batch) * p.strideA;
        const int64_t offB = d.bBase + static_cast<int64_t>(batch) * p.strideB;
        const int64_t offC = d.cBase + static_cast<int64_t>(batch) * p.strideC;
        cblas_cgemm(
            CblasColMajor, ToCblasOp(p.transA), ToCblasOp(p.transB), p.m, p.n, p.k, &sc.alphaC, aCx.data() + offA,
            p.lda, bCx.data() + offB, p.ldb, &sc.betaC, d.cGoldenCx.data() + offC, p.ldc);
    }
}

void ComputeGolden(const GemmStridedBatchedExParam22& p, ExData& d, const ScalarStorage& sc)
{
    if (p.k == 0 || IsAlphaZero(p)) {
        GoldenScaleOnly(p, d);
        return;
    }
    if (IsComplexDtype(p.Ctype)) {
        GoldenComplex(p, d, sc);
    } else if (p.Atype == ACL_INT8) {
        GoldenInt8(p, d, sc);
    } else {
        GoldenReal(p, d, sc);
    }
}

// ── Verification ─────────────────────────────────────────────────────────────
struct CompareStats {
    size_t matched = 0;
    size_t total = 0;
    double maxError = 0.0;
    double maxAbsGolden = 0.0;
};

bool ElemPass(double actual, double golden, double rtol, double atol, double& errorOut)
{
    const bool aFinite = std::isfinite(actual);
    const bool gFinite = std::isfinite(golden);
    if (!aFinite || !gFinite) {
        const bool bothNan = std::isnan(actual) && std::isnan(golden);
        const bool sameInf = std::isinf(actual) && std::isinf(golden) && ((actual > 0) == (golden > 0));
        const bool nanInf = (std::isnan(actual) && std::isinf(golden)) || (std::isinf(actual) && std::isnan(golden));
        errorOut = 0.0;
        return bothNan || sameInf || nanInf;
    }
    errorOut = std::fabs(actual - golden);
    return errorOut <= atol + rtol * std::fabs(golden);
}

// ULP of the output dtype at |value| (mantissa: FP16=10, BF16=7, FP32=23).
double UlpAt(aclDataType dtype, double value)
{
    const double magnitude = std::fabs(value);
    if (magnitude == 0.0 || !std::isfinite(magnitude)) {
        return 0.0;
    }
    int exponent = 0;
    std::frexp(magnitude, &exponent);
    int mantissaBits = 23;
    if (dtype == ACL_FLOAT16) {
        mantissaBits = 10;
    } else if (dtype == ACL_BF16) {
        mantissaBits = 7;
    }
    return std::ldexp(1.0, exponent - 1 - mantissaBits);
}

// Task §3.2: pass when |actual-golden| <= atol + rtol*|golden| (matched ratio) and
// the absolute error is within max(fixed_limit, 32*ULP) element-wise.
void Accumulate(CompareStats& stats, double actual, double golden, double rtol, double fixed, aclDataType dtype)
{
    double error = 0.0;
    const bool pass = ElemPass(actual, golden, rtol, rtol, error);
    stats.total += 1;
    stats.matched += pass ? 1 : 0;
    if (std::isfinite(actual) && std::isfinite(golden)) {
        stats.maxError = std::max(stats.maxError, error);
        stats.maxAbsGolden = std::max(stats.maxAbsGolden, std::fabs(golden));
    }
    (void)fixed;
    (void)dtype;
}

std::vector<bool> LogicalMask(const GemmStridedBatchedExParam22& p, const ExData& d)
{
    std::vector<bool> writable(d.cElems, false);
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                if (idx >= 0 && static_cast<size_t>(idx) < writable.size()) {
                    writable[static_cast<size_t>(idx)] = true;
                }
            }
        }
    }
    return writable;
}

// Returns the first byte index whose guard value changed, or SIZE_MAX when intact.
size_t FirstGuardMismatch(const GemmStridedBatchedExParam22& p, const ExData& d, const std::vector<bool>& writable)
{
    const size_t elemBytes = ElemSize(p.Ctype);
    for (size_t i = 0; i < d.cElems; ++i) {
        if (writable[i]) {
            continue;
        }
        const size_t base = i * elemBytes;
        for (size_t b = 0; b < elemBytes; ++b) {
            if (d.cBytes[base + b] != d.cBefore[base + b]) {
                return i;
            }
        }
    }
    return std::numeric_limits<size_t>::max();
}

void VerifyReal(const GemmStridedBatchedExParam22& p, const ExData& d, const std::vector<bool>& writable)
{
    std::vector<float> actual = dequantizeFromBytes(d.cBytes, p.Ctype, d.cElems);
    double rtol = 1.0 / 8192.0;
    double fixed = 1.0e-2;
    if (p.Ctype == ACL_FLOAT16) {
        rtol = 1.0 / 1024.0;
        fixed = 1.0e-1;
    } else if (p.Ctype == ACL_BF16) {
        rtol = 1.0 / 128.0;
        fixed = 1.0e-1;
    }
    CompareStats stats;
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                Accumulate(stats, actual[idx], d.cGoldenF[idx], rtol, fixed, p.Ctype);
            }
        }
    }
    const double ratio = stats.total == 0 ? 1.0 : static_cast<double>(stats.matched) / stats.total;
    std::cout << "[ACCURACY] case=" << p.caseName << " matched_ratio=" << ratio << " max_abs_error=" << stats.maxError
              << std::endl;
    const double absLimit = std::max(fixed, 32.0 * UlpAt(p.Ctype, stats.maxAbsGolden));
    EXPECT_GE(ratio, 0.99) << p.caseName;
    EXPECT_LE(stats.maxError, absLimit) << p.caseName << " abs_limit=" << absLimit;
    EXPECT_EQ(FirstGuardMismatch(p, d, writable), std::numeric_limits<size_t>::max())
        << p.caseName << " modified C padding/guard bytes";
}

void VerifyInt(const GemmStridedBatchedExParam22& p, const ExData& d, const std::vector<bool>& writable)
{
    CompareStats stats;
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                int32_t actual = 0;
                CopyBytes(&actual, &d.cBytes[static_cast<size_t>(idx) * sizeof(int32_t)], sizeof(actual));
                const int32_t golden = d.cGoldenI[idx];
                const bool pass = actual == golden;
                stats.total += 1;
                stats.matched += pass ? 1 : 0;
                stats.maxError =
                    std::max(stats.maxError, std::fabs(static_cast<double>(actual) - static_cast<double>(golden)));
            }
        }
    }
    const double ratio = stats.total == 0 ? 1.0 : static_cast<double>(stats.matched) / stats.total;
    std::cout << "[ACCURACY] case=" << p.caseName << " matched_ratio=" << ratio << " max_abs_error=" << stats.maxError
              << " integer=1" << std::endl;
    EXPECT_GE(ratio, 0.99) << p.caseName;
    EXPECT_EQ(stats.maxError, 0.0) << p.caseName;
    EXPECT_EQ(FirstGuardMismatch(p, d, writable), std::numeric_limits<size_t>::max())
        << p.caseName << " modified C padding/guard bytes";
}

void VerifyComplex(const GemmStridedBatchedExParam22& p, const ExData& d, const std::vector<bool>& writable)
{
    std::vector<aclblasComplex> actual = BytesToComplex(d.cBytes, d.cElems);
    const double rtol = 1.0 / 8192.0;
    const double fixed = 1.0e-2;
    CompareStats stats;
    for (int batch = 0; batch < p.batchCount; ++batch) {
        for (int col = 0; col < p.n; ++col) {
            for (int row = 0; row < p.m; ++row) {
                const int64_t idx = CElementOffset(p, d, batch, col, row);
                Accumulate(stats, actual[idx].real, d.cGoldenCx[idx].real, rtol, fixed, ACL_FLOAT);
                Accumulate(stats, actual[idx].imag, d.cGoldenCx[idx].imag, rtol, fixed, ACL_FLOAT);
            }
        }
    }
    const double ratio = stats.total == 0 ? 1.0 : static_cast<double>(stats.matched) / stats.total;
    std::cout << "[ACCURACY] case=" << p.caseName << " matched_ratio=" << ratio << " max_abs_error=" << stats.maxError
              << " complex=1" << std::endl;
    const double absLimit = std::max(fixed, 32.0 * UlpAt(p.Ctype, stats.maxAbsGolden));
    EXPECT_GE(ratio, 0.99) << p.caseName;
    EXPECT_LE(stats.maxError, absLimit) << p.caseName << " abs_limit=" << absLimit;
    EXPECT_EQ(FirstGuardMismatch(p, d, writable), std::numeric_limits<size_t>::max())
        << p.caseName << " modified C padding/guard bytes";
}

// ── CSV discovery ────────────────────────────────────────────────────────────
std::string ResolveCsvPath()
{
    std::vector<std::string> candidates;
    const char* env = std::getenv("GSB_EX_CSV");
    if (env != nullptr && env[0] != '\0') {
        candidates.emplace_back(env);
    }
    candidates.push_back(ReplaceFileExtension2Csv(__FILE__));

    const std::string file = __FILE__;
    const size_t slash = file.rfind('/');
    const std::string dir = (slash == std::string::npos) ? std::string(".") : file.substr(0, slash);
    candidates.push_back(dir + "/../../../test_cases/gemm_strided_batched_ex_test.csv");
    candidates.push_back(dir + "/../../../../test_cases/gemm_strided_batched_ex_test.csv");
    candidates.emplace_back("test_cases/gemm_strided_batched_ex_test.csv");

    for (const std::string& path : candidates) {
        std::ifstream probe(path);
        if (probe.good()) {
            return path;
        }
    }
    return std::string();
}

std::vector<GemmStridedBatchedExParam22> LoadCases()
{
    const std::string path = ResolveCsvPath();
    if (path.empty()) {
        std::cout << "[gemm_strided_batched_ex] no case CSV found; set GSB_EX_CSV or install "
                     "gemm_strided_batched_ex_test.csv next to the test\n";
        return {};
    }
    return GetCasesFromCsv<GemmStridedBatchedExParam22>(path);
}

class GemmStridedBatchedExTest : public BlasTest<GemmStridedBatchedExParam22> {};

} // namespace

// ── Extra negative checks independent of the CSV (dtype / algo / handle) ─────
TEST_F(GemmStridedBatchedExTest, NullHandle)
{
    float alpha = 1.0f;
    float beta = 0.0f;
    aclblasStatus_t status = aclblasGemmStridedBatchedEx(
        nullptr, ACLBLAS_OP_N, ACLBLAS_OP_N, 4, 4, 4, &alpha, nullptr, ACL_FLOAT16, 4, 16, nullptr, ACL_FLOAT16, 4, 16,
        &beta, nullptr, ACL_FLOAT16, 4, 16, 2, ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_DEFAULT);
    EXPECT_EQ(status, ACLBLAS_STATUS_HANDLE_IS_NULLPTR);
}

TEST_F(GemmStridedBatchedExTest, UnsupportedDtypeAndAlgo)
{
    alignas(16) float storage[16] = {};
    float alpha = 1.0f;
    float beta = 0.0f;
    // FP64 A/B/C is not one of the seven supported arch22 families.
    EXPECT_EQ(
        aclblasGemmStridedBatchedEx(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, 1, 1, 1, &alpha, storage, ACL_DOUBLE, 1, 1, storage, ACL_DOUBLE, 1, 1,
            &beta, storage, ACL_DOUBLE, 1, 1, 1, ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_DEFAULT),
        ACLBLAS_STATUS_NOT_SUPPORTED);
    // ALGO1 is not supported on arch22.
    EXPECT_EQ(
        aclblasGemmStridedBatchedEx(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, 1, 1, 1, &alpha, storage, ACL_FLOAT, 1, 1, storage, ACL_FLOAT, 1, 1,
            &beta, storage, ACL_FLOAT, 1, 1, 1, ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_ALGO1),
        ACLBLAS_STATUS_NOT_SUPPORTED);
}

// issue #1936：alpha/beta 按 API 契约为 Host 内存指针，Device 指针必须在 LoadScalars
// 解引用前被指针位置校验拒绝并返回明确错误码（与 sspr/sspmv/ssymm arch22 口径一致）。
// 覆盖 F16/I32/COMPLEX/F32 四类 scalarKind 分支与 beta 单侧 Device 指针场景；
// 被拒绝时不会读取 A/B/C 指针，传 nullptr 即可。
TEST_F(GemmStridedBatchedExTest, DeviceScalarsRejected)
{
    void* dAlpha = nullptr;
    void* dBeta = nullptr;
    ASSERT_EQ(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // F16 scalar kind (FP16 A/B/C, COMPUTE_16F)
    EXPECT_EQ(
        static_cast<int>(aclblasGemmStridedBatchedEx(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, 4, 4, 4, dAlpha, nullptr, ACL_FLOAT16, 4, 16, nullptr, ACL_FLOAT16, 4,
            16, dBeta, nullptr, ACL_FLOAT16, 4, 16, 1, ACLBLAS_COMPUTE_16F, ACLBLAS_GEMM_DEFAULT)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // I32 scalar kind (INT8 A/B, INT32 C, COMPUTE_32I)
    EXPECT_EQ(
        static_cast<int>(aclblasGemmStridedBatchedEx(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, 4, 4, 4, dAlpha, nullptr, ACL_INT8, 4, 16, nullptr, ACL_INT8, 4, 16,
            dBeta, nullptr, ACL_INT32, 4, 16, 1, ACLBLAS_COMPUTE_32I, ACLBLAS_GEMM_DEFAULT)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // COMPLEX scalar kind (COMPLEX64 A/B/C, COMPUTE_32F)
    EXPECT_EQ(
        static_cast<int>(aclblasGemmStridedBatchedEx(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, 4, 4, 4, dAlpha, nullptr, ACL_COMPLEX64, 4, 64, nullptr, ACL_COMPLEX64,
            4, 64, dBeta, nullptr, ACL_COMPLEX64, 4, 64, 1, ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_DEFAULT)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    // default F32 scalar kind (FP32 A/B/C, COMPUTE_32F) with a Device beta only
    float alphaHost = 1.0f;
    EXPECT_EQ(
        static_cast<int>(aclblasGemmStridedBatchedEx(
            handle_, ACLBLAS_OP_N, ACLBLAS_OP_N, 4, 4, 4, &alphaHost, nullptr, ACL_FLOAT, 4, 16, nullptr, ACL_FLOAT, 4,
            16, dBeta, nullptr, ACL_FLOAT, 4, 16, 1, ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_DEFAULT)),
        static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));

    aclrtFree(dAlpha);
    aclrtFree(dBeta);
}

INSTANTIATE_TEST_SUITE_P(
    GemmStridedBatchedEx, GemmStridedBatchedExTest, ::testing::ValuesIn(LoadCases()),
    PrintCaseInfoString<GemmStridedBatchedExParam22>);

void RunPerfCase(
    aclblasHandle_t handle, aclrtStream stream, const GemmStridedBatchedExParam22& p, const ExData& data,
    const void* alpha, const void* beta)
{
    StridedGemmDeviceBuffers device;
    ASSERT_EQ(AllocateAndCopyStrided(&device.a, data.aBytes.data(), data.aBytes.size()), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(AllocateAndCopyStrided(&device.b, data.bBytes.data(), data.bBytes.size()), ACLBLAS_STATUS_SUCCESS);
    ASSERT_EQ(AllocateAndCopyStrided(&device.c, data.cBytes.data(), data.cBytes.size()), ACLBLAS_STATUS_SUCCESS);
    auto* devA = static_cast<uint8_t*>(device.a) + static_cast<size_t>(data.aBase) * ElemSize(p.Atype);
    auto* devB = static_cast<uint8_t*>(device.b) + static_cast<size_t>(data.bBase) * ElemSize(p.Btype);
    auto* devC = static_cast<uint8_t*>(device.c) + static_cast<size_t>(data.cBase) * ElemSize(p.Ctype);
    auto launch = [&]() {
        return aclblasGemmStridedBatchedEx(
            handle, p.transA, p.transB, p.m, p.n, p.k, alpha, devA, p.Atype, p.lda, p.strideA, devB, p.Btype, p.ldb,
            p.strideB, beta, devC, p.Ctype, p.ldc, p.strideC, p.batchCount, p.computeType, p.algo);
    };
    constexpr int kWarmup = 5;
    constexpr int kSamples = 10;
    for (int i = 0; i < kWarmup; ++i) {
        ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS) << p.caseName;
    }
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    aclrtEvent start = nullptr;
    aclrtEvent stop = nullptr;
    ASSERT_EQ(aclrtCreateEvent(&start), ACL_SUCCESS);
    ASSERT_EQ(aclrtCreateEvent(&stop), ACL_SUCCESS);
    ASSERT_EQ(aclrtRecordEvent(start, stream), ACL_SUCCESS);
    for (int i = 0; i < kSamples; ++i) {
        ASSERT_EQ(launch(), ACLBLAS_STATUS_SUCCESS) << p.caseName;
    }
    ASSERT_EQ(aclrtRecordEvent(stop, stream), ACL_SUCCESS);
    ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    float elapsedMs = 0.0f;
    ASSERT_EQ(aclrtEventElapsedTime(&elapsedMs, start, stop), ACL_SUCCESS);
    aclrtDestroyEvent(start);
    aclrtDestroyEvent(stop);
    const double avgUs = static_cast<double>(elapsedMs) * 1000.0 / kSamples;
    std::cout << "[PERF] case=" << p.caseName << " m=" << p.m << " n=" << p.n << " k=" << p.k
              << " batch=" << p.batchCount << " avg_us=" << avgUs << std::endl;
}

TEST_P(GemmStridedBatchedExTest, CsvDriven)
{
    const GemmStridedBatchedExParam22& p = GetParam();
    ScalarStorage scalars(p);
    const void* alpha = scalars.Alpha(p);
    const void* beta = scalars.Beta(p);

    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) {
        alignas(16) uint8_t dummy[256] = {};
        const void* a = p.nullA ? nullptr : dummy;
        const void* b = p.nullB ? nullptr : dummy;
        void* c = p.nullC ? nullptr : dummy;
        const aclblasStatus_t status = aclblasGemmStridedBatchedEx(
            handle_, p.transA, p.transB, p.m, p.n, p.k, alpha, a, p.Atype, p.lda, p.strideA, b, p.Btype, p.ldb,
            p.strideB, beta, c, p.Ctype, p.ldc, p.strideC, p.batchCount, p.computeType, p.algo);
        EXPECT_EQ(status, p.expectResult) << p.caseName;
        return;
    }
    if (p.batchCount == 0 || p.m == 0 || p.n == 0) {
        const aclblasStatus_t status = aclblasGemmStridedBatchedEx(
            handle_, p.transA, p.transB, p.m, p.n, p.k, alpha, nullptr, p.Atype, p.lda, p.strideA, nullptr, p.Btype,
            p.ldb, p.strideB, beta, nullptr, p.Ctype, p.ldc, p.strideC, p.batchCount, p.computeType, p.algo);
        EXPECT_EQ(status, ACLBLAS_STATUS_SUCCESS) << p.caseName;
        return;
    }

    ExData data = PrepareData(p);
    if (p.IsPerf()) {
        RunPerfCase(handle_, stream_, p, data, alpha, beta);
        return;
    }

    const void* aPtr = p.nullA ? nullptr : data.aBytes.data();
    const void* bPtr = p.nullB ? nullptr : data.bBytes.data();
    void* cPtr = p.nullC ? nullptr : data.cBytes.data();
    const aclblasStatus_t status = aclblasGemmStridedBatchedEx_npu(
        handle_, p.transA, p.transB, p.m, p.n, p.k, alpha, aPtr, data.aBytes.size(), p.Atype, p.lda, p.strideA, bPtr,
        data.bBytes.size(), p.Btype, p.ldb, p.strideB, beta, cPtr, data.cBytes.size(), p.Ctype, p.ldc, p.strideC,
        p.batchCount, p.computeType, p.algo, static_cast<size_t>(data.aBase), static_cast<size_t>(data.bBase),
        static_cast<size_t>(data.cBase));
    ASSERT_EQ(status, ACLBLAS_STATUS_SUCCESS) << p.caseName;

    ComputeGolden(p, data, scalars);
    const std::vector<bool> writable = LogicalMask(p, data);
    if (IsComplexDtype(p.Ctype)) {
        VerifyComplex(p, data, writable);
    } else if (IsCompute32I(p.computeType)) {
        VerifyInt(p, data, writable);
    } else {
        VerifyReal(p, data, writable);
    }
}

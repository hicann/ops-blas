# Syrkx Operator

## Operator Overview

The Syrkx operator implements the symmetric rank-k update, with the core operation being `C = alpha * op(A) * op(B)^T + beta * C`, where A and B can be different matrices. If the product term is required to stay symmetric, the caller must ensure that `op(A) * op(B)^T` itself is symmetric; for example, when `trans=N` and `B=A·D`, D is also required to be a symmetric matrix, in which case the product term is `A·D·A^T`. A/B not satisfying this condition still update the uplo-specified triangle according to the formula, and the other triangle is not automatically mirrored; A == B is equivalent to syrk. C is a symmetric matrix, with only the triangular part specified by uplo updated.

Mathematical expression:

```text
C = alpha * op(A) * op(B)^T + beta * C
```

*where:*

- `op(A)` and `op(B)` are determined by the `trans` parameter:
  - `trans = ACLBLAS_OP_N`: `op(A) = A` and `op(B) = B`, with A and B being (N, K) matrices
  - `trans = ACLBLAS_OP_T`: `op(A) = A^T` and `op(B) = B^T`, with A and B being (K, N) matrices
- `C` is an (N, N) symmetric matrix, with only the upper or lower triangular part updated
- `alpha` and `beta` are scalar scaling factors
- The `uplo` parameter specifies filling the upper triangle (`ACLBLAS_UPPER`) or the lower triangle (`ACLBLAS_LOWER`)
- Storage order: column-major

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsyrkx | Single-precision floating-point symmetric rank-k update (independent A/B matrices) |
| aclblasCsyrkx | Single-precision complex symmetric rank-k update (independent A/B matrices) |

## Operator Execution APIs

### aclblasSsyrkx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsyrkx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n,
    int k,
    const float* alpha,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    const float* beta,
    float* C,
    int ldc);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies the fill mode of C: ACLBLAS_UPPER("U")=upper triangle, ACLBLAS_LOWER("L")=lower triangle, Host memory |
| trans | Input | aclblasOperation_t | Specifies whether A/B are transposed: ACLBLAS_OP_N("N")=no transposition, ACLBLAS_OP_T("T")=transposition, ACLBLAS_OP_C("C")=conjugate transposition (equivalent to OP_T over the real field), Host memory |
| n | Input | int | Row and column counts of matrix C, which is also the number of rows of op(A) and the number of columns of op(B)^T, Host memory |
| k | Input | int | Number of columns of op(A) and number of rows of op(B)^T, Host memory |
| alpha | Input | const float* (FP32) | Scalar scaling factor, cannot be nullptr, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| A | Input | const float* (FP32) | Input matrix A, stored in column-major order, Device memory |
| lda | Input | int | Leading dimension of A, Host memory |
| B | Input | const float* (FP32) | Input matrix B, stored in column-major order, Device memory |
| ldb | Input | int | Leading dimension of B, Host memory |
| beta | Input | const float* (FP32) | Scalar scaling factor, cannot be nullptr, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| C | Input/Output | float* (FP32) | Input/output matrix C, an (N, N) symmetric matrix stored in column-major order, with only the triangular part specified by uplo updated, Device memory |
| ldc | Input | int | Leading dimension of C, Host memory |

#### Constraint Description

- n >= 0
- k >= 0
- uplo is ACLBLAS_UPPER or ACLBLAS_LOWER
- trans is ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C (OP_C is equivalent to OP_T over the real field)
- `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned when handle is nullptr
- When the handle is valid, `ACLBLAS_STATUS_INVALID_ENUM` is returned when `uplo` or `trans` is outside the legal enumeration range above (the enumeration check precedes the non-negativity check of `n`/`k`: `INVALID_ENUM` is also returned when `n < 0` or `k < 0` and the enumeration is invalid). This rule is unified on both arch22 and arch35, with the remaining structural parameters (`n < 0`, `k < 0`, out-of-range `lda`/`ldb`/`ldc`, null pointers, etc.) returning `ACLBLAS_STATUS_INVALID_VALUE`.
- alpha cannot be nullptr
- beta cannot be nullptr
- A cannot be nullptr when n > 0, k > 0, and alpha != 0 (A/B are not referenced when k == 0 or alpha == 0 on arch22, allowing nullptr)
- B cannot be nullptr when n > 0, k > 0, and alpha != 0 (A/B are not referenced when k == 0 or alpha == 0 on arch22, allowing nullptr)
- C cannot be nullptr when n > 0. This check is intentionally stricter than cuBLAS: cuBLAS treats C being nullptr as an error only when beta != 0, while this implementation requires it to be non-null whenever n > 0 to keep the error code rule consistent. The root cause of the difference is that both generations of implementations must hold a writable C base address: arch35 reads C unconditionally (the non-uplo segment still writes back identically with C_old when beta = 0; see the edge case description below), and arch22 writes back the uplo triangle by column/block; allowing C == nullptr would trigger a null-pointer access; the same-family herkx implementation returns success directly when beta = 0 and C == nullptr (cuBLAS rule), and this dimensional difference between the two entries is a documented intentional rule of each (see also the herkx README)
- When trans = ACLBLAS_OP_N: lda >= max(1, n) and ldb >= max(1, n)
- When trans = ACLBLAS_OP_T or ACLBLAS_OP_C: lda >= max(1, k) and ldb >= max(1, k)
- ldc >= max(1, n)
- When n == 0, parameter validation (including the non-nullness of alpha/beta, leading dimensions, etc.) is still executed, and after validation passes, no computation is started and success is returned directly
- When k == 0 or alpha == 0, the matrix multiplication is skipped and only the scaling update of C = beta * C is executed (A/B are not referenced)

Edge case handling:

- n = 0 is a valid no-op: parameter validation (including the non-nullness of alpha/beta, leading dimensions, etc.) is still executed, and after validation passes, no computation is started and ACLBLAS_STATUS_SUCCESS is returned directly
- When beta = 0, the value of C does not need to be valid (cuBLAS contract "If beta == 0 then C does not have to be a valid input"): the uplo-specified triangle does not read the old value of C for scaling and is written directly as the new value (including all zeros), with its result not depending on the old value of C, and NaN/Inf in the old value of C not entering the result of the uplo triangle; but the C pointer must still be valid (the non-null check when n > 0 is unchanged). In the arch35 implementation, C is still read—the non-uplo segments of the diagonal crossing 64×64 blocks are written back identically with the original value of C_old (semantically unmodified, with the NaN/Inf of that segment retained in place and not spreading to the uplo triangle); on arch22, all paths do not read the old value of C of the updated triangle when beta = 0, and the non-uplo segments and ldc padding columns are not accessed at all

Workspace description:

- **arch35**: when launching the matrix multiplication (`alpha != 0` and `k != 0`), `n * align(n, 8) * 4` bytes (further aligned up to 32 bytes) of library workspace are required to stage the intermediate result `op(B)·op(A)^T`; the pure scaling path of `alpha = 0` or `k = 0` does not apply for this workspace.
- **arch22 (Atlas A2 / A3)**: automatically分流 five execution paths by scale, with the workspace applied for on demand by path, passing the overflow check and constrained by `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB):
  1. **Pure scaling / no-computation path** (`n == 0`, `k == 0`, or `alpha == 0`): zero workspace (`beta == 1` returns the no-op directly; otherwise a single AIV kernel scales the `uplo` triangle in place).
  2. **Small-scale direct AIV path** (`n <= 128, 1 <= k <= 64`): zero workspace, with a pure AIV single kernel directly accumulating and writing the `uplo` triangle by columns.
  3. **Medium-scale extremely-thin K pure AIV path** (`128 < n <= 2304, 1 <= k <= 6, alpha == 1, beta == 1`): zero workspace, with the full `A` resident in UB once, using a 5-slot 4-ahead pipeline + Level-0 `Axpy` and diagonal-block `Brcb+Mul+Add+Select` single-kernel direct computation.
  4. **Medium-scale thin-K fused MIX path** (`128 < n <= 2304, 1 <= k <= 128, lda/ldb <= 65535`, cases not taking path 3): single-kernel AIC+AIV 1:2 fused execution (`k <= 64` double-buffered direct computation, `64 < k <= 128` 4-K slots + double-buffered `B1` prefetch); each AIC/AIV unit requires only a 3-slot ring workspace (single-slot stride `<= 1152` floats, totaling about `15~18 MB`; `trans = T/C` additionally applies for `2 * abLd * k * 4` bytes for in-kernel Phase-0 transposition and `flag` slots), synchronized with hardware `CrossCoreSetFlag` / `CrossCoreWaitFlag`.
  5. **Large-scale multi-core Cube+AIV path** (`n > 2304` or `k > 128`): triangular-blocked AIC `Matmul` (HF32 disabled, exact FP32 accumulation) outputs to an `n * align(n, 16) * 4`-byte workspace, and then the AIV `combine` kernel completes the `alpha/beta` linear fusion, non-`uplo` protection, and extreme-magnitude extended-exponent fallback; when `trans = T/C && n > 2304 && k <= 64 && (k % 8 != 0)`, an independent AIV `transpose_ab` kernel runs first to avoid the narrow `k` unaligned DMA degradation.
- ACLBLAS_STATUS_ALLOC_FAILED is returned when any case exceeds `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB).

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)):

| Architecture | Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit | Non-uplo / Padding Check |
|------|----------|------|------|----------------------|-------------------|------------------------|
| arch22 (Atlas A2/A3) | FLOAT32 | 2^-13 (1.22e-4) | 2^-13 (1.22e-4) | 0.99 | max(1e-2, 32·ULP) | Bitwise exactly unchanged (memcmp == 0) |
| arch35 (Ascend 950) | FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | max(1e-2, 32·ULP) | Bitwise exactly unchanged |

ULP (Unit in the Last Place) denotes the spacing between a given floating-point number and the adjacent representable value.
`max_abs_error_limit` is computed element by element for the output: the error upper limit of the `i`-th element is
`max(1e-2, 32 * ULP(abs(golden[i])))`. Accuracy verification must satisfy the following conditions simultaneously:

- At least 99% of the output elements satisfy `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`.
- All output elements satisfy `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

class AclContext {
public:
    explicit AclContext(int deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclrtMemDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSsyrkxTest(AclContext& ctx)
{
    // Parameter settings: trans=N, uplo=U, n=3, k=2
    constexpr int n = 3;
    constexpr int k = 2;
    constexpr int lda = n;  // trans=N: lda >= max(1, n)
    constexpr int ldb = n;  // trans=N: ldb >= max(1, n)
    constexpr int ldc = n;  // ldc >= max(1, n)
    float alpha = 1.0f;
    float beta = 0.0f;

    // Store matrix A (3x2) in column-major order
    // A = | 1.0  3.0 |
    //     | 2.0  4.0 |
    //     | 5.0  6.0 |
    float hA[lda * k] = {1.0f, 2.0f, 5.0f, 3.0f, 4.0f, 6.0f};

    // Store matrix B (3x2) in column-major order
    // B = | 1.0  4.0 |
    //     | 2.0  5.0 |
    //     | 3.0  6.0 |
    float hB[ldb * k] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

    // Store matrix C (3x3) in column-major order; the initial value does not affect the result when beta=0
    float hC[ldc * n] = {0.0f};

    constexpr size_t bytesA = lda * k * sizeof(float);
    constexpr size_t bytesB = ldb * k * sizeof(float);
    constexpr size_t bytesC = ldc * n * sizeof(float);
    constexpr size_t bytesScalar = sizeof(float);

    // Allocate Device memory
    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, bytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bytesB, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dB(rawB);

    void *rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, bytesC, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dC(rawC);

    void *rawAlpha = nullptr;
    aclRet = aclrtMalloc(&rawAlpha, bytesScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAlpha(rawAlpha);

    void *rawBeta = nullptr;
    aclRet = aclrtMalloc(&rawBeta, bytesScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dBeta(rawBeta);

    // Copy data to the Device
    aclRet = aclrtMemcpy(dA.get(), bytesA, hA, bytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dB.get(), bytesB, hB, bytesB, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dC.get(), bytesC, hC, bytesC, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dAlpha.get(), bytesScalar, &alpha, bytesScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dBeta.get(), bytesScalar, &beta, bytesScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // Invoke aclblasSsyrkx: C = alpha * A * B^T + beta * C
    blasRet = aclblasSsyrkx(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_UPPER,       // uplo: upper triangle
        ACLBLAS_OP_N,        // trans: no transposition
        n, k,
        static_cast<const float*>(dAlpha.get()),
        static_cast<const float*>(dA.get()), lda,
        static_cast<const float*>(dB.get()), ldb,
        static_cast<const float*>(dBeta.get()),
        static_cast<float*>(dC.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Copy the result from the Device back to the Host and print it
    aclRet = aclrtMemcpy(hC, bytesC, dC.get(), bytesC, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Print the upper-triangle result (column-major)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            printf("C[%d][%d] = %f\n", i, j, hC[j * ldc + i]);
        }
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsyrkxTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCsyrkx

#### Product Support

- Ascend 950PR: supported.
- Atlas A3 training products / Atlas A3 inference products (arch22): supported.
- Atlas A2 training products / Atlas A2 inference products (arch22): supported.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb, const aclblasComplex* beta, aclblasComplex* C, int ldc);
```

#### Parameters and Constraints

The matrices are column-major single-precision complex (`aclblasComplex`, with FP32 for each of the real and imaginary parts), with `A`, `B`, and `C` located in Device memory; `alpha` and `beta` support Host or Device scalar pointers (both architectures, Atlas A2/A3 and Ascend 950PR/950DT, automatically detect by pointer location, with Device scalars read after D2H copy and stream synchronization), and the computation is asynchronously submitted on the stream bound to the handle. `uplo` is `ACLBLAS_UPPER` or `ACLBLAS_LOWER`, updating only the corresponding triangle of C (including the diagonal, with diagonal imaginary parts kept per the formula and not forcibly cleared), with the other triangle and `ldc` padding bitwise identical to their values before the invocation.

- When `trans = ACLBLAS_OP_N`, it computes `C = alpha * A * B^T + beta * C`; `A` and `B` are n×k, and `lda` and `ldb` are no less than `max(1, n)`.
- When `trans = ACLBLAS_OP_T` or `ACLBLAS_OP_C`, it computes `C = alpha * A^T * B + beta * C`; `A` and `B` are k×n, and `lda` and `ldb` are no less than `max(1, k)`. In this symmetric operation, `OP_C` is treated as `OP_T`, **without taking the conjugate** (ops-blas extended semantics, distinguished from `aclblasCherkx`).
- Validation order and error codes:
  - `handle == nullptr`: returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`;
  - `uplo` not in `{ACLBLAS_UPPER, ACLBLAS_LOWER}` or `trans` not in `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`: returns `ACLBLAS_STATUS_INVALID_ENUM` (note: cuBLAS returns `CUBLAS_STATUS_INVALID_VALUE` for invalid enumerations; here the unified arch22 convention of ops-blas is followed);
  - `n < 0`, `k < 0`, `lda / ldb / ldc` below the lower bound, `alpha == nullptr`, `beta == nullptr`: returns `ACLBLAS_STATUS_INVALID_VALUE`;
  - `n == 0`: `ACLBLAS_STATUS_SUCCESS` is returned directly after the preceding structural and scalar pointer validations pass (A/B/C are not referenced, and the kernel is not launched);
  - `ACLBLAS_STATUS_INVALID_VALUE` is returned when `C == nullptr` with `n > 0`; `ACLBLAS_STATUS_INVALID_VALUE` is returned when `A == nullptr` or `B == nullptr` with `k > 0` and `alpha != (0,0)`.
- When `k == 0` or `alpha == (0,0)`, A/B are not referenced, and `C = beta * C` is executed only in the `uplo` triangle; `beta == (1,0)` is a no-op.
- When `beta == (0,0)`, the old value of C in the `uplo` triangle is not read, and NaN/Inf in the old value does not propagate into the result.
- Deterministic computation: not required (the multi-core splitting and K-direction accumulation order are determined by the implementation according to the geometric scale).

#### Implementation and Workspace

- **arch35 (Ascend 950PR)**: extremely small matrices and pure scaling use direct computation, small-scale matrices use ordered vector computation, and other cases first split the complex input and then compute through real-valued matrix multiplication and vector finalization; it falls back to the K-ascending path when the input or original C does not satisfy the safe range.
- **arch22 (Atlas A2 / A3)**:分流 seven paths by pure geometry and scalar characteristics (no hardcoded case names):
  1. Pure scaling path (`k == 0` or `alpha == (0,0)`): a single AIV kernel scales in place, with zero workspace (`beta == (1,0)` is a no-op);
  2. Extremely small direct AIV path (`n <= 96 && k <= 64`): a single kernel preloads A/B into UB, with built-in `WholeReduceMax` extreme-value detection; the normal range uses high-speed vector multiplication-accumulation (`LOWER` trims duplicates by 32B-aligned column starts and leverages the hardware `Gather` base), with extreme values and small-size complex scalars automatically falling back to 48-bit 5-bucket double-float exact accumulation, with zero workspace;
  3. Narrow-N 48-bit double-float AIV path (`n <= 32` or `32 < n <= 96 && 64 < k <= 384`): pair-parallel pure FP32 Dekker/Knuth double-float vector dot product + extreme-value 5-bucket fallback, with zero workspace;
  4. Wide-N low-K direct interleaved single-GEMM MIX path (`n > 384 && k <= 32 && beta ∈ {(1,0),(0,0)}`): a single MIX 1:2 kernel, with `k <= 8` using a `32×256` wide-row single GEMM directly outputting interleaved complex numbers (`2048 B/column` bursts), a `2:1` balanced 40-AIV Phase 0 packing, a `5 MiB` L2-resident 4-slot ring buffer, and a single `128-u16` diagonal bit-mask 2D write-back, with built-in extreme-value detection fallback; `9 <= k <= 32` uses a `128×64` single-GEMM L2 Ring pipeline;
  5. Low-K vector BRCB path (remaining `k <= 8`): a single AIV kernel, with a `128×64` half-block + UB Bank staggered `Brcb + MulAddDst` + extreme-value 48-bit double-float fallback, with zero workspace;
  6. Medium/large matrix fused Cube MIX path (`n > 384 && 2*k <= singleK`): a single MIX 1:2 kernel fusing Phase 0 packing, Phase 1 complex dual GEMM (HF32 explicitly disabled, with `2*k > 1024` accumulating in segments by `subK = 512`), and a `5 MiB` L2-resident ring buffer streaming directly into the Phase 2 vector finalization (including a zero-overhead Combine `Inf - Inf` overflow repair guard);
  7. Staged Cube path (remaining scenarios): `n <= 384` uses 64×64-block three phases, and `2*k > singleK` uses 128×128 multi-K-chunk three phases (all disabling HF32 and retaining the exact `2^-24 / 2^24` anti-overflow scaling and the Combine overflow repair guard).
- The workspace is managed uniformly by the handle, with the size checked by overflow-proof integer arithmetic; `ACLBLAS_STATUS_ALLOC_FAILED` is returned when it exceeds `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB). Input matrices A and B are not modified.

#### Accuracy and Performance Acceptance Criteria (arch22)

- Accuracy: the real/imaginary components of COMPLEX64 are compared independently (`rtol = atol = 2^-13`, `matched_ratio >= 0.99`, `max_abs <= max(1e-2, 32 * ULP)`), with the non-`uplo` triangle and `ldc` padding bitwise identical.
- Performance: on Atlas 800T A2 (`ascend910b3`), `msprof op` collects the kernel `Task Duration(us)` (5 warm-ups + mean of 10) benchmarked against the GPU `cublasCsyrkx` kernel elapsed time, requiring each case to reach more than `0.8x` of the GPU benchmark.

#### Return Values

`ACLBLAS_STATUS_SUCCESS` is returned on success; a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`, invalid enumerations return `ACLBLAS_STATUS_INVALID_ENUM`, invalid dimensions or null pointers return `ACLBLAS_STATUS_INVALID_VALUE`, workspace allocation failure returns `ACLBLAS_STATUS_ALLOC_FAILED`, and device/runtime errors return the corresponding status codes.

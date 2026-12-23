# Her2k Operator

## Operator Overview

The Her2k (Single-precision Complex Hermitian Rank-2K Update) operator implements the rank-2k update of a single-precision complex Hermitian matrix, adding the sum of alpha \* op(A) \* op(B)^H and conj(alpha) \* op(B) \* op(A)^H to the specified triangular region of the Hermitian matrix C. alpha is a complex scalar, beta is a real-valued scalar, A and B are complex matrices, and C is a Hermitian complex matrix.

Mathematical expression:

```text
trans='N': C = alpha * A * B^H + conj(alpha) * B * A^H + beta * C
trans='C': C = alpha * A^H * B + conj(alpha) * B^H * A + beta * C
```

A^H is the conjugate transpose of A, that is, A^H\[i\]\[j\] = conj(A\[j\]\[i\]); A and B are both N×K (trans='N') or K×N (trans='C') complex matrices, and C is an N×N Hermitian complex matrix. When uplo='U', only the upper triangular region is updated, and when uplo='L', only the lower triangular region is updated; the other half keeps its original value in the device buffer and is not automatically mirrored. The two terms are conjugate transposes of each other, so the mathematical result interpreted according to the specified triangle is Hermitian: C\[i\]\[j\] = conj(C\[j\]\[i\]), with the imaginary parts of diagonal elements being zero. If a complete dense matrix is needed after the invocation, the other half should be filled in according to the conjugation relation after reading back.

The reason beta is restricted to real values is that a complex beta would break the Hermitian property of C, which is consistent with the BLAS standard.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasCher2k | Single-precision complex Hermitian rank-2k update |

## Operator Execution APIs

### aclblasCher2k

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A2 training products / Atlas A2 inference products: supported
- Atlas A3 training products / Atlas A3 inference products: supported

> cher2k on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCher2k(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, const float* beta, aclblasComplex* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Storage mode of matrix C: ACLBLAS_UPPER(121) updates only the upper triangle, or ACLBLAS_LOWER(122) updates only the lower triangle, Host memory |
| trans | Input | aclblasOperation_t | Transposition mode of A and B: ACLBLAS_OP_N(111) for no transposition or ACLBLAS_OP_C(113) for conjugate transposition, Host memory |
| n | Input | int | Order of matrix C, n >= 0, Host memory |
| k | Input | int | Reduction dimension: the number of columns (second dimension) of A and B when trans='N', and the number of rows (first dimension) of A and B when trans='C', k >= 0, Host memory |
| alpha | Input | const aclblasComplex* (complex FP32) | Complex scalar multiplier, cannot be nullptr, Host or Device memory |
| A | Input | const aclblasComplex* (complex FP32) | Input complex matrix, with dimensions N×K when trans='N' and K×N when trans='C', Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, n) when trans='N', and lda >= max(1, k) when trans='C', Host memory |
| B | Input | const aclblasComplex* (complex FP32) | Input complex matrix, with dimensions the same as A, Device memory |
| ldb | Input | int | Leading dimension of matrix B, with the lower bound the same as lda, Host memory |
| beta | Input | const float* (FP32) | **Real-valued** scalar multiplier, cannot be nullptr, Host or Device memory |
| C | Input/Output | aclblasComplex* (complex FP32) | N×N Hermitian complex matrix, taking the old value as input and the new value as output, with only the triangular region specified by uplo updated, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, n), Host memory |

> Note: alpha/beta support Host or Device pointers, and both generations of implementations automatically detect by pointer location (alpha and beta can independently choose their sides). Host pointers are dereferenced once on the host side and dispatched with the tiling. In the normal computation path, arch22 reads the real values from Device memory per invocation by the kernel only when alpha and beta are both Device pointers; if they are mixed, small ingress does not apply, and the Host reads back the Device scalar through a synchronous `aclrtMemcpy(..., ACL_MEMCPY_DEVICE_TO_HOST)` before selecting the tiling. The K3/K4 kernels of arch35 read the Device scalar directly from GM and derive scalar flags, without Host D2H. The return code validation for `C == nullptr` with `n > 0` also reads the required scalars before launch, and a Device scalar may produce a synchronous D2H in this branch. The "no D2H" statement applies only to the normal computation path.

#### Constraint Description

The following constraints apply to both generations of implementations, arch22 (Atlas A2/A3) and arch35 (Ascend 950):

- n >= 0 and k >= 0
- uplo is ACLBLAS_UPPER or ACLBLAS_LOWER; an out-of-range enumeration value returns ACLBLAS_STATUS_INVALID_ENUM
- trans is ACLBLAS_OP_N or ACLBLAS_OP_C; ACLBLAS_OP_T is a valid enumeration but is not supported, returning ACLBLAS_STATUS_INVALID_VALUE; other out-of-range values return ACLBLAS_STATUS_INVALID_ENUM
- When trans='N': lda >= max(1, n) and ldb >= max(1, n)
- When trans='C': lda >= max(1, k) and ldb >= max(1, k)
- ldc >= max(1, n)
- alpha and beta cannot be nullptr
- A and B cannot be nullptr (when n > 0 and k > 0)
- alpha is complex and beta is **real-valued**: a complex beta would break the Hermitian property of C, so it is restricted to real values according to the BLAS standard
- Only the specified triangle is updated, with the diagonal imaginary parts set to zero. The other triangle and leading-dimension padding keep their original values (value semantics unchanged; in the implementation, when uplo='L', the non-uplo (strictly upper) segment of the diagonal block is written back identically with the old value of C, and when uplo='U', the non-uplo segment is not written out)
- When alpha is 0 (or k is 0) and beta is 1, the call returns directly according to BLAS semantics, and C remains unchanged—**including its diagonal imaginary parts** (in-family difference note: cherk also quick-returns without writing C; cherkx has no quick return, always rewrites the uplo triangle, and always clears the diagonal imaginary parts. See their respective READMEs)
- When beta = 0, the value of C does not need to be valid (cuBLAS contract "If beta == 0 then C does not have to be a valid input"): the uplo-specified triangle does not read the old value of C for scaling and writes the new value directly, so NaN/Inf in the old value of C does not enter the result of the uplo triangle (the K3/K4 path of arch35 behaves the same as the arch22 path); when C is non-nullptr, the non-uplo (strictly upper) segment of the diagonal block of uplo='L' is still written back identically with the old value of C (semantically unmodified, with NaN/Inf retained in place and not spreading); when C is nullptr, success is returned directly per the arch35 rule, with no write-out occurring
- A, B, and C are Device memory stored as column-major complex64 (`aclblasComplex`, that is, an fp32 real part + fp32 imaginary part)
- The workspace size is jointly determined by the aligned n, k, and the kernel path (for the quantitative formula of the arch35 generic pipeline, see the arch35 grouping below). An allocation failure or exceeding `ACLBLAS_MAX_WORKSPACE_SIZE` returns an error and stops the launch

arch22 (Atlas A2/A3) implementation:

- C pointer rule: C must be non-null when n>0; the only exception is the write-less quick return of a zero product (alpha=0 or k=0) with beta=0
- When alpha and beta are both Device pointers, the kernel reads the real values of the Device scalars per invocation, and the same scalar address can be reused after its value is updated; if alpha and beta are mixed Host/Device, small ingress does not apply, and the Host reads the Device scalar through a synchronous `aclrtMemcpy(..., ACL_MEMCPY_DEVICE_TO_HOST)` and then selects the tiling based on the Host value. When `C == nullptr` and `n > 0`, alpha and beta are also read before entering the write-less determination, and a Device scalar produces a synchronous D2H

arch35 (Ascend 950) implementation:

- Depends on CANN asc-devkit >= 9.1; on earlier versions, this operator is skipped during compilation and running
- alpha and beta can be Host or Device pointers (automatically detected by pointer location, consistent with the arch22 rule): Host pointers are dereferenced once by the host and dispatched with the tiling; in the normal K3/K4 computation path, Device pointers are read directly from GM by the kernel and derive isAlphaZero/isBetaZero/skipTemp, with no host-side D2H read-back or synchronization. When `C == nullptr` and `n > 0`, the entry first reads beta to determine write-less success or INVALID_VALUE; Device beta uses a synchronous D2H in this validation branch
- C pointer rule: C cannot be nullptr when n > 0 and beta != 0; C can be nullptr when n > 0 and beta = 0 (returning SUCCESS without any write-out); C can be nullptr when n = 0
- n <= 8 goes through the K4 SIMT fused direct-computation path (no workspace); n > 8 goes through the three-phase Cube+AIV generic pipeline
- The generic pipeline (n > 8) requires about 16·n·k + 16·n² bytes of library workspace (A/B real/imaginary split caches 4×4·n·k and 4 GEMM intermediate results 4×4·n²; n is aligned up in 16-element units, and the total is rounded to 512 bytes; skipTemp is 0 when alpha=0 or k=0); when it exceeds `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB), ACLBLAS_STATUS_ALLOC_FAILED is returned
- The K2f fused core of the generic pipeline enables SEG segmented accumulation (StreamK-style) for fallback shapes (baseM=32, that is, n<64 or CHER2K_L1_SHAPE forced to the 32×16 tier) with k > tileKChunk: each k-chunk is a segment (S=ceil(k/tileKChunk)), with in-segment L0C accumulation and segment-end folding into UB ping-pong slots, and the AIV performs inter-segment sequential reduction using an fp32 UB accumulator before executing the existing folded output—shortening the single-chain fp32 sequential rounding chain of k depth into segment-level short chains, converging the rounding noise of large-k-depth accumulation (under the 2^-13 accuracy standard, TC_EX_0604-type small-n deep-k cases meet the standard: ratio 98.69% → 100%, maxAbsErr 2.63e-3 → 3.55e-4); the main shape of n≥64 (baseM=64) and k≤tileKChunk (S=1) do not enable it, and the output of the main path of n≥64 is bitwise identical to before enabling; the environment variable `CHER2K_SEG_K` is enabled by default, and setting it to 0 falls back to the old single-chain behavior (A/B comparison and on-site fallback, no recompilation needed)
- Only the uplo-specified triangle represents the Hermitian mathematical result; the non-uplo triangle and ldc padding bytes keep the old value of C, without automatic mirroring. If the caller needs a complete dense matrix after reading back, it should be filled in according to the conjugation relation; the imaginary parts of the diagonal elements of the specified triangle are exactly zero (algebraic cancellation)
- Asynchronous execution: all kernels are dispatched to the same stream bound to the handle, automatically ordered by stream semantics, and no explicit synchronization is needed inside the operator; the caller must synchronize the bound stream by itself before reading back the result (such as `aclrtSynchronizeStream(stream)`, see step 5 of the invocation example below)

Test CSV rule: the default CSV on the arch22 side contains the first 50 cases, and `CHER2K_FULL_REGRESSION=1` reads the full 1214 cases; the main CSV on the arch35 side is 1000 accuracy/API cases, with the 200 TC_PF performance cases and 3 TC_WB K4 path lock cases split into separate `cher2k_perf.csv` / `cher2k_wb.csv` (loaded in addition when `CHER2K_FULL_REGRESSION=1`), and ST executes only the main CSV by default.

#### Return Codes

| Return Value | Meaning |
|--------|------|
| ACLBLAS_STATUS_SUCCESS (0) | Success (including n=0—all parameter validation is still executed, the quick return of (alpha=(0,0) or k=0) with beta=1, and the write-less quick return of C=nullptr—arch35 is beta=0, and arch22 is a zero product with beta=0) |
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR (9) | handle is nullptr |
| ACLBLAS_STATUS_INVALID_ENUM (10) | uplo or trans is an out-of-range enumeration value |
| ACLBLAS_STATUS_INVALID_VALUE (3) | trans=OP_T; n<0 or k<0; lda/ldb/ldc violating leading dimension rules; alpha or beta is nullptr; A or B is nullptr when n>0 and k>0; C is nullptr when n>0 and beta!=0 |
| ACLBLAS_STATUS_INTERNAL_ERROR (6) | Internal errors such as core count query, alpha/beta read, and workspace application |

> Note: The conditions under which the C pointer can be nullptr differ between the two generations of implementations (see the arch22/arch35 groupings in the constraint description above), while the rest of the return code rules are consistent.

#### Differences from aclblasCherk

| Difference Item | aclblasCherk | aclblasCher2k |
|--------|--------------|---------------|
| Input matrices | Single matrix A (C = alpha·op(A)·op(A)^H + beta·C) | Dual matrices A and B (independently loaded, same shape, no broadcast) |
| alpha type | Real-valued (float), scaling both the real and imaginary parts of C | Complex (aclblasComplex), with the second term using conj(alpha) |
| Mathematical structure | A·A^H is naturally Hermitian | M + M^H symmetrized construction (M = alpha·A·B^H or alpha·A^H·B) |
| Diagonal imaginary parts | The t3−t4 diagonal comes from two independent GEMMs, requiring the epilogue to force zeroing | M\[i\]\[i\] + conj(M\[i\]\[i\]) algebraic cancellation, exactly zero |
| Computation amount | 4 real-valued GEMMs | 4 real-valued GEMMs (4M decomposition, with the second term synthesized by transposed reads) |
| C pointer rule | Always non-null when n > 0 | Non-null only when beta != 0 and n > 0 (can be nullptr when beta=0, with SUCCESS and no write-out) |
| Invalid uplo/trans return codes | INVALID_VALUE | Out-of-range enumerations return INVALID_ENUM; OP_T returns INVALID_VALUE |

> Note: The C pointer rule of cher2k in the table is for the arch35 implementation; the arch22 implementation is stricter (nullptr allowed only for a zero product with beta=0). See the constraint description above.

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the 2026-09-17 revised rule of the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1). The complex64 output is split into real/imaginary parts and verified separately according to the FP32 rule:

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| COMPLEX64 (real/imaginary parts verified separately per the FP32 rule) | 2^-13 (1.22e-4) | 2^-13 (1.22e-4) | 0.99 | 1e-2 or 32·ULP |

ULP (Unit in the Last Place) denotes the spacing between a given floating-point number and the adjacent representable value.
`max_abs_error_limit` is computed element by element for the output: the error upper limit of the `i`-th element is
`max(1e-2, 32 * ULP(abs(golden[i])))`. Accuracy verification must satisfy the following conditions simultaneously:

- At least 99% of the output elements satisfy `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`.
- All output elements satisfy `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`.

Additional checks (operator-specific hard assertions beyond the mixed tolerance table): the magnitude of the diagonal imaginary parts is unconditionally <= 2^-16 (Hermitian commitment); the non-uplo triangle and ldc padding are bitwise identical to the old value of input C (not referenced means not polluted).

MERE/MARE re-evaluation for large cancellation scenarios: her2k computes the symmetric superposition of M + M^H. Under large alpha (such as 1e4), large k, or high-mean random inputs, cross-product cancellation makes some golden elements close to 0—at that point, the inherent rounding error of float32 at the ~10^3 magnitude (about 0.01) far exceeds atol=2^-13, and the strict mixed tolerance is unreachable (the float cblas reference chain also fails; see the *_float_xcheck columns in the test CSV). Therefore, when the strict mixed tolerance fails and the case CSV pre-populates the mere_threshold/mare_multiplier columns (the full cases of arch35 pre-populate 2^-13 and 10.0), the test re-evaluates by the MERE/MARE relative error rule: near-zero golden values (|golden| < mere_threshold) are skipped from statistics and do not participate in the relative error, while the remaining elements require the mean relative error MERE < mere_threshold and the maximum relative error MARE < mare_multiplier × mere_threshold. The criterion semantics are consistent with MereMareStrategy of test/frame, and the implementation is in EvaluateMereMareDbl of test/her2k/cher2k/arch35/cher2k_test.cpp.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)
// Note: The sample code uses printf for demonstration convenience; production code should use dlog (OP_LOGE/OP_LOGI/OP_LOGD)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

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
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCher2kTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    // A is an N×K column-major complex matrix (trans='N'): A = [[1+1i, 2+0i], [3+0i, 4+0i]]
    // Column-major storage: col0 = [1+1i, 3+0i], col1 = [2+0i, 4+0i]
    constexpr int n = 2;
    constexpr int k = 2;
    constexpr int lda = n;
    constexpr int ldb = n;
    constexpr int ldc = n;
    // B = [[1+0i, 0+0i], [1+0i, 1+0i]], column-major storage: col0 = [1+0i, 1+0i], col1 = [0+0i, 1+0i]
    std::vector<aclblasComplex> hA = {{1.0f, 1.0f}, {3.0f, 0.0f}, {2.0f, 0.0f}, {4.0f, 0.0f}};
    std::vector<aclblasComplex> hB = {{1.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
    std::vector<aclblasComplex> hC(n * n, {0.0f, 0.0f});
    aclblasComplex alpha = {1.0f, 0.0f};  // alpha is complex
    float beta = 0.0f;                    // beta is real-valued

    // 3. Allocate Device memory and copy data
    constexpr size_t aSize = n * k * sizeof(aclblasComplex);
    constexpr size_t bSize = n * k * sizeof(aclblasComplex);
    constexpr size_t cSize = n * n * sizeof(aclblasComplex);

    void* rawA = nullptr;
    aclError aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBPtr(rawB, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtr(rawC, aclrtFree);

    void* rawAlpha = nullptr;
    aclRet = aclrtMalloc(&rawAlpha, sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for alpha failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAlphaPtr(rawAlpha, aclrtFree);

    void* rawBeta = nullptr;
    aclRet = aclrtMalloc(&rawBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for beta failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBetaPtr(rawBeta, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dBPtr.get(), bSize, hB.data(), bSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dCPtr.get(), cSize, hC.data(), cSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dAlphaPtr.get(), sizeof(aclblasComplex), &alpha, sizeof(aclblasComplex), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for alpha failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dBetaPtr.get(), sizeof(float), &beta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for beta failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCher2k
    // Compute C = alpha * A * B^H + conj(alpha) * B * A^H + beta * C (trans='N', uplo=LOWER)
    // B^H = [[1+0i, 1+0i], [0+0i, 1+0i]]
    // A * B^H = [[1+1i, 3+1i], [3+0i, 7+0i]]
    // B * A^H = (A * B^H)^H = [[1-1i, 3+0i], [3-1i, 7+0i]]
    // The complete mathematical result of the sum of the two terms = [[2+0i, 6+1i], [6-1i, 14+0i]]
    // uplo=LOWER updates only the lower triangle (C[0][0], C[1][0], C[1][1]); in the buffer, C[1][0]=6-1i, and C[0][1] still keeps the initial value 0
    // If a complete dense matrix is needed, C[0][1]=conj(C[1][0]) should be filled in on the Host side; the diagonal imaginary parts are zero
    blasRet = aclblasCher2k(
        handlePtr.get(), ACLBLAS_LOWER, ACLBLAS_OP_N,
        n, k,
        static_cast<const aclblasComplex*>(dAlphaPtr.get()),
        static_cast<const aclblasComplex*>(dAPtr.get()), lda,
        static_cast<const aclblasComplex*>(dBPtr.get()), ldb,
        static_cast<const float*>(dBetaPtr.get()),
        static_cast<aclblasComplex*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCher2k failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<aclblasComplex> cResult(n * n, {0.0f, 0.0f});
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aclblasComplex val = cResult[static_cast<size_t>(j) * ldc + i];
            LOG_PRINT("C[%d][%d] = %.4f + %.4fi\n", i, j, static_cast<double>(val.real), static_cast<double>(val.imag));
        }
    }

    LOG_PRINT("aclblasCher2k test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCher2kTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCher2kTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

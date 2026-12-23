# Syr2k Operator

## Operator Overview

The syr2k operator implements the symmetric rank-2k update, with the core operation being C = alpha \* (op(A) \* op(B)^T + op(B) \* op(A)^T) + beta \* C, where C is a symmetric matrix and only the upper or lower triangular part is updated.

Mathematical expression:

```text
C = alpha * (op(A) * op(B)^T + op(B) * op(A)^T) + beta * C

*where op(X) = X     when trans = ACLBLAS_OP_N*
      op(X) = X^T   *when trans = ACLBLAS_OP_T*
      op(X) = X^T   *when trans = ACLBLAS_OP_C (Csyr2k does not perform conjugation)*
*C is an n×n symmetric matrix, and A and B are n×k or k×n matrices*
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsyr2k | Single-precision floating-point symmetric rank-2k update |
| aclblasCsyr2k | Single-precision complex symmetric rank-2k update |

## Operator Execution APIs

### aclblasSsyr2k

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> ssyr2k on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsyr2k(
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
    int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies whether the upper or lower triangle of matrix C is updated, with values ACLBLAS_UPPER or ACLBLAS_LOWER, Host memory |
| trans | Input | aclblasOperation_t | Specifies whether matrices A and B are transposed, with values ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C (equivalent to OP_T over the real field), Host memory |
| n | Input | int | Order of the symmetric matrix C, Host memory |
| k | Input | int | Reduction dimension: the number of columns of op(A)/op(B), which is the number of columns (second dimension) of A/B when trans='N', and the number of rows (first dimension) of A/B when trans='T'/'C', Host memory |
| alpha | Input | const float* (FP32) | Pointer to scalar multiplier alpha, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| A | Input | const float* (FP32) | Input matrix A, stored in column-major order, Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| B | Input | const float* (FP32) | Input matrix B, stored in column-major order, Device memory |
| ldb | Input | int | Leading dimension of matrix B, Host memory |
| beta | Input | const float* (FP32) | Pointer to scalar multiplier beta, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| C | Input/Output | float* (FP32) | n×n symmetric matrix C, stored in column-major order, with only the triangular part specified by uplo updated, Device memory |
| ldc | Input | int | Leading dimension of matrix C, Host memory |

#### Constraint Description

- n >= 0
- k >= 0
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER
- trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C (OP_C is equivalent to OP_T over the real field)
- When trans = ACLBLAS_OP_N, lda >= max(1, n); when trans = ACLBLAS_OP_T or ACLBLAS_OP_C, lda >= max(1, k)
- When trans = ACLBLAS_OP_N, ldb >= max(1, n); when trans = ACLBLAS_OP_T or ACLBLAS_OP_C, ldb >= max(1, k)
- ldc >= max(1, n)
- alpha cannot be nullptr
- beta cannot be nullptr
- A cannot be nullptr when n > 0 and k > 0
- B cannot be nullptr when n > 0 and k > 0
- C cannot be nullptr (when n > 0). This check is intentionally stricter than cuBLAS: cuBLAS treats C being nullptr as an error only when beta != 0, while this implementation requires it to be non-null whenever n > 0 to keep the error code rule consistent

Edge case handling:

- n = 0 is a valid no-op: parameter validation (including the non-nullness of alpha/beta, leading dimensions, etc.) is still executed, and after validation passes, no computation is started and ACLBLAS_STATUS_SUCCESS is returned directly
- When k = 0 or alpha = 0, the matrix multiplication is skipped and C = beta * C is executed only for the uplo-specified triangle
- When beta = 0, the value of C does not need to be valid (cuBLAS contract "If beta == 0 then C does not have to be a valid input"): the uplo-specified triangle does not read the old value of C for scaling and is written directly as the new value (including all zeros), with its result not depending on the old value of C, and NaN/Inf in the old value of C not entering the result of the uplo triangle; but the C pointer must still be valid (the non-null check when n > 0 is unchanged), and the implementation still reads C—the non-uplo segments of the diagonal crossing 64×64 blocks are written back identically with the original value of C_old (semantically unmodified, with the NaN/Inf of that segment retained in place and not spreading to the uplo triangle)

Workspace description (arch35):

- When launching the matrix multiplication (alpha ≠ 0 and k ≠ 0), the arch35 implementation requires about 8·n² bytes (n aligned up in 8-element units, and the total further aligned up to 32 bytes, slightly larger when n is not a multiple of 8) of library workspace to stage the two intermediate results op(A)·op(B)^T and op(B)·op(A)^T; the pure scaling path of alpha = 0 or k = 0 does not apply for this workspace. ACLBLAS_STATUS_ALLOC_FAILED is returned when either case exceeds ACLBLAS_MAX_WORKSPACE_SIZE (2 GiB)

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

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

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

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

int aclblasSsyr2kTest(AclContext& ctx)
{
    // Parameter settings: n=3, k=2, trans=N, uplo=UPPER
    constexpr int n = 3;
    constexpr int k = 2;
    constexpr int lda = n;
    constexpr int ldb = n;
    constexpr int ldc = n;
    float alpha = 1.0f;
    float beta = 0.0f;

    // Matrix A (3x2, column-major): [1,2,3, 4,5,6]
    float hA[lda * k] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    // Matrix B (3x2, column-major): [7,8,9, 10,11,12]
    float hB[ldb * k] = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
    // Matrix C (3x3, column-major), initialized to 0
    float hC[ldc * n] = {0.0f};

    constexpr size_t bytesA = lda * k * sizeof(float);
    constexpr size_t bytesB = ldb * k * sizeof(float);
    constexpr size_t bytesC = ldc * n * sizeof(float);
    constexpr size_t bytesScalar = sizeof(float);

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Allocate Device memory
    void* rawAlpha = nullptr;
    auto aclRet = aclrtMalloc(&rawAlpha, bytesScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc alpha failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAlphaPtr(rawAlpha, aclrtFree);

    void* rawBeta = nullptr;
    aclRet = aclrtMalloc(&rawBeta, bytesScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc beta failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBetaPtr(rawBeta, aclrtFree);

    void* rawA = nullptr;
    aclRet = aclrtMalloc(&rawA, bytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bytesB, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBPtr(rawB, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, bytesC, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtr(rawC, aclrtFree);

    // 3. Copy data to the Device
    aclRet = aclrtMemcpy(dAlphaPtr.get(), bytesScalar, &alpha, bytesScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy alpha failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dBetaPtr.get(), bytesScalar, &beta, bytesScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy beta failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dAPtr.get(), bytesA, hA, bytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dBPtr.get(), bytesB, hB, bytesB, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dCPtr.get(), bytesC, hC, bytesC, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy C failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSsyr2k
    blasRet = aclblasSsyr2k(
        static_cast<aclblasHandle_t>(handlePtr.get()),
        ACLBLAS_UPPER,
        ACLBLAS_OP_N,
        n, k,
        static_cast<const float*>(dAlphaPtr.get()),
        static_cast<const float*>(dAPtr.get()), lda,
        static_cast<const float*>(dBPtr.get()), ldb,
        static_cast<const float*>(dBetaPtr.get()),
        static_cast<float*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSsyr2k failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    aclRet = aclrtMemcpy(hC, bytesC, dCPtr.get(), bytesC, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy C back failed. ERROR: %d\n", aclRet); return aclRet);

    // Print the upper triangular part of matrix C
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            printf("C[%d][%d] = %f  ", i, j, hC[i + j * ldc]);
        }
        printf("\n");
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsyr2kTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSsyr2kTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCsyr2k

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)
- Atlas A3 training products / Atlas A3 inference products: not supported

> The two architecture implementations coexist: `arch22/` is for Atlas A2, and `arch35/` is for Ascend 950PR.
> Both have the same API signature, but the value domain of `trans` differs; see the "Constraint Description" below.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsyr2k(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n,
    int k,
    const aclblasComplex* alpha,
    const aclblasComplex* A,
    int lda,
    const aclblasComplex* B,
    int ldb,
    const aclblasComplex* beta,
    aclblasComplex* C,
    int ldc);
```

#### Parameter Locations, Asynchrony, and Workspace

- `handle`, enumerations, dimensions, and leading dimension parameters are located on the Host; `A`, `B`, `C`, and the complex scalars `alpha` and `beta` must be located on the Device. The arch35 implementation passes `alpha`/`beta` as GM addresses directly to the computation kernel, without copying Host scalars to the Device; the caller should first allocate the scalars with `aclrtMalloc` and copy the data.
- The invocation only submits the computation kernels in order to the stream bound to `handle` and then returns; that stream must be synchronized before reading `C` (for example, `aclrtSynchronizeStream`).
- When `k > 0`, the implementation uses the handle workspace to save the complex components and intermediate matrices; `ACLBLAS_STATUS_ALLOC_FAILED` is returned when the space provided by the user through `aclblasSetWorkspace` is insufficient. `k == 0` only executes the `beta * C` scaling of the specified triangle, without applying for the matrix multiplication temporary space.

#### Constraint Description

- `uplo` is `ACLBLAS_UPPER` or `ACLBLAS_LOWER`, with only the specified triangle updated; the other triangle keeps its value semantics unchanged, but is not "zero-access": when uplo='L', the non-uplo (strictly upper) segment of the diagonal block is written back identically with the old value of C (semantically unmodified), and when uplo='U', the non-uplo segment is not written out.
- `trans` supports `ACLBLAS_OP_N`, `ACLBLAS_OP_T`, and `ACLBLAS_OP_C`; OP_C is treated as OP_T without conjugation (consistent between arch22 and arch35).
- When trans=N, `lda, ldb >= max(1,n)`; when trans=T/C, `lda, ldb >= max(1,k)`; `ldc >= max(1,n)`.
- `alpha` and `beta` support Host and Device memory pointers; `alpha`, `beta`, and C cannot be null; A and B cannot be null when k>0.
- C is a complex symmetric matrix rather than a Hermitian matrix; off-diagonal elements are not conjugated, and the diagonal imaginary parts are not forced to zero.
- n=0 is a valid no-op; when alpha=0 or k=0, only the specified triangle is updated by beta.
- The arch22 implementation writes out only the uplo-specified triangle, with the other triangle keeping the caller-provided values unchanged (bitwise, including NaN/Inf); leading-dimension padding is likewise not accessed.
- Internally, the arch22 implementation splits A and B into real/imaginary real-valued planes and executes 8 half-triangle GEMMs, with a workspace requirement of about `4*k*n + 3*n*n` floats; `ACLBLAS_STATUS_ALLOC_FAILED` is returned when it exceeds `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB).

#### Build and Test

```bash
# Ascend 950PR / 950DT (arch35)
bash build.sh --ops=csyr2k --soc=ascend950
bash build.sh --ops=csyr2k --soc=ascend950 --run --device=0

# Atlas A2 training series (arch22)
bash build.sh --ops=csyr2k --soc=ascend910b3
bash build.sh --ops=csyr2k --soc=ascend910b3 --run --device=0
```

The test code and CSVs are located in `test/syr2k/csyr2k/` (1200 official arch35 cases + 79 arch22 cases). For the detailed steps, see the README in that directory.

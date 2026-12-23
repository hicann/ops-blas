# Tbsv Operator

## Operator Overview

tbsv (Triangular Banded matrix Solve) solves triangular banded systems, with the core operation being `op(A) * x = b`, where A is an n×n triangular banded matrix (bandwidth k), and the result overwrites the input vector x in place.

Mathematical expression:

```text
op(A) * x = b    (*x is updated in place with the solution*)
```

`op(A)` is determined by the trans parameter: `A` (N), `A^T` (T), or `A^H` (C).

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStbsv | Single-precision triangular banded system solver |
| aclblasCtbsv | Single-precision complex triangular banded system solver |

## Operator Execution APIs

### aclblasStbsv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStbsv(aclblasHandle_t handle,
                              aclblasFillMode_t uplo,
                              aclblasOperation_t trans,
                              aclblasDiagType_t diag,
                              int n, int k,
                              const float *A, int lda,
                              float *x, int incx);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies the triangular region: ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N(111), ACLBLAS_OP_T(112), or ACLBLAS_OP_C(113), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT(131) or ACLBLAS_UNIT(132), Host memory |
| n | Input | int | Matrix order, n >= 0, Host memory |
| k | Input | int | Bandwidth (number of super/sub-diagonals), k >= 0, Host memory |
| A | Input | const float\* (FP32) | Banded matrix, stored in column-major order, with dimensions (k+1)×n, Device memory |
| lda | Input | int | Leading dimension of A, lda > k, Host memory |
| x | Input/Output | float\* (FP32) | Solution vector, of length at least 1 + (n-1)\*\|incx\|, Device memory |
| incx | Input | int | Element stride within x, incx != 0 and incx != INT_MIN; arch22 address computation uses 64-bit integers, Host memory |

#### Constraint Description

- n >= 0, with success returned directly when n == 0 after the parameter validation passes
- k >= 0
- lda > k
- incx != 0 and incx != INT_MIN (arch22/arch35, validated likewise before the quick return)
- Success is returned directly when k == 0 and diag == UNIT (x unchanged)
- When diag == NON_UNIT, the diagonal elements must be non-zero; the diagonal elements of A are ignored when diag == UNIT
- The operator input shapes are [(k+1)×n] and [n], and the output shape is [n]
- The Host side does not perform stream synchronization, and the caller needs to manage synchronization by itself

For NON_UNIT inputs of arch22 where neither the original whole-matrix nor the diagonal cache is available, and with incx=1 compact narrow bands, a segmented column window of up to 32 KiB is selected according to the actual UB budget. The window is used only for inputs with an effective bandwidth of 1 to 15 and lda not exceeding 2×(effective bandwidth+1); the original single-core, multi-core, and new-window paths use independent kernel entries, preserving the per-target floating-point operation order and the original fallback paths.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclrtStream stream;
    aclrtCreateStream(&stream);

    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);
    aclblasSetStream(handle, stream);

    int n = 4, k = 1, lda = 2, incx = 1;

    // Lower triangular unit-diagonal banded matrix A (lda x n, column-major), solving A x = b
    float aHost[lda * n] = {1.0f, 1.0f, 0.0f, 1.0f,
                            0.0f, 1.0f, 0.0f, 1.0f};
    float xHost[n] = {1.0f, 1.0f, 1.0f, 1.0f};

    size_t aBytes = lda * n * sizeof(float);
    size_t xBytes = n * sizeof(float);
    void *aDev = nullptr, *xDev = nullptr;
    aclrtMalloc(&aDev, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(aDev, aBytes, aHost, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(xDev, xBytes, xHost, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    aclblasStbsv(handle, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_UNIT,
                 n, k, static_cast<const float *>(aDev), lda,
                 static_cast<float *>(xDev), incx);

    aclrtSynchronizeStream(stream);

    aclrtFree(aDev);
    aclrtFree(xDev);

    aclblasDestroy(handle);
    aclrtDestroyStream(stream);

    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```

### aclblasCtbsv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products (including Atlas 800I A3): supported
- Atlas A2 training products / Atlas A2 inference products (including Atlas 800I A2): supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtbsv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k, const aclblasComplex *A, int lda, aclblasComplex *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Triangular storage mode: ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), Host memory |
| trans | Input | aclblasOperation_t | Matrix operation: ACLBLAS_OP_N(111), ACLBLAS_OP_T(112), or ACLBLAS_OP_C(113, conjugate transposition), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT(131) or ACLBLAS_UNIT(132), Host memory |
| n | Input | int | Matrix order, n >= 0, Host memory |
| k | Input | int | Bandwidth (number of super-diagonals / sub-diagonals), k >= 0, Host memory |
| A | Input | const aclblasComplex\* (COMPLEX64) | Triangular banded matrix, column-major, with array lda×n, Device memory |
| lda | Input | int | Leading dimension of A, lda ≥ k+1, Host memory |
| x | Input/Output | aclblasComplex\* (COMPLEX64) | The right-hand side b on entry and the solution on exit, of length at least 1+(n-1)·\|incx\|, Device memory |
| incx | Input | int | Element stride within x, incx != 0 and incx != INT_MIN, Host memory |

#### Constraint Description

- ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned when handle is nullptr (validated first)
- For invalid values of uplo / trans / diag, Atlas A2/A3 (arch22) returns ACLBLAS_STATUS_INVALID_VALUE, and Ascend 950 (arch35) returns ACLBLAS_STATUS_INVALID_ENUM
- n >= 0 and k >= 0; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- ACLBLAS_STATUS_SUCCESS is returned directly when n == 0 after the parameter validation passes (no-op)
- lda ≥ k+1 (banded storage, not compared with n); otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- incx != 0 and incx != INT_MIN; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned. A negative stride is legal, traversed in reverse per the Netlib semantics, and is not a no-op
- A and x cannot be nullptr when n > 0; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- Success is returned directly when k == 0 and diag == UNIT (x unchanged)
- Only the triangular band specified by uplo is referenced; computed as A^H when trans=C
- No singularity check; the diagonal must be non-zero when diag=NON_UNIT
- The Host side does not perform stream synchronization, and the caller needs to manage synchronization by itself

The Atlas A2/A3 implementation is located in `blas/tbsv/arch22/`. The UB fast path is used when `n<=4096` and `k<=2048`, and the GM fallback path is used beyond that range; an independent AIC kernel is used when `n<=2`. The operator applies for no workspace. For the build and the accuracy and performance reproduction steps, see [Ctbsv Test Description](../../test/tbsv/ctbsv/README_en.md).

#### Parallel and Scalar Paths of Atlas A2/A3

The current API solves one right-hand side per invocation. For a general non-zero-bandwidth triangular system, adjacent steps of forward or backward substitution have data dependencies, and the next step must use the x already computed; therefore, one computation core is used to keep the solving chain, with the intra-column banded updates and dot products using vector APIs such as `Axpy`, `MulAddDst`, and `ReduceSum` respectively. Directly increasing the number of launched cores would make multiple cores repeatedly solve and compete for the in-place output; a multi-core blocking scheme also requires separately designing inter-block data exchange and synchronization, and cannot be achieved by only adjusting blockDim. The diagonal system of `k=0` does not have such dependencies, and currently still reuses the single-core dispatch and Smith complex division, without separately implementing a multi-core diagonal solver.

Inputs with contiguous x use batched transfer and `Gather` to split the real and imaginary parts. When the length reaches the vector packing threshold, the output is written back interleaved through integer vector indices and `Gather`; this step does not change the bit patterns of the floating-point numbers. Short vectors retain scalar packing to avoid the fixed index preparation overhead.

Locations that still retain scalar operations include the pivot of the step-by-step solving, short-band/unaligned prefixes, non-contiguous strides, the large-size GM fallback, and the numerically sensitive wide-band UNIT reference-order path. These paths are respectively used to handle serial dependencies, keep the stride holes unchanged, or keep the floating-point evaluation order consistent with CBLAS; not all intra-column computations use scalar implementations.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <vector>
#include <type_traits>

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

int aclblasCtbsvTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    int n = 4, k = 1, lda = 2, incx = 1;
    std::vector<aclblasComplex> aHost(static_cast<size_t>(lda) * n, {0.0f, 0.0f});
    std::vector<aclblasComplex> xHost(static_cast<size_t>(n), {1.0f, 0.0f});
    for (int j = 0; j < n; ++j) {
        aHost[static_cast<size_t>(j * lda)] = {1.0f, 0.0f};
        if (j + 1 < n) {
            aHost[static_cast<size_t>(1 + j * lda)] = {0.5f, 0.0f};
        }
    }

    size_t aBytes = aHost.size() * sizeof(aclblasComplex);
    size_t xBytes = xHost.size() * sizeof(aclblasComplex);
    void* aDev = nullptr;
    void* xDev = nullptr;
    auto aclRet = aclrtMalloc(&aDev, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> aGuard(aDev, aclrtFree);
    aclRet = aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> xGuard(xDev, aclrtFree);

    aclRet = aclrtMemcpy(aDev, aBytes, aHost.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(xDev, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCtbsv(static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, ACLBLAS_OP_N,
                           ACLBLAS_NON_UNIT, n, k, static_cast<const aclblasComplex*>(aDev), lda,
                           static_cast<aclblasComplex*>(xDev), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCtbsv failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCtbsvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCtbsvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

# Tbmv Operator

## Operator Overview

tbmv (Triangular Band Matrix-Vector Multiplication) implements the multiplication of a triangular banded matrix and a vector. This operator supports upper and lower triangular matrices, transposition and conjugate transposition operations, and unit and non-unit diagonals.

Mathematical expression:

```text
x = op(A) * x    (standard API, overwritten in place)
y = op(A) * x    (arch22 legacy API, separate input and output)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStbmv | Single-precision triangular banded matrix-vector multiplication (standard API) |
| aclblasCtbmv | Single-precision complex triangular banded matrix-vector multiplication (standard API) |
| aclblasStbmv_legacy | Single-precision triangular banded matrix-vector multiplication (early API) |

## Operator Execution APIs

### aclblasStbmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

The arch22 build does not provide the standard API `aclblasStbmv`; this architecture implements the early API `aclblasStbmv_legacy`.

#### Function Prototype

```cpp
aclblasStatus_t aclblasStbmv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k, const float *A, int lda, float *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Matrix fill type: ACLBLAS_UPPER (upper triangle), ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, same as T for real values), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal, with diagonal elements treated as 1), Host memory |
| n | Input | int | Number of rows and columns of the triangular banded matrix A, Host memory |
| k | Input | int | Half-bandwidth of the triangular banded matrix, Host memory |
| A | Input | const float* (FP32) | Triangular banded matrix float array, with dimensions lda x n, Device memory |
| lda | Input | int | Leading dimension length of the matrix A storage, lda >= k + 1, Host memory |
| x | Input/Output | float* (FP32) | float vector containing n elements. The input is the original vector, and the output is the computation result (overwritten in place), Device memory |
| incx | Input | int | Stride between consecutive elements in x, cannot be 0, Host memory |

#### Constraint Description

- n >= 0
- k >= 0
- k <= INT_MAX - 1 (ensuring `k + 1` is representable)
- lda >= k + 1
- incx != 0

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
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

struct AclblasHandleDeleter {
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasStbmvTest(AclContext& ctx)
{
    constexpr int n = 4;
    constexpr int k = 1;
    constexpr int lda = k + 1;
    constexpr int incx = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);

    float hA[lda * n] = {
        4.0f, 1.0f,
        5.0f, 2.0f,
        6.0f, 3.0f,
        7.0f, 0.0f
    };
    float hX[n] = {1.0f, 2.0f, 3.0f, 4.0f};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasStbmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        n, k, static_cast<float*>(dA.get()), lda, static_cast<float*>(dX.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hX, xSize, dX.get(), xSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStbmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCtbmv

#### Product Support

| Product | Support |
| --- | --- |
| Ascend 950PR / Ascend 950DT | Supported |
| Atlas A3 training products / Atlas A3 inference products | Supported |
| Atlas A2 training products / Atlas A2 inference products | Supported |

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtbmv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, int k, const aclblasComplex *A, int lda, aclblasComplex *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Matrix fill type: ACLBLAS_UPPER (upper triangle), ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, with elements conjugated on the complex path), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal, with diagonal elements not read and treated as 1), Host memory |
| n | Input | int | Number of rows and columns of the triangular banded matrix A, Host memory, n >= 0 |
| k | Input | int | Half-bandwidth of the triangular banded matrix, Host memory, k >= 0 |
| A | Input | const aclblasComplex* (COMPLEX64) | Triangular banded matrix complex array, with dimensions lda x n, stored in column-major banded format, Device memory |
| lda | Input | int | Leading dimension length of the matrix A storage, lda >= k + 1, Host memory |
| x | Input/Output | aclblasComplex* (COMPLEX64) | Complex vector containing n elements. The input is the original vector, and the output is the computation result (overwritten in place), Device memory |
| incx | Input | int | Stride between consecutive elements in x, cannot be 0, supporting negative strides (traversed in reverse from the tail), Host memory |

#### Computation Formula

```text
x = op(A) * x    (overwritten in place)
```

- `op(A) = A` when `trans = ACLBLAS_OP_N`
- `op(A) = Aᵀ` when `trans = ACLBLAS_OP_T`
- `op(A) = Aᴴ` when `trans = ACLBLAS_OP_C` (conjugate transposition)

#### Constraint Description

- n >= 0
- k >= 0
- lda >= k + 1
- incx != 0
- Only the in-band elements of the triangle specified by uplo are referenced; diagonal elements are not read when diag = ACLBLAS_UNIT
- n = 0 is a valid no-op, returning success directly

#### Invocation Example

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// Assume that aclInit / aclrtSetDevice / aclblasCreate / aclblasSetStream have been completed
// Lower triangular banded A (lda=2, n=4, k=1, incx=1), A(0,0)=1+2i ... stored in column-major banded format
// aclblasComplex A[2*4] = {{1,2},{3,4}, {0,0},{5,6}, {0,0},{7,8}, {0,0},{9,10}};
// aclblasComplex x[4] = {{1,0},{1,0},{1,0},{1,0}};
// aclblasCtbmv(handle, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, 4, 1, A, 2, x, 1);
```

(For a complete compilable example, see the repository docs/en/develop/compile_and_run_example.md)

### aclblasStbmv_legacy

#### Product Support

- Ascend 950PR / Ascend 950DT: not supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStbmv_legacy(aclblasHandle_t handle, aclblasFillMode uplo, aclblasOperation trans, aclblasDiagType diag, const float *a, const int64_t lda, const float *x, float *y, const int64_t n, const int64_t k, const int64_t incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode | Matrix fill type: ACLBLAS_UPPER (upper triangle), ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, same as T for real values), Host memory |
| diag | Input | aclblasDiagType | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal, with diagonal elements treated as 1), Host memory |
| a | Input | const float* (FP32) | Triangular banded matrix float array, arranged as `(k+1) x lda` by banded storage rows, with each row covering n column slots, Device memory |
| lda | Input | int64_t | Element span between adjacent banded storage rows; to cover column indices `0..n-1`, the caller should provide lda >= n when n > 0, Host memory |
| x | Input | const float* (FP32) | float input vector, containing n elements, Device memory |
| y | Output | float* (FP32) | float output vector, containing n elements, Device memory |
| n | Input | int64_t | Number of rows and columns of matrix A, Host memory |
| k | Input | int64_t | Half-bandwidth of the banded matrix, that is, the number of sub-diagonals or super-diagonals on the side specified by uplo, Host memory |
| incx | Input | int64_t | Stride between consecutive elements in x, Host memory |

#### Constraint Description

- n >= 0
- k >= 0
- To make each banded storage row cover column indices `0..n-1`, the caller should provide lda >= n when n > 0; this condition comes from the kernel address mapping, and the Host entry does not validate lda
- incx != 0

#### Computation Formula and Banded Storage Layout

`aclblasStbmv_legacy` computes `y = op(A) * x`. `op(A)=A` when `trans = ACLBLAS_OP_N`; `op(A)=Aᵀ` when `trans = ACLBLAS_OP_T`; `op(A)=Aᵀ` when `trans = ACLBLAS_OP_C` (the same as transposition for the real-valued API). When `diag = ACLBLAS_UNIT`, the main diagonal elements participate in the computation as 1.

The banded storage of matrix `A` is arranged by rows: `a` contains `k+1` banded storage rows, each with an element span of `lda`, and element `(bandRow,j)` is located at `a[bandRow*lda+j]`. Let `0 <= i,j < n` be the zero-based row and column indices of the original matrix:

- When `uplo = ACLBLAS_UPPER`, `A(i,j)` with `max(0,j-k) <= i <= j` is located at `a[(k+i-j)*lda + j]`, with the main diagonal located at banded storage row `k`.
- When `uplo = ACLBLAS_LOWER`, `A(i,j)` with `j <= i <= min(n-1,j+k)` is located at `a[(i-j)*lda + j]`, with the main diagonal located at banded storage row `0`.

These indices describe the matrix `A` before applying `trans`. Only in-band elements within the triangle specified by `uplo` are referenced; out-of-band positions are not matrix data.

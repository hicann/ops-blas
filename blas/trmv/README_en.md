# Trmv Operator

## Operator Overview

trmv (Triangular Matrix-Vector Multiplication) implements the multiplication of a triangular matrix and a vector. This operator contains the real-valued triangular matrix-vector multiplication (Strmv) and the complex triangular matrix-vector multiplication (Ctrmv).

Mathematical expression:

```text
x = op(A) * x
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStrmv | Real-valued triangular matrix-vector multiplication |
| aclblasCtrmv | Complex triangular matrix-vector multiplication |

## Operator Execution APIs

### aclblasStrmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStrmv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const float *A, int lda, float *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Matrix fill type: ACLBLAS_UPPER (upper triangle), ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, same as T for real values), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal, with diagonal elements treated as 1), Host memory |
| n | Input | int | Number of rows and columns of the triangular matrix A, Host memory |
| A | Input | const float* (FP32) | Triangular matrix array, with dimensions lda x n, Device memory |
| lda | Input | int | Leading dimension length of the matrix A storage, lda >= n, Host memory |
| x | Input/Output | float* (FP32) | Vector containing n elements. The input is the original vector, and the output is the computation result (overwritten in place), Device memory |
| incx | Input | int | Stride between consecutive elements in x, Host memory. Arch22 requires a positive value; Arch35 supports any non-zero stride, with a negative value indicating reverse traversal |

#### Constraint Description

- n >= 0
- Arch22: incx > 0; Arch35: incx != 0, with a negative stride indicating reverse traversal
- lda >= n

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

int aclblasStrmvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);

    // A is stored in column-major order, storing the lower triangular part here.
    float hA[lda * n] = {
        1.0f, 2.0f, 4.0f,
        0.0f, 3.0f, 5.0f,
        0.0f, 0.0f, 6.0f
    };
    float hX[n] = {1.0f, 2.0f, 3.0f};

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

    blasRet = aclblasStrmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        n, static_cast<float*>(dA.get()), lda, static_cast<float*>(dX.get()), incx);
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

    ret = aclblasStrmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCtrmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrmv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const aclblasComplex *A, int lda, aclblasComplex *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies the upper or lower triangular part of matrix A. ACLBLAS_UPPER or ACLBLAS_LOWER, Host memory |
| trans | Input | aclblasOperation_t | Specifies the operation type on matrix A. ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition), Host memory |
| diag | Input | aclblasDiagType_t | Specifies whether the diagonal elements are unit elements. ACLBLAS_UNIT (unit diagonal, with the diagonal treated as 1 and not accessed) or ACLBLAS_NON_UNIT (non-unit diagonal), Host memory |
| n | Input | int | Order of the triangular matrix A (row/column count), which is also the logical length of the vector, Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Complex triangular matrix, fully stored as lda x n in column-major order, with only the triangle specified by uplo referenced, Device memory |
| lda | Input | int | Leading dimension of matrix A, lda >= max(1, n), Host memory |
| x | Input/Output | aclblasComplex* (COMPLEX64) | Complex vector with a logical length of n. The input is the original vector, and the output is the computation result (overwritten in place), Device memory |
| incx | Input | int | Stride between consecutive elements in x, Host memory. Arch22 requires a positive value; Arch35 supports any non-zero stride, with a negative value indicating reverse traversal |

#### Constraint Description

- n >= 0; n = 0 is a valid no-op, returning ACLBLAS_STATUS_SUCCESS without executing the computation; but the parameter validations of the uplo/trans/diag enumerations, incx, and lda precede the n = 0 quick return, and ACLBLAS_STATUS_INVALID_VALUE is still returned when n = 0 with incx = 0 (consistent with the stpmv #748 contract)
- Arch22: incx > 0; Arch35: incx != 0, with a negative stride indicating reverse traversal
- lda >= max(1, n)
- Only the triangle specified by uplo is referenced, with the other part not read; diagonal elements are not accessed when diag = ACLBLAS_UNIT
- The API declaration aligns with the semantics of cuBLAS `cublasCtrmv` (Netlib `ctrmv`)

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

int aclblasCtrmvTest(aclblasHandle_t handle, aclrtStream stream)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr size_t aSize = lda * n * sizeof(aclblasComplex);
    constexpr size_t xSize = n * sizeof(aclblasComplex);

    // A is stored in column-major order, storing the lower triangular part here (3 elements per column, flattened in column-major order).
    aclblasComplex hA[lda * n] = {
        {1.0f, 2.0f}, {2.0f, 0.0f}, {4.0f, 1.0f},
        {0.0f, 0.0f}, {3.0f, 3.0f}, {5.0f, 2.0f},
        {0.0f, 0.0f}, {0.0f, 0.0f}, {6.0f, 4.0f}
    };
    aclblasComplex hX[n] = {{1.0f, 0.0f}, {2.0f, 1.0f}, {3.0f, 2.0f}};

    void* rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void* rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasStatus_t blasRet = aclblasCtrmv(
        handle, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, n,
        static_cast<const aclblasComplex*>(dA.get()), lda, static_cast<aclblasComplex*>(dX.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hX, xSize, dX.get(), xSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    return 0;
}
```

The definition of `AclrtMemDeleter` is in the `aclblasStrmv` invocation example; the creation methods of `handle` and `stream` are the same as above.

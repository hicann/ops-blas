# Dgmm Operator

## Operator Overview

The Dgmm (Diagonal Matrix-Matrix Multiplication) operator implements the multiplication of a diagonal matrix and a normal matrix. It constructs a diagonal matrix from a vector and scales the input matrix by rows (LEFT) or by columns (RIGHT). The core operation is element-wise multiplication.

Mathematical expression:

```text
LEFT mode:  C = diag(x) * A,  C[i,j] = x[i] * A[i,j]    (*x has length m, scaling by rows*)
RIGHT mode: C = A * diag(x),  C[i,j] = A[i,j] * x[j]    (*x has length n, scaling by columns*)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSdgmm | Single-precision real-valued diagonal matrix multiplication |
| aclblasCdgmm | Single-precision complex diagonal matrix multiplication; 950PR supports LEFT/RIGHT, while A2/A3 keeps LEFT |

### Differences Between sdgmm and cdgmm

Interfaces with the same name use different storage and parameter contracts on different product lines. When invoking them, prepare data according to the product line.

| Difference Item | aclblasSdgmm (950) | aclblasCdgmm (950PR) | aclblasCdgmm (A2/A3 existing product lines) |
|---|---|---|---|
| Data type | FP32 | complex64 | complex64 |
| mode | LEFT / RIGHT | LEFT / RIGHT | LEFT; RIGHT returns NOT_SUPPORTED |
| Storage layout | Column-major | Column-major | Row-major |
| lda / ldc | At least max(1,m) | At least max(1,m) | At least max(1,n) |
| incx==0 | INVALID_VALUE | INVALID_VALUE | INVALID_VALUE |
| incx<0 | Supported | Supported, taking elements in reverse from the tail using the raw pointer | Follows the contract of existing product lines |
| Invalid mode | INVALID_ENUM | INVALID_VALUE | Follows the contract of existing product lines |
| Empty matrix | Contract of existing product lines | Returns SUCCESS after validating mode, dimensions, incx, and leading dimensions | Contract of existing product lines |
| Product support | Ascend 950PR / Ascend 950DT | Ascend 950PR | Atlas A2 / Atlas A3 series |

## Operator Execution APIs

### aclblasSdgmm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> sdgmm on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSdgmm(aclblasHandle_t handle, aclblasSideMode_t mode, int m, int n, const float *A, int lda, const float *x, int incx, float *C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| mode | Input | aclblasSideMode_t | Scaling mode: ACLBLAS_SIDE_LEFT (scaling by rows, x has length m) or ACLBLAS_SIDE_RIGHT (scaling by columns, x has length n), Host memory |
| m | Input | int | Number of rows of matrix A/C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrix A/C, n >= 0, Host memory |
| A | Input | const float* (FP32) | Input matrix, stored in column-major order, with dimensions m×n, Device memory |
| lda | Input | int | Leading dimension of matrix A, lda >= max(1, m), Host memory |
| x | Input | const float* (FP32) | Diagonal vector, with length m when mode=LEFT and length n when mode=RIGHT, Device memory |
| incx | Input | int | Stride between adjacent elements in x, which cannot be 0 (ACLBLAS_STATUS_INVALID_VALUE is returned when incx==0). A negative value indicates reverse access to x, Host memory |
| C | Output | float* (FP32) | Output matrix, stored in column-major order, with dimensions m×n, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, m), Host memory |

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- When m == 0 or n == 0, ACLBLAS_STATUS_SUCCESS is returned immediately after the non-null handle check; this path does not validate mode, the non-negativity of m/n, incx, lda, ldc, the A/x/C pointers, or in-place execution conditions
- When m != 0 and n != 0, mode must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT; otherwise, ACLBLAS_STATUS_INVALID_ENUM is returned
- When m != 0 and n != 0, m >= 0 and n >= 0 are required; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- The following constraints take effect only when m > 0 and n > 0:
- incx cannot be 0 or INT32_MIN (ACLBLAS_STATUS_INVALID_VALUE is returned). A negative value indicates reverse access to x (issue #1326: arch35 rejects INT32_MIN to align with arch22)
- lda >= max(1, m), otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- ldc >= max(1, m), otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- A, x, and C cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- In-place execution (A==C) requires lda == ldc; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- The addressing spans of matrices/vectors (lda*n and ldc*n of A/C, or (xLen-1)*|incx|+1 of x) have no uint32 element range upper limit: the sdgmm_kernel_common.h kernel shared by arch22 and arch35 computes GM offsets in uint64, and the stride range of batch DMA is guaranteed by CalcBatchCols converging batch=1 (issue #1832: arch22 removes the old uint32 span rejection, consistent with arch35); the actually allocatable Device memory remains the final boundary

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates the LEFT mode (C = diag(x) * A), with m = 3, n = 3, and x = [2, 3, 4]:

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

int aclblasSdgmmTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    // LEFT mode: C = diag(x) * A, where x has length m
    int m = 3;
    int n = 3;
    int incx = 1;
    int lda = m;
    int ldc = m;
    // x = [2, 3, 4]
    std::vector<float> xHostData = {2.0f, 3.0f, 4.0f};
    // A (column-major, 3x3):
    //   column 0=[1,2,3], column 1=[4,5,6], column 2=[7,8,9]
    std::vector<float> aHostData = {1.0f, 2.0f, 3.0f,
                                    4.0f, 5.0f, 6.0f,
                                    7.0f, 8.0f, 9.0f};
    size_t xBytes = static_cast<size_t>(m) * sizeof(float);
    size_t aBytes = static_cast<size_t>(lda) * static_cast<size_t>(n) * sizeof(float);
    size_t cBytes = static_cast<size_t>(ldc) * static_cast<size_t>(n) * sizeof(float);

    // 3. Allocate Device memory and copy data
    void* xRawMem = nullptr;
    auto aclRet = aclrtMalloc(&xRawMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> xDevicePtr(xRawMem, aclrtFree);
    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    void* aRawMem = nullptr;
    aclRet = aclrtMalloc(&aRawMem, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> aDevicePtr(aRawMem, aclrtFree);
    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, aHostData.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    void* bRawMem = nullptr;
    aclRet = aclrtMalloc(&bRawMem, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> bDevicePtr(bRawMem, aclrtFree);

    // 4. Invoke aclblasSdgmm (LEFT mode)
    blasRet = aclblasSdgmm(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_SIDE_LEFT, m, n,
        static_cast<const float*>(aDevicePtr.get()), lda,
        static_cast<const float*>(xDevicePtr.get()), incx,
        static_cast<float*>(bDevicePtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSdgmm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    // Expected C = diag(x) * A (column-major):
    //   column 0=[2,6,12], column 1=[8,15,24], column 2=[14,24,36]
    std::vector<float> resultData(ldc * n, 0.0f);
    aclRet = aclrtMemcpy(resultData.data(), cBytes, bDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet); return aclRet);
    for (int col = 0; col < n; col++) {
        for (int row = 0; row < m; row++) {
            LOG_PRINT("C[%d,%d] = %f\n", row, col, resultData[col * ldc + row]);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSdgmmTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSdgmmTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

Expected output (C = diag(x) * A, column-major):

```text
C[0,0] = 2.000000
C[1,0] = 6.000000
C[2,0] = 12.000000
C[0,1] = 8.000000
C[1,1] = 15.000000
C[2,1] = 24.000000
C[0,2] = 14.000000
C[1,2] = 24.000000
C[2,2] = 36.000000
```

### aclblasCdgmm (Atlas A2 / Atlas A3)

#### Product Support

- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCdgmm(aclblasHandle_t handle, aclblasSideMode_t mode, int m, int n, const aclblasComplex *A, int lda, const aclblasComplex *x, int incx, aclblasComplex *C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| mode | Input | aclblasSideMode_t | Scaling mode: currently only ACLBLAS_SIDE_LEFT is supported (C = diag(x) * A, where x has length m); ACLBLAS_SIDE_RIGHT returns ACLBLAS_STATUS_NOT_SUPPORTED, Host memory |
| m | Input | int | Number of rows of matrix A/C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrix A/C, n >= 0, Host memory |
| A | Input | const aclblasComplex* | Input matrix, stored in row-major order, with dimensions m×n, Device memory |
| lda | Input | int | Row stride of matrix A (row-major), lda >= max(1, n), Host memory |
| x | Input | const aclblasComplex* | Diagonal vector, with length m in LEFT mode, Device memory |
| incx | Input | int | Stride between adjacent elements in x, incx != 0. A negative value is allowed, Host memory |
| C | Output | aclblasComplex* | Output matrix, stored in row-major order, with dimensions m×n, Device memory |
| ldc | Input | int | Row stride of matrix C (row-major), ldc >= max(1, n), Host memory |

#### Constraint Description

- Currently only the `ACLBLAS_SIDE_LEFT` mode is supported (C = diag(x) \* A, C[i,j] = x[i] \* A[i,j])
- `ACLBLAS_SIDE_RIGHT` is a valid enumeration, but currently `ACLBLAS_STATUS_NOT_SUPPORTED` is returned
- A and C are stored in row-major order, which differs from the column-major semantics of cuBLAS `cublasCdgmm`. Column-major input of cuBLAS cannot be passed in directly without conversion
- `lda` and `ldc` denote the row stride in row-major order (number of complex elements between the starting positions of two adjacent rows). The constraint is no less than n
- handle cannot be nullptr; otherwise, `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned
- mode must be `ACLBLAS_SIDE_LEFT` or `ACLBLAS_SIDE_RIGHT`; otherwise, `ACLBLAS_STATUS_INVALID_ENUM` is returned
- m >= 0 and n >= 0 are required; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned
- incx != 0 and incx != INT32_MIN (a negative value is allowed, indicating reverse access to x; INT32_MIN has no valid use case and is explicitly rejected to align with scnrm2), otherwise `ACLBLAS_STATUS_INVALID_VALUE` is returned
- lda >= max(1, n), otherwise `ACLBLAS_STATUS_INVALID_VALUE` is returned
- ldc >= max(1, n), otherwise `ACLBLAS_STATUS_INVALID_VALUE` is returned
- When m > 0 and n > 0, A, x, and C cannot be nullptr; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned
- When m == 0 or n == 0, it is a no-op and `ACLBLAS_STATUS_SUCCESS` is returned directly
- Positive and negative `incx` values are supported
- Independent `lda` and `ldc` values are supported (lda != ldc)
- The padding area of C (C[i*ldc+n ... i*ldc+ldc-1]) is not modified
- In-place execution with `A == C && lda == ldc` is supported; `A == C && lda != ldc` returns `ACLBLAS_STATUS_INVALID_VALUE`
- Atlas A2 / Atlas A3 uses the arch22 implementation. Ascend 950PR uses the arch35 implementation. For the API conventions, see the 950PR section below.

### aclblasCdgmm (Ascend 950PR)

#### Product Support

- Ascend 950PR: supported (arch35, CANN 9.1.0).
- Ascend 950DT: not verified in this task.
- Atlas A2 / Atlas A3 series: the original arch22 implementation is retained.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCdgmm(
    aclblasHandle_t handle,
    aclblasSideMode_t mode,
    int m,
    int n,
    const aclblasComplex* A,
    int lda,
    const aclblasComplex* x,
    int incx,
    aclblasComplex* C,
    int ldc);
```

#### 950PR Parameter Description

| Parameter | Description |
|---|---|
| handle | Valid ops-blas handle, carrying the invocation stream |
| mode | LEFT scales by rows, and RIGHT scales by columns |
| m / n | Non-negative numbers of rows and columns. When either is 0, a valid early return is allowed |
| A | complex64 input, with column-major address A[i+j*lda], Device memory |
| lda | Input leading dimension, at least max(1,m) |
| x | Logical length m for LEFT and logical length n for RIGHT, Device memory |
| incx | Non-zero positive or negative stride; x[k*incx] is taken for positive values, and x[(L-1-k)*abs(incx)] is taken for negative values. It cannot be 0 or INT32_MIN (INVALID_VALUE is returned, issue #1326) |
| C | complex64 output, with column-major address C[i+j*ldc], Device memory |
| ldc | Output leading dimension, at least max(1,m) |

#### 950PR Constraints and Error Codes

- Validation order: handle, mode, m, n, incx, lda, ldc; then empty matrices are handled, followed by checking the A/x/C pointers and in-place conditions.
- An empty handle returns HANDLE_IS_NULLPTR; an invalid mode, negative dimensions, incx=0 or INT32_MIN, invalid leading dimensions, and null pointers for non-empty matrices return INVALID_VALUE.
- When m=0 or n=0, A/x/C can be null, but the preceding scalar validations must still be passed. For example, n=0 and lda=0 return INVALID_VALUE.
- A==C supports in-place computation and requires lda==ldc; otherwise, INVALID_VALUE is returned. C does not share storage with x, and partial overlap is not within the supported contract.
- Only the m*n logical elements of C are written, and the ldc padding is preserved; A and x are read-only.
- Complex multiplication is `(ar*xr-ai*xi, ar*xi+ai*xr)`, computed in float32. The real and imaginary parts are verified for accuracy separately.
- The call asynchronously uses the stream bound to the handle, and the caller synchronizes before reading the result.

The API with the same name on A2/A3 retains the original row-major LEFT contract. The preceding 950PR column-major data layout cannot be used directly on that product line. This task does not modify the arch22 implementation.

For the test and reproduction steps, see [arch35 Test Description](../../test/dgmm/cdgmm/arch35/README_en.md).

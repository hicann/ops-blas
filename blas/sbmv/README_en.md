# Sbmv Operator

## Operator Overview

The Sbmv (Symmetric Banded Matrix-Vector Multiplication) operator implements the multiplication of a symmetric banded matrix and a vector.

Mathematical expression:

```text
y = alpha * A * x + beta * y
```

### Banded Matrix Storage Format

`A` is stored in column-major banded format, and the physical array contains at least `lda * n` elements. Let `i` and `j` be the zero-based row and column indices of the original matrix:

- When `uplo = ACLBLAS_UPPER`, for `max(0, j-k) <= i <= j`, `A(i,j)` is stored at `A[j * lda + (k + i - j)]`.
- When `uplo = ACLBLAS_LOWER`, for `j <= i <= min(n-1, j+k)`, `A(i,j)` is stored at `A[j * lda + (i - j)]`.

`uplo` specifies the stored triangular part, with the other half determined by symmetry. Each column has `k+1` banded storage rows; when `lda > k+1`, the extra rows are inter-column padding and do not belong to the matrix data.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsbmv | Single-precision floating-point symmetric banded matrix-vector multiplication |
| aclblasCsbmv | Single-precision complex symmetric banded matrix-vector multiplication |
| aclblasChbmv | Single-precision complex Hermitian banded matrix-vector multiplication |

## Operator Execution APIs

### aclblasSsbmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsbmv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const float *alpha, const float *A, int lda, const float *x, int incx, const float *beta, float *y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), Host memory; an invalid value returns `ACLBLAS_STATUS_INVALID_ENUM` on Arch22 and `ACLBLAS_STATUS_INVALID_VALUE` on Arch35 |
| n | Input | int | Order of the square matrix, Host memory |
| k | Input | int | Number of sub-diagonals/super-diagonals, Host memory |
| alpha | Input | const float* (FP32) | Pointer to scalar alpha, Host memory; Device memory is also supported (issue #1896: the Device scalar is read back and parsed through the handle stream, which introduces one synchronization) |
| A | Input | const float* (FP32) | Banded symmetric matrix, stored in column-major order, with array dimensions lda×n; see above for the row mapping, Device memory |
| lda | Input | int | Leading dimension of A, the number of elements between the start positions of adjacent columns, Host memory |
| x | Input | const float* (FP32) | Input vector, with n elements, Device memory |
| incx | Input | int | Stride of x (can be positive or negative), Host memory |
| beta | Input | const float* (FP32) | Pointer to scalar beta, Host memory; Device memory is also supported (issue #1896: the Device scalar is read back and parsed through the handle stream, which introduces one synchronization) |
| y | Input/Output | float* (FP32) | Input/output vector, with n elements, Device memory |
| incy | Input | int | Stride of y (can be positive or negative), Host memory |

#### Constraint Description

- n >= 0 and k >= 0
- lda >= k + 1 when n > 0
- alpha and beta cannot be nullptr; they can be Host or Device memory pointers (issue #1896: a Host pointer is dereferenced directly, while a Device pointer is asynchronously read back through the handle stream and used after synchronization; both architectures follow the same rule; the no-op with n == 0 still does not touch the scalar pointers)
- When the handle is non-null and n == 0, it is a valid no-op, returning `ACLBLAS_STATUS_SUCCESS` directly; uplo, k, lda, alpha, beta, A, x, y, incx, and incy are not checked, and y remains unchanged.
- incx != 0 and incy != 0, and neither is INT32_MIN (the stride has no valid use case, and `ACLBLAS_STATUS_INVALID_VALUE` is returned, issue #1370: arch35 aligns with the arch22 rule)
- (n-1)*|incx| and (n-1)*|incy| must not exceed UINT32_MAX (a span beyond the uint32 carrying domain returns `ACLBLAS_STATUS_INVALID_VALUE`, issue #1370: arch35 aligns with the arch22 rule)

### aclblasCsbmv

#### Product Support

| Product | Implementation Architecture | Supported |
|------|----------|:---:|
| Ascend 950PR | Existing implementation | Supported |
| Ascend 950DT | — | Not yet verified |
| Atlas A3 training products / Atlas A3 inference products | arch22 | Supported |
| Atlas A2 training products / Atlas A2 inference products | arch22 | Supported |
| Atlas 200I/500 A2 inference products | — | Not supported |
| Other Atlas products | — | Not supported |

The arch22 implementation of `aclblasCsbmv` is located in `blas/sbmv/arch22/`, currently using an AIV kernel on the Atlas A2/A3
series; Ascend 950PR keeps the existing implementation in the repository, and Ascend 950DT has not yet been verified.
The API declaration is located in `include/cann_ops_blas.h`, and the test entry is located in `test/sbmv/csbmv/`.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx, const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

#### Semantics and Constraints

- Computes `y = alpha * A * x + beta * y`.
- `A` stores one triangular band in column-major order; `UPPER` stores the upper triangular band, and `LOWER` stores the lower triangular band.
- CSBMV is a complex symmetric operation, with mirror elements read as `A[row][col] = A[col][row]`, without performing conjugation.
- `n >= 0`, `k >= 0`, `lda >= k + 1`, and `incx` and `incy` cannot be zero or `INT_MIN`.
- Positive, negative, and non-contiguous vector strides are supported; `n == 0` quickly returns after parameter validation completes, without launching the kernel.
- `A` and `x` are read-only inputs and can use overlapping storage; `y` cannot overlap with `A` or `x`.

#### Testing and Build

```bash
bash build.sh --ops=csbmv --soc=ascend910b3 --run
```

The tests cover UPPER/LOWER, complex alpha/beta, bandwidth boundaries, positive and negative strides, invalid parameters, NaN/Inf,
read-only input aliasing, and output overlap checks. For the complete implementation description, see
[`blas/sbmv/arch22/README.md`](arch22/README_en.md).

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

int aclblasSsbmvTest(AclContext& ctx)
{
    constexpr int n = 4;
    constexpr int k = 1;
    constexpr int lda = k + 1;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t ySize = n * sizeof(float);
    float alpha = 1.0f;
    float beta = 1.0f;

    float hA[lda * n] = {
        4.0f, 1.0f,
        5.0f, 2.0f,
        6.0f, 3.0f,
        7.0f, 0.0f
    };
    float hX[n] = {1.0f, 2.0f, 3.0f, 4.0f};
    float hY[n] = {10.0f, 20.0f, 30.0f, 40.0f};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dY.get(), ySize, hY, ySize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasSsbmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_LOWER, n, k, &alpha,
        static_cast<float*>(dA.get()), lda, static_cast<float*>(dX.get()), incx, &beta,
        static_cast<float*>(dY.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, ySize, dY.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsbmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasChbmv

#### Product Support

- Ascend 950PR: supported
- Atlas A2 / A3: supported
- Other products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasChbmv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the execution stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies whether the Hermitian banded matrix A stores the upper triangular band (`ACLBLAS_UPPER`) or the lower triangular band (`ACLBLAS_LOWER`), Host memory |
| n | Input | int | Number of rows and columns of the Hermitian banded matrix A, n >= 0, Host memory |
| k | Input | int | Number of super-diagonals (or sub-diagonals) of matrix A (half-bandwidth), k >= 0, Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar multiplier, Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Hermitian banded matrix, stored compactly in column-major banded format, with physical dimensions lda x n. The imaginary parts of diagonal elements are assumed to be 0 (not read), and the unstored side is inferred by conjugate symmetry, Device memory |
| lda | Input | int | Leading dimension of the two-dimensional array used to store the banded matrix A, lda >= k + 1, Host memory |
| x | Input | const aclblasComplex* (COMPLEX64) | Input complex vector, with a logical length of n; when n>0, the physical span is at least `1 + (n-1)×abs(incx)` elements. A negative stride is read in reverse logical order, with the parameter pointing to the start address of the physical buffer, Device memory |
| incx | Input | int | Stride between consecutive elements in x, which can be positive or negative but not 0; see the constraint description for the additional restrictions of A2/A3, Host memory |
| beta | Input | const aclblasComplex* (COMPLEX64) | Complex scalar multiplier; the input value of y is not read when beta == (0, 0), Host memory |
| y | Input/Output | aclblasComplex* (COMPLEX64) | Input/output complex vector, with a logical length of n; when n>0, the physical span is at least `1 + (n-1)×abs(incy)` elements. A negative stride is read and written in reverse logical order, with the parameter pointing to the start address of the physical buffer, writing the computation result back in place, Device memory |
| incy | Input | int | Stride between consecutive elements in y, which can be positive or negative but not 0; see the constraint description for the additional restrictions of A2/A3, Host memory |

#### Banded Storage Format

`A` is arranged in column-major order; `lda` is the number of complex elements between the start positions of adjacent columns, so the buffer requires `lda * n` `aclblasComplex` elements. Let `i` and `j` be the matrix row and column indices starting from 0, and only the matrix elements within the following range are stored:

- `uplo=ACLBLAS_UPPER`: `max(0, j-k) <= i <= j`, with `A(i,j)` located at `A[j * lda + (k + i - j)]`.
- `uplo=ACLBLAS_LOWER`: `j <= i <= min(n-1, j+k)`, with `A(i,j)` located at `A[j * lda + (i-j)]`.

For example, when `n=4`, `k=1`, and `lda=3`, the four columns are listed below by storage (`·` indicates no corresponding matrix element at the boundary, and `pad` indicates the extra padding of `lda`):

```text
UPPER
band row 0: ·       A(0,1)  A(1,2)  A(2,3)
band row 1: A(0,0)  A(1,1)  A(2,2)  A(3,3)
pad row 2:  pad     pad     pad     pad

LOWER
band row 0: A(0,0)  A(1,1)  A(2,2)  A(3,3)
band row 1: A(1,0)  A(2,1)  A(3,2)  ·
pad row 2:  pad     pad     pad     pad
```

#### Constraint Description

- n >= 0 (when n == 0, `ACLBLAS_STATUS_SUCCESS` is returned directly after validating that the handle is non-null)
- k >= 0
- lda >= k + 1
- incx != 0, incy != 0, and neither is INT32_MIN (the stride has no valid use case, and `ACLBLAS_STATUS_INVALID_VALUE` is returned, issue #1370: arch35 aligns with the arch22 rule)
- (n-1)*|incx| and (n-1)*|incy| must not exceed INT32_MAX (a span beyond the int32 index carrying domain returns `ACLBLAS_STATUS_INVALID_VALUE`, issue #1370: arch35 aligns with the arch22 rule)
- uplo supports only `ACLBLAS_UPPER` and `ACLBLAS_LOWER`
- Only the real parts of diagonal elements participate in the computation, with the imaginary parts ignored (treated as 0); the symmetric off-diagonal positions automatically take the complex conjugate `conj(A[j, i])`

#### Implementation Description of Atlas A2/A3

The A2/A3 path uses scalars, narrow-band Gather caching, and wide-band blocked vector computation. The Host queries and caches by device the
Vector core count and UB capacity, with medium bandwidths split evenly across cores in 8-row alignment; wide bands (band > 128) use 32 groups of
FP32 partial sums, and band <= 128 uses 8 groups of partial sums (consistent with `PartialCount()`), with intermediate overflow cancellation of finite inputs handled by independent exponents and compensated mantissa recomputation. The launch API directly returns the status of this query and
dispatch, avoiding reading errors from previous runs. The Ascend 950PR path remains independent.

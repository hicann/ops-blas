# Symv Operator

## Operator Overview

symv (Symmetric Matrix-Vector Multiplication) implements the multiplication of a symmetric matrix and a vector. This operator is optimized for the storage characteristics of symmetric matrices, storing only the upper or lower triangular part and inferring the unstored part through symmetry, efficiently completing the matrix-vector multiplication-accumulation.

Mathematical expression:

```text
y = alpha * A * x + beta * y
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsymv | Single-precision symmetric matrix-vector multiplication |
| aclblasCsymv | Single-precision complex symmetric matrix-vector multiplication |
| aclblasChemv | Single-precision complex Hermitian matrix-vector multiplication |

## Operator Execution APIs

### aclblasSsymv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsymv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* A, int lda, const float* x, int incx, const float* beta, float* y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies whether matrix A stores the upper triangle (ACLBLAS_UPPER) or the lower triangle (ACLBLAS_LOWER), Host memory |
| n | Input | int | Number of rows and columns of the symmetric matrix A, Host memory |
| alpha | Input | const float* (FP32) | float scalar used for multiplication; Arch22 supports Host/Device memory, and Arch35 uses Host memory |
| A | Input | const float* (FP32) | Symmetric matrix float array, with dimensions lda x n, storing only the triangular part specified by uplo, Device memory |
| lda | Input | int | Leading dimension of the two-dimensional array used to store matrix A, lda >= max(1, n), Host memory |
| x | Input | const float* (FP32) | float vector, with a logical length of n, Device memory; when n > 0, the physical storage contains at least `1 + (n - 1) × abs(incx)` elements |
| incx | Input | int | Stride between consecutive elements in x, incx != 0, Host memory |
| beta | Input | const float* (FP32) | float scalar used for multiplication. If beta == 0, y does not need to be a valid input; Arch22 supports Host/Device memory, and Arch35 uses Host memory |
| y | Input/Output | float* (FP32) | float vector, with a logical length of n, taking the initial y value as input and the computation result as output, Device memory; when n > 0, the physical storage contains at least `1 + (n - 1) × abs(incy)` elements |
| incy | Input | int | Stride between consecutive elements in y, incy != 0, Host memory |

#### Constraint Description

- n >= 0
- incx != 0
- incy != 0
- lda >= max(1, n)
- When n == 0, success is returned directly, without accessing alpha, beta, A, x, or y, and these pointers can be null; the validation of uplo and the handle precedes the early exit of n == 0, and ACLBLAS_STATUS_INVALID_VALUE is returned even when n == 0 if uplo is invalid. The two arches are consistent in the semantics of "uplo and handle validation preceding the n == 0 early exit" (the other parameter validation rules, such as n < 0, still differ between the two arches).
- For invocations with n > 0, a successful return only means that the beta scaling and the alpha \* A \* x computation have been enqueued on the handle stream, and does not mean that y has been updated; this stream needs to be synchronized before reading or reusing y.
- On Atlas A2/A3 (Arch22), when alpha or beta is located on the Device, the host performs the D2H scalar read respectively on the handle stream and synchronizes that stream. That synchronization only completes the scalar read, and does not mean that the subsequent y update has been completed.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <memory>
#include <type_traits>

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

int aclblasSsymvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t ySize = n * sizeof(float);
    float alpha = 1.0f;
    float beta = 1.0f;

    // A is stored in column-major order, storing the upper triangular part here.
    float hA[lda * n] = {
        1.0f, 0.0f, 0.0f,
        2.0f, 5.0f, 0.0f,
        3.0f, 6.0f, 9.0f
    };
    float hX[n] = {1.0f, 2.0f, 3.0f};
    float hY[n] = {10.0f, 20.0f, 30.0f};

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
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasSsymv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n, &alpha,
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

    ret = aclblasSsymvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCsymv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsymv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* x, int incx,
    const aclblasComplex* beta, aclblasComplex* y, int incy);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of ops-blas, carrying the execution stream, Host memory |
| uplo | Input | aclblasFillMode_t | `ACLBLAS_UPPER` uses the upper triangle of A, and `ACLBLAS_LOWER` uses the lower triangle, Host memory |
| n | Input | int | Row and column counts of A and the logical lengths of x and y, `n>=0`, Host memory |
| alpha | Input | const aclblasComplex* | Complex multiplier, cannot be null; both Host/Device memory are supported. A Host scalar is read by the host, and a Device scalar is read by the kernel on the handle stream |
| A | Input | const aclblasComplex* | Column-major complex symmetric matrix, with array size `lda*n`, Device memory |
| lda | Input | int | Leading dimension of A, `lda>=max(1,n)`, Host memory |
| x | Input | const aclblasComplex* | Complex vector with a logical length of n, Device memory |
| incx | Input | int | Element stride of x, supporting positive and negative values, `incx!=0`, Host memory |
| beta | Input | const aclblasComplex* | Complex multiplier, cannot be null; both Host/Device memory are supported. A Host scalar is read by the host, and a Device scalar is read by the kernel on the handle stream; the original value of y is not read when beta is zero |
| y | Input/Output | aclblasComplex* | Complex vector with a logical length of n, written back in place, Device memory |
| incy | Input | int | Element stride of y, supporting positive and negative values, `incy!=0`, Host memory |

`aclblasComplex` contains two FP32 components, `real` and `imag`, with the data type `COMPLEX64`.

#### Computation and Storage

Computes `y = alpha * A * x + beta * y`, with A satisfying `A=A^T`. Only the triangle specified by `uplo` is read, with the other half used by the transposition relation, keeping the imaginary part signs. The column-major element address is `A[row+col*lda]`; the part of `lda` beyond n does not participate in the computation.

When `n>0`, the vector storage length is at least `1+(n-1)*abs(inc)` complex numbers. The passed-in pointer always points to the storage base address; when `inc<0`, the logical first element is located at `(n-1)*abs(inc)`, traversed by inc afterwards. The output rewrites only the logical elements of y, with stride gaps keeping their original values.

#### A2/A3 workspace

The API directly uses the original matrices and vectors, internally selecting the execution path according to the input layout and size. Blocked computation uses the existing workspace of the handle to save intermediate results; the Owner path is used when the space is insufficient.

#### Parameter Validation and Scalar Semantics

- `handle` must be valid. When `n=0`, success is returned directly after checking that the handle is valid and n is non-negative, without checking or accessing uplo, lda, incx, incy, alpha, beta, A, x, or y.
- When `n>0`, uplo, lda, incx, and incy are validated, and alpha and beta must both be valid.
- When `alpha=(0,0),beta=(1,0)`, y remains unchanged; a Host scalar can quick-return directly on the host side, and a Device scalar has this no-op determined by the kernel.
- When `alpha=(0,0)`, A/x are not read, and both can be null; y must be valid when the result needs to be written.
- When `beta=(0,0)`, the input value of y is not read; when `beta=(1,0)`, the old y is used directly, preserving the semantics of components containing Inf.

#### Scalar Read and Return Timing

- When alpha or beta is located in Device memory, an invocation with all normal data pointers valid passes the scalar addresses to the kernel, which reads them on the stream bound to the handle. If A, x, or y is null, the host needs to determine the scalar value first to decide whether the quick return or the null pointer is legal; in that case, a Device-to-Host scalar copy is performed on the same stream with synchronization, and a copy or synchronization failure returns `ACLBLAS_STATUS_INTERNAL_ERROR`.
- A successful invocation with n > 0 only means the parameter checks are complete and the task has been submitted to the handle stream, and does not mean that y has completed the update. The caller must synchronize that stream before reading or reusing y; n = 0 or a host-side no-op quick return does not submit the kernel.

#### Return Codes

| Scenario | Return Code |
|---|---|
| `handle==nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| Invalid uplo | `ACLBLAS_STATUS_INVALID_ENUM` |
| Invalid n, lda, or stride; missing required pointer; scalar address query failure | `ACLBLAS_STATUS_INVALID_VALUE` |
| Device scalar read-back or synchronization failure | `ACLBLAS_STATUS_INTERNAL_ERROR` |
| Failure to obtain computation resources or submit the kernel | `ACLBLAS_STATUS_EXECUTION_FAILED` |
| Valid parameters with a completed quick return or submitted computation | `ACLBLAS_STATUS_SUCCESS` |

#### Invocation Example

For the compilation and execution methods, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <memory>
#include <type_traits>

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

int aclblasCsymvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(aclblasComplex);
    constexpr size_t xSize = n * sizeof(aclblasComplex);
    constexpr size_t ySize = n * sizeof(aclblasComplex);
    aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex beta = {1.0f, 0.0f};

    // A is stored in column-major order, storing the upper triangular part here.
    aclblasComplex hA[lda * n] = {
        {1.0f, 1.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
        {2.0f, 1.0f}, {5.0f, 1.0f}, {0.0f, 0.0f},
        {3.0f, 1.0f}, {6.0f, 1.0f}, {9.0f, 1.0f}
    };
    aclblasComplex hX[n] = {{1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}};
    aclblasComplex hY[n] = {{10.0f, 0.0f}, {20.0f, 0.0f}, {30.0f, 0.0f}};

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
    std::unique_ptr<std::remove_pointer_t<aclblasHandle_t>, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(handle.get(), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasCsymv(
        handle.get(), ACLBLAS_UPPER, n, &alpha,
        static_cast<aclblasComplex*>(dA.get()), lda, static_cast<aclblasComplex*>(dX.get()), incx, &beta,
        static_cast<aclblasComplex*>(dY.get()), incy);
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

    ret = aclblasCsymvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasChemv

#### Product Support

- Ascend 950PR: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported
- Other products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasChemv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Data Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Created ops-blas handle, carrying the execution stream; Host memory |
| uplo | Input | aclblasFillMode_t | `ACLBLAS_UPPER` uses the upper triangle, and `ACLBLAS_LOWER` uses the lower triangle; Host memory |
| n | Input | int | Hermitian matrix order and vector logical length, n >= 0; Host memory |
| alpha | Input | const aclblasComplex* | complex64 scalar, which must be non-null when n > 0; supports Host or Device memory |
| A | Input | const aclblasComplex* | lda × n matrix stored in column-major order, with only the specified triangle valid; Device memory |
| lda | Input | int | Inter-column span of the matrix, lda >= max(1, n) when n > 0; Host memory |
| x | Input | const aclblasComplex* | Logical length of n, with a storage span of at least 1+(n-1)×abs(incx); Device memory |
| incx | Input | int | Element stride of x, supporting positive and negative values, not 0 or INT_MIN; Host memory |
| beta | Input | const aclblasComplex* | complex64 scalar, which must be non-null when n > 0; supports Host or Device memory |
| y | Input/Output | aclblasComplex* | Stores y in place, with a storage span of at least 1+(n-1)×abs(incy); Device memory |
| incy | Input | int | Element stride of y, supporting positive and negative values, not 0 or INT_MIN; Host memory |

#### Constraint Description

- Computes `y = alpha * A * x + beta * y`; A satisfies `A = Aᴴ`, with the unstored triangle derived by the conjugation relation and only the real parts of diagonal elements read.
- handle must be valid. When n is 0, success is returned directly, without checking the remaining parameters and without accessing data.
- When n > 0, uplo, lda, strides, and scalar pointers are validated first, and then the scalar shortcut paths are processed.
- When alpha is `(0, 0)` and beta is `(1, 0)`, success is returned directly, A, x, and y can all be null, and y remains unchanged.
- When alpha is `(0, 0)`, A and x are not read; other computation paths require the necessary pointers of A, x, and y to be valid. The old y is not read when beta is `(0, 0)`, but the output buffer must still be valid.
- For a negative stride, the base address is the start address of the complete storage region, with the offset of the first logical element being `(1-n)*inc`; x and y use independent buffers.
- alpha and beta support Host or Device memory: Host scalars are dereferenced directly, and Device scalars are read asynchronously D2H through the handle stream and used after synchronization. A, x, and y must remain valid until the handle stream completes; that stream must be synchronized before reading the result.
- A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`, an invalid uplo returns `ACLBLAS_STATUS_INVALID_ENUM`, invalid numeric parameters or required pointers return `ACLBLAS_STATUS_INVALID_VALUE`, and no available AIV core returns `ACLBLAS_STATUS_EXECUTION_FAILED`.

#### Invocation Example

For the build and run methods, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_CALL(call) \
    do { \
        const auto status = (call); \
        if (status != 0) { return static_cast<int>(status); } \
    } while (false)

class AclContext {
public:
    ~AclContext()
    {
        if (stream_ != nullptr) { aclrtDestroyStream(stream_); }
        if (deviceSet_) { aclrtResetDevice(0); }
        if (initialized_) { aclFinalize(); }
    }
    int Init()
    {
        CHECK_CALL(aclInit(nullptr));
        initialized_ = true;
        CHECK_CALL(aclrtSetDevice(0));
        deviceSet_ = true;
        CHECK_CALL(aclrtCreateStream(&stream_));
        return 0;
    }
    aclrtStream Stream() const { return stream_; }
private:
    aclrtStream stream_ = nullptr;
    bool initialized_ = false;
    bool deviceSet_ = false;
};

struct DeviceDeleter {
    void operator()(void* pointer) const
    {
        if (pointer != nullptr) { aclrtFree(pointer); }
    }
};
using DevicePtr = std::unique_ptr<void, DeviceDeleter>;

int CopyToDevice(const aclblasComplex* data, size_t count, DevicePtr& device)
{
    const size_t bytes = count * sizeof(aclblasComplex);
    void* raw = nullptr;
    CHECK_CALL(aclrtMalloc(&raw, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    device.reset(raw);
    CHECK_CALL(aclrtMemcpy(device.get(), bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return 0;
}

int RunChemv(AclContext& context)
{
    aclblasHandle_t rawHandle = nullptr;
    CHECK_CALL(aclblasCreate(&rawHandle));
    using HandlePtr = std::unique_ptr<std::remove_pointer_t<aclblasHandle_t>, decltype(&aclblasDestroy)>;
    HandlePtr handle(rawHandle, aclblasDestroy);
    CHECK_CALL(aclblasSetStream(handle.get(), context.Stream()));

    // A is stored in column-major order, with the upper triangle valid; the lower triangle is derived by the conjugation relation.
    const aclblasComplex a[] = {{2, 0}, {0, 0}, {1, 1}, {3, 0}};
    const aclblasComplex x[] = {{1, 0}, {2, 0}};
    aclblasComplex y[] = {{1, 0}, {1, 0}};
    const aclblasComplex alpha{1, 0}, beta{1, 0};
    DevicePtr deviceA, deviceX, deviceY;
    CHECK_CALL(CopyToDevice(a, 4, deviceA));
    CHECK_CALL(CopyToDevice(x, 2, deviceX));
    CHECK_CALL(CopyToDevice(y, 2, deviceY));
    CHECK_CALL(aclblasChemv(handle.get(), ACLBLAS_UPPER, 2, &alpha,
        static_cast<const aclblasComplex*>(deviceA.get()), 2,
        static_cast<const aclblasComplex*>(deviceX.get()), 1, &beta,
        static_cast<aclblasComplex*>(deviceY.get()), 1));
    CHECK_CALL(aclrtSynchronizeStream(context.Stream()));
    CHECK_CALL(aclrtMemcpy(y, sizeof(y), deviceY.get(), sizeof(y), ACL_MEMCPY_DEVICE_TO_HOST));
    for (const auto& value : y) {
        std::printf("(%g, %g)\n", value.real, value.imag);
    }
    return 0;
}

int main()
{
    AclContext context;
    CHECK_CALL(context.Init());
    return RunChemv(context);
}
```

For the implementation design, see the [Design Document](../../docs/en/develop/aclblasChemv_design.md).

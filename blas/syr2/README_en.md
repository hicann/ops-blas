# Syr2 Operator

## Operator Overview

syr2 (Symmetric Rank-2 Update) implements the symmetric rank-2 update operation. This operator adds the combination of the outer products of two vectors to the specified triangular region of the symmetric matrix.

Mathematical expression:

```text
A = alpha * x * y^T + alpha * y * x^T + A
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsyr2 | Single-precision symmetric rank-2 update |
| aclblasCsyr2 | Single-precision complex symmetric rank-2 update, without conjugation |
| aclblasCher2 | Single-precision complex Hermitian rank-2 update |

## Operator Execution APIs

### aclblasSsyr2

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsyr2(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float *alpha, const float *x, int incx, const float *y, int incy, float *A, int lda)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies the storage format of matrix A. ACLBLAS_LOWER(122): lower triangle, ACLBLAS_UPPER(121): upper triangle, Host memory |
| n | Input | int | Number of elements in vectors x and y, and the row and column counts of matrix A. n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar alpha pointer, the scaling factor of the vector products; Atlas A2/A3 (arch22) supports Host/Device, with a Device alpha read back and synchronized on the stream bound to the handle; Ascend 950PR (arch35) supports only Host, and passing a Device pointer returns ACLBLAS_STATUS_INVALID_VALUE |
| x | Input | const float* (FP32) | Input vector, corresponding to x in the formula. FLOAT32 data type and ND data format are supported, with shape [n], Device memory |
| incx | Input | int | Memory address offset between adjacent elements of x, incx != 0, Host memory |
| y | Input | const float* (FP32) | Input vector, corresponding to y in the formula. FLOAT32 data type and ND data format are supported, with shape [n], Device memory |
| incy | Input | int | Memory address offset between adjacent elements of y, incy != 0, Host memory |
| A | Input/Output | float* (FP32) | Input/output matrix, corresponding to A in the formula. FLOAT32 data type and ND data format are supported, with shape [n, n], Device memory |
| lda | Input | int | Storage stride of the elements of each column of matrix A, lda >= max(1, n), Host memory |

#### Constraint Description

- n >= 0, with success returned directly when n==0
- The validation order of zero-dimension invocations differs by architecture: Atlas A2/A3 (arch22) still validates uplo, incx/incy, lda, and the non-nullness of alpha/x/y/A before returning; Ascend 950PR/950DT (arch35) returns directly after validating the handle and n, without validating or reading the remaining parameters when n==0, and x/y/A can be null. For consistent behavior in cross-architecture invocations, use a valid uplo, non-zero incx/incy, lda >= 1, and non-null alpha/x/y/A
- incx != 0 and incy != 0
- lda >= max(1, n)
- The operator input shapes are [n], [n], [n, n], and the output shape is [n, n]
- During the actual computation, the operator does not support ND high-dimensional operations (operations with dimensions >= 3 are not supported)
- The Host side does not perform stream synchronization, and the caller needs to manage synchronization by itself

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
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

int aclblasSsyr2Test(AclContext& ctx)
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

    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int lda = n;
    constexpr size_t vSize = n * sizeof(float);
    constexpr size_t aSize = n * n * sizeof(float);

    std::vector<float> hX = {1.0f, 2.0f};
    std::vector<float> hY = {3.0f, 4.0f};
    std::vector<float> hA(n * n, 0.0f);
    float alpha = 1.0f;

    void* rawX = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawX, vSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);

    void* rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, vSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtr(rawY, aclrtFree);

    void* rawA = nullptr;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    aclRet = aclrtMemcpy(dXPtr.get(), vSize, hX.data(), vSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dYPtr.get(), vSize, hY.data(), vSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for y failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSsyr2(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, n, &alpha,
        static_cast<const float*>(dXPtr.get()), incx, static_cast<const float*>(dYPtr.get()), incy,
        static_cast<float*>(dAPtr.get()), lda);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSsyr2 failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<float> aResult(n * n, 0.0f);
    aclRet = aclrtMemcpy(aResult.data(), aSize, dAPtr.get(), aSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            LOG_PRINT("A[%d][%d] = %f\n", i, j, aResult[j * lda + i]);
        }
    }

    LOG_PRINT("aclblasSsyr2 test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsyr2Test(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSsyr2Test failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCsyr2

#### Product Support

| Product | Support |
| --- | --- |
| Ascend 950PR / Ascend 950DT | Supported |
| Atlas A3 training products / Atlas A3 inference products | Supported |
| Atlas A2 training products / Atlas A2 inference products | Supported |

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsyr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy, aclblasComplex* A, int lda);
```

The API declaration is located in `include/cann_ops_blas.h`. The Atlas A2/A3 implementation is located in `blas/syr2/arch22/`, and the Ascend 950PR implementation is located in `blas/syr2/arch35/`.

#### Parameters and Constraints

| Parameter | Description |
| --- | --- |
| handle | Valid library handle, using `aclblasSetStream` to bind the execution stream. |
| uplo | `ACLBLAS_UPPER` or `ACLBLAS_LOWER`, updating only the corresponding triangular region; an invalid value returns `ACLBLAS_STATUS_INVALID_ENUM`. |
| n | Matrix order, `n >= 0`. |
| alpha | complex64 scalar pointer; Atlas A2/A3 supports Host/Device, and Ascend 950PR uses Host. |
| x / incx | Device read-only vector, with `incx != 0`. |
| y / incy | Device read-only vector, with `incy != 0`. |
| A / lda | Column-major Device input/output matrix, with `lda >= max(1, n)`. |

The computation formula is `A += alpha*x*y^T + alpha*y*x^T`. This API uses the ordinary transposition, without conjugating x or y; only the triangular region specified by `uplo` is read and written, with the other triangle and `lda` padding unchanged. Success is returned without accessing x, y, or A when `n=0` or `alpha=(0,0)`.

On Atlas A2/A3, the Host alpha path adds no stream synchronization; a Device alpha is read back and synchronized on the stream bound to the handle, and then the computation is dispatched. When the matrix column span exceeds the 32-bit DMA byte stride, the generic core with 64-bit addressing is used, continuing to support a legal large `lda`. On Ascend 950PR, the Host side does not synchronize the stream, the AIV optimized path is used for the contiguous layout `incx=incy=1` with `1 <= n <= 4096`, and the generic SIMT path is used for other legal layouts.

#### Invocation Example

The following example invokes `aclblasCsyr2` on Ascend 950PR, updating the upper triangle of a column-major complex matrix. `alpha` is located on the Host, and x, y, and A are located on the Device; after the invocation, the bound stream is synchronized before reading back the result. For the complete source code, see [example_csyr2.cpp](../../test/syr2/csyr2/examples/example_csyr2.cpp).

```cpp
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "acl/acl.h"
#include "cann_ops_blas.h"

namespace {
struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclblasHandle_t handle = nullptr;
    aclrtStream stream = nullptr;
    void* x = nullptr;
    void* y = nullptr;
    void* a = nullptr;
    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (void* allocation : {x, y, a}) {
            if (allocation != nullptr) {
                aclrtFree(allocation);
            }
        }
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(0);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};
} // namespace

#define CHECK(call, success) do { \
    const auto status = (call); \
    if (status != (success)) { \
        std::fprintf(stderr, "%s failed: %d\n", #call, static_cast<int>(status)); \
        return 1; \
    } \
} while (false)

int main()
{
    Resources r;
    CHECK(aclInit(nullptr), ACL_SUCCESS);
    r.initialized = true;
    CHECK(aclrtSetDevice(0), ACL_SUCCESS);
    r.deviceSet = true;
    CHECK(aclblasCreate(&r.handle), ACLBLAS_STATUS_SUCCESS);
    CHECK(aclrtCreateStream(&r.stream), ACL_SUCCESS);
    CHECK(aclblasSetStream(r.handle, r.stream), ACLBLAS_STATUS_SUCCESS);

    const aclblasComplex alpha{1.0f, 1.0f};
    const aclblasComplex x[]{{1.0f, 2.0f}, {-1.0f, 1.0f}};
    const aclblasComplex y[]{{2.0f, -1.0f}, {3.0f, 2.0f}};
    // Column-major storage, n=lda=2. Only UPPER is updated.
    aclblasComplex a[]{{1.0f, 1.0f}, {2.0f, 3.0f}, {2.0f, 3.0f}, {-1.0f, 4.0f}};
    const aclblasComplex expected[]{{3.0f, 15.0f}, {2.0f, 3.0f}, {-11.0f, 12.0f}, {-13.0f, -4.0f}};
    CHECK(aclrtMalloc(&r.x, sizeof(x), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    CHECK(aclrtMalloc(&r.y, sizeof(y), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    CHECK(aclrtMalloc(&r.a, sizeof(a), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    CHECK(aclrtMemcpy(r.x, sizeof(x), x, sizeof(x), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    CHECK(aclrtMemcpy(r.y, sizeof(y), y, sizeof(y), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    CHECK(aclrtMemcpy(r.a, sizeof(a), a, sizeof(a), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
    CHECK(aclblasCsyr2(r.handle, ACLBLAS_UPPER, 2, &alpha,
        static_cast<const aclblasComplex*>(r.x), 1, static_cast<const aclblasComplex*>(r.y), 1,
        static_cast<aclblasComplex*>(r.a), 2), ACLBLAS_STATUS_SUCCESS);
    CHECK(aclrtSynchronizeStream(r.stream), ACL_SUCCESS);
    CHECK(aclrtMemcpy(a, sizeof(a), r.a, sizeof(a), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    for (int index = 0; index < 4; ++index) {
        std::printf("A[%d,%d] = (%g,%g)\n", index % 2, index / 2, a[index].real, a[index].imag);
    }
    CHECK(std::memcmp(a, expected, sizeof(a)), 0);
    std::puts("PASS: complex symmetric UPPER update; lower element preserved");
    return 0;
}
```

Compile and run in the ops-blas root directory with the CANN environment configured:

```bash
source /usr/local/Ascend/cann/set_env.sh
# When CANN is installed in another directory, use the actual installation path instead: source ${install_path}/cann/set_env.sh
cmake -S . -B build-release -DSOC_VERSION=ascend950 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ASCEND_HOME_PATH/lib64/cmake"
cmake --build build-release --target ops_blas -j8
g++ -std=c++17 test/syr2/csyr2/examples/example_csyr2.cpp \
  -Iinclude -I"$ASCEND_HOME_PATH/include" -Lbuild-release \
  -L"$ASCEND_HOME_PATH/lib64" -Wl,-rpath,"$PWD/build-release" \
  -lops_blas -lascendcl -o build-release/example_csyr2
./build-release/example_csyr2
```

Adjust the CANN installation path according to the actual environment. The example output is as follows, with the unselected lower-triangle element `A[1,0]` remaining unchanged:

```text
A[0,0] = (3,15)
A[1,0] = (2,3)
A[0,1] = (-11,12)
A[1,1] = (-13,-4)
PASS: complex symmetric UPPER update; lower element preserved
```

### aclblasCher2

#### Product Support

| Product | Support |
| --- | --- |
| Ascend 950PR | Supported |
| Atlas A3 training products / Atlas A3 inference products | Supported |
| Atlas A2 training products / Atlas A2 inference products | Supported |

#### Function Prototype

The public declaration is located in `include/cann_ops_blas.h`, using the
`aclblasComplex` defined by `cann_ops_blas_common.h` (one FLOAT32 each for the real and imaginary parts).

```cpp
aclblasStatus_t aclblasCher2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha, const aclblasComplex* x, const int incx,
    const aclblasComplex* y, const int incy, aclblasComplex* A, const int lda);
```

Computes `A = A + alpha*x*y^H + conj(alpha)*y*x^H`, with the matrix in column-major order.

#### Parameter Description

| Parameter | Direction and Location | Constraint |
| --- | --- | --- |
| handle | Input, Host | Valid handle, using the stream bound by `aclblasSetStream` |
| uplo | Input, Host | `ACLBLAS_UPPER` or `ACLBLAS_LOWER` |
| n | Input, Host | `n >= 0`, the matrix order and vector logical length |
| alpha | Input, Host | Non-null, pointing to a complex64 scalar, read directly on the Host |
| x | Input, Device, read-only | complex64, with a physical length of at least `1+(n-1)*abs(incx)` |
| incx | Input, Host | Non-zero complex element stride, supporting negative strides |
| y | Input, Device, read-only | complex64, with a physical length of at least `1+(n-1)*abs(incy)` |
| incy | Input, Host | Non-zero complex element stride, supporting negative strides |
| A | Input/Output, Device | complex64, `lda*n`, updating the specified triangle in place |
| lda | Input, Host | `lda >= max(1,n)`, the number of complex elements per column |

#### Semantics and Constraints

- Only the triangle specified by `uplo` is referenced and updated; the other triangle and `lda` padding remain unchanged.
- A non-null update ignores the original diagonal imaginary parts and sets the result imaginary parts to zero. The input specified triangle represents a Hermitian matrix.
- For a negative stride, the base address of the allocation region is passed in, with logical element `i` located at `(n-1-i)*abs(inc)`.
- Structural parameters are checked first, and then `n=0` or `alpha=(0,0)` is handled: SUCCESS is returned without accessing x/y/A, and these three pointers can be null.
- x/y/A must be non-null in non-no-op cases. A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`,
  an invalid uplo returns `ACLBLAS_STATUS_INVALID_ENUM`, and other invalid structural parameters or null data pointers return `ACLBLAS_STATUS_INVALID_VALUE`.
- Arch35 checks `n<0` first, and then `uplo`: when both are invalid, `ACLBLAS_STATUS_INVALID_VALUE` is returned; with `n>=0`, an invalid `uplo` returns `ACLBLAS_STATUS_INVALID_ENUM` (including `n=0`). These checks precede the no-op quick return.
- Consistent with the accompanying task CSV, an `INT_MIN` stride returns INVALID_VALUE, avoiding an unrepresentable int absolute value.
- The Host does not synchronize the stream; the caller synchronizes before reading back the result. There is no device alpha pointer mode or CPU fallback.
- The Ascend C kernel direct-invocation implementation is located in `arch35/cher2_*`. The AIV SoA path is used for contiguous vectors with n=256~4096,
  and the SIMT path is used for other sizes and strides, with indices computed in 64 bits, without allocating an external workspace.
- x/y/A only need to satisfy the 4-byte natural alignment of `aclblasComplex`. SIMT uses
  `float2` loads only when both x/y are 8-byte aligned, otherwise reads per `float`; A is always read and written as scalars.

#### Testing and Invocation

For the complete API invocation, Netlib CBLAS 3.10.0 golden, and performance reproduction descriptions, see
[aclblasCher2 Self-Test Description](../../test/syr2/cher2/README_en.md).

```cpp
aclblasComplex alpha{1.0f, 0.0f};
// dx/dy/dA are Device pointers, with lengths >= n, n, and lda*n respectively.
aclblasStatus_t status = aclblasCher2(handle, ACLBLAS_UPPER, n,
    &alpha, dx, 1, dy, 1, dA, lda);
// Synchronize the stream bound to the handle before reading dA.
```

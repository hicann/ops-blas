# Spmv Operator

## Operator Overview

The Spmv (Symmetric Packed Matrix-Vector Multiplication) operator implements the multiplication of a symmetric packed matrix and a vector. This operator is optimized for the storage characteristics of symmetric matrices, adopting a compressed storage format to save memory space and efficiently completing the matrix-vector multiplication-accumulation.

Mathematical expression:

```text
y = alpha * A * x + beta * y
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSspmv | Single-precision floating-point symmetric packed matrix-vector multiplication |
| aclblasChpmv | Single-precision complex Hermitian packed matrix-vector multiplication |

## Operator Execution APIs

### aclblasSspmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSspmv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float* alpha, const float* AP, const float* x, int incx, const float* beta, float* y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), Host memory |
| n | Input | int | Order of the square matrix; Ascend 950 (Arch35) requires n >= 0, while Atlas A2/A3 (Arch22) returns success directly for n <= 0 with a valid uplo and a non-null handle, Host memory |
| alpha | Input | const float* (FP32) | Pointer to scalar alpha, Host memory |
| AP | Input | const float* (FP32) | Symmetric packed matrix, with a total of n(n+1)/2 elements, Device memory |
| x | Input | const float* (FP32) | Input vector, with n elements, Device memory |
| incx | Input | int | Stride of x, incx != 0 (can be positive or negative), Host memory |
| beta | Input | const float* (FP32) | Pointer to scalar beta, Host memory |
| y | Input/Output | float* (FP32) | Input/output vector, with n elements, Device memory |
| incy | Input | int | Stride of y, incy != 0 (can be positive or negative), Host memory |

#### Constraint Description

- Ascend 950PR / Ascend 950DT (Arch35): ACLBLAS_STATUS_INVALID_VALUE is returned when n < 0, and ACLBLAS_STATUS_SUCCESS is returned directly when n == 0.
- Atlas A2 / Atlas A3 (Arch22): when uplo is valid and the handle is non-null, ACLBLAS_STATUS_SUCCESS is returned directly for n <= 0; when n > 0, incx, incy, and other pointer parameters are validated.
- When n > 0, incx != 0 and incy != 0.
- When n > 0, alpha, beta, AP, x, and y must all be non-null pointers; ACLBLAS_STATUS_INVALID_VALUE is returned if any is null. This requirement is not exempted by the value of alpha or beta being 0.
- When n > 0 and the handle is valid, uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; other values return ACLBLAS_STATUS_INVALID_VALUE.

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

int aclblasSspmvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t apSize = n * (n + 1) / 2 * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t ySize = n * sizeof(float);
    float alpha = 1.0f;
    float beta = 1.0f;

    float hAP[n * (n + 1) / 2] = {1.0f, 2.0f, 5.0f, 3.0f, 6.0f, 9.0f};
    float hX[n] = {1.0f, 2.0f, 3.0f};
    float hY[n] = {10.0f, 20.0f, 30.0f};

    void *rawAP = nullptr;
    auto aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dAP.get(), apSize, hAP, apSize, ACL_MEMCPY_HOST_TO_DEVICE);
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

    blasRet = aclblasSspmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n, &alpha,
        static_cast<float*>(dAP.get()), static_cast<float*>(dX.get()), incx, &beta,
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

    ret = aclblasSspmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasChpmv

Computes the multiplication-accumulation of a single-precision complex Hermitian packed matrix and a vector: `y = alpha * A * x + beta * y`.

#### Product Support

| Product | Support |
|------|----------|
| Ascend 950PR | Supported |
| Ascend 950DT | Supported |
| Atlas A3 training products / Atlas A3 inference products | Supported |
| Atlas A2 training products / Atlas A2 inference products | Supported |

#### Function Prototype

```cpp
aclblasStatus_t aclblasChpmv(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const aclblasComplex* alpha, const aclblasComplex* AP, const aclblasComplex* x, int incx, const aclblasComplex* beta, aclblasComplex* y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER or ACLBLAS_LOWER, specifying the packed-stored triangle, Host memory |
| n | Input | int | Order of the square matrix, n >= 0, Host memory |
| alpha | Input | const aclblasComplex* (complex64) | Pointer to the complex scalar alpha; A2/A3 supports Host or Device memory, and 950 supports Host memory |
| AP | Input | const aclblasComplex* (complex64) | Triangle matrix stored in column-compressed format, with a total of n(n+1)/2 elements, Device memory, read-only |
| x | Input | const aclblasComplex* (complex64) | Input vector, with a logical length of n, Device memory, read-only |
| incx | Input | int | Non-zero stride of x, which can be positive or negative, Host memory |
| beta | Input | const aclblasComplex* (complex64) | Pointer to the complex scalar beta; A2/A3 supports Host or Device memory, and 950 supports Host memory |
| y | Input/Output | aclblasComplex* (complex64) | Vector with a logical length of n, updated in place, Device memory |
| incy | Input | int | Non-zero stride of y, which can be positive or negative, Host memory |

#### Constraint Description

- AP stores the UPPER or LOWER triangle continuously by column, with no leading dimension parameter; the other half of the matrix is determined by conjugate symmetry, and only the real parts of diagonal elements are used.
- The vector storage length is at least `1+(n-1)*abs(inc)` (n > 0); for a negative stride, the passed-in address is still the start of the allocation. When computing the capacity, promote the stride to 64 bits before taking the absolute value.
- A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`, and a negative n returns `ACLBLAS_STATUS_INVALID_VALUE`. A2/A3 also checks uplo, non-zero strides, and the non-nullness of alpha/beta before returning success for n=0; 950 returns success directly for n=0 after checking the handle and n.
- When n > 0, an invalid uplo returns `ACLBLAS_STATUS_INVALID_ENUM`; a zero incx/incy or alpha/beta/AP/x/y being null returns `ACLBLAS_STATUS_INVALID_VALUE`.
- alpha=0 still requires the preceding pointers to be non-null; the computation path does not read AP/x. The old y is not read when beta=0.
- The invocation is executed asynchronously on the stream bound to the handle. A2/A3 supports Host/Device scalars and mixed locations, with Device scalars read by the kernel on that stream; the alpha/beta of 950 must reside in Host memory. AP, x, and y should use mutually non-overlapping storage regions. A2/A3 does not require an extra GM workspace.

#### Self-Test

For the build, accuracy, and performance test steps of Atlas A2/A3, see [Chpmv Test Description](../../test/spmv/chpmv/README_en.md).

On Ascend 950PR with CANN 9.1.0, Netlib BLAS/CBLAS 3.10.0 is used as the numerical reference. Execute in the repository root directory, replacing the reference library path with the actual path on the local machine:

```bash
source /usr/local/Ascend/cann/set_env.sh
# When CANN is installed in another directory, use the actual installation path instead: source ${install_path}/cann/set_env.sh
export CHPMV_NETLIB_CBLAS=/absolute/path/netlib-build/lib/libcblas.so.3.10.0
export CHPMV_NETLIB_BLAS=/absolute/path/netlib-build/lib/libblas.so.3.10.0
export BLAS_DEVICE_ID=0
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=chpmv \
  -DREFBLAS_INCLUDE_DIR=/absolute/path/netlib-build/include \
  -DREFBLAS_LIB="$CHPMV_NETLIB_CBLAS" -DREFLAPACK_LIB:FILEPATH=
cmake --build build --target chpmv_test -j8
python3 test/spmv/chpmv/run_self_test.py --binary build/test/spmv/chpmv/chpmv_test --output ../chpmv_self_test
```

The output directory must not yet exist. `run_self_test.py` checks that all 1200 items of the original CSV (including 200 performance shapes) are registered, and executes all 2504 fixed, original, and supplementary tests; it verifies the XML, the complete real/imaginary comparison records, and the failures and skips item by item, outputting `summary.json`, `precision.jsonl`, and raw logs. Performance shapes here are only verified for accuracy, and do not replace formal performance timing.

Memory checking uses an independent Debug build, explicitly specifying `-O0`. In the current CANN 9.1.0 / mssanitizer 26.1.0 environment, running exceptions occur when the optimized build is combined with instrumentation, so the normal build cannot be used directly for this check. The check artifacts use the same source code and reference library, for mssanitizer use only, and not for performance timing:

```bash
cmake -S . -B ../chpmv_memcheck_build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=chpmv \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_ASC_FLAGS_DEBUG="-O0 -g" \
  -DCANN_3RD_LIB_PATH="$PWD/build/third_party" -DCMAKE_ASC_FLAGS="-g --cce-enable-sanitizer" \
  -DREFBLAS_INCLUDE_DIR=/absolute/path/netlib-build/include \
  -DREFBLAS_LIB="$CHPMV_NETLIB_CBLAS" -DREFLAPACK_LIB:FILEPATH=
cmake --build ../chpmv_memcheck_build --target chpmv_test -j8
python3 test/spmv/chpmv/run_memcheck.py --binary ../chpmv_memcheck_build/test/spmv/chpmv/chpmv_test --output ../chpmv_memcheck
```

`run_memcheck.py` uses `mssanitizer --tool=memcheck --leak-check=yes` to check the contract and success path in separate processes, covering UPPER/LOWER, contiguous and negative strides, the SIMT/SIMD dispatch boundaries, and UB staging reuse. The actually executed list is verified for each group; the success path must also have the expected number of `chpmv_kernel` launches and the corresponding `No error detected.` records. Missing tools, timeouts, diagnostic errors, missed tests, or missing kernel records all return a non-zero status and are recorded in `summary.json`, and cannot be regarded as passing.

#### Invocation Example

The example uses RAII to manage resources. For the detailed compilation and running methods, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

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

int aclblasChpmvTest(AclContext& ctx)
{
    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t apSize = n * (n + 1) / 2 * sizeof(aclblasComplex);
    constexpr size_t xSize = n * sizeof(aclblasComplex);
    constexpr size_t ySize = n * sizeof(aclblasComplex);
    aclblasComplex alpha{1.0f, 0.0f};
    aclblasComplex beta{0.0f, 0.0f};

    aclblasComplex hAP[n * (n + 1) / 2] = {{2.0f, 0.0f}, {1.0f, 2.0f}, {3.0f, 0.0f}};
    aclblasComplex hX[n] = {{1.0f, 1.0f}, {2.0f, -1.0f}};
    aclblasComplex hY[n] = {};

    void *rawAP = nullptr;
    auto aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dAP.get(), apSize, hAP, apSize, ACL_MEMCPY_HOST_TO_DEVICE);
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

    blasRet = aclblasChpmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n, &alpha,
        static_cast<aclblasComplex*>(dAP.get()), static_cast<aclblasComplex*>(dX.get()), incx, &beta,
        static_cast<aclblasComplex*>(dY.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, ySize, dY.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    CHECK_RET(hY[0].real == 6.0f && hY[0].imag == 5.0f &&
              hY[1].real == 9.0f && hY[1].imag == -4.0f, return 1);
    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasChpmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

- The behavior of the `INT_MIN` stride differs by product: Atlas A2/A3 (Arch22) returns `ACLBLAS_STATUS_INVALID_VALUE` when n > 0, uplo is valid, and the other parameters are valid, and incx or incy equals `INT_MIN`; Ascend 950PR/950DT (Arch35) returns success when n=1 and incx=incy=`INT_MIN`. Cross-product code should avoid using `INT_MIN`.

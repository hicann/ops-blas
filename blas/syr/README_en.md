# Syr Operator

## Operator Overview

syr (Symmetric Rank-1 Update) implements the rank-1 update of a symmetric matrix. For `aclblasSsyr` and `aclblasCsyr`, this operator adds `alpha * x * x^T` to the specified triangular region of the symmetric matrix A; `aclblasCher` is a Hermitian rank-1 update using the conjugate transpose, with the formula in the API description below.

Mathematical expression (`aclblasSsyr` / `aclblasCsyr`):

```text
A := alpha * x * x^T + A
```

`aclblasCher` uses the Hermitian formula `A := alpha * x * x^H + A`, where `x^H` is the conjugate transpose; for its detailed description, see the `aclblasCher` API section below.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsyr | Single-precision symmetric rank-1 update |
| aclblasCsyr | Single-precision complex symmetric rank-1 update (no conjugation) |
| aclblasCher | Single-precision complex Hermitian rank-1 update (arch35 / Ascend 950PR) |

## Operator Execution APIs

### aclblasSsyr

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsyr(aclblasHandle_t handle, aclblasFillMode_t uplo, const int n, const float* alpha, const float* x, const int incx, float* A, const int lda)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), specifying the triangular region to update, Host memory |
| n | Input | int | Matrix order, n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier pointer, Host/Device memory |
| x | Input | const float* (FP32) | Input vector pointer, of length at least 1 + (n-1) * abs(incx), Device memory |
| incx | Input | int | Element stride within x, incx != 0, Host memory |
| A | Input/Output | float* (FP32) | Symmetric matrix pointer, with dimensions (lda, n), Device memory |
| lda | Input | int | Leading dimension of A, lda >= max(1, n), Host memory |

#### Constraint Description

- n >= 0
- incx != 0
- lda >= max(1, n)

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

int aclblasSsyrTest(AclContext& ctx)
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
    constexpr int lda = n;
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t aSize = n * n * sizeof(float);

    std::vector<float> hX = {1.0f, 2.0f};
    std::vector<float> hA(n * n, 0.0f);
    float alpha = 1.0f;

    void* rawX = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);

    void* rawA = nullptr;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    aclRet = aclrtMemcpy(dXPtr.get(), xSize, hX.data(), xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSsyr(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, n, &alpha,
        static_cast<const float*>(dXPtr.get()), incx, static_cast<float*>(dAPtr.get()), lda);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSsyr failed. ERROR: %d\n", blasRet);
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

    LOG_PRINT("aclblasSsyr test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsyrTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSsyrTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCsyr

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35 implementation)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsyr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha, const aclblasComplex* x, const int incx,
    aclblasComplex* A, const int lda);
```

Benchmarked against cuBLAS `cublasCsyr`, computing the single-precision complex (COMPLEX64) symmetric rank-1 update:

```text
A := alpha * x * x^T + A
```

where `x^T` is the ordinary transposition (**no conjugation**, distinguishing from the `x^H` of the Hermitian rank-1 update `aclblasCher`); alpha is a complex scalar. A is a symmetric (non-Hermitian) complex matrix, stored in column-major order, with only the triangular region specified by `uplo` referenced and updated, and the other triangle neither read nor written; diagonal elements are ordinary complex elements, with their imaginary parts neither assumed nor zeroed.

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), specifying the referenced/updated triangular region, Host memory |
| n | Input | int | Matrix order, n >= 0, Host memory; n = 0 or alpha = (0,0) is a valid quick return |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar multiplier pointer, Host/Device memory |
| x | Input | const aclblasComplex* (COMPLEX64) | Input complex vector pointer, with a logical length of n and a physical length of at least 1 + (n-1) * abs(incx), Device memory |
| incx | Input | int | Element stride within x (in units of complex elements), incx != 0, which can be positive or negative (negative strides are traversed in reverse per the Netlib ssyr semantics), Host memory |
| A | Input/Output | aclblasComplex* (COMPLEX64) | Symmetric complex matrix pointer, with dimensions (lda, n), column-major, updated in place, Device memory |
| lda | Input | int | Leading dimension of A, lda >= max(1, n), Host memory |

#### Constraint Description

API-level constraints (consistent between the arch22 and arch35 implementations):

- Executes `A := alpha * x * x^T + A`, where `x^T` is the ordinary transposition without conjugation; only the triangular region specified by `uplo` (including the diagonal) is referenced and updated, with the other triangular region and padding rows unchanged; diagonal elements are computed as ordinary complex numbers, with their imaginary parts not forcibly zeroed
- n >= 0, incx != 0, and lda >= max(1, n)
- Success is returned directly when the handle is valid and n = 0; when n > 0, uplo, lda, incx, and the alpha pointer are checked first, and after the checks pass, success is returned without updating A if alpha = (0, 0); x and A must not be null pointers when n > 0 and alpha != (0, 0)
- alpha supports Host/Device pointer input: a Device pointer is read back through internal D2H, and a Host pointer is read directly

Implementation differences:

- arch22 (Atlas A2/A3): supports n <= 4864 under the single-core UB capacity constraint; lda and |incx| must satisfy the element-level span constraints: (n-1)·lda + n (A) and (n-1)·|incx| + 1 (x) must both be ≤ 2^31, with `ACLBLAS_STATUS_INVALID_VALUE` returned when exceeded (the n = 0 quick return is unaffected)
- arch35 (Ascend 950PR/DT): no fixed n upper limit (4096 is a tuning parameter, not an API size limit); `aclblasComplex` is naturally 4-byte aligned, and the float2 fast path is taken when x/A satisfy 8-byte alignment, otherwise the scalar GM path is taken (including independent x/A offset regression); complex multiplication is rounded per product with independently rounded `__fma` code, ensuring that the Inf/NaN classification of large-number overflow is consistent with the CPU golden (the zero-product terms of unit alpha are retained, avoiding changing the NaN propagation after omitting `0*Inf`)

#### Execution Model Description (arch22 synchronous API)

**The arch22 implementation is a synchronous API**: `aclblasCsyr` internally completes `aclrtSynchronizeStream` before returning, and this update has been fully written into A upon return. This differs from the asynchronous contract of regular cuBLAS/aclBLAS operators, "only enqueuing, with the caller synchronizing by itself"—the caller neither needs to nor can rely on the asynchronous queuing behavior of this API on arch22; callers requiring pipeline parallelism should organize multiple streams at a higher level. The arch35 implementation uses regular asynchronous enqueuing semantics, with the caller calling `aclrtSynchronizeStream` on demand.

Cause: the arch22 implementation uses a host-side pre-built x interleaved mirror and a staging scheme uploaded per invocation, and the kernel completes the in-place update with atomic accumulation writes (SetAtomicAdd); on the current driver generation, stream synchronization cannot reliably wait for in-flight atomic writes, so the implementation uses the per-invocation device memory allocation/release as the drain point, and explicitly synchronizes the stream before returning, to ensure the strict correctness of the staging buffer lifecycle and update visibility.

Mid-term direction: reuse of a per-stream staging buffer pool; after de-atomicization of the kernel, the forced synchronization is removed, returning the API to the enqueue-only asynchronous contract.

#### Return Values

- `ACLBLAS_STATUS_SUCCESS`: success
- `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`: handle is a null pointer
- `ACLBLAS_STATUS_INVALID_ENUM`: an invalid uplo value
- `ACLBLAS_STATUS_INVALID_VALUE`: n < 0, incx = 0, lda < max(1, n), alpha/x/A being null pointers (when n > 0 and alpha ≠ (0,0)), n exceeding the implementation support limit (arch22: n > 4864), or the element-level span exceeding the bound (arch22)

#### Scheduling Configuration Description (arch35)

The Host uses `GetAivCoreCount()` to query the number of AIV (vector core) of the current device, and the actually launched
block count is `min(n, number of AIV cores)`. `CSYR_TUNED_AIV_BLOCKS = 56` indicates the 56 AIV blocks targeted by the existing
Ascend 950PR optimized configuration, and is not the fixed core count of all supported devices.
The fixed-stride specialization is selected only when the actual launch configuration is 56 blocks, each with 1024 SIMT threads; other configurations traverse with the runtime block/thread counts.

The 64 × 64 triangular tiling divides the 1024 threads into 64 row lanes and 16 column lanes, with each column lane
traversing by a stride of 16 columns. This path is enabled only when there is a non-zero Host alpha, `incx = 1`, 8-byte alignment,
`1024 < n <= 4096`, `lda <= 4096`, and the preceding launch configuration is satisfied.
In other cases, the cyclic-column or scalar GM path is selected according to the stride, alignment, and matrix size. The 512/1024-thread policies and
the 4096-order fast path upper limit are tuning parameters, not API size limits; data is accessed directly in GM,
and there is no UB buffer allocation of the corresponding size.

#### Invocation Example

```cpp
#include <cstdio>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "cann_ops_blas.h"

// Precondition: aclInit / aclrtSetDevice / aclblasCreate / aclblasSetStream have been completed
aclblasStatus_t CsyrExample(aclblasHandle_t handle, aclrtStream stream)
{
    constexpr int n = 4;
    constexpr int lda = n;
    std::vector<aclblasComplex> hX(n, {1.0f, 1.0f});
    std::vector<aclblasComplex> hA(n * lda, {0.0f, 0.0f});
    aclblasComplex alpha = {1.0f, 0.0f};
    const size_t xBytes = hX.size() * sizeof(aclblasComplex);
    const size_t aBytes = hA.size() * sizeof(aclblasComplex);

    // Device memory is managed by unique_ptr RAII (with deleter aclrtFree): released at destruction,
    // with zero leakage on any error return path, equivalent to manual aclrtFree at each location.
    void* rawX = nullptr;
    aclError aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "aclrtMalloc for x failed. ERROR: %d\n", static_cast<int>(aclRet));
        return ACLBLAS_STATUS_ALLOC_FAILED;
    }
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);
    auto* dX = static_cast<aclblasComplex*>(rawX);

    void* rawA = nullptr;
    aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "aclrtMalloc for A failed. ERROR: %d\n", static_cast<int>(aclRet));
        return ACLBLAS_STATUS_ALLOC_FAILED;  // dX is released by the destructor of dXPtr
    }
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);
    auto* dA = static_cast<aclblasComplex*>(rawA);

    aclRet = aclrtMemcpy(dX, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "aclrtMemcpy H2D for x failed. ERROR: %d\n", static_cast<int>(aclRet));
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclRet = aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "aclrtMemcpy H2D for A failed. ERROR: %d\n", static_cast<int>(aclRet));
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }

    const aclblasStatus_t blasRet = aclblasCsyr(handle, ACLBLAS_UPPER, n, &alpha, dX, 1, dA, lda);
    if (blasRet != ACLBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "aclblasCsyr failed. STATUS: %d\n", static_cast<int>(blasRet));
        return blasRet;
    }
    aclRet = aclrtSynchronizeStream(stream);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "aclrtSynchronizeStream failed. ERROR: %d\n", static_cast<int>(aclRet));
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }
    aclRet = aclrtMemcpy(hA.data(), aBytes, dA, aBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (aclRet != ACL_SUCCESS) {
        fprintf(stderr, "aclrtMemcpy D2H failed. ERROR: %d\n", static_cast<int>(aclRet));
        return ACLBLAS_STATUS_INTERNAL_ERROR;
    }

    return ACLBLAS_STATUS_SUCCESS;  // dX/dA are released by the destructors of dXPtr/dAPtr
}
```

The RAII management of `std::unique_ptr` (with deleter `aclrtFree`) in the example is fully equivalent to manual `aclrtFree` at each location: each error return path automatically releases the applied device memory, and the success path releases uniformly when the function returns.

#### Test Description

Tests follow the [ST Development Guide](../../docs/en/develop/st_develop_guide.md), with the directory being
`test/syr/csyr/`. Parameter parsing and the CPU golden are located in the API directory (shared by the arch22 and arch35 ST),
with the NPU wrapper, GTest cases, and the same-named CSVs located in `arch22/` and `arch35/` respectively,
using the common `BlasTest`, data generation, and accuracy verification frameworks.

On a device with the CANN environment configured, run from the repository root directory (taking Atlas A2/A3 as an example):

```bash
bash build.sh --ops=csyr --soc=ascend910B3 --run
```

The arch22 tests cover the upper and lower triangles, positive and negative strides, parameter validation, Host/Device alpha, special floating-point values,
quick returns, G3 unreferenced region snapshot assertions, and performance cases; the arch35 tests cover the upper and lower triangles, positive and negative strides,
parameter validation, Host/Device alpha, special floating-point values, 4-byte address alignment, and the checks that the input vector, the other
triangular region, and the padding are not modified.

#### Optional Environment Switches (arch22 production code, disabled by default)

`blas/syr/arch22/csyr_host.cpp` embeds the following tuning/debug switches (read via `std::getenv`, following the automatically derived behavior when
unset by default). The registration rule aligns with the environment switch table of `test/trmm/ctrmm/README.md`.

| Variable | Purpose | Values and Risks |
| --- | --- | --- |
| `CSYR_BATCH_COLS` | Overrides the automatically derived per-core column batchCols (for UB batched scanning/debugging) | Takes effect for positive integers; internally converged to the upper limit of the UB budget of the current layout, taking the upper limit when exceeded |
| `CSYR_FORCE_CORES` | Overrides the core count policy tiered by shape | Takes effect within `[1, platform AIV core count]`, ignored when out of range; forcibly deviating from the tiering may noticeably regress performance |
| `CSYR_DBG_MODE` | Selects the kernel debug scheduling mode (1~7, such as the V-only attribution mode) | 1~7 take effect, others are ignored; **changes the kernel execution path (some modes do not write back results), for diagnosis only, and must not be enabled in production environments** |

### aclblasCher

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

#### Function Prototype

```cpp
aclblasStatus_t aclblasCher(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const float* alpha, const aclblasComplex* x, const int incx,
    aclblasComplex* A, const int lda);
```

Benchmarked against cuBLAS `cublasCher` / Netlib `cher`, computing the single-precision complex Hermitian rank-1 update:

```text
A := alpha * x * x^H + A
```

where `alpha` is a real-valued float; `x` and `A` are COMPLEX64; only the triangular region specified by `uplo` is referenced and updated; the diagonal imaginary parts are set to 0 after the update.

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Library context handle, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER / ACLBLAS_LOWER |
| n | Input | int | Matrix order, n >= 0 |
| alpha | Input | const float* | Real-valued scalar, Host or Device pointer; the Device path is read asynchronously by the kernel (consistent with Csyr); nullptr is invalid; see the constraints below for the zero-value behavior |
| x | Input | const aclblasComplex* | Complex vector, Device memory |
| incx | Input | int | Stride, incx != 0, supporting negative strides; `INT_MIN` is invalid |
| A | Input/Output | aclblasComplex* | Hermitian matrix, Device memory, column-major |
| lda | Input | int | Leading dimension, lda >= max(1, n) |

#### Constraint Description

- `n == 0`: a valid quick return, without updating A
- `alpha` is a Host pointer with the value `0.0`: quick return after the parameter validation passes, without updating A
- When `alpha` is a Device pointer and both `x` and `A` are non-null, the kernel asynchronously reads `alpha` and executes the update; this path does not guarantee a zero-value quick return. If `x` contains NaN/Inf, IEEE operations may write NaN into the specified triangular region, with the diagonal imaginary parts set to 0 after the update. If `x` or `A` is null, the Host side reads the Device `alpha` to determine whether to quick-return
- An invalid `uplo` returns `ACLBLAS_STATUS_INVALID_ENUM`
- `incx == 0` or `incx == INT_MIN` returns `ACLBLAS_STATUS_INVALID_VALUE`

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

int aclblasCherTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<void, aclblasStatus_t (*)(void*)> handlePtr(rawHandle, aclblasDestroy);
    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int lda = n;
    constexpr size_t xBytes = n * sizeof(aclblasComplex);
    constexpr size_t aBytes = static_cast<size_t>(lda) * n * sizeof(aclblasComplex);
    std::vector<aclblasComplex> hX = {{1.0f, 2.0f}, {3.0f, -1.0f}};
    std::vector<aclblasComplex> hA(static_cast<size_t>(lda) * n, {0.0f, 0.0f});
    float alpha = 1.0f;

    void* rawX = nullptr;
    void* rawA = nullptr;
    aclError aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);
    aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    aclRet = aclrtMemcpy(dXPtr.get(), xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dAPtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy A failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCher(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, n, &alpha,
        static_cast<const aclblasComplex*>(dXPtr.get()), incx, static_cast<aclblasComplex*>(dAPtr.get()), lda);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCher failed. ERROR: %d\n", blasRet);
              return blasRet);
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);
    return ACLBLAS_STATUS_SUCCESS;
}
```

#### Build and Self-Test

```bash
bash build.sh --ops=cher --soc=ascend950 --run
```

Test directory: `test/syr/cher/` (CSV + GTest; the golden is the hand-written CPU reference implementation `ComputeGoldenCher`, including negative `incx`).

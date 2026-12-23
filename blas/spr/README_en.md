# Spr Operator

## Operator Overview

spr (Symmetric Packed Rank-1 Update) implements the rank-1 update of a symmetric matrix in packed format. This operator adds `alpha * x * x^T` to the specified triangular region of the packed symmetric matrix.

Mathematical expression:

```text
A := alpha * x * x^T + A
```

- `x` is an n-element float32 vector, `alpha` is a float32 scalar, and `A` is an n×n symmetric real-valued matrix.
- **Packed Storage**: A is stored as the one-dimensional array `ap`, of length `n*(n+1)/2`, stacking the columns of the triangle specified by `uplo` (including the diagonal) in **column-major order**, with **no leading dimension lda and no beta**. Only the triangle specified by `uplo` is referenced and updated, and the other triangle is not stored in ap, being implied by the symmetry A = A^T. Do not confuse it with the full-storage same-family operator `aclblasSsyr` (with lda, where A is an n×n two-dimensional array).
- 0-based index mapping: for UPPER, A(i,j) (i ≤ j) → `ap[j*(j+1)/2 + i]`; for LOWER, A(i,j) (j ≤ i) → `ap[j*(2n-j+1)/2 + (i-j)]`.
- `n = 0` or `alpha = 0` is a valid no-op (quick return, with ap unchanged, and the content of x not read when alpha=0).
- Negative strides are supported (traversed in reverse from the tail of x per the Netlib `sspr` semantics); when n > 0, incx must be non-zero and cannot be `INT_MIN`. When n = 0, the call quickly returns before the incx validation.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSspr | Single-precision symmetric packed rank-1 update |

## Operator Execution APIs

### aclblasSspr

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

> The arch22 implementation depends on CANN 9.1.0; the API declaration is located in the repository `include/cann_ops_blas.h`, shared by all product lines, with no product-private parallel API.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSspr(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float *alpha, const float *x, int incx, float *ap)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory; `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned when it is nullptr |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), specifying the referenced/updated triangular region, Host memory; Arch22 returns `ACLBLAS_STATUS_INVALID_ENUM` for an invalid value, and Arch35 returns `ACLBLAS_STATUS_INVALID_VALUE` |
| n | Input | int | Matrix order, n >= 0, Host memory; n=0 is a valid no-op (quick return), and n<0 returns `ACLBLAS_STATUS_INVALID_VALUE` |
| alpha | Input | const float* (FP32) | Real-valued scalar multiplier pointer; `ACLBLAS_STATUS_INVALID_VALUE` is returned when it is nullptr; alpha=0 is a valid no-op (x is not read, and ap is unchanged). The memory location differs by arch: arch22 supports only Host memory (dereferenced directly); arch35 supports Host/Device memory (a Host pointer is read directly, and a Device pointer is read back through internal D2H, consistent with the hpr rule) |
| x | Input | const float* (FP32) | Input vector pointer, read-only, ND layout, with a logical length of n and a physical length of at least 1 + (n-1) * abs(incx), Device memory; `ACLBLAS_STATUS_INVALID_VALUE` is returned when it is nullptr with n>0 and alpha!=0 (x is not validated or referenced when alpha=0) |
| incx | Input | int | Element stride within x, Host memory; when n>0, incx cannot be 0 or `INT_MIN` (otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned); other negative strides (reverse traversal) are supported |
| ap | Input/Output | float* (FP32) | Packed symmetric matrix pointer, a one-dimensional array of length n*(n+1)/2, stacking the uplo triangle (including the diagonal) in column-major order, with the old value as input and the output overwritten in place, Device memory; `ACLBLAS_STATUS_INVALID_VALUE` is returned when it is nullptr with n>0 and alpha!=0 (ap is not validated or referenced when alpha=0) |

Return value `aclblasStatus_t`: `ACLBLAS_STATUS_SUCCESS` (including the valid no-ops of n=0 / alpha=0), `ACLBLAS_STATUS_INVALID_VALUE` (n<0, or incx=0 or `INT_MIN` when n>0, or alpha being nullptr, or x or ap being nullptr when alpha!=0 and n>0, as well as an invalid uplo of Arch35), `ACLBLAS_STATUS_INVALID_ENUM` (an invalid uplo of Arch22), and `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` (handle being nullptr). Validation order: handle → n<0 → n=0 → uplo enumeration and incx validation (including `INT_MIN`) → alpha null check and value → alpha=0 quick return (no pointer validation) → validation of the x/ap pointers when alpha!=0.

#### Constraint Description

- n >= 0
- When n > 0, incx != 0 and incx != `INT_MIN`; when n = 0, the call quickly returns before the stride validation
- The alpha pointer cannot be nullptr; when alpha=0, the function returns successfully with a quick return before the x/ap null checks, without validating or referencing x/ap (a valid ap remains unchanged, and NaN/Inf in x does not affect the result); the x / ap pointers cannot be nullptr when alpha!=0 and n>0
- Negative incx semantics (Netlib `sspr`): logical element x(i) (0-based) is taken from `x[(n-1-i)*|incx|]`, and the physical length of x is ≥ 1+(n-1)×|incx|
- Only FLOAT32 is supported for the data type; both x and ap are ND contiguous layouts; n / incx are runtime inputs (dynamic shape compilation is not required)
- When a Device `alpha` is used on Arch35, the scalar D2H read-back is first performed on the handle stream and that stream is synchronized; the Host invocation waits for the previous stream work and the scalar read-back to complete. The SSPR kernel with a non-zero alpha is asynchronously dispatched after this synchronization, and a successful invocation return does not mean that `ap` has been updated; the handle stream must still be synchronized before reading back or releasing `x` or `ap`. A Host `alpha` is read directly, without triggering this scalar synchronization.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cmath>
#include <cstdio>
#include <cstring>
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
    void operator()(void *ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct AclblasHandleDeleter {
    void operator()(void *handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(static_cast<aclblasHandle_t>(handle));
        }
    }
};

// Packed index (0-based): UPPER: ap[j*(j+1)/2+i]; LOWER: ap[j*(2n-j+1)/2+(i-j)]
static inline size_t PackedIndex(aclblasFillMode_t uplo, int n, int i, int j)
{
    if (uplo == ACLBLAS_UPPER) {
        return static_cast<size_t>(j) * (j + 1) / 2 + i;
    }
    return static_cast<size_t>(j) * (2 * n - j + 1) / 2 + (i - j);
}

// Single case: device memory preparation -> aclblasSspr -> synchronization -> result verification (CPU golden comparison)
// Case coverage: UPPER / LOWER, positive stride / negative stride / unit stride
struct SsprCase {
    const char *name;
    aclblasFillMode_t uplo;
    int n;
    int incx;
    float alpha;
};

int RunSsprCase(AclContext &ctx, aclblasHandle_t handle, const SsprCase &c)
{
    const size_t apLen = static_cast<size_t>(c.n) * (c.n + 1) / 2;
    const size_t apBytes = apLen * sizeof(float);
    const size_t xPhysLen = 1 + static_cast<size_t>(c.n - 1) * static_cast<size_t>(std::abs(c.incx));
    const size_t xBytes = xPhysLen * sizeof(float);

    std::vector<float> hAp(apLen);
    std::vector<float> hX(xPhysLen);
    for (size_t k = 0; k < apLen; ++k) {
        hAp[k] = 0.5f + 0.25f * static_cast<float>(k % 11);
    }
    for (size_t k = 0; k < xPhysLen; ++k) {
        hX[k] = 0.1f * static_cast<float>(k % 7) - 0.3f;
    }

    // CPU golden: ap_out = alpha * xL * xL^T + ap_in
    // Positive incx: xL(i) = x[i*incx]; negative incx (Netlib sspr semantics): xL(i) = x[(n-1-i)*|incx|]
    const int absInc = std::abs(c.incx);
    std::vector<float> xL(c.n);
    for (int i = 0; i < c.n; ++i) {
        xL[i] = (c.incx > 0) ? hX[static_cast<size_t>(i) * absInc]
                             : hX[static_cast<size_t>(c.n - 1 - i) * absInc];
    }
    std::vector<float> golden = hAp;
    for (int j = 0; j < c.n; ++j) {
        const int iBegin = (c.uplo == ACLBLAS_UPPER) ? 0 : j;      // UPPER: i <= j; LOWER: i >= j
        const int iEnd = (c.uplo == ACLBLAS_UPPER) ? j : c.n - 1;
        for (int i = iBegin; i <= iEnd; ++i) {
            golden[PackedIndex(c.uplo, c.n, i, j)] += c.alpha * xL[i] * xL[j];
        }
    }

    // Device memory preparation
    void *rawAp = nullptr;
    auto aclRet = aclrtMalloc(&rawAp, apBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAp(rawAp);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    aclRet = aclrtMemcpy(dAp.get(), apBytes, hAp.data(), apBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Invoke aclblasSspr (alpha is a Host pointer; x/ap are Device pointers)
    float alpha = c.alpha;
    auto blasRet = aclblasSspr(handle, c.uplo, c.n, &alpha, static_cast<const float *>(dX.get()), c.incx,
        static_cast<float *>(dAp.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // Synchronization + result read-back + verification
    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::vector<float> hOut(apLen);
    aclRet = aclrtMemcpy(hOut.data(), apBytes, dAp.get(), apBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    float maxAbsErr = 0.0f;
    for (size_t k = 0; k < apLen; ++k) {
        maxAbsErr = std::fmaxf(maxAbsErr, std::fabs(hOut[k] - golden[k]));
    }
    const bool pass = std::isfinite(maxAbsErr) && maxAbsErr <= 1e-4f;
    std::printf("[sspr-example] %-16s n=%-3d incx=%-3d maxAbsErr=%.3e %s\n", c.name, c.n, c.incx,
        static_cast<double>(maxAbsErr), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Handle creation (aclblasCreate) + stream binding (aclblasSetStream), released by RAII
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    const std::vector<SsprCase> cases = {
        {"UPPER_incx_1", ACLBLAS_UPPER, 6, 1, 2.5f},   // Upper triangle, unit stride
        {"LOWER_incx_2", ACLBLAS_LOWER, 6, 2, -1.5f},  // Lower triangle, positive stride > 1
        {"UPPER_incx_-2", ACLBLAS_UPPER, 6, -2, 1.0f}, // Upper triangle, negative stride (reverse traversal)
        {"LOWER_incx_-3", ACLBLAS_LOWER, 8, -3, 0.0f}, // Lower triangle, negative stride + alpha=0 quick return
    };
    for (const auto &c : cases) {
        ret = RunSsprCase(ctx, static_cast<aclblasHandle_t>(handle.get()), c);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    std::printf("[sspr-example] all %zu cases passed\n", cases.size());
    return 0;
}
```

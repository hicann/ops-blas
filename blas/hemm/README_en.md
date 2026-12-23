# aclblasChemm (Complex Hermitian Matrix Multiplication)

## Brief Introduction

`aclblasChemm` computes the product of a single-precision complex (complex64) Hermitian matrix and a normal matrix. A Hermitian matrix satisfies `A = A^H`, with only one side of the triangle stored and referenced, and the imaginary parts of diagonal elements treated as 0.

According to the value of `side`, the computation is:

```text
side = LEFT : C := alpha * A * B + beta * C
side = RIGHT: C := alpha * B * A + beta * C
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasChemm | Single-precision complex Hermitian matrix multiplication |

## Operator Execution APIs

### aclblasChemm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> This operator maintains two implementations, arch35 and arch22:
>
> - arch35 (Ascend 950PR / Ascend 950DT): [`blas/hemm/arch35/chemm_host.cpp`](arch35/chemm_host.cpp)
> - arch22 (Atlas A2 / A3): [`blas/hemm/arch22/chemm_host.cpp`](arch22/chemm_host.cpp)
>
> The operator description of the arch35 implementation is also available in [`blas/symm/README.md`](../symm/README_en.md#aclblaschemm). Both share the same API declaration in `include/cann_ops_blas.h` and the same self-test project ([`test/symm/chemm`](../../test/symm/chemm/README_en.md)).

#### Function Prototype

```cpp
aclblasStatus_t aclblasChemm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, int64_t m, int64_t n, const aclblasComplex *alpha, const aclblasComplex *A, int64_t lda, const aclblasComplex *B, int64_t ldb, const aclblasComplex *beta, aclblasComplex *C, int64_t ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ACL-BLAS handle, Host memory |
| side | Input | aclblasSideMode_t | Whether A is on the left or right side, Host memory |
| uplo | Input | aclblasFillMode_t | Specifies whether the upper or lower triangle of A is referenced, Host memory |
| m | Input | int64_t | Number of rows of B and C, Host memory |
| n | Input | int64_t | Number of columns of B and C, Host memory |
| alpha | Input | const aclblasComplex* | Complex multiplier, Host memory |
| A | Input | const aclblasComplex* | Hermitian matrix, Device memory |
| lda | Input | int64_t | Leading dimension of A, Host memory |
| B | Input | const aclblasComplex* | Normal matrix, Device memory |
| ldb | Input | int64_t | Leading dimension of B, Host memory |
| beta | Input | const aclblasComplex* | Complex multiplier, Host memory |
| C | Input/Output | aclblasComplex* | Takes the old value as input and writes the result back in place, Device memory |
| ldc | Input | int64_t | Leading dimension of C, Host memory |

#### Constraint Description

- A, B, and C are all stored in column-major order, and both the real and imaginary parts of `aclblasComplex` are FP32.
- `side=ACLBLAS_SIDE_LEFT`: A is an `m×m` Hermitian matrix, and the result is `C = alpha*A*B + beta*C`.
- `side=ACLBLAS_SIDE_RIGHT`: A is an `n×n` Hermitian matrix, and the result is `C = alpha*B*A + beta*C`.
- Only the triangle of A indicated by `uplo` (UPPER/LOWER) is accessed; the imaginary parts of the diagonal elements of A are always treated as 0.
- In the arch22 implementation, an invalid value of `side`/`uplo` returns `ACLBLAS_STATUS_INVALID_ENUM`.
- When `m<0`, `n<0`, `alpha`/`beta` are null pointers, or the leading dimensions do not satisfy the lower bounds, `ACLBLAS_STATUS_INVALID_VALUE` is returned.
- When `handle` is valid, `side`/`uplo` are valid, and both `m` and `n` are non-negative, if `m==0` or `n==0`, `ACLBLAS_STATUS_SUCCESS` is returned directly; in this case, `alpha`, `beta`, `A`, `B`, and `C` are neither checked nor read, and the leading dimensions are not validated.
- Lower bounds of leading dimensions: `lda >= max(1, side==LEFT ? m : n)`, `ldb >= max(1, m)`, and `ldc >= max(1, m)`.
- Atlas A2/A3 (arch22) also requires `m`, `n`, `lda`, `ldb`, and `ldc` to be no greater than `INT32_MAX` when `m>0` and `n>0`, returning `ACLBLAS_STATUS_INVALID_VALUE` when exceeded; the no-op returns before this range check.
- When `beta=(0,0)`, the old value of C is not read, but C is still the output buffer.
- The computation is dispatched to the stream bound to the handle, and this stream must be synchronized before reading the output.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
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
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
        }
        if (aclInited_) {
            aclFinalize();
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
    void operator()(void* handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(static_cast<aclblasHandle_t>(handle));
        }
    }
};

int RunChemm(AclContext& ctx)
{
    constexpr int64_t m = 2;
    constexpr int64_t n = 2;
    constexpr int64_t ld = 2;
    constexpr size_t bytes = 4 * sizeof(aclblasComplex);
    const aclblasComplex alpha{1.0f, 0.0f};
    const aclblasComplex beta{0.0f, 0.0f};
    // Column-major A = [[2, 1+2i], [1-2i, 3]], B = I, C = 0.
    aclblasComplex hA[4] = {
        {2.0f, 0.0f}, {1.0f, -2.0f},
        {1.0f, 2.0f}, {3.0f, 0.0f}};
    aclblasComplex hB[4] = {
        {1.0f, 0.0f}, {0.0f, 0.0f},
        {0.0f, 0.0f}, {1.0f, 0.0f}};
    aclblasComplex hC[4] = {};

    void* rawA = nullptr;
    void* rawB = nullptr;
    void* rawC = nullptr;
    auto ret = aclrtMalloc(&rawA, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);
    ret = aclrtMalloc(&rawB, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::unique_ptr<void, AclrtMemDeleter> dB(rawB);
    ret = aclrtMalloc(&rawC, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::unique_ptr<void, AclrtMemDeleter> dC(rawC);

    ret = aclrtMemcpy(dA.get(), bytes, hA, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(dB.get(), bytes, hB, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(dC.get(), bytes, hC, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);
    blasRet = aclblasSetStream(
        static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasChemm(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_SIDE_LEFT,
        ACLBLAS_UPPER, m, n, &alpha,
        static_cast<const aclblasComplex*>(dA.get()), ld,
        static_cast<const aclblasComplex*>(dB.get()), ld, &beta,
        static_cast<aclblasComplex*>(dC.get()), ld);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    ret = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(hC, bytes, dC.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    for (int64_t col = 0; col < n; ++col) {
        for (int64_t row = 0; row < m; ++row) {
            const auto& value = hC[row + col * ld];
            std::printf("C[%lld,%lld] = (%f, %f)\n",
                static_cast<long long>(row), static_cast<long long>(col),
                value.real, value.imag);
        }
    }
    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return RunChemm(ctx);
}
```

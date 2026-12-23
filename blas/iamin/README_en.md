# Iamin Operator

## Operator Overview

The Iamin operator implements the search for the index of the element with the minimum absolute value in a vector, with the core operation being traversing the vector, taking absolute values, and comparing magnitudes. This operator returns a 1-based index, following the BLAS convention, and is commonly used in sparse matrix preprocessing and numerical optimization.

Mathematical expression:

```text
result = 1 + argmin_i |x[i]|
       (*Returns a 1-based index; the complex API compares by |Re(x[i])| + |Im(x[i])|*)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasIsamin | Finds the 1-based index of the element with the minimum absolute value in an FP32 vector |
| aclblasIcamin | Finds the 1-based index of the element with the minimum 1-norm magnitude (\|Re\|+\|Im\|) in a COMPLEX64 vector |

## Operator Execution APIs

### aclblasIsamin

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported (arch22 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)

#### Function Prototype

```cpp
aclblasStatus_t aclblasIsamin(aclblasHandle_t handle, int n, const float *x, int incx, int *result)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of vector elements, Host memory |
| x | Input | const float* | Device pointer to a float vector, Device memory |
| incx | Input | int | Stride between adjacent elements in vector x, Host memory |
| result | Output | int* | 1-based index of the element with the minimum absolute value, Device memory |

#### Constraint Description

- ACLBLAS_STATUS_INVALID_VALUE is returned when n < 0
- When n = 0 or incx < 1, result is written to 0 and ACLBLAS_STATUS_SUCCESS is returned
- The normal computation path (n > 0 and incx >= 1) requires `(n - 1) * incx <= INT32_MAX`; when this address span limit is exceeded, ACLBLAS_STATUS_INVALID_VALUE is returned before the kernel is dispatched, and the kernel is not dispatched
- handle cannot be nullptr
- result cannot be nullptr under any n
- x cannot be nullptr when n > 0 and incx >= 1
- When multiple elements have the same absolute value, the element with the smallest index is returned
- NaN does not participate in the minimum absolute value update; when all elements are NaN, 1 is returned

#### Implementation Description of Atlas A2/A3 (arch22)

The arch22 implementation is located in `blas/iamin/arch22/`, using direct invocation of CANN 9.1.0 Ascend C kernels:

- The host side completes parameter validation, runtime core splitting, and tiling, and dispatches asynchronously through the stream bound to the handle.
- The contiguous-stride path is sliced across AIV cores, using `Abs + ReduceMin` to complete the indexed intra-block reduction.
- The non-unit positive stride path gathers by `incx` and reuses the same reduction logic.
- Cross-core results are written into the handle workspace as `(value, index)` pairs, aggregated by a single `SyncAll` within one kernel.
- Formal performance uses per-case `msprof op BasicInfo` kernel task duration; `aclrtEvent` is used only for the 200-case quick screening.

The test project is located in `test/isamin/arch22/`, containing 1000 accuracy cases and 200 performance cases:

```bash
bash build.sh --soc=ascend910b3 --ops=isamin --run --device=0
```

Formal performance collection:

```bash
python3 test/isamin/arch22/verify_performance_msprof.py \
  --binary build/test/isamin/isamin_test \
  --output /path/to/new/evidence
```

### aclblasIcamin

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasIcamin(aclblasHandle_t handle, int n, const aclblasComplex *x, int incx, int *result)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of vector elements, Host memory |
| x | Input | const aclblasComplex* | Device pointer to a COMPLEX64 vector, Device memory |
| incx | Input | int | Stride between adjacent elements in vector x, Host memory |
| result | Output | int* | 1-based index of the element with the minimum \|Re\|+\|Im\|, Device memory |

#### Constraint Description

- ACLBLAS_STATUS_INVALID_VALUE is returned when n < 0
- When n = 0 or incx < 1, result is written to 0 and ACLBLAS_STATUS_SUCCESS is returned
- handle cannot be nullptr
- result cannot be nullptr; x cannot be nullptr when n > 0 and incx >= 1
- ACLBLAS_STATUS_INVALID_VALUE is returned when `(n-1)*incx` exceeds the representable range of int32
- The magnitude comparison uses strictly less than (consistent with the CPU reference loop of the test project): a NaN magnitude never updates the result; when the magnitude of the first element is NaN, the result is 1
- When multiple elements have the same magnitude, the element with the smallest index is returned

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

int aclblasIsaminTest(AclContext& ctx)
{
    constexpr int n = 5;
    constexpr int incx = 1;
    constexpr size_t xBytes = n * sizeof(float);

    float hX[n] = {1.0f, -5.0f, 3.0f, -4.0f, 2.0f};

    void *rawX = nullptr;
    auto aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawResult = nullptr;
    aclRet = aclrtMalloc(&rawResult, sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dResult(rawResult);

    aclRet = aclrtMemcpy(dX.get(), xBytes, hX, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasIsamin(
        static_cast<aclblasHandle_t>(handle.get()), n,
        static_cast<const float*>(dX.get()), incx,
        static_cast<int*>(dResult.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    int result = 0;
    aclRet = aclrtMemcpy(&result, sizeof(int), dResult.get(), sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: 1 (1-based index, |1| is the minimum)
    printf("isamin result = %d\n", result);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasIsaminTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

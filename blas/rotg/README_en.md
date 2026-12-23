# rotg Operator

## Operator Overview

The rotg operator constructs Givens rotation parameters, computing the cosine c and sine s of the planar rotation matrix from the two input scalars a and b, so that the second element of the rotated 2×1 vector (a, b)ᵀ is zeroed. On output, scalar a is overwritten with the rotation norm r, and b is overwritten with the recovery parameter z. It is commonly used in numerical algorithms such as QR factorization and least-squares solving, and its outputs c and s can be directly used as inputs to the downstream rot operator.

Mathematical expression:

```text
| c   s |   | a |   | r |
| -s  c | * | b | = | 0 |
```

where r = ±√(a² + b²), and the algorithm uses scale = |a| + |b| for scaling to avoid overflow. For the specific sign selection rule of `aclblasSrotg`, see the parameter description below.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSrotg | Single-precision construction of Givens rotation parameters |
| aclblasCrotg | Single-precision complex construction of Givens rotation parameters |

## Directory Structure Introduction

```text
blas/rotg/
├── README.md                       // Documentation
├── arch22/
│   ├── srotg_host.cpp              // Host-side entry: parameter validation + Host/Device dual-path discrimination + CPU computation
│   ├── srotg_kernel.cpp            // Device kernel: scalar Givens rotation parameter generation
│   ├── srotg_tiling_data.h         // Tiling data structure
│   ├── crotg_host.cpp              // Host-side entry: complex Givens rotation parameter construction
│   ├── crotg_kernel.cpp            // Device kernel: complex Givens rotation parameter generation
│   └── crotg_tiling_data.h         // Tiling data structure
└── arch35/
    ├── srotg_host.cpp              // Host-side entry: parameter validation + Host/Device dual-path discrimination + CPU computation
    ├── srotg_kernel.cpp            // Device SIMT kernel: scalar Givens rotation parameter generation
    ├── srotg_kernel.h              // Declaration of srotg_kernel_do
    ├── crotg_common.h              // CROTG_ALGO macro: single algorithm source for host/SIMT
    ├── crotg_host.cpp              // Host-side entry: complex Givens rotation parameter construction
    ├── crotg_kernel.cpp            // Device SIMT kernel: complex Givens rotation parameter generation
    └── crotg_kernel.h              // Declaration of crotg_kernel_do

test/rotg/srotg/
├── CMakeLists.txt
├── srotg_param.h                   // CSV case parameter structure
├── srotg_golden.h                  // CPU golden (cblas_srotg)
├── arch22/
│   ├── srotg_test.cpp              // GTest: arch22 test cases
│   ├── srotg_test.csv              // Case data
│   └── srotg_npu_wrapper.h         // NPU device pointer path wrapper
└── arch35/
    ├── srotg_test.cpp              // GTest: error paths + Device/Host dual-path CSV driven
    ├── srotg_test.csv              // Case data (including NaN/Inf/denormal)
    └── srotg_npu_wrapper.h         // NPU device pointer path wrapper

test/rotg/crotg/
├── CMakeLists.txt
├── crotg_param.h                   // CSV case parameter structure (complex a/b + iters)
├── crotg_golden.h                  // CPU golden (Netlib crotg, double high precision)
├── arch22/
│   ├── CrotgArch22Test.cpp         // GTest: arch22 test cases
│   ├── crotg_test.csv              // Case data
│   └── crotg_npu_wrapper.h         // NPU device pointer path wrapper
└── arch35/
    ├── crotg_test.cpp              // GTest: error paths + Device/Host dual path + mathematical property verification + performance
    ├── crotg_test.csv              // Case data (CI smoke loads the first 50 cases)
    ├── crotg_test_full.csv         // Full case data archive (1202 cases)
    ├── gpu_baseline.csv            // GPU performance baseline data
    └── crotg_npu_wrapper.h         // NPU device pointer path wrapper
```

## Operator Execution APIs

### aclblasSrotg

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported (arch22 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)

#### Function Prototype

```cpp
aclblasStatus_t aclblasSrotg(aclblasHandle_t handle, float *a, float *b, float *c, float *s);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| a | Input/Output | float* (FP32) | Input scalar a, overwritten with the rotation norm r after the operation (see below for sign selection), Host or Device memory (the four pointers must be on the same side) |
| b | Input/Output | float* (FP32) | Input scalar b, overwritten with the recovery parameter z after the operation. For finite inputs that are not all zero (`a_in` and `b_in` being the values before the invocation), `z=s` if `abs(a_in) > abs(b_in)`; otherwise, `z=1/c` if `c != 0`, and `z=1` otherwise. Host or Device memory (the four pointers must be on the same side) |
| c | Output | float* (FP32) | Cosine element of the Givens rotation matrix, Host or Device memory (the four pointers must be on the same side) |
| s | Output | float* (FP32) | Sine element of the Givens rotation matrix, Host or Device memory (the four pointers must be on the same side) |

For finite inputs of `aclblasSrotg`, let the original inputs be `a_in` and `b_in`. When they are not all zero, let `roe = a_in` (if `|a_in|>|b_in|`), otherwise let `roe = b_in`; `r = (roe >= 0 ? +1 : -1) * √(a_in²+b_in²)`. Therefore, when the absolute values are equal, the sign of `r` is determined by `b_in`; in this case, `c=a_in/r` and `s=b_in/r`. When the inputs are all zero, the outputs are `r=0`, `z=0`, `c=1`, and `s=0`.

#### Constraint Description

- a, b, c, and s cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- a, b, c, and s must all be on the Host side or all on the Device side; mixed Host/Device pointers return ACLBLAS_STATUS_INVALID_VALUE
- Host path: direct CPU computation, with no kernel overhead and no data movement
- Device path: launches a device kernel (1 block SIMT), with both the computation and the result staying on the device
- The operator input shape is a scalar (1 element each), and the output shape is also a scalar
- The Host side does not perform stream synchronization, and the caller needs to manage synchronization by itself

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSrotgTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle and bind the stream
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data (input scalars a and b; rotg overwrites a with r and b with the recovery parameter z)
    float aHost = 3.0f;
    float bHost = 4.0f;  // Expected r=5.0, c=0.6, s=0.8, z≈1.6667
    size_t scalarBytes = sizeof(float);

    // 3. Allocate Device memory (the four scalar pointers a/b/c/s must be on the same side; here they are all located on the Device)
    void* rawMemA = nullptr;
    void* rawMemB = nullptr;
    void* rawMemC = nullptr;
    void* rawMemS = nullptr;
    auto aclRet = aclrtMalloc(&rawMemA, scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for a failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> aDevicePtr(static_cast<float*>(rawMemA));
    aclRet = aclrtMalloc(&rawMemB, scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for b failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> bDevicePtr(static_cast<float*>(rawMemB));
    aclRet = aclrtMalloc(&rawMemC, scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for c failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> cDevicePtr(static_cast<float*>(rawMemC));
    aclRet = aclrtMalloc(&rawMemS, scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for s failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> sDevicePtr(static_cast<float*>(rawMemS));

    aclRet = aclrtMemcpy(aDevicePtr.get(), scalarBytes, &aHost, scalarBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for a failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), scalarBytes, &bHost, scalarBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for b failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSrotg (a/b are overwritten in place with r/z, and c/s output the cosine/sine of the Givens rotation matrix)
    blasRet = aclblasSrotg(handlePtr.get(), aDevicePtr.get(), bDevicePtr.get(),
                           cDevicePtr.get(), sDevicePtr.get());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSrotg failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    float rHost = 0.0f;
    float zHost = 0.0f;
    float cHost = 0.0f;
    float sHost = 0.0f;
    aclRet = aclrtMemcpy(&rHost, scalarBytes, aDevicePtr.get(), scalarBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy r from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    aclRet = aclrtMemcpy(&zHost, scalarBytes, bDevicePtr.get(), scalarBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy z from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    aclRet = aclrtMemcpy(&cHost, scalarBytes, cDevicePtr.get(), scalarBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy c from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    aclRet = aclrtMemcpy(&sHost, scalarBytes, sDevicePtr.get(), scalarBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy s from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    LOG_PRINT("rotg result: r=%f, z=%f, c=%f, s=%f\n", rHost, zHost, cHost, sHost);
    // Expected: r=5.000000, z≈1.666667, c=0.600000, s=0.800000

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSrotgTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSrotgTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCrotg

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCrotg(
    aclblasHandle_t handle, aclblasComplex* a, aclblasComplex* b, float* c, aclblasComplex* s);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| a | Input/Output | aclblasComplex* (COMPLEX64) | Input complex scalar a, overwritten with r = sgn(a)·sqrt(\|a\|²+\|b\|²) after the operation |
| b | Input | aclblasComplex* (COMPLEX64) | Input complex scalar b, read-only and not overwritten |
| c | Output | float* (FP32) | Cosine element of the Givens rotation matrix, real-valued |
| s | Output | aclblasComplex* (COMPLEX64) | Sine element of the Givens rotation matrix, complex |

#### Mathematical Definition

```text
[  c         s ] [ a ] = [ r ]
[ -conjg(s)  c ] [ b ]   [ 0 ]
c = |a|/sqrt(|a|²+|b|²) (real-valued)
s = sgn(a)·conjg(b)/sqrt(|a|²+|b|²)
r = sgn(a)·sqrt(|a|²+|b|²), with sgn(a) = a/|a| (taking 1 when a=0)
```

The complex magnitudes |a| and |b|, as well as sqrt(|a|²+|b|²), are all computed by hypotf (with internal overflow-prevention scaling inside hypotf), ensuring that large numbers do not overflow and small numbers do not underflow; whereas c = |a|/sqrt(...), sgn(a) = a/|a|, etc. are normalizations (floating-point/complex division) on top of the above magnitudes, and do not belong to complex magnitude computation, so hypotf is not used for them.

#### Constraint Description

- a, b, c, and s cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- A nullptr handle returns ACLBLAS_STATUS_HANDLE_IS_NULLPTR
- a, b, c, and s must all be on the Host side or all on the Device side, and a mixture returns ACLBLAS_STATUS_INVALID_VALUE
- Data types: a, b, and s are COMPLEX64, and c is FLOAT32

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCrotgTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle and bind the stream
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data (input complex scalars a and b; rotg overwrites a with r, and c/s output the cosine/sine of the Givens rotation matrix)
    aclblasComplex aHost = {3.0f, 4.0f};
    aclblasComplex bHost = {1.0f, 2.0f};
    size_t complexBytes = sizeof(aclblasComplex);
    size_t floatBytes = sizeof(float);

    // 3. Allocate Device memory (the four scalar pointers a/b/c/s must be on the same side; here they are all located on the Device)
    void* rawMemA = nullptr;
    void* rawMemB = nullptr;
    void* rawMemC = nullptr;
    void* rawMemS = nullptr;
    auto aclRet = aclrtMalloc(&rawMemA, complexBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for a failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> aDevicePtr(static_cast<aclblasComplex*>(rawMemA));
    aclRet = aclrtMalloc(&rawMemB, complexBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for b failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> bDevicePtr(static_cast<aclblasComplex*>(rawMemB));
    aclRet = aclrtMalloc(&rawMemC, floatBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for c failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> cDevicePtr(static_cast<float*>(rawMemC));
    aclRet = aclrtMalloc(&rawMemS, complexBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for s failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> sDevicePtr(static_cast<aclblasComplex*>(rawMemS));

    aclRet = aclrtMemcpy(aDevicePtr.get(), complexBytes, &aHost, complexBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for a failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), complexBytes, &bHost, complexBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for b failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCrotg (a is overwritten in place with r, and c/s output the cosine/sine of the Givens rotation matrix)
    blasRet = aclblasCrotg(handlePtr.get(), aDevicePtr.get(),
                           bDevicePtr.get(),
                           cDevicePtr.get(),
                           sDevicePtr.get());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCrotg failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    aclblasComplex rHost = {0.0f, 0.0f};
    aclblasComplex sHost = {0.0f, 0.0f};
    float cHost = 0.0f;
    aclRet = aclrtMemcpy(&rHost, complexBytes, aDevicePtr.get(), complexBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy r from device to host failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(&cHost, floatBytes, cDevicePtr.get(), floatBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy c from device to host failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(&sHost, complexBytes, sDevicePtr.get(), complexBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy s from device to host failed. ERROR: %d\n", aclRet); return aclRet);
    LOG_PRINT("rotg result: r=(%f,%f), c=%f, s=(%f,%f)\n", rHost.real, rHost.imag, cHost, sHost.real, sHost.imag);

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCrotgTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCrotgTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

## Compilation and Running

Execute the following steps in the repository root directory to compile and run the operator tests.

- Configure the environment variables

  ```bash
  source /usr/local/Ascend/cann/set_env.sh
  # When CANN is installed in another directory, use the actual installation path instead: source ${install_path}/cann/set_env.sh
  ```

- Compile and run the tests of Srotg

  ```bash
  bash build.sh --ops=srotg --soc=ascend950 --run
  ```

  The execution result below indicates that all test cases passed.

  ```text
  [PASS] srotg_test

  ========================================
  Test Summary:
    Passed:  1 - srotg
    Skipped: 0 -  (not supported on ascend950)
    Failed:  0 -
  ========================================
  ```

- Compile and run the tests of Crotg

  ```bash
  bash build.sh --ops=crotg --soc=ascend950 --run
  ```

  The execution result below indicates that all test cases passed.

  ```text
  [PASS] crotg_test

  ========================================
  Test Summary:
    Passed:  1 - crotg
    Skipped: 0 -  (not supported on ascend950)
    Failed:  0 -
  ========================================
  ```

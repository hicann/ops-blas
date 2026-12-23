# {Operator Name} Operator

<!--
Template usage notes:
1. Replace all {placeholders} with actual content. For the placeholder naming rules, see the table below.
2. Add or remove sub-sections (### sections) according to the APIs actually included. If there is only a single-precision API, keep only one ### section; if there are more APIs (such as aclblasH{op} and aclblasC{op}), continue adding.
3. The parameter description column must clearly state the parameter meaning and memory location (Host memory/Device memory).
4. If there are no constraints, write "None" in the constraint description; leaving it blank is not allowed.
5. The function prototype must be written on one line, with no line breaks, and no `;` at the end.
6. The invocation example must use the RAII pattern (AclContext class + std::unique_ptr) to manage ACL resources and Device memory, consistent with compile_and_run_example.md; developers must run it through locally before submitting.
7. Delete this usage notes comment block after completing the document.

Placeholder conventions:

| Placeholder | Meaning | Example |
|--------|------|------|
| {Operator Name} | Chinese name of the operator | Vector scaling |
| {op} | English abbreviation of the operator (lowercase) | scal |
| {Function description} | One-sentence description of the operator function | Scalar scaling of a vector |
| {Operation description} | Description of the core mathematical operation | y = alpha * x |
| {Parameter meaning} | Specific meaning of each parameter | Number of vector elements |
-->

## Operator Overview

{One paragraph describing the function positioning and core operation of the operator. For example: "The {op} operator implements {function description}, with the core operation being {operation description}."}

Mathematical expression:

```text
{Mathematical formula, in plain text. LaTeX format ($$...$$) can be used if needed}
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasS{op} | {Single-precision function description} |
| aclblasD{op} | {Double-precision function description} |

## Operator Execution APIs

### aclblasS{op}

#### Product Support

- Ascend 950PR / Ascend 950DT: {supported/not supported}
- Atlas A3 training products / Atlas A3 inference products: {supported/not supported}
- Atlas A2 training products / Atlas A2 inference products: {supported/not supported}

#### Function Prototype

```cpp
aclblasStatus_t aclblasS{op}(aclblasHandle_t handle, int n, const float *x, float *y, ...)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | {Parameter meaning}, Host memory |
| x | Input | const float* (FP32) | {Parameter meaning}, Device memory |
| y | Input/Output | float* (FP32) | {Parameter meaning}, Device memory |

#### Constraint Description

- n >= 0
- incx != 0

{If there are no constraints, write "None"; leaving it blank is not allowed.}

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](compile_and_run_example.md).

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

int aclblasS{op}Test(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, decltype(&aclblasDestroy)>
        handlePtr(rawHandle, aclblasDestroy);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    // {Define parameters and initialize Host data according to the operator requirements, such as std::vector<float> hX(n, 1.0f); }

    // 3. Allocate Device memory and copy data
    // {Manage Device memory with aclrtMalloc + std::unique_ptr + aclrtFree according to the operator requirements}
    // {Copy data to the Device with aclrtMemcpy according to the operator requirements}

    // 4. Invoke aclblasS{op}
    // blasRet = aclblasS{op}(static_cast<aclblasHandle_t>(handlePtr.get()), ...);
    // CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasS{op} failed. ERROR: %d\n", blasRet);
    //           return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    auto aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    // {Copy the result back to the Host with aclrtMemcpy and print it for verification according to the operator requirements}

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasS{op}Test(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasS{op}Test failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasD{op}

#### Product Support

- Ascend 950PR / Ascend 950DT: {supported/not supported}
- Atlas A3 training products / Atlas A3 inference products: {supported/not supported}
- Atlas A2 training products / Atlas A2 inference products: {supported/not supported}

#### Function Prototype

```cpp
aclblasStatus_t aclblasD{op}(aclblasHandle_t handle, int n, const double *x, double *y, ...)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | {Parameter meaning}, Host memory |
| x | Input | const double* (FP64) | {Parameter meaning}, Device memory |
| y | Input/Output | double* (FP64) | {Parameter meaning}, Device memory |

#### Constraint Description

- n >= 0

{If there are no constraints, write "None"; leaving it blank is not allowed.}

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](compile_and_run_example.md).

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

int aclblasD{op}Test(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, decltype(&aclblasDestroy)>
        handlePtr(rawHandle, aclblasDestroy);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    // {Define parameters and initialize Host data according to the operator requirements, such as std::vector<double> hX(n, 1.0); }

    // 3. Allocate Device memory and copy data
    // {Manage Device memory with aclrtMalloc + std::unique_ptr + aclrtFree according to the operator requirements}
    // {Copy data to the Device with aclrtMemcpy according to the operator requirements}

    // 4. Invoke aclblasD{op}
    // blasRet = aclblasD{op}(static_cast<aclblasHandle_t>(handlePtr.get()), ...);
    // CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasD{op} failed. ERROR: %d\n", blasRet);
    //           return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    auto aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    // {Copy the result back to the Host with aclrtMemcpy and print it for verification according to the operator requirements}

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasD{op}Test(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasD{op}Test failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

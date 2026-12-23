# MatrixTransform Operator

## Operator Overview

The MatrixTransform operator implements the BLAS Lt matrix transform, with the core operation being C = alpha \* op(A) + beta \* op(B). It supports matrix transposition, scalar scaling, addition, and conversion between multiple memory layouts (orders) and data types. It adopts the aclBLASLt descriptor-style API, reusing `aclblasLtHandle_t` / `aclblasLtMatrixLayout_t`, together with the independent transform descriptor `aclblasLtMatrixTransformDesc_t`.

Mathematical expression:

```text
C = alpha * op(A) + beta * op(B)
```

- `op(·)` is specified by the `TRANSA` / `TRANSB` of the transform descriptor: `N` (no transposition), `T` (transposition), `C` (conjugate transposition; this operator has no complex types, so it is equivalent to `T`)
- `alpha` / `beta` are host-side scalars (pointer mode = HOST), interpreted by `scaleType`: `float` for floating-point/FP8 paths, `int32_t` for integer paths, and `bfloat16_t` for FP4 paths
- It degenerates to `C = alpha * op(A)` when `beta = 0` and `B = nullptr`; it degenerates to a pure layout/type conversion when `alpha = 1` and `beta = 0`

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasLtMatrixTransform | Matrix transform computation (transposition / scaling / addition / layout and dtype conversion) |

## Operator Execution APIs

### aclblasLtMatrixTransform

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasLtMatrixTransform(aclblasLtHandle_t lightHandle, aclblasLtMatrixTransformDesc_t transformDesc, const void* alpha, const void* A, aclblasLtMatrixLayout_t Adesc, const void* beta, const void* B, aclblasLtMatrixLayout_t Bdesc, void* C, aclblasLtMatrixLayout_t Cdesc, aclrtStream stream)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| lightHandle | Input | aclblasLtHandle_t | Context handle of the aclBLASLt library, must be created by `aclblasLtCreate`, cannot be NULL; otherwise, `ACLBLAS_STATUS_NOT_INITIALIZED` is returned, Host memory |
| transformDesc | Input | aclblasLtMatrixTransformDesc_t | Transform descriptor, carrying scaleType / pointerMode / TRANSA / TRANSB, cannot be NULL, Host memory |
| alpha | Input | const void* | Scaling coefficient of A, interpreted by scaleType (float for floating-point/FP8 paths, int32_t for integer paths, bfloat16_t for FP4 paths), cannot be NULL, Host memory |
| A | Input | const void* | Input matrix A, with dtype/order/ld described by Adesc, Device memory |
| Adesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix A, Host memory |
| beta | Input | const void* | Scaling coefficient of B, interpreted by scaleType, cannot be NULL; B/Bdesc can be NULL when beta=0, Host memory |
| B | Input | const void* | Input matrix B, which can be NULL when beta=0, Device memory |
| Bdesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix B, which can be NULL when beta=0, Host memory |
| C | Output | void* | Output matrix, with dtype/order/ld described by Cdesc, Device memory |
| Cdesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix C, Host memory |
| stream | Input | aclrtStream | AscendCL execution stream, Host memory |

#### Constraint Description

- rows and cols >= 0; it is a no-op returning `ACLBLAS_STATUS_SUCCESS` directly when rows=0 or cols=0; the participating rows, cols, and ld in a non-empty transform must all not exceed `UINT32_MAX` (2^32−1), with `ACLBLAS_STATUS_INVALID_VALUE` returned when out of range
- Computation flow: inputs are read in by their own dtype, converted into the `scaleType` domain to complete `alpha·A + beta·B`, then converted to the output dtype and written back per the order specified by Cdesc
- The dtypes of A / B must be identical (when B exists); the dtype of C can be set independently according to the supported scaleType paths. FP32 / FP16 / BF16 / INT8 / INT32 / FP8_E4M3FN / FP8_E5M2 / FP4_E2M1 are supported
- scaleType must match the dtype path: `ACL_FLOAT` for floating-point paths and FP8 paths, `ACL_INT32` for integer paths, and `ACL_BF16` for FP4 paths; cross-scaleType path conversion (such as floating-point input directly converted to integer output) returns `ACLBLAS_STATUS_NOT_SUPPORTED`
- Any in → out conversion within the same scaleType path is supported; FP8 converts with FP32/FP16/BF16 through float, and FP4 converts with BF16/FP32 through bf16
- order supports COL / ROW / COL32 / COL4_4R2_8C / COL32_2R_4R4; COL / ROW / COL32 support all dtypes and all ops (N/T, with C equivalent to T)
- The complex quantization layouts COL4_4R2_8C / COL32_2R_4R4 support only the quantization path dtypes of INT8 / INT32 / FP8 / FP4; combining pure floating-point dtypes with complex quantization layouts returns `ACLBLAS_STATUS_NOT_SUPPORTED`
- transA / transB support N / T (C equivalent to T); the logical dimensions of op(A), op(B), and C must be compatible
- batchCount > 1 supports the ROW/COL layouts of FP32 A/B/C, N/T/C operations, and optional B, processing all batches in one kernel launch. Other batched types or layouts return `ACLBLAS_STATUS_NOT_SUPPORTED`.
- The A and C participating in the computation, and B when beta is non-zero, must have the same positive batchCount; the STRIDED_BATCH_OFFSET of multiple batches is counted in elements and must be at least the complete storage length of each physical matrix (including ld padding), must not be negative, and must not cause address range overflow. The descriptor and data of B are ignored when beta=0.
- batchCount=1 retains the existing type and layout capabilities. Input and output allow only in-place transforms satisfying the single-matrix API rules, without aliasing between different batches.
- Leading dimension (ld, element count) lower bounds: ld >= rows for COL; ld >= cols for ROW; COL32 / COL4_4R2_8C / COL32_2R_4R4 are computed by the corresponding composite tile strides
- The ld of FP4 (fp4x2 packed) is understood as the packed byte stride: rounded up as `packedLd = (logicalLd + 1) / 2`; odd logical dimensions are legally supported (with the high nibble of the tail byte zero-padded)
- FP64, complex, HiF8, FP8_E8M0, FP6, and FP4_E1M2 are not supported
- The transform descriptor is created through `aclblasLtMatrixTransformDescCreate` with scaleType set; `SetAttribute` can set TRANSA / TRANSB (defaulting to `ACLBLAS_OP_N`)
- The layout descriptor is created through `aclblasLtMatrixLayoutCreate`, and `SetAttribute` can set TYPE / ORDER / ROWS / COLS / LD / BATCH_COUNT

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md). When using the BLASLt APIs, additionally link `libops_blasLt.so` in CMakeLists.txt.

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blasLt.h"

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
struct LtHandleDeleter {
    void operator()(aclblasLtHandle_t h) const { aclblasLtDestroy(h); }
};
struct LtTransformDescDeleter {
    void operator()(aclblasLtMatrixTransformDesc_t d) const { aclblasLtMatrixTransformDescDestroy(d); }
};
struct LtLayoutDeleter {
    void operator()(aclblasLtMatrixLayout_t d) const { aclblasLtMatrixLayoutDestroy(d); }
};

int aclblasLtMatrixTransformTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();
    const uint64_t rows = 16;
    const uint64_t cols = 16;
    const int64_t ld = 16;
    float alpha = 2.0f;
    float beta = 1.0f;

    // 1. Create the aclBLASLt handle and transform descriptor
    aclblasLtHandle_t rawHandle = nullptr;
    auto blasRet = aclblasLtCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasLtHandle_t>::type, LtHandleDeleter> handlePtr(rawHandle);

    aclblasLtMatrixTransformDesc_t rawTransformDesc = nullptr;
    blasRet = aclblasLtMatrixTransformDescCreate(&rawTransformDesc, ACL_FLOAT);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasLtMatrixTransformDescCreate failed. ERROR: %d\n", blasRet); return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixTransformDesc_t>::type, LtTransformDescDeleter>
        transformDescPtr(rawTransformDesc);

    int32_t opN = ACLBLAS_OP_N;
    blasRet = aclblasLtMatrixTransformDescSetAttribute(
        transformDescPtr.get(), ACLBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opN, sizeof(int32_t));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("SetAttribute TRANSA failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixTransformDescSetAttribute(
        transformDescPtr.get(), ACLBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opN, sizeof(int32_t));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("SetAttribute TRANSB failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Create the layout descriptors of A / B / C
    aclblasLtMatrixLayout_t rawAdesc = nullptr;
    aclblasLtMatrixLayout_t rawBdesc = nullptr;
    aclblasLtMatrixLayout_t rawCdesc = nullptr;
    int32_t order = ACLBLASLT_ORDER_COL;

    blasRet = aclblasLtMatrixLayoutCreate(&rawAdesc, ACL_FLOAT, rows, cols, ld);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate A failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawBdesc, ACL_FLOAT, rows, cols, ld);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate B failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawCdesc, ACL_FLOAT, rows, cols, ld);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate C failed. ERROR: %d\n", blasRet);
              return blasRet);

    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> aDescPtr(rawAdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> bDescPtr(rawBdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> cDescPtr(rawCdesc);

    aclblasLtMatrixLayoutSetAttribute(aDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(bDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(cDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));

    // 3. Prepare Host data
    std::vector<float> hA(rows * cols, 1.0f);
    std::vector<float> hB(rows * cols, 2.0f);
    size_t bytes = rows * cols * sizeof(float);

    // 4. Allocate Device memory and copy data
    void* rawA = nullptr;
    void* rawB = nullptr;
    void* rawC = nullptr;
    auto aclRet = aclrtMalloc(&rawA, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc(&rawB, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc(&rawC, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);

    std::unique_ptr<void, AclMemDeleter> aDevicePtr(rawA);
    std::unique_ptr<void, AclMemDeleter> bDevicePtr(rawB);
    std::unique_ptr<void, AclMemDeleter> cDevicePtr(rawC);

    aclRet = aclrtMemcpy(aDevicePtr.get(), bytes, hA.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), bytes, hB.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    // 5. Invoke aclblasLtMatrixTransform: C = alpha * A + beta * B
    blasRet = aclblasLtMatrixTransform(
        handlePtr.get(), transformDescPtr.get(),
        &alpha, aDevicePtr.get(), aDescPtr.get(),
        &beta, bDevicePtr.get(), bDescPtr.get(),
        cDevicePtr.get(), cDescPtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtMatrixTransform failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 6. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 7. Copy the result from the Device back to the Host and print it
    std::vector<float> hC(rows * cols, 0.0f);
    aclRet = aclrtMemcpy(hC.data(), bytes, cDevicePtr.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    LOG_PRINT("C[0] = %f (expected %f)\n", hC[0], alpha * hA[0] + beta * hB[0]);

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasLtMatrixTransformTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasLtMatrixTransformTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

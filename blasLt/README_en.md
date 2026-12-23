# LtMatmul Operator

## Operator Overview

The LtMatmul operator implements the BLAS Lt general matrix multiplication, with the core operation being D = alpha \* op(A) \* op(B) + beta * C. A and B are input matrices, C is the accumulation matrix, D is the output matrix, and alpha and beta are scalars. Atlas A2/A3 supports FP32, op(A)/op(B) supports N/T/C, with conjugate transposition C of real values executed as T; Ascend 950PR/950DT supports N/T, as well as FP32, FP16, BF16, ordinary FP8, INT8, and MXFP8/MXFP4 paths.

Mathematical expression:

```text
D = alpha * op(A) * op(B) + beta * C
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasLtMatmul | General matrix multiplication |

## Operator Execution APIs

### aclblasLtMatmul

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 series products: supported (FP32, arch22)
- Atlas A2 series products: supported (FP32, arch22)

> The MXFP8/MXFP4 quantization paths depend on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`).

#### Architecture Support Domain and Descriptor Conventions

The following differences are distinguished by build architecture; except for the "empty matrix" row, the status code comparison targets non-empty matrix invocations with other parameters valid.
All products reuse the same public APIs and descriptor structures in `include/cann_ops_blasLt.h`.

| Item | Atlas A2/A3 (arch22) | Ascend 950PR/950DT (arch35) |
|---|---|---|
| Input/Output types | A/B/C/D are all FP32, `ACLBLAS_COMPUTE_32F` | FP32, the ordinary type table below, and MXFP8/MXFP4 combinations |
| Layout and batch | ROW, single batch, no batch stride | ROW, single batch, no batch stride |
| Transposition | N/T/C; the C of FP32 real values is executed as T | N/T; C returns `ACLBLAS_STATUS_NOT_SUPPORTED` |
| Scalar pointerMode | FP32 HOST; DEVICE returns `ACLBLAS_STATUS_INVALID_VALUE` | The existing FP32/MX paths support HOST/DEVICE; the newly added ordinary types support only HOST |
| Non-FP32 scaleType | `ACLBLAS_STATUS_NOT_SUPPORTED` | The INT8 path uses INT32; other paths use FP32 |
| Empty matrix (m=0 or n=0) + invalid descriptor | The empty-matrix no-op short-circuits to success before the layout/type/enumeration validation (supplementary declaration of issue #835; see the validation order of the [arch22 operator description](../blas/lt_matmul/README_en.md)) | Scalar validation (transposition/epilogue/scaleType) precedes the no-op, with invalid descriptors returning the corresponding error codes |
| Reading LD after `MatrixLayoutCreate(..., ld=0)` | Returns the original value 0, resolved as `max(1, cols)` when executing a ROW plan | Returns the original value 0, resolved as `max(1, cols)` when executing a ROW plan (issue #1374: arch35 aligns with arch22, retaining the zero value at creation) |

The layout creation with `ld=0` retains the original value 0 on both architectures (issue #1374: arch35 no longer normalizes at creation, consistent with the
arch22 semantics), resolving to the compact stride as `max(1, cols)` when executing a ROW plan. Callers that need to compute the actual stride by LD
should explicitly pass in a non-zero leading dimension; a non-zero LD of a ROW layout must be no less than the physical column count.
The validation chain of `aclblasLtMatrixTransform` requires a non-zero LD explicitly satisfying the main-order lower bound (ld=0 retained at creation returns
`ACLBLAS_STATUS_INVALID_VALUE`), and the preceding zero-value resolution does not apply.
The four-way LDs of Atlas A2/A3 are mutually independent, and C/D in-place requires the valid layouts to be identical.
For the detailed workspace and degenerate input semantics, see the [arch22 operator description](../blas/lt_matmul/README_en.md).

#### Function Prototype

```cpp
aclblasStatus_t aclblasLtMatmul(aclblasLtHandle_t lightHandle, aclblasLtMatmulDesc_t computeDesc, const void* alpha, const void* A, aclblasLtMatrixLayout_t Adesc, const void* B, aclblasLtMatrixLayout_t Bdesc, const void* beta, const void* C, aclblasLtMatrixLayout_t Cdesc, void* D, aclblasLtMatrixLayout_t Ddesc, const aclblasLtMatmulAlgo_t* algo, void* workspace, size_t workspaceSizeInBytes, aclrtStream stream)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| lightHandle | Input | aclblasLtHandle_t | Context handle of the aclBLASLt library, created by `aclblasLtCreate`, cannot be NULL; otherwise, `ACLBLAS_STATUS_NOT_INITIALIZED` is returned, Host memory |
| computeDesc | Input | aclblasLtMatmulDesc_t | Matrix multiplication descriptor, setting attributes such as transA/transB, epilogue, and scale pointers, cannot be NULL, Host memory |
| alpha | Input | const void* | Scaling scalar pointer, cannot be NULL; Host INT32 for the INT8 path and FP32 for other paths; see the table above for the pointerMode support domain |
| A | Input | const void* | Input matrix A, with the data type specified by Adesc, cannot be NULL when m>0 and n>0, Device memory |
| Adesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix A (rows/cols/ld/order/dtype), Host memory |
| B | Input | const void* | Input matrix B, with the data type specified by Bdesc, cannot be NULL when m>0 and n>0, Device memory |
| Bdesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix B, Host memory |
| beta | Input | const void* | Type and storage location consistent with alpha, cannot be NULL; C need not participate in the computation when beta=0 |
| C | Input | const void* | Accumulation matrix C, which can be NULL when beta=0, Device memory |
| Cdesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix C, Host memory |
| D | Output | void* | Output matrix D, with dimensions m x n, cannot be NULL when m>0 and n>0, Device memory |
| Ddesc | Input | aclblasLtMatrixLayout_t | Layout descriptor of matrix D, specifying the output data type, Host memory |
| algo | Input | const aclblasLtMatmulAlgo_t* | Algorithm descriptor, which can be NULL (using the default algorithm), Host memory |
| workspace | Input | void* | Workspace memory, which can be NULL and requires 16B alignment when non-NULL, Device memory |
| workspaceSizeInBytes | Input | size_t | Workspace size (bytes), Host memory |
| stream | Input | aclrtStream | AscendCL execution stream, Host memory |

#### Constraint Description

- M, N, and K are non-negative dimensions; `ACLBLAS_STATUS_SUCCESS` is returned directly when M=0 or N=0.
  When M and N>0 with K=0, Atlas A2/A3 (arch22) executes `D=beta*C` without reading A/B;
  Ascend 950PR/950DT (arch35) returns `ACLBLAS_STATUS_INVALID_VALUE`.
- A/B/C/D of Atlas A2/A3 are all FP32; the following MXFP8/MXFP4 and BF16 output constraints apply only to Ascend 950PR/950DT
- The original FP32 path remains unchanged. The MXFP8 path supports only E4M3FN inputs and BF16 outputs; MXFP4 supports E2M1 inputs and FP32/BF16 outputs. C of the preceding paths is FP32/BF16
- transA / transB support `ACLBLAS_OP_N` (no transposition) and `ACLBLAS_OP_T` (transposition); Atlas A2/A3 also supports `ACLBLAS_OP_C`, whose FP32 real-valued computation is equivalent to T
- The MXFP8/MXFP4 paths require K to be an integer multiple of 32; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned
- order must be explicitly set to `ACLBLASLT_ORDER_ROW` (the default of the layout descriptor is `ACLBLASLT_ORDER_COL`, and `ACLBLAS_STATUS_NOT_SUPPORTED` is returned when any of A/B/C/D is not set to ROW, no longer silently interpreted as row-major); non-zero lda / ldb / ldc / ldd must be >= the physical column count of the matrix; see the architecture support table for the zero-value convention; the ld of MXFP4 is the logical element leading dim (2 FP4 elements packed into 1 byte)
- epilogue supports `ACLBLASLT_EPILOGUE_DEFAULT`; Ascend 950PR/950DT also supports FP32 A/B/C/D,
  `ACLBLAS_COMPUTE_32F`, and `ACLBLASLT_EPILOGUE_BIAS` with Host FP32 alpha/beta, computing
  `D[r,c] = alpha * op(A) * op(B)[r,c] + beta * C[r,c] + bias[r]`. The bias pointer must point to
  M FP32 elements on the Device, with BIAS_DATA_TYPE being FP32 or unspecified (parsed as FP32). This path always
  requires an `M*N*sizeof(float)`-byte raw workspace (excluding the larger requirement declared by the algo itself); Heuristic/
  AlgoCheck reports the required capacity. C cannot be null with a non-zero beta; C/D in-place requires the valid leading dimensions to be identical,
  with the row padding of D unchanged. When K>0, the write-back with row bias is executed even when alpha=0; C is not read when beta=0.
  This FP32 Bias path requires K>0 when M and N>0; `ACLBLAS_STATUS_INVALID_VALUE` is returned when K=0. Other epilogue or BIAS type combinations return `ACLBLAS_STATUS_NOT_SUPPORTED`
- The MXFP8/MXFP4 paths must set scaleA / scaleB through computeDesc (`ACLBLASLT_MATMUL_DESC_A/B_SCALE_POINTER`), in E8M0 format, grouped per 32 elements in the K direction, and cannot be NULL
- algo can be NULL, using the default algorithm
- workspace requires 16B alignment when non-NULL; workspaceSizeInBytes must be >= algo->max_workspace_bytes when algo is non-NULL

Ascend 950 ordinary type combinations (without block scaling):

| A | B | C/D | computeType | alpha/beta |
|---|---|---|---|---|
| FP16 | FP16 | FP16 | ACLBLAS_COMPUTE_32F | Host FP32 |
| BF16 | BF16 | BF16 | ACLBLAS_COMPUTE_32F | Host FP32 |
| E4M3FN / E5M2 | E4M3FN / E5M2 (four combinations) | FP16 | ACLBLAS_COMPUTE_32F | Host FP32 |
| INT8 | INT8 | INT32 | ACLBLAS_COMPUTE_32I | Host INT32 |

Ordinary FP8 is distinguished from MXFP8 through FP16 C/D, without setting A/B_SCALE_POINTER; ordinary types all require
these two pointers to be empty. Ordinary FP8 supports any positive K, retaining the N/T, ROW, single-batch, and DEFAULT
epilogue constraints. C/D can be separated, or accumulated in place when the valid leading dimensions are identical;
C cannot be null with a non-zero beta. The padding of each matrix remains unchanged.

The M/N/K and valid leading dimensions of ordinary types must be representable in int32, with the total output tile count
not exceeding the uint32 range. INT8 additionally requires the A/B addresses and leading dimensions to be multiples of 4, and
K <= 131071, so that the worst case of the raw INT32 dot product does not overflow. Integer coefficients and outputs are not converted through FP32.
`ACLBLAS_STATUS_INVALID_VALUE` is still returned when K=0.

Ordinary types provide only the default algorithm: AlgoInit accepts 0 or the unique ID returned by AlgoGetIds, and other IDs or
modified tiling configurations cannot be used for this path. Heuristic/AlgoCheck validates the layouts processable by the actual backend,
and reports the worst-case workspace of `M*N*sizeof(float)` bytes, covering non-unit alpha, non-zero beta, and C/D
aliasing. AlgoInit does not know the shape, and its initial workspace size is 0; the specific requirement should be obtained through queries.
Without passing algo, D can be written directly when alpha=1 and beta=0, without a workspace. The computation is executed asynchronously on the stream,
and that stream must be synchronized before reading D or releasing the matrices and workspace.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../docs/en/develop/compile_and_run_example.md). When using the BLASLt APIs, additionally link `libops_blasLt.so` in CMakeLists.txt.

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
struct LtDescDeleter {
    void operator()(aclblasLtMatmulDesc_t d) const { aclblasLtMatmulDescDestroy(d); }
};
struct LtLayoutDeleter {
    void operator()(aclblasLtMatrixLayout_t d) const { aclblasLtMatrixLayoutDestroy(d); }
};

int aclblasLtMatmulTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the aclBLASLt handle and descriptors
    aclblasLtHandle_t rawHandle = nullptr;
    auto blasRet = aclblasLtCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasLtHandle_t>::type, LtHandleDeleter> handlePtr(rawHandle);

    aclblasLtMatmulDesc_t rawDesc = nullptr;
    blasRet = aclblasLtMatmulDescCreate(&rawDesc, ACLBLAS_COMPUTE_32F, ACL_FLOAT);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtMatmulDescCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasLtMatmulDesc_t>::type, LtDescDeleter> descPtr(rawDesc);

    const uint64_t m = 16, n = 16, k = 16;
    aclblasLtMatrixLayout_t rawAdesc = nullptr;
    aclblasLtMatrixLayout_t rawBdesc = nullptr;
    aclblasLtMatrixLayout_t rawCdesc = nullptr;
    aclblasLtMatrixLayout_t rawDdesc = nullptr;
    int32_t order = ACLBLASLT_ORDER_ROW;

    blasRet = aclblasLtMatrixLayoutCreate(&rawAdesc, ACL_FLOAT, m, k, k);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate A failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawBdesc, ACL_FLOAT, k, n, n);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate B failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawCdesc, ACL_FLOAT, m, n, n);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate C failed. ERROR: %d\n", blasRet);
              return blasRet);
    blasRet = aclblasLtMatrixLayoutCreate(&rawDdesc, ACL_FLOAT, m, n, n);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("MatrixLayoutCreate D failed. ERROR: %d\n", blasRet);
              return blasRet);

    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> aDescPtr(rawAdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> bDescPtr(rawBdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> cDescPtr(rawCdesc);
    std::unique_ptr<std::remove_pointer<aclblasLtMatrixLayout_t>::type, LtLayoutDeleter> dDescPtr(rawDdesc);

    aclblasLtMatrixLayoutSetAttribute(aDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(bDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(cDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    aclblasLtMatrixLayoutSetAttribute(dDescPtr.get(), ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));

    // 2. Prepare Host data
    float alpha = 1.0f;
    float beta = 0.0f;
    std::vector<float> hA(m * k, 1.0f);
    std::vector<float> hB(k * n, 1.0f);

    // 3. Allocate Device memory and copy data
    void* rawA = nullptr;
    void* rawB = nullptr;
    void* rawD = nullptr;
    size_t aBytes = hA.size() * sizeof(float);
    size_t bBytes = hB.size() * sizeof(float);
    size_t dBytes = m * n * sizeof(float);

    auto aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc(&rawB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMalloc(&rawD, dBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for D failed. ERROR: %d\n", aclRet); return aclRet);

    std::unique_ptr<void, AclMemDeleter> aDevicePtr(rawA);
    std::unique_ptr<void, AclMemDeleter> bDevicePtr(rawB);
    std::unique_ptr<void, AclMemDeleter> dDevicePtr(rawD);

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasLtMatmul: D = alpha * A * B + beta * C (beta=0, C can be nullptr)
    blasRet = aclblasLtMatmul(
        handlePtr.get(), descPtr.get(), &alpha,
        aDevicePtr.get(), aDescPtr.get(), bDevicePtr.get(), bDescPtr.get(),
        &beta, nullptr, cDescPtr.get(),
        dDevicePtr.get(), dDescPtr.get(),
        nullptr, nullptr, 0, stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasLtMatmul failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<float> hD(m * n, 0.0f);
    aclRet = aclrtMemcpy(hD.data(), dBytes, dDevicePtr.get(), dBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    LOG_PRINT("D[0] = %f (expected %f)\n", hD[0], static_cast<float>(k));

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasLtMatmulTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasLtMatmulTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

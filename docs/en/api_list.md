# Operator APIs

## Usage Notes

ops-blas provides C-based BLAS standard APIs, as well as lightweight GEMM / matrix transform APIs, to efficiently complete linear algebra computation on NPUs.

- **Header files / library files**

  When invoking the APIs, you need to reference the dependent header files and library files. Header files are by default located in `${INSTALL_DIR}/include`, and library files are by default located in `${INSTALL_DIR}/lib64`. The specific files are as follows:

  - Header files (referencing the master header file is recommended):
    - [cann_ops_blas.h](../../include/cann_ops_blas.h): aclBLAS computation APIs and aclBLAS helper APIs
    - [cann_ops_blas_common.h](../../include/cann_ops_blas_common.h): common types and enumeration definitions
    - [cann_ops_blasLt.h](../../include/cann_ops_blasLt.h): aclBLASLt computation APIs and aclBLASLt helper APIs
  - Library files:
    - `libops_blas.so`: the aclBLAS library
    - `libops_blasLt.so`: the aclBLASLt library

  `${INSTALL_DIR}` denotes the CANN installation path.

## aclBLAS Datatypes Reference

[cann_ops_blas_common.h](../../include/cann_ops_blas_common.h) defines the types and enumerations shared by aclBLAS / aclBLASLt.

### aclblasStatus_t

Function status return type. All aclBLAS / aclBLASLt library functions return execution results through this type. `aclblasLtStatus` is an alias of the same type.

| Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` (0) | The function is executed successfully. |
| `ACLBLAS_STATUS_NOT_INITIALIZED` (1) | The library is not initialized, usually because `aclblasCreate` / `aclblasLtCreate` has not been called first, or the CANN runtime environment is not ready. |
| `ACLBLAS_STATUS_ALLOC_FAILED` (2) | Internal library resource allocation failure (such as a failure to allocate device/host memory). |
| `ACLBLAS_STATUS_INVALID_VALUE` (3) | An illegal or unsupported parameter value is passed in (such as a negative dimension, or a null pointer that is not allowed to be null). |
| `ACLBLAS_STATUS_MAPPING_ERROR` (4) | Failure to access the device memory space. |
| `ACLBLAS_STATUS_EXECUTION_FAILED` (5) | The operator fails to execute on the device side (such as dispatch failure or stream synchronization failure). |
| `ACLBLAS_STATUS_INTERNAL_ERROR` (6) | An internal library operation fails. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` (7) | The function is not yet implemented or not supported under the current platform, data type, or parameter combination. |
| `ACLBLAS_STATUS_ARCH_MISMATCH` (8) | The device architecture does not match the current implementation. |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` (9) | The passed-in handle is a null pointer. |
| `ACLBLAS_STATUS_INVALID_ENUM` (10) | An unsupported enumeration value is passed in. |
| `ACLBLAS_STATUS_UNKNOWN` (11) | The backend returns a status code not recognized by the library. |

### aclblasFillMode_t

Specifies whether a symmetric, triangular, or packed matrix uses the upper or lower triangular part. The values have the same semantics as the `U` / `L` parameters in Fortran BLAS.

| Value | Meaning |
|---|---|
| `ACLBLAS_UPPER` (121) | Uses the upper triangular part of the matrix. |
| `ACLBLAS_LOWER` (122) | Uses the lower triangular part of the matrix. |

### aclblasDiagType_t

Specifies whether the diagonal elements of a triangular matrix are treated as the identity (diagonal elements are 1 and do not participate in reads or writes). The values have the same semantics as the `N` / `U` parameters in Fortran BLAS.

| Value | Meaning |
|---|---|
| `ACLBLAS_NON_UNIT` (131) | Non-unit diagonal, with diagonal elements read from the matrix data. |
| `ACLBLAS_UNIT` (132) | Unit diagonal, with diagonal elements treated as 1; the caller does not need to store them explicitly. |

### aclblasSideMode_t

Specifies whether the symmetric matrix is on the left or right side of the product in operations such as symmetric matrix multiplication (symm).

| Value | Meaning |
|---|---|
| `ACLBLAS_SIDE_LEFT` (141) | The symmetric/triangular matrix is on the left side of the multiplication (the op(A)·B form). |
| `ACLBLAS_SIDE_RIGHT` (142) | The symmetric/triangular matrix is on the right side of the multiplication (the B·op(A) form). |

### aclblasOperation_t

Specifies the operation performed on a dense matrix: the original matrix, transposition, or conjugate transposition. The values have the same semantics as the `N` / `T` / `C` parameters in Fortran BLAS.

| Value | Meaning |
|---|---|
| `ACLBLAS_OP_N` (111) | No transposition, using the original matrix op(A) = A. |
| `ACLBLAS_OP_T` (112) | Transposition, op(A) = A<sup>T</sup>. |
| `ACLBLAS_OP_C` (113) | Conjugate transposition, op(A) = A<sup>H</sup>; equivalent to `ACLBLAS_OP_T` for real-valued matrices. |

### aclblasComputeType_t

Specifies the internal computation precision of extended GEMM APIs such as GemmEx / GemmBatchedEx. The specific support scope depends on the backend implementation and the input data types.

| Value | Meaning |
|---|---|
| `ACLBLAS_COMPUTE_16F` (0) | The computation precision is at least 16-bit floating point. |
| `ACLBLAS_COMPUTE_16F_PEDANTIC` (1) | The computation precision is strictly 16-bit floating point. |
| `ACLBLAS_COMPUTE_32F` (2) | The computation precision is at least 32-bit floating point. |
| `ACLBLAS_COMPUTE_32F_PEDANTIC` (3) | The computation precision is strictly 32-bit floating point. |
| `ACLBLAS_COMPUTE_32F_FAST_16F` (4) | 32-bit inputs can be downgraded to 16-bit computation to improve performance. |
| `ACLBLAS_COMPUTE_32F_FAST_16BF` (5) | 32-bit inputs are computed through the BF16 path. |
| `ACLBLAS_COMPUTE_32F_FAST_TF32` (6) | 32-bit inputs can use accelerated computation paths such as TF32. |
| `ACLBLAS_COMPUTE_64F` (7) | The computation precision is at least 64-bit floating point. |
| `ACLBLAS_COMPUTE_64F_PEDANTIC` (8) | The computation precision is strictly 64-bit floating point. |
| `ACLBLAS_COMPUTE_32I` (9) | The computation precision is at least 32-bit integers. |
| `ACLBLAS_COMPUTE_32I_PEDANTIC` (10) | The computation precision is strictly 32-bit integers. |

### aclblasGemmAlgo_t

Specifies the GEMM algorithm used by APIs such as GemmEx. Except for the default algorithm, the other enumeration values are reserved, with the specific support depending on the backend.

| Value | Meaning |
|---|---|
| `ACLBLAS_GEMM_DEFAULT` (0) | Default algorithm, selected automatically by the backend. |
| `ACLBLAS_GEMM_ALGO0` (1) – `ACLBLAS_GEMM_ALGO7` (8) | Reserved algorithm numbers for future extension. |

### aclblasLapackInfo_t

The value conventions of the `info` / `infoArray` parameters in batched LAPACK-style APIs (such as `aclblasSgetrfBatched` and `aclblasSgeqrfBatched`), with semantics aligned to LAPACK `xINFO`:

- `info = 0`: successful exit.
- `info < 0`: if `info = -i`, the `i`-th parameter is invalid (excluding handle and info themselves).

Parameter numbering follows the LAPACK convention: handle and info do not participate in counting. For example, in `aclblasSgeqrfBatched(handle, m, n, Aarray, lda, TauArray, info, batchSize)`, m=1, n=2, Aarray=3, lda=4, TauArray=5, and batchSize=6.

| Value | Meaning |
|---|---|
| `ACLBLAS_LAPACK_INFO_OK` (0) | Successful exit. |
| `ACLBLAS_LAPACK_INFO_ARG_1` (-1) | The 1st LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_2` (-2) | The 2nd LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_3` (-3) | The 3rd LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_4` (-4) | The 4th LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_5` (-5) | The 5th LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_6` (-6) | The 6th LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_7` (-7) | The 7th LAPACK-style parameter is invalid. |
| `ACLBLAS_LAPACK_INFO_ARG_8` (-8) | The 8th LAPACK-style parameter is invalid. |

## aclBLAS Helper Function Reference

Helper functions are used for library initialization, resource management, logging configuration, and aclBLASLt descriptor management, and do not directly execute BLAS computation.

### aclBLAS Helper

#### aclblasCreate()

```cpp
aclblasStatus_t aclblasCreate(aclblasHandle_t* handle);
```

Initializes the ops-blas library and allocates a handle on the heap, returning an opaque library context. A 32 MiB default workspace (device memory, managed by the library) is pre-allocated at creation. This function must be successfully called before calling any other aclBLAS function.

Before the invocation, `*handle` must be `nullptr`; if `*handle` is already non-null, it is regarded as repeated creation and an error is returned to prevent memory leaks. The aclBLAS library context is bound to the current CANN device; in multi-device scenarios, an independent handle should be created for each device.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Creation succeeded. |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` is a null pointer. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `*handle` is non-null. |
| `ACLBLAS_STATUS_ALLOC_FAILED` | Memory allocation failed. |

#### aclblasDestroy()

```cpp
aclblasStatus_t aclblasDestroy(aclblasHandle_t handle);
```

Releases the library resources occupied by the handle. Before destruction, the associated stream is synchronized, the library default workspace is released, and the user workspace reference is cleared (without releasing the device memory allocated by the user). This is usually the last library invocation for that handle.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Destruction succeeded. |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` is a null pointer. |
| `ACLBLAS_STATUS_EXECUTION_FAILED` | Stream synchronization failed. |

#### aclblasSetStream()

```cpp
aclblasStatus_t aclblasSetStream(aclblasHandle_t handle, aclrtStream stream);
```

Sets the AscendCL stream bound to the handle, and all operators dispatched through this handle are executed on this stream. If no stream is set, the default stream is used. When `stream` is `nullptr`, the default stream is selected.

**Note:** Switching the stream automatically restores the library default workspace; if a user workspace was previously set through `aclblasSetWorkspace`, it must be set again after switching the stream.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` is a null pointer. |

#### aclblasGetStream()

```cpp
aclblasStatus_t aclblasGetStream(aclblasHandle_t handle, aclrtStream* stream);
```

Obtains the stream currently bound to the handle.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` is a null pointer. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `stream` is a null pointer. |

#### aclblasSetWorkspace()

```cpp
aclblasStatus_t aclblasSetWorkspace(aclblasHandle_t handle, void* workspace, size_t workspaceSize);
```

Lends the user-provided device memory to the handle as the operator temporary storage area, and the library does not take ownership. Grow-only updates are supported: the setting is updated only when the new `workspaceSize` is greater than the current user workspace size. **A valid `workspace` and `workspaceSize` must be passed in together**; call `aclblasSetStream()` to restore the library default workspace (consistent with cuBLAS behavior).

Operators are prohibited from applying for an additional workspace through `aclrtMalloc` internally; when the workspace is insufficient, some operators may return `ACLBLAS_STATUS_EXECUTION_FAILED`, and users can expand it through this API and retry.

| Parameter | Description |
|---|---|
| `handle` | aclBLAS handle. |
| `workspace` | Device memory allocated by the user; cannot be `nullptr`. |
| `workspaceSize` | Workspace size in bytes; must be greater than 0. |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | `handle` is a null pointer. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `workspace` is `nullptr` or `workspaceSize` is 0. |

#### aclblasGetVersion()

```cpp
aclblasStatus_t aclblasGetVersion(aclblasHandle_t handle, int* version);
```

Returns the ops-blas library version number, encoded as `MAJOR * 10000 + MINOR * 100 + PATCH` (for example, 1.0.0 corresponds to 10000). `handle` can be `nullptr`, allowing version query without creating a handle.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | Invalid parameter (such as `version` being null). |

#### aclblasLoggerConfigure()

```cpp
aclblasStatus_t aclblasLoggerConfigure(
    int logIsOn, int logToStdOut, int logToStdErr, const char* logFile);
```

Reserved API. The current invocation only saves the configuration and does not affect the actual log output of ops-blas. Library logs are output by the external logging framework `log/log.h` through `OP_LOGx`, and that framework does not read this configuration; do not rely on this API to enable, disable, redirect, or suppress logs.

| Parameter | Description |
|---|---|
| `logIsOn` | Reserved configuration item; the value is saved currently, but does not affect the actual log output. |
| `logToStdOut` | Reserved configuration item; the value is saved currently, but does not affect the actual log output. |
| `logToStdErr` | Reserved configuration item; the value is saved currently, but does not affect the actual log output. |
| `logFile` | Reserved configuration item; the path string is copied and saved at invocation, and the original buffer can be released or reused after the invocation returns. The actual library logs are currently not written to this path; no file is written when `nullptr` is passed in. |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | The configuration values are saved successfully; it does not mean that the actual log behavior has changed. |

#### aclblasSetLoggerCallback()

```cpp
aclblasStatus_t aclblasSetLoggerCallback(aclblasLogCallback userCallback);
```

Reserved API: saves the user-defined log callback function pointer, which can be read back through `aclblasGetLoggerCallback()`, but the callback is not invoked currently. Library logs are output by the external logging framework `log/log.h` through `OP_LOGx` and are not called back into user code. Passing `nullptr` clears the saved callback pointer.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | The callback pointer is saved successfully; it does not mean that the callback will receive logs. |

#### aclblasGetLoggerCallback()

```cpp
aclblasStatus_t aclblasGetLoggerCallback(aclblasLogCallback* userCallback);
```

Obtains the currently saved user-defined log callback function pointer. This API only reads back the pointer, and does not mean that the callback will be used for log output.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `userCallback` is a null pointer. |

### aclBLASLt Helper

#### aclblasLtGetVersion()

```cpp
aclblasStatus_t aclblasLtGetVersion(size_t* version);
```

Returns the aclBLASLt library package version number.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `version` is a null pointer. |

#### aclblasLtGetProperty()

```cpp
aclblasStatus_t aclblasLtGetProperty(aclblasLtPropertyType_t type, int* value);
```

Queries the aclBLASLt library properties. For the values of `type`, see `aclblasLtPropertyType_t`: `ACLBLASLT_PROPERTY_MAJOR_VERSION`, `ACLBLASLT_PROPERTY_MINOR_VERSION`, and `ACLBLASLT_PROPERTY_PATCH_LEVEL`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `type` is invalid or `value` is a null pointer. |

#### aclblasLtCreate()

```cpp
aclblasStatus_t aclblasLtCreate(aclblasLtHandle_t* lightHandle);
```

Initializes the aclBLASLt library and creates an opaque library context handle, allocating the necessary lightweight host/device resources. This function must be successfully called before calling any other aclBLASLt function. The library context is bound to the current CANN device; in multi-device scenarios, an independent handle should be created for each device.

It is recommended to minimize the number of `aclblasLtCreate` / `aclblasLtDestroy` invocations, as Destroy implicitly triggers device synchronization.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Creation succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `lightHandle` is a null pointer. |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | The CANN runtime environment is not initialized. |
| `ACLBLAS_STATUS_ALLOC_FAILED` | Memory allocation failed. |

#### aclblasLtDestroy()

```cpp
aclblasStatus_t aclblasLtDestroy(const aclblasLtHandle_t lightHandle);
```

Releases the hardware resources occupied by the aclBLASLt handle, usually being the last library invocation for that handle.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Destruction succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `lightHandle` is a null pointer or an invalid handle. |

#### aclblasLtMatrixLayoutCreate()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutCreate(aclblasLtMatrixLayout_t* matLayout,
                                            aclDataType type,
                                            uint64_t rows,
                                            uint64_t cols,
                                            int64_t ld);
```

Creates a matrix layout descriptor, used to describe the data type, dimensions, and leading dimension of a matrix. In column-major order, `ld` is the element span between adjacent columns, and must satisfy `ld >= rows`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Creation succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matLayout` is a null pointer or `ld` is negative. |
| `ACLBLAS_STATUS_ALLOC_FAILED` | Descriptor memory allocation failed. |

#### aclblasLtMatrixLayoutDestroy()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutDestroy(const aclblasLtMatrixLayout_t matLayout);
```

Destroys a previously created matrix layout descriptor.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Destruction succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matLayout` is a null pointer. |

#### aclblasLtMatrixLayoutSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutSetAttribute(aclblasLtMatrixLayout_t matLayout,
                                                  aclblasLtMatrixLayoutAttribute_t attr,
                                                  const void* buf,
                                                  size_t sizeInBytes);
```

Sets matrix layout descriptor attributes. Common attributes include batch count, strided batch offset, data type, memory order (`aclblasLtOrder_t`), row/column counts, leading dimension, etc. For details, see `aclblasLtMatrixLayoutAttribute_t`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `buf` is null, `sizeInBytes` does not match the size required by the attribute, or the attribute value is invalid (`LD` is negative, or `ORDER` is not a valid `aclblasLtOrder_t` enumeration value). |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtMatrixLayoutGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixLayoutGetAttribute(const aclblasLtMatrixLayout_t matLayout,
                                                  aclblasLtMatrixLayoutAttribute_t attr,
                                                  void* buf,
                                                  size_t sizeInBytes,
                                                  size_t* sizeWritten);
```

Queries matrix layout descriptor attributes. `sizeWritten` can be `nullptr`; if the `buf` buffer is too small, the required size can be learned through `sizeWritten`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matLayout` is null, or `buf` is non-null but the buffer is too small. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtMatmulDescCreate()

```cpp
aclblasStatus_t aclblasLtMatmulDescCreate(aclblasLtMatmulDesc_t* matmulDesc,
                                          aclblasComputeType_t computeType,
                                          aclDataType scaleType);
```

Creates a matrix multiplication descriptor, specifying the internal computation precision (`computeType`) and the scaling factor data type (`scaleType`). transA/transB, epilogue, scale pointers, etc. are configured later through SetAttribute, for use by `aclblasLtMatmul`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Creation succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matmulDesc` is a null pointer. |
| `ACLBLAS_STATUS_ALLOC_FAILED` | Descriptor memory allocation failed. |

#### aclblasLtMatmulDescDestroy()

```cpp
aclblasStatus_t aclblasLtMatmulDescDestroy(const aclblasLtMatmulDesc_t matmulDesc);
```

Destroys a previously created matrix multiplication descriptor.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Destruction succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matmulDesc` is a null pointer. |

#### aclblasLtMatmulDescInit()

```cpp
aclblasStatus_t aclblasLtMatmulDescInit(aclblasLtMatmulDesc_t matmulDesc,
                                        aclblasComputeType_t computeType,
                                        aclDataType scaleType);
```

Initializes a caller-pre-allocated matrix multiplication descriptor capsule (such as stack allocation), without allocating heap memory. The difference from `aclblasLtMatmulDescCreate`: Create allocates the capsule on the heap and returns a pointer, while Init only writes into the already-allocated capsule. A stack capsule initialized through Init is **prohibited** from being passed to `aclblasLtMatmulDescDestroy` (which performs `delete`).

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Initialization succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `matmulDesc` is a null pointer. |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | Internal copy failed. |

#### aclblasLtMatmulDescSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulDescSetAttribute(aclblasLtMatmulDesc_t matmulDesc,
                                                aclblasLtMatmulDescAttribute_t attr,
                                                const void* buf,
                                                size_t sizeInBytes);
```

Sets matrix multiplication descriptor attributes, such as `ACLBLASLT_MATMUL_DESC_TRANSA`, `ACLBLASLT_MATMUL_DESC_TRANSB`, `ACLBLASLT_MATMUL_DESC_EPILOGUE`, and the scale pointers of each matrix. For details, see `aclblasLtMatmulDescAttribute_t`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `buf` is null, or `sizeInBytes` does not match the size required by the attribute. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtMatmulDescGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulDescGetAttribute(aclblasLtMatmulDesc_t desc,
                                                aclblasLtMatmulDescAttribute_t attr,
                                                void* buf,
                                                size_t sizeInBytes,
                                                size_t* sizeWritten);
```

Queries matrix multiplication descriptor attributes.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `desc` or `buf` is null, or the buffer is too small. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtMatmulPreferenceCreate()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceCreate(aclblasLtMatmulPreference_t* pref);
```

Creates an algorithm search preference descriptor for matrix multiplication, used by `aclblasLtMatmulAlgoGetHeuristic` to constrain search conditions such as the workspace upper limit.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Creation succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` is a null pointer. |
| `ACLBLAS_STATUS_ALLOC_FAILED` | Descriptor memory allocation failed. |

#### aclblasLtMatmulPreferenceInit()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceInit(aclblasLtMatmulPreference_t pref);
```

Initializes a caller-pre-allocated algorithm search preference descriptor capsule (such as stack allocation), without allocating heap memory, writing in place the same default attribute values as `aclblasLtMatmulPreferenceCreate` (`SEARCH_MODE`=0, `MAX_WORKSPACE_BYTES`=32MB, etc.; benchmarked against cuBLASLt `cublasLtMatmulPreferenceInit(pref)`, with an identical per-parameter signature). The difference from Create: Create allocates the capsule on the heap and returns a pointer, while Init only writes into the already-allocated capsule. A **stack capsule** initialized through Init is prohibited from being passed to `aclblasLtMatmulPreferenceDestroy()`—passing it incorrectly yields `ACLBLAS_STATUS_INVALID_VALUE` (runtime origin protection) rather than performing `delete` on a non-heap pointer. Calling Init on a **Create product** is a "pure reset", consistent with the cuBLASLt semantics of "initializes ... in a previously allocated one": all attributes return to defaults, the internal heap-origin flag is retained, so the capsule can still be `Destroy`ed normally; the cuBLASLt-legal "Create → Init (reset and reuse) → Destroy" pattern therefore releases normally without leaking.

**Storage precondition (`[in,out]` parameter)**: the storage pointed to by `pref` is first read and then written by this function—to recognize Create products and retain their heap-origin bits, Init first reads back its leading bytes, so the storage entry content must be a **deterministic value**: either zero-initialized (such as `aclblasLtMatmulPreferenceOpaque_t pref{};`), or a product capsule of `aclblasLtMatmulPreferenceCreate` / `aclblasLtMatmulPreferenceInit`. Passing in uninitialized (indeterminate) storage violates this precondition and is undefined behavior. This is one usage difference from cuBLASLt: the Init of cuBLASLt does not read the storage content and allows uninitialized handle declarations; this implementation requires a deterministic entry due to the origin-bit retention mechanism. All-zero bytes never match the internal magic number, so zero-initialized storage always takes the pure-reset path (origin bit 0, with `Destroy` rejecting), and will not be mislabeled as heap-origin.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Initialization succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` is a null pointer. |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | Internal copy failed. |

#### aclblasLtMatmulPreferenceDestroy()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceDestroy(const aclblasLtMatmulPreference_t pref);
```

Destroys a previously created algorithm search preference descriptor.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Destruction succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` is a null pointer, or the capsule is not a product of `aclblasLtMatmulPreferenceCreate()` (a capsule `Init`ed on caller storage has `heapOwned=0`, and the origin protection rejects it before delete). Calling `Init` on a `Create` product retains `heapOwned=1`, so such capsules can still be destroyed normally. |

#### aclblasLtMatmulPreferenceSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceSetAttribute(aclblasLtMatmulPreference_t pref,
                                                      aclblasLtMatmulPreferenceAttribute_t attr,
                                                      const void* buf,
                                                      size_t sizeInBytes);
```

Sets algorithm search preference attributes, such as `ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (the maximum allowed workspace bytes, defaulting to 32MB—both that default and the semantics of a 0-value budget intentionally deviate from cuBLASLt; see `aclblasLtMatmulPreferenceAttribute_t` for details). Value range constraints: `ACLBLASLT_MATMUL_PREF_SEARCH_MODE` accepts only 0 (heuristic)/1 (exhaustive)/2 (fast), and the write buffer must be a 4-byte `uint32_t`—these three value semantics are **repository-custom**, with 1/2 diverging from cuBLASLt `cublasLtMatmulSearch_t` (in cuBLASLt, 1=`CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID` and 2–7 are reserved values); only 0 (`BEST_FIT` on both sides) is portable; this divergence is currently dormant, with no execution path in the repository consuming the stored search mode (`Set` stores it, `Get` reads it back, and heuristic does not read it), so it affects no results; see `aclblasLtMatmulPreferenceAttribute_t` for details. The write buffer of `ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` must be 8 bytes (`uint64_t`)—the implementation matches `sizeof(size_t)` and `sizeof(uint64_t)` exactly, and all build targets of this repository are LP64 (AArch64 / x86_64), so both are 8, and a 4-byte write is rejected; the value must not exceed `INT64_MAX`, with `INVALID_VALUE` returned when out of range.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `buf` is null, `sizeInBytes` does not match the size required by the attribute, or the attribute value exceeds the preceding value range. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtMatmulPreferenceGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulPreferenceGetAttribute(aclblasLtMatmulPreference_t pref,
                                                      aclblasLtMatmulPreferenceAttribute_t attr,
                                                      void* buf,
                                                      size_t sizeInBytes,
                                                      size_t* sizeWritten);
```

Queries algorithm search preference descriptor attributes. `sizeWritten` can be `nullptr` (without writing back the required size); when `sizeInBytes=0`, it is probe mode, not writing `buf` and only returning the required byte count through `sizeWritten`. **Intentionally lenient**: the combination of `sizeInBytes=0` and `sizeWritten=nullptr` returns `SUCCESS` in this API, while both cuBLASLt and the repository's `aclblasLtMatmulAlgoCapGetAttribute` return `INVALID_VALUE` for that combination—this attribute family designs `sizeWritten` as optional (a probe discarding the required size is still a legal empty invocation), while the Cap family replicates the guard of cuBLASLt line by line (its error code matrix was formulated row by row per the cuBLASLt documentation); callers requiring a strict rule can pass in a non-null `sizeWritten`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded (including `sizeInBytes=0` probing, and the combination of `sizeInBytes=0` with `sizeWritten=nullptr`). |
| `ACLBLAS_STATUS_INVALID_VALUE` | `pref` is null; or `sizeInBytes` is non-0 while `buf` is null; or the buffer is too small (in that case `sizeWritten` still returns the required byte count, being a lenient superset relative to cuBLASLt—the cuBLASLt documentation states that `sizeWritten` is valid only when `SUCCESS` is returned). |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtMatmulAlgoInit()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoInit(aclblasLtHandle_t lightHandle,
                                        aclblasComputeType_t computeType,
                                        aclDataType scaleType,
                                        aclDataType Atype,
                                        aclDataType Btype,
                                        aclDataType Ctype,
                                        aclDataType Dtype,
                                        int algoId,
                                        aclblasLtMatmulAlgo_t* algo);
```

Initializes the `aclblasLtMatmulAlgo_t` structure according to the algorithm ID and data type combination. `algoId=0` requests the default configuration; the default ID varies with the build architecture: Atlas A2/A3 (arch22) is H0 `0x22000000`, and Ascend 950PR/950DT (arch35) is `0x00808201`. Non-0 values must be algorithm IDs supported by the selected architecture; otherwise, `INVALID_VALUE` is returned.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Initialization succeeded. |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | `lightHandle` is a null pointer. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `algo` is null, `algoId` is negative, or a non-zero `algoId` cannot be decoded. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | The data type combination is not supported. |

#### aclblasLtMatmulAlgoConfigSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoConfigSetAttribute(aclblasLtMatmulAlgo_t* algo,
                                                      aclblasLtMatmulAlgoConfigAttributes_t attr,
                                                      const void* buf,
                                                      size_t sizeInBytes);
```

Sets the configuration attributes of the algorithm descriptor. For the mapping from attributes to internal fields, see `aclblasLtMatmulAlgoConfigAttributes_t`. After each Set, `algoId` is recomputed automatically, where l1k is taken from the K-dimension tile encoded in the high bits of the internal flags of algo (set by Heuristic/AlgoInit, defaulting to 128) and is not reset due to modifying other attributes.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | The attribute is set successfully. |
| `ACLBLAS_STATUS_INVALID_VALUE` | Null pointer, mismatched `sizeInBytes`, value out of range, invalid tileId, or magic validation failure. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | The attribute is read-only (`ALGO_CONFIG_ID`), unsupported (`INNER_SHAPE_ID`), or unrecognized. |

#### aclblasLtMatmulAlgoConfigGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoConfigGetAttribute(const aclblasLtMatmulAlgo_t* algo,
                                                      aclblasLtMatmulAlgoConfigAttributes_t attr,
                                                      void* buf,
                                                      size_t sizeInBytes,
                                                      size_t* sizeWritten);
```

Queries the configuration attributes of the algorithm descriptor. When `sizeInBytes=0`, only the required byte count is returned through `sizeWritten` without writing `buf` (aligned with the cuBLAS probe semantics).

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded (including `sizeInBytes=0` probing). |
| `ACLBLAS_STATUS_INVALID_VALUE` | Null pointer, buffer too small, or magic validation failure. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | The attribute is unrecognized or unsupported. |

#### aclblasLtMatmulAlgoCapGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoCapGetAttribute(const aclblasLtMatmulAlgo_t* algo,
                                                   aclblasLtMatmulAlgoCapAttributes_t cap,
                                                   void* capAttribute,
                                                   size_t capAttributeSize,
                                                   size_t* sizeWritten);
```

Queries the static capability attributes of an algorithm (benchmarked against cuBLASLt `cublasLtMatmulAlgoCapGetAttribute`). Capability values are derived from the static valid domain, independent of the A/B/C/D data types and the encoded configuration inside algo (algo only performs magic validation, enforcing the "initialized" contract). The rule is a hybrid rule: implementation-capability caps report the actual implementation capability (`SPLITK_SUPPORT`=0 / `REDUCTION_SCHEME_MASK`=0 / `STRIDED_BATCH_SUPPORT`=0), and acceptance-domain caps report the Host API acceptance domain (`STAGES_IDS` / `CUSTOM_OPTION_MAX`, self-consistent with `ConfigSet/GetAttribute`). Scalar attributes write 1 `uint32_t`; array attributes (`TILE_IDS` / `STAGES_IDS`) write ascending `uint32_t` arrays. When `capAttributeSize=0`, it is a length probe: `capAttribute` is not written, and only the required byte count is returned through `sizeWritten` (aligned with the cuBLAS length-probe semantics).

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded (including the `capAttributeSize=0` length probe). |
| `ACLBLAS_STATUS_INVALID_VALUE` | `algo` is null, magic validation fails, `capAttributeSize=0` with `sizeWritten` being null, `capAttributeSize!=0` with `capAttribute` being null, or the buffer is too small. When the parameter, algo, or capability value validation fails, `sizeWritten` is not modified; after the capability values are validated and the result write-out phase is entered, `sizeWritten` first returns the required byte count, so the value can still be read even when the buffer is too small. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `cap` is any value outside the enumeration subset (8–12, 14 and above, including the sentinel; `INVALID_ENUM` is not used). |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | securec copy failure (defensive branch, normally unreachable); when the result write-out phase is entered, `sizeWritten` has already first returned the required byte count. |

#### aclblasLtMatmulAlgoGetIds()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoGetIds(aclblasLtHandle_t lightHandle,
                                          aclblasComputeType_t computeType,
                                          aclDataType scaleType,
                                          aclDataType Atype,
                                          aclDataType Btype,
                                          aclDataType Ctype,
                                          aclDataType Dtype,
                                          int requestedAlgoCount,
                                          int algoIdsArray[],
                                          int* returnAlgoCount);
```

Queries the complete set of algorithm IDs supported by aclBLASLt under the specified computation type and data type combination, with each ID being a valid `algoId` input of `aclblasLtMatmulAlgoInit`. IDs are written into `algoIdsArray` in ascending order; when `requestedAlgoCount` is less than the number of available IDs, only the first `requestedAlgoCount` IDs are written, with the actually written count returned through `returnAlgoCount`. The participation of `scaleType` differs by build target: under the **arch35** (Ascend 950 series) implementation, it does not participate in the type combination validation (the parameter is retained), with the legality of the type combination determined only by `computeType` and A/B and C/D (semantics different from the `scaleType` of `aclblasLtMatmulAlgoInit`); under the **arch22** (Atlas A2/A3 series) implementation, it participates in validation, and `NOT_SUPPORTED` is returned when `scaleType` is not `ACL_FLOAT`. `returnAlgoCount` is always written when non-null: any failure return path writes 0, and success writes the actual count.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded. |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | `lightHandle` is a null pointer. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `algoIdsArray` or `returnAlgoCount` is a null pointer, or `requestedAlgoCount <= 0`. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | The data type combination is not supported, or `Ctype` is inconsistent with `Dtype`. |

#### aclblasLtMatmulAlgoGetHeuristic()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoGetHeuristic(aclblasLtHandle_t lightHandle,
                                                aclblasLtMatmulDesc_t matmulDesc,
                                                aclblasLtMatrixLayout_t Adesc,
                                                aclblasLtMatrixLayout_t Bdesc,
                                                aclblasLtMatrixLayout_t Cdesc,
                                                aclblasLtMatrixLayout_t Ddesc,
                                                aclblasLtMatmulPreference_t pref,
                                                int requestedAlgoCount,
                                                aclblasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                                int* returnAlgoCount);
```

Retrieves the available matrix multiplication algorithm heuristic results according to the given matmul descriptor and the A/B/C/D matrix layouts. Results are written into `heuristicResultsArray` according to the internal heuristic rules of the current build target; that order is not a guarantee of measured or estimated computation time, nor a commitment to remain consistent across devices or versions. arch35 (Ascend 950 series) currently ranks by a score matching comprehensive multi-core load balance, L1 utilization, and L0 tile preferences; arch22 (Atlas A2/A3 series) lists candidates by shape-dependent algorithm priority. Callers should not rely on fixed indices representing a fixed performance order, should check each item's state and workspace, and should measure by the actual workload. The actually returned count is written into `returnAlgoCount`. When invoking `aclblasLtMatmul`, `heuristicResultsArray[i].algo` can be passed into the `algo` parameter. `pref` can be null, but **a null preference is not equivalent to explicitly passing in the default preference**: under the arch35 (Ascend 950 series) implementation, the workspace budget is 0 when `pref` is null, while the semantics of a 0-value budget in this repository is "disable budget filtering" (that is, no upper limit), and explicitly passing in a `Create`/`Init` product filters candidates by the default 32MB budget, with different results when candidates requiring more than 32MB workspace exist; under the arch22 (Atlas A2/A3 series) implementation, the budget is the default 32MB when `pref` is null, consistent with explicitly passing in the default preference. Under both implementations, no L0 tile preference is set when `pref` is null.

**Matrix layout restriction**: the matmul kernel supports only row-major order, and the order of all four layouts A/B/C/D must be explicitly set to `ACLBLASLT_ORDER_ROW` (the default of the layout descriptor is `ACLBLASLT_ORDER_COL`). This API currently **does not filter candidates by order**—candidates are still returned under the default COL layout, but the returned candidates can only be executed under ROW layouts: the subsequent `aclblasLtMatmulAlgoCheck` and `aclblasLtMatmul` return `ACLBLAS_STATUS_NOT_SUPPORTED` for any non-ROW layout. Callers should explicitly set all layouts to `ACLBLASLT_ORDER_ROW` before querying. For constraint details, see the [LtMatmul README](../../blasLt/README_en.md).

After a successful return, check `heuristicResultsArray[0 .. returnAlgoCount-1].state` to confirm whether each candidate algorithm is available. Candidate algorithms exceeding the workspace budget in the preference are skipped (not counted in the returned count, with the corresponding result item not written); **the semantics of a 0 budget differs by build target**—the arch35 (Ascend 950 series) implementation reads 0 as "disable budget filtering" (that is, no upper limit, filtering no candidates), while the arch22 (Atlas A2/A3 series) implementation is consistent with cuBLASLt and reads 0 as "zero-byte budget" (keeping only candidates with no workspace requirement); see `aclblasLtMatmulPreferenceAttribute_t` for details. `INVALID_VALUE` is returned when the computation type is incompatible with the input matrix data types, and `heuristicResultsArray[0].state` is written as `INVALID_VALUE`. Regardless of the return code, `returnAlgoCount` is always written (failure paths write 0). In the result items, `wavesCount` is currently a fixed filler value of 1.0 (not representing the measured device utilization), and `reserved` is a reserved field (filled with 0, ignored by callers).

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded (each result item's `state` must be checked further). |
| `ACLBLAS_STATUS_INVALID_VALUE` | `lightHandle`, `matmulDesc`, `Adesc`, `Bdesc`, `Cdesc`, `Ddesc`, `heuristicResultsArray`, or `returnAlgoCount` is null, `requestedAlgoCount` is less than or equal to 0, or the computation type is incompatible with the input matrix data types. |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | No available candidate algorithm (with `returnAlgoCount` being 0 in that case). |

#### aclblasLtMatmulAlgoCheck()

```cpp
aclblasStatus_t aclblasLtMatmulAlgoCheck(aclblasLtHandle_t lightHandle,
                                         aclblasLtMatmulDesc_t operationDesc,
                                         aclblasLtMatrixLayout_t Adesc,
                                         aclblasLtMatrixLayout_t Bdesc,
                                         aclblasLtMatrixLayout_t Cdesc,
                                         aclblasLtMatrixLayout_t Ddesc,
                                         const aclblasLtMatmulAlgo_t* algo,
                                         aclblasLtMatmulHeuristicResult_t* result);
```

Validates whether the given algorithm can be used for the matrix multiplication problem described by `operationDesc` and the four layouts A/B/C/D, and writes the conclusion into `result`. The difference from `aclblasLtMatmulAlgoGetHeuristic`: the latter retrieves candidate algorithms by the library, while this API has the caller specify the algorithm and the library only judges its availability and fills back the required workspace size.

**Matrix layout restriction**: the matmul kernel supports only row-major order, and the order of all four layouts A/B/C/D must be explicitly set to `ACLBLASLT_ORDER_ROW` (the default of the layout descriptor is `ACLBLASLT_ORDER_COL`); when any layout is not set to ROW, this API returns `ACLBLAS_STATUS_NOT_SUPPORTED` directly, no longer silently interpreting it as row-major (aligned with the rejection behavior of `aclblasLtMatmul`). Note that `aclblasLtMatmulAlgoGetHeuristic` does not filter candidates by order, and candidates queried under the default COL layout are rejected by this API; when using the two APIs together, set them uniformly to ROW first.

The no-op case of `m == 0` or `n == 0` is regarded as available, with the `workspaceSize` of `result` being 0 in that case.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | The algorithm can be used for the given problem (including the no-op case), with `result` filled. |
| `ACLBLAS_STATUS_NOT_INITIALIZED` | `lightHandle` is a null pointer, **and all the other pointer parameters are non-null** (the parameter shape check precedes the handle check). |
| `ACLBLAS_STATUS_INVALID_VALUE` | Any pointer parameter other than `lightHandle` is null (this parameter shape check precedes the handle check; when both are null simultaneously, this status is still returned), the `algo` structure is invalid (wrong magic, or a non-0 `algoId` that cannot be decoded), or the problem parameters conflict (unsupported pointer mode, non-float scale type, invalid dimensions/layout/leading dimensions, batch metadata, integer value range, or MXFP k / scale pointer constraints). |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | The algorithm cannot run the given problem (unsupported transpose mode, dtype combination, or matrix order). |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | Internal copy failed. |

#### aclblasLtMatrixTransformDescCreate()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescCreate(aclblasLtMatrixTransformDesc_t* transformDesc,
                                                   aclDataType scaleType);
```

Creates a matrix transform descriptor, specifying the computation (scale) precision type, for use by `aclblasLtMatrixTransform`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Creation succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` is a null pointer. |
| `ACLBLAS_STATUS_ALLOC_FAILED` | Descriptor memory allocation failed. |

#### aclblasLtMatrixTransformDescInit()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescInit(aclblasLtMatrixTransformDesc_t transformDesc,
                                                 aclDataType scaleType);
```

Initializes in place a caller-pre-allocated matrix transform descriptor capsule (such as stack allocation), specifying the computation (scale) precision type, for use by `aclblasLtMatrixTransform`. The parameter surface is consistent with cuBLASLt `cublasLtMatrixTransformDescInit(transformDesc, scaleType)`—transa/transb are **not** Init parameters (the same as cuBLASLt), and are set after initialization through the `TRANSA`/`TRANSB` of `aclblasLtMatrixTransformDescSetAttribute`; when unset, the default `ACLBLAS_OP_N` is kept, with the **attribute values** equivalent to a newly created `Create` descriptor; however, a capsule `Init`ed on caller storage is not byte-identical to a `Create` product—the internal origin flag `heapOwned` is 1 in a `Create` product and 0 in an `Init` product on caller storage, and this difference is exactly the basis for `Destroy` to distinguish the two origins and reject the latter (calling Init on a `Create` product retains that flag; see below).

This function **does not allocate heap memory**, so a descriptor initialized on caller storage **must not** be passed to `aclblasLtMatrixTransformDescDestroy()`—when passed incorrectly, `Destroy` rejects it with `ACLBLAS_STATUS_INVALID_VALUE` (runtime origin protection), rather than performing delete on a non-heap pointer. Calling Init on a **`Create` product** is a "pure reset", consistent with the cuBLASLt semantics of "initializes ... in a previously allocated one": `scaleType` takes the input parameter, the other attributes return to defaults, and the internal heap-origin flag is retained, so the descriptor can still be `Destroy`ed normally; the cuBLASLt-legal "Create → Init (reset and reuse) → Destroy" pattern therefore releases normally without leaking. `transformDesc` is passed by value (consistent with cuBLASLt `cublasLtMatrixTransformDescInit` and the repository's `aclblasLtMatmulDescInit` / `aclblasLtMatmulPreferenceInit`), and must point to caller storage of no less than `sizeof(aclblasLtMatrixTransformDescOpaque_t)` bytes (**[in,out] parameter**: the function first reads back its leading bytes to recognize whether it is a `Create` product and retain its heap-origin bits). The storage entry content must be a **deterministic value**: either zero-initialized (such as `aclblasLtMatrixTransformDescOpaque_t desc{};`), or a product capsule of `Create` / `Init`; passing in uninitialized (indeterminate) storage violates this precondition and is undefined behavior. This is one usage difference from cuBLASLt: the Init of cuBLASLt does not read the storage content and allows uninitialized handle declarations; this implementation requires a deterministic entry due to the origin-bit retention mechanism. All-zero bytes never match the internal magic number, so zero-initialized storage always takes the pure-reset path (origin bit 0, with `Destroy` rejecting), and will not be mislabeled as heap-origin.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Initialization succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` is a null pointer. |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | Internal copy failed. |

#### aclblasLtMatrixTransformDescDestroy()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescDestroy(const aclblasLtMatrixTransformDesc_t transformDesc);
```

Destroys a previously created matrix transform descriptor.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Destruction succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` is a null pointer, or the capsule is not a product of `aclblasLtMatrixTransformDescCreate()` (an `Init` capsule on caller storage / corrupted / foreign capsule, with origin and magic protection rejecting it before delete). Calling `Init` on a `Create` product retains `heapOwned=1`, so such capsules can still be destroyed normally. |

#### aclblasLtMatrixTransformDescSetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescSetAttribute(aclblasLtMatrixTransformDesc_t transformDesc,
                                                         aclblasLtMatrixTransformDescAttribute_t attr,
                                                         const void* buf,
                                                         size_t sizeInBytes);
```

Sets matrix transform descriptor attributes, such as `TRANSA`/`TRANSB` (`aclblasOperation_t`) and pointer mode. For details, see `aclblasLtMatrixTransformDescAttribute_t`. `SCALE_TYPE` can be overridden in the Set phase, but its value must be a precision supported by the transform engine (`ACL_FLOAT` / `ACL_BF16` / `ACL_INT32`), with other `aclDataType` values rejected. `TRANSA` / `TRANSB` are likewise validated against the value domain in the Set phase, with the whitelist in the same domain as the runtime determination of the transform engine (`ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C`, with C treated as T—this library has no complex dtype); out-of-range values return `INVALID_VALUE` instead of being stored first and failing only at the `aclblasLtMatrixTransform` phase; this rule is consistent with the Set-phase whitelist of the `ORDER` attribute of `MatrixLayout` in this repository. `POINTER_MODE` **accepts only `ACLBLASLT_POINTER_MODE_HOST`(0)**: the scalar execution chain of `aclblasLtMatrixTransform` always dereferences alpha/beta as host pointers, and this library has not implemented the device pointer mode, so a non-HOST value returns `NOT_SUPPORTED` at the Set phase, rather than being recorded and then silently interpreting a device address as a host pointer at the execution phase; cuBLASLt supports `CUBLASLT_POINTER_MODE_DEVICE` for this attribute, and migration code depending on device-side scalars receives a loud rejection here. The validation order is: descriptor null check and magic validation → `buf` null check → `sizeInBytes` validation → `attr` recognition and value-domain validation; therefore, an invalid `sizeInBytes` combined with an unrecognized `attr` returns `INVALID_VALUE` (the size check precedes attr recognition).

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` or `buf` is null, descriptor magic validation fails, `sizeInBytes` does not match, or the attribute value is out of range (`SCALE_TYPE` is not a precision supported by the transform engine; `TRANSA` / `TRANSB` are not `ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C`). |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute; or `attr` is `POINTER_MODE` while the value is not `ACLBLASLT_POINTER_MODE_HOST` (this library implements only the host pointer mode). |

#### aclblasLtMatrixTransformDescGetAttribute()

```cpp
aclblasStatus_t aclblasLtMatrixTransformDescGetAttribute(aclblasLtMatrixTransformDesc_t transformDesc,
                                                         aclblasLtMatrixTransformDescAttribute_t attr,
                                                         void* buf,
                                                         size_t sizeInBytes,
                                                         size_t* sizeWritten);
```

Queries matrix transform descriptor attributes. The descriptor must have been created by `aclblasLtMatrixTransformDescCreate` and not destroyed (internal magic validation; uninitialized or corrupted descriptors return `INVALID_VALUE`). `sizeWritten` can be `nullptr` (without writing back the required size); when `sizeInBytes=0`, it is probe mode, not writing `buf` and only returning the required byte count through `sizeWritten`. **Intentionally lenient**: the combination of `sizeInBytes=0` and `sizeWritten=nullptr` returns `SUCCESS` in this API, while both cuBLASLt and the repository's `aclblasLtMatmulAlgoCapGetAttribute` return `INVALID_VALUE` for that combination—this attribute family designs `sizeWritten` as optional (a probe discarding the required size is still a legal empty invocation), while the Cap family replicates the guard of cuBLASLt line by line (its error code matrix was formulated row by row per the cuBLASLt documentation); callers requiring a strict rule can pass in a non-null `sizeWritten`.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Query succeeded (including `sizeInBytes=0` probing, and the combination of `sizeInBytes=0` with `sizeWritten=nullptr`). |
| `ACLBLAS_STATUS_INVALID_VALUE` | `transformDesc` is null or descriptor magic validation fails; or `sizeInBytes` is non-0 while `buf` is null; or the buffer is too small (in that case `sizeWritten` still returns the required byte count, being a lenient superset relative to cuBLASLt—the cuBLASLt documentation states that `sizeWritten` is valid only when `SUCCESS` is returned). |
| `ACLBLAS_STATUS_NOT_SUPPORTED` | `attr` is not a recognized attribute. |

#### aclblasLtLoggerSetFile()

```cpp
aclblasStatus_t aclblasLtLoggerSetFile(FILE* file);
```

Sets the log output file handle. After registration, that file handle must not be closed, unless this function is called again to switch to another file handle. If this function has never been called, logs are by default output to stdout.

| Parameter | Description |
|---|---|
| `file` | An opened file pointer with write permission. |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `file` is a null pointer. |

#### aclblasLtLoggerSetLevel()

```cpp
aclblasStatus_t aclblasLtLoggerSetLevel(int level);
```

Sets the log level. Log messages are output only when allowed by the mask and the level matches. For the values, see `aclblasLtLogLevel_t`, with a valid range of [0, 5].

| Parameter | Description |
|---|---|
| `level` | Log level; see `aclblasLtLogLevel_t` for the values. |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `level` is not a valid log level. |

#### aclblasLtLoggerSetMask()

```cpp
aclblasStatus_t aclblasLtLoggerSetMask(int mask);
```

Sets the log mask, controlling the output of each type of message in the form of a bit mask. The value is a bitwise OR combination of the `aclblasLtLogMask_t` flags (for example, `5` = Error + Hints).

| Parameter | Description |
|---|---|
| `mask` | Log mask (bitwise OR of `ACLBLASLT_LOG_MASK_*`). |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |

#### aclblasLtLoggerForceDisable()

```cpp
aclblasStatus_t aclblasLtLoggerForceDisable(void);
```

Forcibly disables logging. After the invocation, logging cannot be re-enabled through any other Logger API or environment variable within the lifetime of the entire process.

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Logging has been disabled successfully. |

#### aclblasLtLoggerSetCallback()

```cpp
aclblasStatus_t aclblasLtLoggerSetCallback(aclblasLtLoggerCallback_t callback);
```

Sets the log callback function. After setting, log messages are passed to the callback function instead of being written to a file or stdout. Passing `nullptr` clears the set callback.

| Parameter | Description |
|---|---|
| `callback` | Callback function pointer; see `aclblasLtLoggerCallback_t`. Passing `nullptr` clears the callback. |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | Setting succeeded. |

#### aclblasLtLoggerOpenFile()

```cpp
aclblasStatus_t aclblasLtLoggerOpenFile(const char* logFile);
```

Opens the log file by path and sets it as the log output target. The file handle is managed inside the library, and is closed automatically when the log output is reconfigured or the program exits.

| Parameter | Description |
|---|---|
| `logFile` | Log file path. |

| Return Value | Meaning |
|---|---|
| `ACLBLAS_STATUS_SUCCESS` | The file is opened successfully. |
| `ACLBLAS_STATUS_INVALID_VALUE` | `logFile` is a null pointer. |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | The file cannot be opened. |

## aclBLAS Level 1 Function Reference

Level 1 APIs perform operations between vectors, with typical operations including vector scaling (scal), vector addition (axpy), dot product (dot), norm (nrm2), element swap (swap), etc.

The operator API list is as follows:

| API Name | Description |
|---|---|
| [aclblasSasum](../../blas/asum/README_en.md) | Sum of absolute values of a real-valued vector |
| [aclblasScasum](../../blas/asum/README_en.md) | Sum of absolute value components of a complex (complex64) vector (supported on Ascend 950PR) |
| [aclblasSaxpy](../../blas/axpy/README_en.md) | Single-precision floating-point AXPY (y = αx + y) |
| [aclblasCaxpy](../../blas/axpy/README_en.md) | Complex AXPY |
| [aclblasAxpyEx](../../blas/axpy_ex/README_en.md) | Mixed-precision vector AXPY (alpha is FP32, and x/y support FP16/BF16/FP32) |
| [aclblasScopy](../../blas/copy/README_en.md) | Single-precision floating-point vector copy |
| [aclblasCcopy](../../blas/copy/README_en.md) | Complex vector copy |
| [aclblasScopy_legacy](../../blas/copy/README_en.md) | Single-precision floating-point vector copy (legacy API) |
| [aclblasSdot](../../blas/dot/README_en.md) | Real-valued vector dot product |
| [aclblasCdotu](../../blas/dot/README_en.md) | Complex dot product without conjugation |
| [aclblasCdotc](../../blas/dot/README_en.md) | Conjugated complex dot product |
| [aclblasDotEx](../../blas/dotex/README_en.md) | Extended-precision vector dot product |
| [aclblasIsamax](../../blas/iamax/README_en.md) | Finds the index of the element with the maximum absolute value in a vector |
| [aclblasIcamax](../../blas/iamax/README_en.md) | Finds the index of the element with the maximum absolute value in a complex vector |
| [aclblasIsamin](../../blas/iamin/README_en.md) | Finds the index of the element with the minimum absolute value in a vector |
| [aclblasIcamin](../../blas/iamin/README_en.md) | Finds the index of the element with the minimum magnitude in a complex vector |
| [aclblasSnrm2](../../blas/nrm2/README_en.md) | Euclidean norm of a real-valued vector |
| [aclblasScnrm2](../../blas/nrm2/README_en.md) | Euclidean norm of a complex vector |
| [aclblasSnrm2Ex](../../blas/nrm2/README_en.md) | Extended-precision Euclidean norm (supporting FP16/FP32 inputs) |
| [aclblasCsrot](../../blas/rot/README_en.md) | Planar rotation of a complex vector |
| [aclblasSrot](../../blas/rot/README_en.md) | Planar rotation of a single-precision real-valued vector |
| [aclblasCrot](../../blas/rot/README_en.md) | Planar rotation of a complex vector (the rotation sine is complex, and the y update uses its conjugate) |
| [aclblasRotEx](../../blas/rotex/README_en.md) | Mixed-precision Givens vector rotation |
| [aclblasSrotm](../../blas/rotm/README_en.md) | Modified Givens rotation of a real-valued vector |
| [aclblasSrotmg](../../blas/rotmg/README_en.md) | Constructs modified Givens rotation parameters |
| [aclblasSrotg](../../blas/rotg/README_en.md) | Single-precision construction of Givens rotation parameters |
| [aclblasCrotg](../../blas/rotg/README_en.md) | Single-precision complex construction of Givens rotation parameters |
| [aclblasSscal](../../blas/scal/README_en.md) | Real-valued vector multiplied by a scalar |
| [aclblasCscal](../../blas/scal/README_en.md) | Complex vector multiplied by a complex scalar |
| [aclblasCsscal](../../blas/scal/README_en.md) | Complex vector multiplied by a real-valued scalar |
| [aclblasScalex](../../blas/scalex/README_en.md) | Mixed-precision vector scalar multiplication |
| [aclblasSswap](../../blas/swap/README_en.md) | Real-valued vector swap |
| [aclblasCswap](../../blas/swap/README_en.md) | Complex vector swap |

## aclBLAS Level 2 Function Reference

Level 2 APIs perform operations between matrices and vectors, with typical operations including general matrix-vector multiplication (gemv), symmetric matrix-vector multiplication (symv), rank-1 update (ger), triangular matrix-vector multiplication (trmv), etc.

The operator API list is as follows:

| API Name | Description |
|---|---|
| [aclblasSgbmv](../../blas/gbmv/README_en.md) | Single-precision floating-point banded matrix-vector multiplication |
| [aclblasCgbmv](../../blas/gbmv/README_en.md) | Single-precision complex banded matrix-vector multiplication |
| [aclblasSgemv](../../blas/gemv/README_en.md) | Single-precision floating-point matrix-vector multiplication |
| [aclblasCgemv](../../blas/gemv/README_en.md) | Complex matrix-vector multiplication |
| [aclblasSgemvBatched](../../blas/gemv_batched/README_en.md) | Single-precision batched matrix-vector multiplication |
| [aclblasHSHgemvBatched](../../blas/gemv_batched/README_en.md) | FP16 input/output batched matrix-vector multiplication |
| [aclblasHSSgemvBatched](../../blas/gemv_batched/README_en.md) | FP16 input/FP32 output batched matrix-vector multiplication |
| [aclblasTSTgemvBatched](../../blas/gemv_batched/README_en.md) | BF16 input/BF16 output batched matrix-vector multiplication (T precision variant) |
| [aclblasTSSgemvBatched](../../blas/gemv_batched/README_en.md) | BF16 input/FP32 output batched matrix-vector multiplication (T precision variant) |
| [aclblasCgemvBatched](../../blas/gemv_batched/README_en.md) | Complex batched matrix-vector multiplication |
| [aclblasSgemvStridedBatched](../../blas/gemv_strided_batched/README_en.md) | FP32 batched strided matrix-vector multiplication |
| [aclblasHSHgemvStridedBatched](../../blas/gemv_strided_batched/README_en.md) | FP16 input/output batched strided matrix-vector multiplication |
| [aclblasHSSgemvStridedBatched](../../blas/gemv_strided_batched/README_en.md) | FP16 input/FP32 output batched strided matrix-vector multiplication |
| [aclblasTSTgemvStridedBatched](../../blas/gemv_strided_batched/README_en.md) | BF16 input/output batched strided matrix-vector multiplication (T precision variant) |
| [aclblasTSSgemvStridedBatched](../../blas/gemv_strided_batched/README_en.md) | BF16 input/FP32 output batched strided matrix-vector multiplication (T precision variant) |
| [aclblasSger](../../blas/ger/README_en.md) | Single-precision floating-point matrix rank-1 update |
| [aclblasCgeru](../../blas/ger/README_en.md) | Complex matrix rank-1 update without conjugation |
| [aclblasCgerc](../../blas/gerc/README_en.md) | Complex matrix conjugated rank-1 update |
| [aclblasSsbmv](../../blas/sbmv/README_en.md) | Single-precision floating-point symmetric banded matrix-vector multiplication |
| [aclblasCsbmv](../../blas/sbmv/README_en.md#aclblascsbmv) | Single-precision complex symmetric banded matrix-vector multiplication |
| [aclblasChbmv](../../blas/sbmv/README_en.md#aclblaschbmv) | Single-precision complex Hermitian banded matrix-vector multiplication |
| [aclblasSspmv](../../blas/spmv/README_en.md) | Single-precision floating-point symmetric packed matrix-vector multiplication |
| [aclblasChpmv](../../blas/spmv/README_en.md#aclblaschpmv) | Single-precision complex Hermitian packed matrix-vector multiplication |
| [aclblasSspr](../../blas/spr/README_en.md) | Single-precision symmetric packed rank-1 update |
| [aclblasChpr](../../blas/hpr/README_en.md) | Single-precision complex Hermitian packed rank-1 update |
| [aclblasSspr2](../../blas/spr2/README_en.md) | Rank-2 update of a symmetric matrix in packed format, single-precision |
| [aclblasChpr2](../../blas/spr2/README_en.md) | Single-precision complex Hermitian packed rank-2 update |
| [aclblasSsymv](../../blas/symv/README_en.md) | Single-precision symmetric matrix-vector multiplication |
| [aclblasCsymv](../../blas/symv/README_en.md) | Single-precision complex symmetric matrix-vector multiplication |
| [aclblasChemv](../../blas/symv/README_en.md) | Single-precision complex Hermitian matrix-vector multiplication (supporting Atlas A2 / A3 and Ascend 950PR) |
| [aclblasStbmv](../../blas/tbmv/README_en.md) | Single-precision triangular banded matrix-vector multiplication (standard API) |
| [aclblasCtbmv](../../blas/tbmv/README_en.md) | Single-precision complex triangular banded matrix-vector multiplication (standard API) |
| [aclblasStbmv_legacy](../../blas/tbmv/README_en.md) | Single-precision triangular banded matrix-vector multiplication (legacy API) |
| [aclblasStpmv](../../blas/tpmv/README_en.md) | Single-precision triangular packed matrix-vector multiplication (standard API) |
| [aclblasCtpmv](../../blas/tpmv/README_en.md) | Single-precision complex triangular packed matrix-vector multiplication |
| [aclblasStpmv_legacy](../../blas/tpmv/README_en.md) | Single-precision triangular packed matrix-vector multiplication (legacy API) |
| [aclblasStpsv](../../blas/tpsv/README_en.md) | Single-precision triangular packed matrix solver |
| [aclblasCtpsv](../../blas/tpsv/README_en.md) | Single-precision complex triangular packed matrix solver |
| [aclblasStpttr](../../blas/tpttr/README_en.md) | Single-precision packed triangular matrix expanded into a regular matrix |
| [aclblasCtpttr](../../blas/tpttr/README_en.md#aclblasctpttr) | Single-precision complex packed triangular matrix unpacked by column |
| [aclblasStrmv](../../blas/trmv/README_en.md) | Real-valued triangular matrix-vector multiplication |
| [aclblasCtrmv](../../blas/trmv/README_en.md) | Complex triangular matrix-vector multiplication |
| [aclblasStrsv](../../blas/trsv/README_en.md) | Single-precision triangular matrix solver |
| [aclblasCtrsv](../../blas/trsv/README_en.md#aclblasctrsv) | Single-precision complex triangular matrix solver |
| [aclblasStbsv](../../blas/tbsv/README_en.md) | Single-precision triangular banded system solver |
| [aclblasCtbsv](../../blas/tbsv/README_en.md) | Single-precision complex triangular banded system solver |
| [aclblasStrttp](../../blas/trttp/README_en.md) | Single-precision regular triangular matrix compressed to packed format |
| [aclblasCtrttp](../../blas/trttp/README_en.md#aclblasctrttp) | Single-precision complex regular triangular matrix compressed to packed format |
| [aclblasSsyr](../../blas/syr/README_en.md) | Single-precision symmetric rank-1 update |
| [aclblasCsyr](../../blas/syr/README_en.md) | Single-precision complex symmetric rank-1 update (no conjugation) |
| [aclblasCher](../../blas/syr/README_en.md) | Single-precision complex Hermitian rank-1 update (Ascend 950PR / Ascend 950DT) |
| [aclblasSsyr2](../../blas/syr2/README_en.md) | Single-precision symmetric rank-2 update |
| [aclblasCsyr2](../../blas/syr2/README_en.md) | Single-precision complex symmetric rank-2 update (no conjugation) |
| [aclblasCher2](../../blas/syr2/README_en.md) | Single-precision complex Hermitian rank-2 update |

## aclBLAS Level 3 Function Reference

Level 3 APIs perform operations between matrices, with typical operations including symmetric matrix multiplication (symm), grouped batched GEMM, batched LAPACK factorization and solving, etc.

The operator API list is as follows:

| API Name | Description |
|---|---|
| [aclblasSgemm](../../blas/gemm/README_en.md) | Single-precision floating-point general matrix multiplication |
| [aclblasCgemm](../../blas/gemm/README_en.md) | Complex general matrix multiplication |
| [aclblasHgemm](../../blas/gemm/README_en.md#aclblashgemm) | Half-precision floating-point general matrix multiplication (FLOAT32 accumulation) |
| [aclblasCgemm3m](../../blas/gemm/README_en.md#aclblascgemm3m) | Complex three-multiplication general matrix multiplication (supporting Atlas A2 / A3 and Ascend 950PR) |
| [aclblasSgemmBatched](../../blas/gemm_batched/README_en.md) | Single-precision floating-point batched matrix multiplication |
| [aclblasCgemmBatched](../../blas/gemm_batched/README_en.md) | Single-precision complex batched matrix multiplication |
| [aclblasHgemmBatched](../../blas/gemm_batched/README_en.md#aclblashgemmbatched) | Half-precision floating-point batched matrix multiplication (supported on Ascend 950PR) |
| [aclblasHgemmStridedBatched](../../blas/gemm/README_en.md) | Half-precision fixed-stride batched matrix multiplication (FP32 accumulation) |
| [aclblasSgemmStridedBatched](../../blas/gemm_strided_batched/README_en.md) | Single-precision floating-point batched strided matrix multiplication |
| [aclblasCgemmStridedBatched](../../blas/gemm_strided_batched/README_en.md) | Single-precision complex batched strided matrix multiplication |
| [aclblasCgemm3mStridedBatched](../../blas/gemm/README_en.md) | Complex 3M-method fixed-stride batched matrix multiplication |
| [aclblasSgemm3m](../../blas/gemm3m/README_en.md) | Single-precision 3M-method matrix multiplication |
| [aclblasSgemmGroupedBatched](../../blas/gemm_grouped_batched/README_en.md) | Single-precision floating-point grouped batched matrix multiplication |
| [aclblasSsyrk](../../blas/syrk/README_en.md) | Single-precision symmetric rank-k update |
| [aclblasCsyrk](../../blas/syrk/README_en.md) | Single-precision complex symmetric rank-k update |
| [aclblasSsyr2k](../../blas/syr2k/README_en.md) | Single-precision floating-point symmetric rank-2k update |
| [aclblasCsyr2k](../../blas/syr2k/README_en.md) | Single-precision complex symmetric rank-2k update |
| [aclblasSsyrkx](../../blas/syrkx/README_en.md) | Extended single-precision floating-point symmetric rank-k update (A≠B) |
| [aclblasCsyrkx](../../blas/syrkx/README_en.md) | Extended single-precision complex symmetric rank-k update (A≠B) |
| [aclblasCsyrkEx](../../blas/syrk/README_en.md) | Extended single-precision complex symmetric rank-k update (Atlas 950PR) |
| [aclblasCherk](../../blas/herk/README_en.md) | Single-precision complex Hermitian rank-k update |
| [aclblasCherkEx](../../blas/herk/README_en.md#aclblascherkex) | Extended single-precision complex Hermitian rank-k update (Ascend 950PR, supporting complex64 and complex-int8 inputs) |
| [aclblasCherk3mEx](../../blas/herk/README_en.md#aclblascherk3mex) | Single-precision complex 3M (three-multiplication) Hermitian rank-k update (Atlas 950PR), supporting interleaved complex-int8 and complex64 inputs |
| [aclblasCherkx](../../blas/herkx/README_en.md) | Extended single-precision complex Hermitian rank-k update (A≠B) |
| [aclblasCher2k](../../blas/her2k/README_en.md) | Single-precision complex Hermitian rank-2k update |
| [aclblasSsymm](../../blas/symm/README_en.md) | Single-precision floating-point symmetric matrix multiplication |
| [aclblasCsymm](../../blas/symm/README_en.md) | Single-precision complex symmetric matrix multiplication |
| [aclblasChemm](../../blas/hemm/README_en.md) | Single-precision complex Hermitian matrix multiplication |
| [aclblasStrmm](../../blas/trmm/README_en.md) | Single-precision floating-point triangular matrix multiplication |
| [aclblasCtrmm](../../blas/trmm/README_en.md) | Single-precision complex triangular matrix multiplication |
| [aclblasStrsm](../../blas/trsm/README_en.md#aclblasstrsm) | Single-precision triangular matrix linear system solver |
| [aclblasStrsmBatched](../../blas/trsmbatched/README_en.md) | Single-precision floating-point batched triangular solver |
| [aclblasCtrsmBatched](../../blas/trsmbatched/README_en.md) | Single-precision complex batched triangular solver (Atlas 950PR) |
| [aclblasSgelsBatched](../../blas/gels_batched/README_en.md) | Single-precision batched least-squares/minimum-norm solver |
| [aclblasSgeqrfBatched](../../blas/geqrf_batched/README_en.md) | Single-precision batched QR factorization |
| [aclblasSgetrfBatched](../../blas/getrf_batched/README_en.md) | Single-precision batched LU factorization (with partial pivoting) |
| [aclblasCgetrfBatched](../../blas/getrf_batched/arch35/README_en.md) | Single-precision complex batched LU factorization (with partial pivoting) |
| [aclblasSgetriBatched](../../blas/getri_batched/README_en.md) | Single-precision batched matrix inversion |
| [aclblasCgetriBatched](../../blas/getri_batched/README_en.md) | Single-precision complex batched matrix inversion |
| [aclblasSgetrsBatched](../../blas/getrs_batched/README_en.md) | Single-precision batched linear system solver |
| [aclblasSmatinvBatched](../../blas/matinv_batched/README_en.md) | Single-precision batched matrix inversion |
| [aclblasCtrsm](../../blas/trsm/README_en.md#aclblasctrsm) | Single-precision complex triangular matrix linear system solver (Ascend 950PR) |

## BLAS-like Extension

BLAS-like Extension provides matrix extension APIs beyond the standard BLAS Level 1/2/3, including diagonal matrix multiplication (DGMM), matrix addition (GEAM), extended GEMM, and element-wise matrix operations. `aclblasGemmEx` has 19 parameters, including computeType/algo; `aclblasSgemmEx` and `aclblasCgemmEx` each have 17 parameters, including the aclDataType of A/B/C but not computeType/algo. The supported type combinations are subject to the implementation descriptions of each architecture.

The operator API list is as follows:

| API Name | Description |
|---|---|
| [aclblasSgeam](../../blas/geam/README_en.md) | Single-precision matrix addition: C = alpha \* op(A) + beta \* op(B) |
| [aclblasCgeam](../../blas/geam/README_en.md) | Complex matrix addition: C = alpha \* op(A) + beta \* op(B) |
| [aclblasSdgmm](../../blas/dgmm/README_en.md) | Diagonal matrix multiplied by a single-precision matrix (scaling by rows or columns) |
| [aclblasCdgmm](../../blas/dgmm/README_en.md) | Diagonal matrix multiplied by a complex matrix (currently supporting the LEFT mode) |
| [aclblasGemmEx](../../blas/gemm_ex/README_en.md) | Extended general matrix multiplication API, supporting independent data types for A/B/C |
| [aclblasSgemmEx](../../blas/gemm_ex/README_en.md) | Single-precision general matrix multiplication (supporting transposition and alpha/beta scaling) |
| [aclblasCgemmEx](../../blas/gemm_ex/README_en.md) | Extended complex general matrix multiplication, with the element types of A/B/C independently specifiable |
| [aclblasGemmBatchedEx](../../blas/gemm_batched_ex/README_en.md) | Batched extension API for general matrix multiplication |
| [aclblasGemmStridedBatchedEx](../../blas/gemm_strided_batched_ex/README_en.md) | Strided batched extension API for general matrix multiplication |
| [aclblasGemmGroupedBatchedEx](../../blas/gemm_grouped_batched_ex/README_en.md) | Grouped batched extension API for general matrix multiplication |
| [aclblasComplexMatDot](../../extensions/complexmatdot/README_en.md) | Element-wise dot product of complex matrices |

## aclBLASLt Datatypes Reference

### aclblasLtLoggerCallback_t

Log callback function pointer type. After being set through `aclblasLtLoggerSetCallback`, in-library log messages are output through this callback, replacing file or stdout output.

```c
typedef void (*aclblasLtLoggerCallback_t)(int logLevel,
                                          const char* functionName,
                                          const char* message);
```

| Parameter | Description |
|---|---|
| `logLevel` | Level of the log message; see `aclblasLtLogLevel_t`. |
| `functionName` | API function name that produced the log. |
| `message` | Log message text (null-terminated). |

### aclblasLtLogLevel_t

aclBLASLt log level enumeration, with values one-to-one corresponding to the `CUBLASLT_LOG_LEVEL` of cuBLASLt.

| Value | Meaning |
|---|---|
| `ACLBLASLT_LOG_LEVEL_OFF` (0) | Disables logging (default). |
| `ACLBLASLT_LOG_LEVEL_ERROR` (1) | Records errors only. |
| `ACLBLASLT_LOG_LEVEL_TRACE` (2) | Records the API invocation parameters and key information of kernel launches. |
| `ACLBLASLT_LOG_LEVEL_HINTS` (3) | Records hints that may improve performance. |
| `ACLBLASLT_LOG_LEVEL_INFO` (4) | Records general information of library execution. |
| `ACLBLASLT_LOG_LEVEL_API_TRACE` (5) | Records the parameters and key information of all API invocations. |

### aclblasLtLogMask_t

aclBLASLt log mask bit-flag enumeration, controlling the output of each type of message through bitwise combination. The values one-to-one correspond to the `CUBLASLT_LOG_MASK` of cuBLASLt.

| Value | Meaning |
|---|---|
| `ACLBLASLT_LOG_MASK_OFF` (0) | Off. |
| `ACLBLASLT_LOG_MASK_ERROR` (1) | Error messages. |
| `ACLBLASLT_LOG_MASK_TRACE` (2) | Kernel launch tracing. |
| `ACLBLASLT_LOG_MASK_HINTS` (4) | Performance hints. |
| `ACLBLASLT_LOG_MASK_INFO` (8) | General information. |
| `ACLBLASLT_LOG_MASK_API_TRACE` (16) | API tracing. |

### aclblasLtOrder_t

Specifies the memory layout order of a matrix. Used by the `ACLBLASLT_MATRIX_LAYOUT_ORDER` attribute.

| Value | Meaning |
|---|---|
| `ACLBLASLT_ORDER_COL` (0) | Column-major order. |
| `ACLBLASLT_ORDER_ROW` (1) | Row-major order. |
| `ACLBLASLT_ORDER_COL32` (2) | 32-column composite blocking, column-major within blocks. |
| `ACLBLASLT_ORDER_COL4_4R2_8C` (3) | 32-column 8-row composite quantization blocking. |
| `ACLBLASLT_ORDER_COL32_2R_4R4` (4) | 32-column 32-row composite quantization blocking. |

### aclblasLtPropertyType_t

The library property types queried by `aclblasLtGetProperty`.

| Value | Meaning |
|---|---|
| `ACLBLASLT_PROPERTY_MAJOR_VERSION` (0) | Major version number. |
| `ACLBLASLT_PROPERTY_MINOR_VERSION` (1) | Minor version number. |
| `ACLBLASLT_PROPERTY_PATCH_LEVEL` (2) | Patch version number. |

### aclblasLtEpilogue_t

Specifies the post-processing (epilogue) fusion operation on the matrix multiplication result, set through the `ACLBLASLT_MATMUL_DESC_EPILOGUE` attribute. The value is a bit mask and can be combined (for example, `BIAS | RELU` = 6). `AUX` variants additionally write the raw GEMM result into an auxiliary buffer.

| Value | Meaning |
|---|---|
| `ACLBLASLT_EPILOGUE_DEFAULT` (1) | No special post-processing; scale / quantization executed when necessary. |
| `ACLBLASLT_EPILOGUE_RELU` (2) | Applies ReLU point-wise to the result (`x := max(x, 0)`). |
| `ACLBLASLT_EPILOGUE_BIAS` (4) | Broadcasts and adds a bias vector; the bias length must equal the row count of D with a stride of 1. |
| `ACLBLASLT_EPILOGUE_RELU_BIAS` (6) | Adds the bias first, and then applies ReLU. |
| `ACLBLASLT_EPILOGUE_GELU` (32) | Applies GELU point-wise to the result (`x := GELU(x)`). |
| `ACLBLASLT_EPILOGUE_GELU_BIAS` (36) | Adds the bias first, and then applies GELU. |
| `ACLBLASLT_EPILOGUE_RELU_AUX` (130) | Outputs the raw GEMM result to an auxiliary buffer, and then applies ReLU. |
| `ACLBLASLT_EPILOGUE_RELU_AUX_BIAS` (134) | Outputs the biased GEMM result to an auxiliary buffer, and then applies ReLU. |
| `ACLBLASLT_EPILOGUE_DRELU` (136) | Applies the ReLU gradient transform, requiring an extra auxiliary input. |
| `ACLBLASLT_EPILOGUE_DRELU_BGRAD` (152) | Applies the ReLU gradient transform and computes the gradient of the bias, requiring an extra auxiliary input. |
| `ACLBLASLT_EPILOGUE_GELU_AUX` (160) | Outputs the raw GEMM result to an auxiliary buffer, and then applies GELU. |
| `ACLBLASLT_EPILOGUE_GELU_AUX_BIAS` (164) | Outputs the biased GEMM result to an auxiliary buffer, and then applies GELU. |
| `ACLBLASLT_EPILOGUE_DGELU` (192) | Applies the GELU gradient transform, requiring an extra auxiliary input. |
| `ACLBLASLT_EPILOGUE_DGELU_BGRAD` (208) | Applies the GELU gradient transform and computes the gradient of the bias, requiring an extra auxiliary input. |
| `ACLBLASLT_EPILOGUE_BGRADA` (256) | Computes the bias gradient of A and outputs the GEMM result. |
| `ACLBLASLT_EPILOGUE_BGRADB` (512) | Computes the bias gradient of B and outputs the GEMM result. |
| `ACLBLASLT_EPILOGUE_SIGMOID` (1024) | Applies the sigmoid activation function point-wise to the result. |
| `ACLBLASLT_EPILOGUE_SWISH_EXT` (65536) | Applies Swish point-wise to the result (`x := Swish(x, 1)`). |
| `ACLBLASLT_EPILOGUE_SWISH_BIAS_EXT` (65540) | Adds the bias first, and then applies Swish. |
| `ACLBLASLT_EPILOGUE_CLAMP_EXT` (131072) | Clamps the result point-wise (`x := max(alpha, min(x, beta))`). |
| `ACLBLASLT_EPILOGUE_CLAMP_BIAS_EXT` (131076) | Adds the bias first, and then clamps. |
| `ACLBLASLT_EPILOGUE_CLAMP_AUX_EXT` (131200) | Outputs the raw GEMM result to an auxiliary buffer, and then clamps. |
| `ACLBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT` (131204) | Outputs the biased GEMM result to an auxiliary buffer, and then clamps. |

### aclblasLtMatrixLayoutAttribute_t

The configurable attributes of the matrix layout descriptor, used by `aclblasLtMatrixLayoutSetAttribute` / `aclblasLtMatrixLayoutGetAttribute`. The values one-to-one correspond to the measured authoritative values of the cuBLASLt `cublasLtMatrixLayoutAttribute_t` subset 0–6 (stable across CUDA 11.0.3–13.2.0, migration friendly); the `PLANE_OFFSET`(7)/`BATCH_MODE`(8) of cuBLASLt have no repository counterpart and are intentionally not included in the enumeration, and any value outside the subset returns `NOT_SUPPORTED` for Set/Get.

| Value | Meaning | Data Type | Default |
|---|---|---|---|
| `ACLBLASLT_MATRIX_LAYOUT_TYPE` (0) | Matrix data type; see `aclDataType`. | `uint32_t` | Specified at creation |
| `ACLBLASLT_MATRIX_LAYOUT_ORDER` (1) | Memory order; see `aclblasLtOrder_t`. | `int32_t` | `ACLBLASLT_ORDER_COL` |
| `ACLBLASLT_MATRIX_LAYOUT_ROWS` (2) | Row count. | `uint64_t` | Specified at creation |
| `ACLBLASLT_MATRIX_LAYOUT_COLS` (3) | Column count. | `uint64_t` | Specified at creation |
| `ACLBLASLT_MATRIX_LAYOUT_LD` (4) | Leading dimension (element count). | `int64_t` | Specified at creation |
| `ACLBLASLT_MATRIX_LAYOUT_BATCH_COUNT` (5) | Batch count. | `int32_t` | 1 |
| `ACLBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET` (6) | Strided-batch offset (element count). | `int64_t` | 0 |

### aclblasLtMatmulDescAttribute_t

The configurable attributes of the matrix multiplication descriptor, used by `aclblasLtMatmulDescSetAttribute` / `aclblasLtMatmulDescGetAttribute`.

| Value | Meaning | Data Type | Default |
|---|---|---|---|
| `ACLBLASLT_MATMUL_DESC_TRANSA` (0) | Transform operation on matrix A; see `aclblasOperation_t`. | `int32_t` | `ACLBLAS_OP_N` |
| `ACLBLASLT_MATMUL_DESC_TRANSB` (1) | Transform operation on matrix B; see `aclblasOperation_t`. | `int32_t` | `ACLBLAS_OP_N` |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE` (2) | Epilogue post-processing; see `aclblasLtEpilogue_t`. | `uint32_t` | `ACLBLASLT_EPILOGUE_DEFAULT` |
| `ACLBLASLT_MATMUL_DESC_BIAS_POINTER` (3) | Device-side bias / bias gradient vector pointer. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_BIAS_DATA_TYPE` (4) | Bias vector data type, which can be the same as the D matrix or the scale type. | `int32_t` (`aclDataType`) | — |
| `ACLBLASLT_MATMUL_DESC_A_SCALE_POINTER` (5) | Device pointer to the scale factor of A; treated as 1 when NULL. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_B_SCALE_POINTER` (6) | Same as A_SCALE_POINTER, applied to matrix B. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_C_SCALE_POINTER` (7) | Same as A_SCALE_POINTER, applied to matrix C. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_D_SCALE_POINTER` (8) | Same as A_SCALE_POINTER, applied to matrix D. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER` (9) | Same as A_SCALE_POINTER, applied to the auxiliary buffer. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER` (10) | Device pointer to the epilogue auxiliary buffer. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD` (11) | Leading dimension of the auxiliary buffer. | `int64_t` | — |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE` (12) | Batch stride of the auxiliary buffer. | `int64_t` | — |
| `ACLBLASLT_MATMUL_DESC_POINTER_MODE` (13) | Transmission method of alpha / beta (host / device / vector). | `int32_t` | host |
| `ACLBLASLT_MATMUL_DESC_AMAX_D_POINTER` (14) | Device pointer to which the maximum absolute value of matrix D is written upon completion. | `void*` / `const void*` | NULL |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE` (22) | Auxiliary vector data type; the D matrix type is used by default. | `int32_t` (`aclDataType`) | D matrix type |
| `ACLBLASLT_MATMUL_DESC_A_SCALE_MODE` (31) | Interpretation method of the scale factor of A. | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_B_SCALE_MODE` (32) | Interpretation method of the scale factor of B. | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT` (100) | Data type of input A participating in the computation. | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT` (101) | Data type of input B participating in the computation. | `int32_t` | — |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT` (102) | First additional parameter of the activation function. | `float` | — |
| `ACLBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT` (103) | Second additional parameter of the activation function. | `float` | — |

### aclblasLtMatrixTransformDescAttribute_t

The configurable attributes of the matrix transform descriptor, used by `aclblasLtMatrixTransformDescSetAttribute` / `aclblasLtMatrixTransformDescGetAttribute`.

| Value | Meaning | Data Type | Default |
|---|---|---|---|
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE` (0) | Computation (scale) data type, specified at creation. | `int32_t` (`aclDataType`) | Specified at creation |
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE` (1) | Transmission method of alpha / beta. **Host only is accepted** (`ACLBLASLT_POINTER_MODE_HOST`=0): the scalar execution chain of this library always dereferences alpha/beta as host pointers, and setting a device value returns `NOT_SUPPORTED` at the `SetAttribute` phase (cuBLASLt supports device, being an intentional deviation). | `int32_t` | host |
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_TRANSA` (2) | Transform operation on matrix A; see `aclblasOperation_t`. The whitelist `ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C` is validated at the Set phase (with C treated as T), and out-of-range values return `INVALID_VALUE`. | `int32_t` | `ACLBLAS_OP_N` |
| `ACLBLASLT_MATRIX_TRANSFORM_DESC_TRANSB` (3) | Transform operation on matrix B; see `aclblasOperation_t`. The whitelist validated at the Set phase is the same as `TRANSA`, and out-of-range values return `INVALID_VALUE`. | `int32_t` | `ACLBLAS_OP_N` |

### aclblasLtMatmulPreferenceAttribute_t

The configurable attributes of the algorithm search preference, used by `aclblasLtMatmulPreferenceSetAttribute` / `aclblasLtMatmulPreferenceGetAttribute`.

The value semantics of `ACLBLASLT_MATMUL_PREF_SEARCH_MODE` are **repository-custom**, diverging from the cuBLASLt `cublasLtMatmulSearch_t`: 0/1/2 in the repository denote "heuristic / exhaustive / fast" respectively, while in cuBLASLt 0=`CUBLASLT_SEARCH_BEST_FIT`, 1=`CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID` ("finding the best configuration only for a pre-configured algo id"), and 2–7 are reserved values. Therefore, code migrated from cuBLASLt that passes in `CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID`(1) is interpreted as "exhaustive" in this repository, and passing in the cuBLASLt reserved value 2 is interpreted as "fast"; only 0 is synonymous on both sides and portable. This divergence is currently **dormant**: no execution path in the repository consumes the stored search mode (`SetAttribute` stores it, `GetAttribute` reads it back, and heuristic does not read it), so it affects no returned results; it is disclosed here because it will take effect once a consumer lands.

The default value of 32MB for `ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` is an **intentional deviation relative to cuBLASLt** (cuBLASLt defaults to 0, meaning "no workspace allowed"): the `aclblasLtMatmulAlgoInit` of this repository tags each algorithm with `max_workspace_bytes = 32MB`, and `aclblasLtMatmul` validates `workspaceSizeInBytes` against that tag; if the 0 default of cuBLASLt were copied, the default preference obtained from `Create`/`Init` would reject all candidate algorithms.

**The semantics of a 0 budget differs by build target**: the arch35 (Ascend 950 series) implementation reads 0 as "disable budget filtering" (that is, no upper limit), while the arch22 (Atlas A2/A3 series) implementation is consistent with cuBLASLt and reads 0 as "zero-byte budget". Therefore, code migrated from cuBLASLt that expresses "no workspace" with `SetAttribute(MAX_WORKSPACE_BYTES, 0)` would instead obtain candidate algorithms requiring workspace on arch35, and then invoking `aclblasLtMatmul` with a 0-byte workspace per the cuBLASLt habit would yield `INVALID_VALUE`; such callers should instead read `heuristicResultsArray[i].workspaceSize` and allocate accordingly.

| Value | Meaning | Data Type | Default |
|---|---|---|---|
| `ACLBLASLT_MATMUL_PREF_SEARCH_MODE` (0) | Search mode: 0=heuristic, 1=exhaustive, 2=fast. **Repository-custom semantics**, with 1/2 diverging from cuBLASLt `cublasLtMatmulSearch_t` (see above); currently no execution path consumes this value. | `uint32_t` | 0 |
| `ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (1) | Maximum allowed workspace bytes; the semantics of 0 differs by build target (see above). | `uint64_t` | 32MB (`32*1024*1024`); cuBLASLt defaults to 0 |
| `ACLBLASLT_MATMUL_PREF_MAX` (2) | Repo-local sentinel (cuBLASLt has no such sentinel), **not a readable/writable attribute**: invoking Set/Get with this value returns `NOT_SUPPORTED` just like any value outside the subset. The value coincides with the cuBLASLt `MATH_MODE_MASK`(2, deprecated); this library does not provide that attribute, and migration code passing that number receives a loud rejection rather than a silent misinterpretation. | — | — |

### aclblasLtMatmulTile_t

The M×N shape enumeration of the matrix multiplication L1 tile. Contains only the M×N combinations actually present in the internal tile candidate list; the K dimension is not encoded (constrained by the 16-byte layout of `PackedAlgo`). Used by the `ACLBLASLT_ALGO_CONFIG_TILE_ID` attribute.

| Value | Meaning |
|---|---|
| `ACLBLASLT_MATMUL_TILE_UNDEFINED` (0) | Undefined, determined by heuristic. |
| `ACLBLASLT_MATMUL_TILE_128x128` (1) | 128×128 (l1mDiv16=8, l1nDiv16=8). |
| `ACLBLASLT_MATMUL_TILE_128x256` (2) | 128×256 (l1mDiv16=8, l1nDiv16=16). |
| `ACLBLASLT_MATMUL_TILE_256x128` (3) | 256×128 (l1mDiv16=16, l1nDiv16=8). |
| `ACLBLASLT_MATMUL_TILE_256x256` (4) | 256×256 (l1mDiv16=16, l1nDiv16=16). |

### aclblasLtMatmulStages_t

The matrix multiplication pipeline stage (buffer depth) enumeration. Mapped to `PackedAlgo.numBuffers`. Used by the `ACLBLASLT_ALGO_CONFIG_STAGES_ID` attribute.

| Value | Meaning |
|---|---|
| `ACLBLASLT_MATMUL_STAGES_UNDEFINED` (0) | Automatic selection (a no-op at Set). |
| `ACLBLASLT_MATMUL_STAGES_1` (1) | Single buffering. |
| `ACLBLASLT_MATMUL_STAGES_2` (2) | Double buffering. |
| `ACLBLASLT_MATMUL_STAGES_3` (3) | Three-stage pipeline. |
| `ACLBLASLT_MATMUL_STAGES_4` (4) | Four-stage pipeline. |

### aclblasLtReductionScheme_t

The SplitK reduction scheme enumeration. Mapped to the low 2 bits of `PackedAlgo.flags`. Used by the `ACLBLASLT_ALGO_CONFIG_REDUCTION_SCHEME` attribute. Phase 1 only completes the flags field read/write, and the matmul computation path does not yet consume it.

| Value | Meaning |
|---|---|
| `ACLBLASLT_REDUCTION_SCHEME_NONE` (0) | No reduction (splitK=1). |
| `ACLBLASLT_REDUCTION_SCHEME_INPLACE` (1) | In-place reduction (reserved). |
| `ACLBLASLT_REDUCTION_SCHEME_WORKSPACE` (2) | Reduction using workspace (reserved). |

### aclblasLtMatmulAlgoConfigAttributes_t

The matrix multiplication algorithm configuration attribute enumeration, used by `aclblasLtMatmulAlgoConfigSetAttribute` / `aclblasLtMatmulAlgoConfigGetAttribute`.

| Value | Meaning | Data Type | Default |
|---|---|---|---|
| `ACLBLASLT_ALGO_CONFIG_ID` (0) | Read-only. Algorithm index, maintained by AlgoInit / ConfigSet. | `int32_t` | arch22: `0x22000000` (H0); arch35: `0x00808201` |
| `ACLBLASLT_ALGO_CONFIG_TILE_ID` (1) | L1 tile M×N shape; see `aclblasLtMatmulTile_t`. | `uint32_t` | `TILE_128x128` |
| `ACLBLASLT_ALGO_CONFIG_STAGES_ID` (2) | Pipeline stages; see `aclblasLtMatmulStages_t`. | `uint32_t` | `STAGES_1` |
| `ACLBLASLT_ALGO_CONFIG_SPLITK_NUM` (3) | K-dimension split count, in the range [1, 255]. | `uint32_t` | 1 |
| `ACLBLASLT_ALGO_CONFIG_REDUCTION_SCHEME` (4) | SplitK reduction scheme; see `aclblasLtReductionScheme_t`. | `uint32_t` | `NONE` |
| `ACLBLASLT_ALGO_CONFIG_CUSTOM_OPTION` (5) | dispatch policy (0=sync, 1=pingpong, 2=multi_stage). | `uint32_t` | 0 |
| `ACLBLASLT_ALGO_CONFIG_INNER_SHAPE_ID` (6) | Internal MMA shape (currently unsupported, with Set/Get returning `NOT_SUPPORTED`). | `uint16_t` | — |

### aclblasLtMatmulAlgoCapAttributes_t

The matrix multiplication algorithm capability query attribute enumeration, used by `aclblasLtMatmulAlgoCapGetAttribute`. The values one-to-one correspond to the measured authoritative values of the cuBLASLt `cublasLtMatmulAlgoCapAttributes_t` (0–6 + `CUSTOM_OPTION_MAX`=7 + `STAGES_IDS`=13, stable across CUDA 11.0.3–13.2.0, migration friendly); the other attributes of cuBLASLt (8–12, 14–23: `MATHMODE_IMPL`/`GAUSSIAN_IMPL`/`CUSTOM_MEMORY_ORDER`/`POINTER_MODE_MASK`/`EPILOGUE_MASK`/`LD_NEGATIVE`/`NUMERICAL_IMPL_FLAGS`/`MIN_ALIGNMENT_*`/`ATOMIC_SYNC`/newly added in 13.x) have no repository counterpart and are not included in the enumeration, and any query value outside the subset returns `NOT_SUPPORTED`. `ACLBLASLT_ALGO_CAP_MAX`(=14) is a repo-local sentinel (cuBLASLt has no such sentinel); this library returns `NOT_SUPPORTED` for 14. That value coincides with the cuBLASLt `LD_NEGATIVE`(14), but this library does not provide that attribute (in cuBLASLt, that attribute is supported and the query returns `SUCCESS`). The capability value rule is a hybrid rule: implementation-capability caps (`SPLITK_SUPPORT`/`REDUCTION_SCHEME_MASK`/`STRIDED_BATCH_SUPPORT`) report the actual implementation capability; acceptance-domain caps (`STAGES_IDS`/`CUSTOM_OPTION_MAX`) report the Host API acceptance domain (self-consistent with `ConfigSet/GetAttribute`, aligned with the respective official cuBLASLt wording); the known differences between the recorded configuration and the kernel-effective behaviors are annotated item by item as follows.

| Value | Meaning | Data Type | Capability Value |
|---|---|---|---|
| `ACLBLASLT_ALGO_CAP_SPLITK_SUPPORT` (0) | Whether split-K is supported. Rule = implementation capability (the official cuBLASLt semantics "split-K implementation is supported"): the current kernel set has no split-K reduction stage and the FP32 tiling path does not consume splitK, so it is always 0; self-consistent with `REDUCTION_SCHEME_MASK`=0 (no reduction implementation means no split-K execution). Note: `ConfigSetSplitK` still accepts [1,255] and the algoId encoding domain {1,2,3}, with splitK>1 being recorded but not executed as a real split. | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK` (1) | Bit mask of supported reduction schemes, with semantics aligned to cuBLASLt = the bitwise OR of the supported `aclblasLtReductionScheme_t` enumeration values (NONE=0 occupies no bit); INPLACE/WORKSPACE have no implementation and are not supported, so it is always 0; self-consistent with SPLITK_SUPPORT=0 (no reduction implementation means no split-K execution). Migration check example: `mask & ACLBLASLT_REDUCTION_SCHEME_INPLACE == 0` → INPLACE is not supported. | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT` (2) | CTA swizzling support. This library has no CTA swizzling concept. | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT` (3) | Strided batch support. The `BATCH_COUNT`/`STRIDED_BATCH_OFFSET` attributes of the layout can be stored and read, but the computation path of `aclblasLtMatmul` does not consume the batch fields (single matrix only), so it is 0. | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT` (4) | Out-of-place result support: `aclblasLtMatmul` supports in-place (C==D) and out-of-place (C!=D). | `uint32_t` | `1` |
| `ACLBLASLT_ALGO_CAP_UPLO_SUPPORT` (5) | uplo/triangular attribute support. The matmul descriptor has no uplo/triangular attributes. | `uint32_t` | `0` |
| `ACLBLASLT_ALGO_CAP_TILE_IDS` (6) | All supported L1 tile shape ids (ascending), that is, the full set of `aclblasLtMatmulTile_t` (128×128..256×256). The length probe (`capAttributeSize=0`) yields the required byte count of 16. Note: the FP32 tiling path consumes only the N/K tiles and not the M tile (`ApplyAlgoTilingOverrideFp32`), and the 256 M tile is reported only per the acceptance/encoding domain. | `uint32_t` array | `{1,2,3,4}` (16 bytes) |
| `ACLBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX` (7) | Upper bound of the acceptance domain of `ConfigSetCustomOption`. | `uint32_t` | `2` |
| `ACLBLASLT_ALGO_CAP_STAGES_IDS` (13) | All supported pipeline stages (ascending) = the acceptance domain [1,4] of `ConfigSetStages`. Note: the stages decoding is recorded, but the current FP32 tiling path does not take effect. | `uint32_t` array | `{1,2,3,4}` (16 bytes) |

## aclBLASLt Function Reference

aclBLASLt provides descriptor-style matrix multiplication and matrix transform capabilities, supporting multiple data types, memory layouts (orders), and epilogue fusion, suitable for scenarios such as large-model inference.

| API Name | Description |
|---|---|
| [aclblasLtMatmul](../../blasLt/README_en.md) | Matrix multiplication D = α·op(A)·op(B) + β·C, supporting FP32/MXFP8/MXFP4 etc. |
| [aclblasLtMatrixTransform](../../blasLt/matrix_transform/README_en.md) | Matrix transposition, scaling, addition, and layout/dtype conversion |

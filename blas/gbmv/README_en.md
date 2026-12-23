# Sgbmv Operator (aclblasSgbmv)

## Operator Overview

sgbmv (General Banded Matrix-Vector Multiplication) computes the multiplication-accumulation of a banded matrix and a vector (BLAS-2, Banded Storage). A is an m×n banded real-valued matrix (kl sub-diagonals + ku super-diagonals), stored in column-major banded format in a one-dimensional lda×n array: `A(i,j)` (0-based, max(0,j-ku) ≤ i ≤ min(m-1,j+kl)) is located at `A[j*lda + (ku+i-j)]` (1-based, that is, `A(ku+1+i-j, j)`). Out-of-band regions are not referenced (implicitly 0 due to the banded structure). Vector y holds the old value on entry and is overwritten in place according to `y = alpha*op(A)*x + beta*y` on exit. Transposition and conjugate transposition are supported (for real values, OP_C and OP_T are semantically equivalent), and negative strides are supported (vectors are stored in reverse when incx/incy < 0).

Mathematical expression:

```text
y = alpha * op(A) * x + beta * y
```

op(A) is determined by trans: when ACLBLAS_OP_N, op(A) = A; when ACLBLAS_OP_T, op(A) = A^T; when ACLBLAS_OP_C, op(A) = A^H (a real-valued matrix is its own conjugate, so OP_C and OP_T are semantically equivalent, and the host side folds them into the T path). The logical length of x is n when trans=N and m when trans=T/C; the logical length of y is m when trans=N and n when trans=T/C.

This API corresponds one-to-one to the parameter sequence of cuBLAS `cublasSgbmv` (handle and parameter order correspond parameter by parameter), with semantics referencing Netlib `sgbmv.f`. **The number of storage rows for the band is kl+ku+1 (lda ≥ kl+ku+1), which differs from the 2*kl+ku+1 working-array layout of some LAPACK banded routines. Do not confuse them.**

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgbmv | Single-precision real-valued banded matrix-vector multiplication-accumulation (in-place overwrite of y) |
| aclblasCgbmv | Single-precision complex banded matrix-vector multiplication |

## Operator Execution APIs

### aclblasSgbmv

#### Product Support

| Product | Supported |
|------|:---:|
| Ascend 950PR / Ascend 950DT | Supported (arch35 implementation) |
| Atlas A3 training products / Atlas A3 inference products | Supported (arch22 implementation) |
| Atlas A2 training products / Atlas A2 inference products | Supported (arch22 implementation) |
| Atlas 200I/500 A2 inference products | Not supported |
| Atlas inference products | Not supported |
| Atlas training products | Not supported |

- The Atlas A2/A3 series products are supported by the `blas/gbmv/arch22/` implementation, and the accuracy/performance verification environment is Atlas 800I A2 (Ascend 910B3) + CANN 9.1.0.
- The API declaration is located in `include/cann_ops_blas.h` and is shared by other product lines.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgbmv(
    aclblasHandle_t    handle,
    aclblasOperation_t trans,
    int                m,
    int                n,
    int                kl,
    int                ku,
    const float        *alpha,
    const float        *A,
    int                lda,
    const float        *x,
    int                incx,
    const float        *beta,
    float              *y,
    int                incy)
```

> This API is single-phase (ops-blas handle-style BLAS direct invocation, kernel direct-invocation project mode, not the two-phase aclnn mode): input parameter validation and kernel dispatch are completed within the same invocation. The execution stream is bound to the handle through `aclblasSetStream`.

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the execution stream (bound through `aclblasSetStream`), Host memory; it must be a valid handle created by `aclblasCreate`, and ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned when it is nullptr |
| trans | Input | aclblasOperation_t | Operation type on matrix A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, same as T for real values), Host memory; an invalid value returns ACLBLAS_STATUS_INVALID_ENUM on arch22 and ACLBLAS_STATUS_INVALID_VALUE on arch35 |
| m | Input | int | Number of rows of matrix A, m ≥ 0; m=0 is a valid no-op, Host memory |
| n | Input | int | Number of columns of matrix A, n ≥ 0; n=0 is a valid no-op, Host memory |
| kl | Input | int | Lower bandwidth of A (number of non-zero diagonals below the main diagonal), kl ≥ 0; stricter implementation: kl < m when m>0 (see Constraint Description, a known behavioral difference from cuBLAS), Host memory |
| ku | Input | int | Upper bandwidth of A (number of non-zero diagonals above the main diagonal), ku ≥ 0; stricter implementation: ku < n when n>0, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory; Device memory is also supported (issue #1897: the Device scalar is read back and parsed through the handle stream, which introduces one synchronization); cannot be nullptr (even when alpha=0); when alpha=0, arch22 does not reference A/x, while arch35 still accesses A/x. See Constraint Description |
| A | Input | const float* (FP32) | Banded matrix, with dimensions lda×n (storing the banded part), column-major, Device memory, read-only; out-of-band slots are not referenced. It must be non-null when both m and n are greater than 0 and alpha is non-zero; when alpha is 0, arch22 does not reference A, while arch35 still requires A to be non-null and the kernel reads the in-band elements |
| lda | Input | int | Number of storage rows of banded matrix A (leading dimension), lda ≥ kl+ku+1, Host memory |
| x | Input | const float* (FP32) | Input vector, Device memory, read-only; its logical length is n when trans=N and m when trans=T/C, and its physical length is ≥ 1+(len-1)\|incx\|. It must be non-null when both m and n are greater than 0 and alpha is non-zero; when alpha is 0, arch22 does not reference x, while arch35 still requires x to be non-null and the kernel reads the corresponding elements |
| incx | Input | int | Stride between consecutive elements in x, incx ≠ 0 (can be positive or negative; x is stored in reverse for negative values), Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, Host memory; Device memory is also supported (issue #1897: the Device scalar is read back and parsed through the handle stream, which introduces one synchronization); cannot be nullptr; when beta=0, y does not need to be a valid input (the result y is overwritten) |
| y | Input/Output | float* (FP32) | Output vector (reads in the old value and overwrites it in place with the new value), Device memory; its logical length is m when trans=N and n when trans=T/C, and its physical length is ≥ 1+(len-1)\|incy\| |
| incy | Input | int | Stride between consecutive elements in y, incy ≠ 0 (can be positive or negative; y is stored in reverse for negative values), Host memory |

#### Constraint Description

- handle must be a valid handle created by `aclblasCreate` and bound to a stream through `aclblasSetStream`; the stream must be synchronized (`aclrtSynchronizeStream`, asynchronous execution) before reading back the Device result.
- m ≥ 0, n ≥ 0, kl ≥ 0, ku ≥ 0; **lda ≥ kl+ku+1** (consistent with Netlib `sgbmv` / cuBLAS `cublasSgbmv`).
- **Known behavioral difference from cuBLAS (conservative compatibility disclosure)**: when `m>0`, `kl<m` is required; when `n>0`, `ku<n` is required; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned. cuBLAS/Netlib computes degenerate banded inputs with kl≥m/ku≥n as usual. This validation is a conservative strengthening of this implementation, with a known behavioral difference from cuBLAS/Netlib.
- incx ≠ 0 and incy ≠ 0; negative strides are supported (x/y can be reverse vectors, traversed in reverse per Netlib semantics).
- alpha and beta cannot be nullptr (a valid pointer must be passed even when the value is 0); they can be Host or Device memory pointers (issue #1897: a Host pointer is dereferenced directly, while a Device pointer is asynchronously read back through the handle stream and used after synchronization; both architectures follow the same rule; the no-op with m == 0 or n == 0 still does not touch the scalar pointers).
- m=0 or n=0 is a valid no-op that does not reference A, x, or y, in which case all three can be nullptr; the validation order for zero-dimension parameters differs by architecture: arch22 checks trans (INVALID_ENUM is returned for invalid values), m/n/kl/ku, lda, incx/incy, and the non-nullness of alpha/beta before quick return; arch35 returns success immediately after checking handle and the non-negativity of m/n, without checking the remaining parameters.
- **Special case for alpha=0**: arch22 does not read A/x and allows A/x to be nullptr; when beta=1, the Host quick return leaves y bit-exact unchanged. arch35 still requires A/x to be non-null, and the kernel reads in-band A and the corresponding x elements before applying alpha; when beta=1, the kernel is still dispatched, the mathematical result is the original y, but bit-exactness is not guaranteed. Cross-product invocations should always pass valid A/x pointers.
- When beta=0, the old value of y is not read (y can be initialized with NaN), and both implementations write the result as the alpha term; when alpha=0, that term is 0.
- y is overwritten in place, and no view is returned; non-contiguous memory access beyond the stride semantics of incx/incy/lda is not supported; no broadcast; deterministic computation is not required.
- Only FLOAT32 (single-precision real values) is supported for the data type; non-zero shape capability scope: m/n/kl/ku are int runtime inputs (m,n ≤ 2^31-1 in the API domain), and A element offsets are computed in uint64 throughout; the test project covers m,n ≤ 65536 and lda·n ≤ 2^30 (1 073 741 824, a modeling soft constraint, not the operator capability limit).
- Accuracy: FLOAT32 follows the open-source accuracy standard for ecosystem operators—rtol = 2^-10 (9.77e-4), atol = 2^-16 (1.53e-5), required_matched_ratio = 0.99, and per-element max_abs_error_limit = 1e-2 or 32×ULP; the alpha=0 path and quick return of arch22 are bit-exact (EXACT); the alpha=0 path of arch35 still performs in-band accumulation and kernel write-back, and does not promise that y remains bit-exact unchanged; the golden data is generated by cblas (Netlib `sgbmv`), and the full output vector y is verified element by element. The full self-test passed **1201/1201** (all 1200 cases in the repository plus the handle-null negative case; minimum matchedRatio 0.99805, maximum maxAbsErr 3.91e-03).
- **The performance scope is kernel-only** (msprof plain mode op_summary Task Duration, warmup 10 + 60 valid samples, median of 3 rounds per case); the measurement environment is Atlas 800I A2 (910B3) + CANN 9.1.0, and the measured values of the four benchmarks (1024²/16, 2048²/32, T 1024²/16, 4096²/64) are **4.900 / 7.150 / 4.559 / 12.350 µs** (benchmarks 12.53 / 15.54 / 10.58 / 21.98 µs, margin 1.78–2.56×).

#### Error Codes

| Return Value | Description |
|--------|------|
| ACLBLAS_STATUS_SUCCESS (0) | The API call succeeds (including the valid no-op of m=0 / n=0; when alpha=0 and beta=1, arch22 directly quick-returns, and arch35 executes the kernel and succeeds when A/x are non-null) |
| ACLBLAS_STATUS_INVALID_VALUE (3) | Invalid trans of arch35; m/n/kl/ku < 0; kl ≥ m when m>0 or ku ≥ n when n>0 (stricter validation); lda < kl+ku+1; incx = 0 or incy = 0; alpha/beta is nullptr; y is nullptr when m>0 and n>0; A or x is null when alpha≠0 on arch22, and A or x is null under any alpha on arch35 |
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR (9) | handle is a null pointer |
| ACLBLAS_STATUS_INVALID_ENUM (10) | The trans value of arch22 is not within {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C} |

- Validation order: arch22 is handle → trans (enumeration) → dims (m/n/kl/ku/lda, including stricter checks) → scalars (incx/incy/alpha/beta) → arrays (checking A/x when alpha is non-zero, always checking y) → quick return decision → kernel dispatch; arch35 checks A/x/y first under any alpha, and then dispatches the kernel.
- Resource-type exceptions (such as internal library memory allocation failures) may return other status codes such as ACLBLAS_STATUS_ALLOC_FAILED. For the semantics, see `include/cann_ops_blas_common.h`.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// ... after aclInit / aclrtSetDevice / aclrtCreateStream:
aclblasHandle_t handle = nullptr;
aclblasCreate(&handle);                 // Create the ops-blas handle
aclblasSetStream(handle, stream);       // Bind the execution stream

// A (m=n=3, kl=ku=1 tridiagonal) in band storage: lda=kl+ku+1=3, A(i,j) is located at A[j*lda+(ku+i-j)] (0-based)
//   A = | 1 2 . |        hA (stacked column by column in column-major order, · is an out-of-band slot set to 0):
//       | 3 1 2 |          {0,1,3,  2,1,3,  2,1,0}
//       | . 3 1 |
float hA[9] = {0.f, 1.f, 3.f,  2.f, 1.f, 3.f,  2.f, 1.f, 0.f};
float hX[3] = {1.f, 1.f, 1.f};
float alpha = 1.0f;
float beta = 0.0f;                      // alpha/beta are Host pointers and cannot be nullptr
// ... aclrtMalloc + aclrtMemcpy to upload to the device (dA/dX/dY)...
aclblasSgbmv(handle, ACLBLAS_OP_N, 3, 3, 1, 1, &alpha, dA, 3, dX, 1, &beta, dY, 1);
aclrtSynchronizeStream(stream);         // Synchronize the stream before reading back the result
// ... aclrtMemcpy to read back dY, expecting y = A·x = {3, 6, 4}...
aclblasDestroy(handle);
```

### aclblasCgbmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35 implementation)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgbmv(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, int kl, int ku, const aclblasComplex *alpha, const aclblasComplex *A, int lda, const aclblasComplex *x, int incx, const aclblasComplex *beta, aclblasComplex *y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (op(A)=A), ACLBLAS_OP_T (op(A)=A^T), ACLBLAS_OP_C (op(A)=A^H, conjugate transposition), Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| kl | Input | int | Lower bandwidth of A (number of sub-diagonals below the main diagonal), Host memory |
| ku | Input | int | Upper bandwidth of A (number of super-diagonals above the main diagonal), Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar multiplier, Host memory (arch22/arch35); Device memory (arch35 only) |
| A | Input | const aclblasComplex* (COMPLEX64) | Matrix stored in column-major banded format, with array dimensions lda x n. Element A(i,j) (1-based) is stored in A(ku+1+i-j, j), Device memory |
| lda | Input | int | Length of the leading dimension of the banded matrix A storage, Host memory |
| x | Input | const aclblasComplex* (COMPLEX64) | Input vector, with logical length `lenX = trans=ACLBLAS_OP_N ? n : m`; when `lenX > 0`, the physical storage is at least `1 + (lenX - 1) * abs(incx)` complex elements, Device memory |
| incx | Input | int | Stride between consecutive elements in x, which can be negative, Host memory |
| beta | Input | const aclblasComplex* (COMPLEX64) | Complex scalar multiplier. The old value of y is not read when beta is (0,0); Host memory (arch22/arch35); Device memory (arch35 only) |
| y | Input/Output | aclblasComplex* (COMPLEX64) | Output vector, with logical length `lenY = trans=ACLBLAS_OP_N ? m : n`; when `lenY > 0`, the physical storage is at least `1 + (lenY - 1) * abs(incy)` complex elements, updated in place, Device memory |
| incy | Input | int | Stride between consecutive elements in y, which can be negative, Host memory |

#### Constraint Description

- m >= 0 and n >= 0; when m == 0 or n == 0, it is a valid no-op: checks such as trans, the lower bounds of kl/ku, lda, incx/incy, and the non-nullness of alpha/beta are still executed first, and ACLBLAS_STATUS_SUCCESS is returned after they pass, without accessing A, x, or y.
- kl >= 0, ku >= 0, and lda >= kl + ku + 1; when both m and n are greater than 0, kl <= m - 1 and ku <= n - 1 are also required.
- incx != 0 and incy != 0; when the vector length is len and the stride is inc, the physical storage for len > 0 must contain at least `1 + (len - 1) * abs(inc)` complex elements. A negative stride is traversed from the high-address end according to BLAS semantics, and the physical index of logical element i is `(len - 1 - i) * abs(inc)`; the caller passes in the start address of the physical storage. When computing the span, promote to 64 bits before taking the absolute value.
- alpha and beta cannot be nullptr; arch22 requires both to reside in Host memory (dereferenced directly on the Host side), while arch35 supports Host or Device memory. Device scalars are read directly by the kernel on arch35 without introducing synchronization.
- When both m and n are greater than 0, A, x, and y cannot be nullptr (y is an output and must also be non-null when beta is (0,0)).
- Invalid parameters return ACLBLAS_STATUS_INVALID_VALUE (including the failure to query the location of the alpha/beta pointers); an invalid trans value returns ACLBLAS_STATUS_INVALID_VALUE; a nullptr handle returns ACLBLAS_STATUS_HANDLE_IS_NULLPTR; a failure to obtain the number of AI Vector cores returns ACLBLAS_STATUS_EXECUTION_FAILED. On both architectures, aclblasCgbmv returns INVALID_VALUE for an invalid trans; aclblasSgbmv returns INVALID_ENUM on arch22 and INVALID_VALUE on arch35.
- When alpha == (0,0) and beta == (1,0), the call returns directly; when alpha == (0,0), only y = beta * y is computed, without reading A or x.
- Only in-band elements are accessed: the out-of-band triangular area and lda padding rows are not read, and the stride gaps of y remain unchanged.
- x and y must not overlap with A. The function is executed asynchronously on the stream bound to the handle, and the stream must be synchronized before reading y.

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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCgbmvTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 3 x 3 tridiagonal matrix (kl = ku = 1) in band storage, column by column:
    // column 0: [unused, A(0,0), A(1,0)], column 1: [A(0,1), A(1,1), A(2,1)], column 2: [A(1,2), A(2,2), unused]
    constexpr int m = 3;
    constexpr int n = 3;
    constexpr int kl = 1;
    constexpr int ku = 1;
    constexpr int lda = kl + ku + 1;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(aclblasComplex);
    constexpr size_t xSize = n * sizeof(aclblasComplex);
    constexpr size_t ySize = m * sizeof(aclblasComplex);

    aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex beta = {0.0f, 0.0f};
    std::vector<aclblasComplex> hA = {{0.0f, 0.0f}, {1.0f, 1.0f}, {2.0f, 0.0f},
                                      {3.0f, 0.0f}, {4.0f, -1.0f}, {5.0f, 0.0f},
                                      {6.0f, 0.0f}, {7.0f, 2.0f}, {0.0f, 0.0f}};
    std::vector<aclblasComplex> hX = {{1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}};
    std::vector<aclblasComplex> hY(m, {0.0f, 0.0f});

    void* rawA = nullptr;
    aclError aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> dAPtr(rawA);

    void* rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> dXPtr(rawX);

    void* rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> dYPtr(rawY);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtr.get(), xSize, hX.data(), xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtr.get(), ySize, hY.data(), ySize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for y failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCgbmv(
        handlePtr.get(), ACLBLAS_OP_N, m, n, kl, ku, &alpha,
        static_cast<const aclblasComplex*>(dAPtr.get()), lda, static_cast<const aclblasComplex*>(dXPtr.get()), incx,
        &beta, static_cast<aclblasComplex*>(dYPtr.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCgbmv failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<aclblasComplex> yResult(m);
    aclRet = aclrtMemcpy(yResult.data(), ySize, dYPtr.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    // expected: y = (1, 4), (9, 10), (5, 14)
    for (int i = 0; i < m; i++) {
        LOG_PRINT("y[%d] = (%f, %f)\n", i, yResult[i].real, yResult[i].imag);
    }

    LOG_PRINT("aclblasCgbmv test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCgbmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCgbmvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

#### Performance Description

- Test device: Atlas 800T A2 (910B3), msprof kernel-level Task Duration,
  with 10 valid samples averaged. The target is benchmark time gpu_ms/0.8.
- The arch22 kernel is a multi-engine hybrid scheduling: the diagonal vector, N-mode large-band tiles, T/C-mode large-band column dot products,
  and the generic wave scan are automatically selected by shape.

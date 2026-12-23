# aclblasSaxpy Operator Design Document

Document header information table (task, team, repository, directories, and status):

| Item | Content |
| --- | --- |
| Task name | November community task - aclblasSaxpy operator development (A2/A3) |
| Submitting team | 三寸人间 |
| Task discussion | [ops-blas discussions #73](https://gitcode.com/cann/ops-blas/discussions/73) |
| Design document submission directory | `04_tasks/01_community-task-2026/tasklist/11月社区任务-aclblasSaxpy算子开发（A2A3）/三寸人间/docs/design.md` |
| Adapted hardware | Atlas A2/A3, `arch22`; primary verification platform `ascend910b3`, with A3 using `ascend910_93*` |
| CANN version | 9.1.0 |
| Related code repository | `cann/ops-blas` (development branch `master`) |
| Code target directories | `blas/axpy/arch22/`, `test/saxpy/arch22/` |
| Document status | Design review phase; this document describes only the design, with code and self-verification evidence submitted in the subsequent `ops-blas` code PR |

# Requirement Background (required)

## Requirement Source

This operator comes from the November 2026 CANN community task "November community task - aclblasSaxpy operator development (A2A3)", with the goal of completing the single-precision real-valued AXPY API (BLAS-1) on Atlas A2/A3 (`arch22`) in `cann/ops-blas`, completing the design review, operator development, self-verification, and community PR merge.

There are three semantic baselines, adjudicated in the following order upon conflict:

1. cuBLAS `cublasSaxpy` (CUBLAS_Library §2.5.4): parameter order, return codes, and quick-return rules;
2. Netlib `saxpy.f`: the quick-return semantics of `IF (N.LE.0) RETURN` and `IF (DA.EQ.ZERO) RETURN`;
3. The existing in-repository 950PR implementation `blas/axpy/arch35/saxpy_host.cpp` (`ValidateSaxpyParams` and the `aclblasSaxpy` entry, L20-160): the landed rules of validation order and return codes.

## Background Introduction

### aclblasSaxpy operator implementation

The operator completes the in-place vector update of `y ← alpha·x + y`: `x` and `y` are one-dimensional FLOAT32, `alpha` is a Host-memory scalar, and `y` is overwritten in place. The API reuses the in-repository public declaration `include/cann_ops_blas.h`:

~~~cpp
aclblasStatus_t aclblasSaxpy(aclblasHandle_t handle, int n, const float* alpha,
                             float* x, int incx, float* y, int incy);
~~~

In the header file, `x` is a non-`const` pointer (cuBLAS uses `const float*`), which is an existing ABI; this task does not change it, and the implementation is prohibited from writing `x` internally.

### Status Analysis

- `ops-blas` already has the public declaration `include/cann_ops_blas.h` and `blas/axpy/README.md`; `blas/axpy/arch35/` is the 950PR implementation, and `blas/axpy/arch22/` currently has only the complex version `caxpy`, lacking the single-precision real-valued implementation.
- On the test side, the original cases of `test/saxpy/` are in `arch35`, with the `arch22` cases to be completed with this task; `test/saxpy/CMakeLists.txt` needs to register GTest when the SOC is `ascend950` or `SOC_ARCH_DIRS` contains `arch22` (this task completes that registration with the code PR), otherwise the A2/A3 build falls back to the non-GTest runner.
- The non-contiguous path of `arch35` depends on SIMT thread-level per-element addressing, and `arch22` has no SIMT, so it cannot be reused; its Host validation and quick-return rules can be aligned directly.

### Operator functional analysis

| Parameter | Meaning | Type/Location | Constraints and Exceptional Behavior |
| --- | --- | --- | --- |
| handle | BLAS handle, carrying the stream | Host | Returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` when null |
| n | Number of vector elements | Host `int` | `n <= 0` is a valid no-op, without accessing alpha/x/y, returning SUCCESS |
| alpha | Scalar multiplier | Host `const float*` | Cannot be null when `n > 0`; the value is not validated (including 0, Inf, NaN) |
| x | Input vector | Device `float*` | Cannot be null when `n > 0`; physical span `1+(n-1)×abs(incx)` |
| incx | Stride of x (elements) | Host `int` | Non-0, not `INT32_MIN`, positive and negative both allowed |
| y | Input and output vector | Device `float*` | Cannot be null when `n > 0`; overwritten in place; span `1+(n-1)×abs(incy)` |
| incy | Stride of y (elements) | Host `int` | Same as incx |

## Rule Adjudication

1. `n <= 0` always returns SUCCESS without accessing `alpha/x/y`, even when null pointers or zero strides are passed simultaneously; this adjudication precedes all parameter validations (consistent across Netlib, cuBLAS, and the in-repository arch35).
2. When `n > 0`, if any of `alpha`, `x`, or `y` is null, or `incx == 0`, `incy == 0`, `incx == INT32_MIN`, or `incy == INT32_MIN`, `ACLBLAS_STATUS_INVALID_VALUE` is returned without entering the kernel.
3. `(n-1)×abs(inc)` exceeding the int32 representable range (`> INT32_MAX`) returns `ACLBLAS_STATUS_INVALID_VALUE`; the Host side uniformly computes in int64 before comparing, avoiding int overflow (rules of issues #780/#866).
4. `alpha == 0.0F` (including `-0.0F`) returns SUCCESS directly per the Netlib `IF (DA.EQ.ZERO) RETURN`: `y` is unchanged and `x` is not read; null pointers are still validated first per item 2, so this quick return does not silently accept null pointers.
5. Negative stride semantics: the physical span is fixed as `[0, (n-1)×abs(inc)]`, with logical element `i` (0-based) located at `(n-1-i)×abs(inc)` (counted from the span tail); `x` and `y` are mapped independently.
6. `alpha` is dereferenced synchronously by the Host and dispatched by value; NaN/Inf propagate naturally per IEEE rules, without special handling.
7. Return code priority: `HANDLE_IS_NULLPTR` > `INVALID_VALUE` (parameters) > `NOT_INITIALIZED` (stream uninitialized) > `INTERNAL_ERROR` (core count acquisition failure).

## Design Phase Scope

This PR submits only the design document, not the `ops-blas` operator code, test project, CSV cases, or self-verification logs. The operator code, test project, CSV, and self-verification evidence are submitted in an independent code PR of `ops-blas` referencing this document; this document does not include acceptance screenshots, nor claim PASS counts, measured elapsed times, or performance improvement ratios, providing only decidable acceptance criteria and judgments.

# Requirement Analysis (required)

## Requirement Description

Using Ascend C kernel direct invocation, implement `aclblasSaxpy` in `blas/axpy/arch22/`, with the NPU kernel launched asynchronously on the stream bound to the handle, supporting only FLOAT32; no new private parallel APIs, no modification of the public ABI or parameter order, and no extra workspace.

## Requirement Breakdown

1. Implement the in-place vector computation of `y = alpha·x + y`, with semantics consistent with cuBLAS/Netlib/in-repository arch35.
2. Complete Host parameter validation, the `n <= 0` quick return, the `alpha == 0` fast return, and standard status codes.
3. Support non-contiguous memory access with positive and negative strides, with the `(n-1)×abs(inc)` span validated on the Host side in int64.
4. The contiguous path uses an SIMD double-buffered pipeline; under the premise that arch22 has no SIMT, the non-contiguous path is implemented with "contiguous physical span transfer + UB index compaction".
5. Using `cblas_saxpy` as the golden, meet the FLOAT32 mixed_tolerance accuracy standard and the Inf/NaN equivalence determination.
6. Complete performance self-testing on Atlas A2 (910B3) per the task sampling rule, with the mean per-invocation elapsed time reaching more than 0.8 times the A100 benchmark.
7. Deliver the operator code of `blas/axpy/arch22/`, the test project of `test/saxpy/arch22/`, CSV cases, the operator README, the self-test report, and the personal repository branch.

# Detailed Design (required)

## Operator Analysis

### Mathematical Formula

~~~text
for i = 1..n:
    k = 1 + (i - 1) * incx      # Element position of x
    j = 1 + (i - 1) * incy      # Element position of y
    y[j] = alpha * x[k] + y[j]
~~~

`y` is not modified when `n <= 0`; `y` is not modified and `x` is not read when `alpha == 0`. The kernel uses 0-based indices internally: `y[j0] = alpha * x[i0] + y[j0]`, with `i0` and `j0` obtained by the mapping in the next section. Each element pair performs one multiplication-accumulation, with `y` updated in place in a single pass, and no temporary accumulators.

### Vector Strides

The mapping from logical indices (0-based) to physical indices:

~~~text
inc > 0: offset(i) = i * abs(inc)
inc < 0: offset(i) = ((n - 1) - i) * abs(inc)
~~~

This yields two invariants:

- The physical span is always `[0, (n-1)×abs(inc)]`, of length `1+(n-1)×abs(inc)`, independent of the stride sign;
- A negative stride only reverses the logical traversal direction, and does not require reversing the whole data.

When processing by tile inside the kernel (`lo` being the start logical index of the tile, `cnt` the tile element count, and `N = n`):

~~~text
inc > 0: spanStart = lo * abs(inc);                spanLen = (cnt - 1) * abs(inc) + 1
inc < 0: spanStart = (N - lo - cnt) * abs(inc);    spanLen = (cnt - 1) * abs(inc) + 1
The span index of the i-th element within the tile: inc > 0 ? i * abs(inc) : (cnt - 1 - i) * abs(inc)
~~~

### Supported Data Types and Shapes

- `alpha`, `x`, and `y` are all FLOAT32; `n`, `incx`, and `incy` are runtime parameters, with dynamic-shape compilation support not required.
- The logical shape is one-dimensional `[n]`, with physical length `1+(n-1)×abs(inc)`; any `n > 0` and any non-zero, non-`INT32_MIN` positive/negative strides are supported.
- Broadcast, multi-dimensional tensors, and view semantics are not involved; `y` is the in-place output, with no new view returned; no workspace is used.

## Operator Implementation

### Implementation Scheme

#### 3.2.1 Host-side design

The Host side completes validation, quick returns, tiling, and asynchronous dispatch, with the order of the entry `aclblasSaxpy` fixed as:

1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`;
2. `n <= 0` → `ACLBLAS_STATUS_SUCCESS`, without accessing `alpha/x/y`;
3. Null pointer and stride validation (`ValidateSaxpyParams`): `alpha`, `x`, and `y` are null-checked in order; `incx` and `incy` are checked for `0` and `INT32_MIN`; `SaxpySpanOverflow` checks `(n-1)×abs(inc) > INT32_MAX` (computed in int64); `ACLBLAS_STATUS_INVALID_VALUE` is returned when any is not satisfied;
4. `handle->stream == nullptr` → `ACLBLAS_STATUS_NOT_INITIALIZED`;
5. `alphaHost = *alpha`; `alphaHost == 0.0F` → `ACLBLAS_STATUS_SUCCESS` (without reading `x`);
6. `coreNum = GetAivCoreCount()`; `ACLBLAS_STATUS_INTERNAL_ERROR` when it is 0;
7. `CalSaxpyTilingData` computes the core splitting parameters, and `saxpy_kernel_do` is dispatched asynchronously on `h->stream` with `activeBlocks` AIV cores.

This order guarantees that error paths do not dereference null pointers, and that `n <= 0` combined with null pointers or zero strides still returns SUCCESS; the `alpha == 0` determination is placed after validation, avoiding silent acceptance of null pointers. `alpha` is in Host memory, first dereferenced only at step 5.

The tiling structure shared by Host and kernel is passed into the kernel by value (avoiding an extra GM tiling copy per dispatch), with fields keeping the same names as the arch35 common fields:

~~~cpp
struct SaxpyTilingData {
    uint32_t totalN;        // Logical element count n (> 0)
    uint32_t activeBlocks;  // AIV core count dispatched this time
    uint32_t perBlockN;     // Base element count per core
    uint32_t remainder;     // Remainder
    uint32_t tileSize;      // Elements per UB block of the contiguous path (12288)
    float    alpha;         // Dereferenced scalar
    int64_t  incx;          // Stride of x (signed)
    int64_t  incy;          // Stride of y (signed)
};
~~~

Core splitting constants: `SAXPY_UB_BYTES = 192 KiB`, `SAXPY_QUEUE_NUM = 2`, `SAXPY_BUFFER_NUM = 2`, `SAXPY_TILE_ELEMS = 192 KiB / (2×2×sizeof(float)) = 12288` (48 KiB per buffer); `SAXPY_BLOCK_ALIGN = 32 B / 4 B = 8` elements.

The two core splitting policies are selected by `dense = (incx == 1 && incy == 1)`, and Host and kernel must use the same determination:

| Policy | Condition | Core count blocks | perBlockN | Remainder assignment |
| --- | --- | --- | --- | --- |
| Contiguous even split | `incx == incy == 1` | `min(coreNum, max(1, n/8))` | `floor(n/blocks/8)×8` | All assigned to the last core, ensuring a 32B-aligned GM start per core |
| Non-contiguous even split | Others | `min(coreNum, max(1, n))` | `n/blocks` | Scattered to the first remainder cores, load-balanced |

The corresponding kernel block-taking rules:

~~~text
dense  : start = perBlockN * blockIdx;  count = perBlockN + (blockIdx == activeBlocks-1 ? remainder : 0)
strided: start = perBlockN * blockIdx + min(blockIdx, remainder);
         count = perBlockN + (blockIdx < remainder ? 1 : 0)
~~~

For small shapes, `blocks` shrinks automatically (for example, the contiguous path has only 1 core when `n < 8`), avoiding launch overhead exceeding the computation volume; `tileSize` is written by the Host and no longer derived repeatedly in the kernel, keeping the constants consistent on both sides.

#### 3.2.2 Kernel-side design

The kernel entry `saxpy_kernel` declares `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`, returning directly when `GetBlockIdx() >= activeBlocks`; it is split into two paths by `incx == 1 && incy == 1`.

**Contiguous path (SIMD double-buffered pipeline)**: `SaxpyAIV` builds two VECIN queues (x, y) with `TPipe`, each with 2 buffers × 48 KiB, i.e., 4 × 48 KiB totaling 192 KiB of UB budget. A single tile:

1. `todo = min(tileElems, count - done)`, `aligned = todo - todo % 8`, `tail = todo - aligned`;
2. The aligned segment `DataCopy(xLocal, xGM[start+done], aligned)` and `DataCopy(yLocal, ...)`;
3. Tail block `DataCopyPad`: `DataCopyExtParams{1, tail×4, 0, 0, 0}` with `DataCopyPadExtParams<float>{true, 0, 8-tail, 0.0F}` (right-padded with 0, computing only the valid length);
4. `EnQue`/`DeQue` establishes MTE2→V synchronization, with `Axpy(yLocal, xLocal, alpha, todo)` completing `y += alpha·x` in place;
5. After `SetFlag<HardEvent::V_MTE3>` / `WaitFlag`, `DataCopy`/`DataCopyPad` writes back `y`;
6. After `FreeTensor`, `SetFlag<HardEvent::MTE3_MTE2>` / `WaitFlag` makes the buffers reusable by the next tile; event IDs are obtained by `GetTPipePtr()->FetchEventID(...)`.

This path carries all performance cases (the performance subset is always `incx = incy = 1`).

**Non-contiguous path (contiguous physical span transfer + UB index compaction)**: `SaxpyStridedAIV` does not use `TPipe`, directly partitioning two span buffers in UB: x at offset 0 (`8192×sizeof(float) = 32 KiB`), and y at offset 32 KiB, totaling 64 KiB, with the rest of the UB left to the compiler. Each tile:

1. `tileCount = (8192 - 1) / max(abs(incx), abs(incy)) + 1`, guaranteeing `(cnt-1)×abs(inc) + 1 ≤ 8192`;
2. `asc_copy_gm2ub_align` transfers the physical spans of x and y contiguously into UB, with GM accessed only through DMA;
3. `set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0)` / `wait_flag` establishes the transfer→scalar synchronization;
4. Within UB, indices are compacted by `idx = inc > 0 ? i×abs(inc) : (cnt-1-i)×abs(inc)` and computed in place as `ubY[idxY] = alpha×ubX[idxX] + ubY[idxY]`;
5. After `set_flag(PIPE_S, PIPE_MTE3)` / `wait_flag`, `asc_copy_ub2gm_align` writes the y span back contiguously;
6. `set_flag(PIPE_MTE3, PIPE_MTE2)` / `wait_flag` reuses the UB.

Both x and y are processed in logical ascending order within the same tile, so positive and negative strides share the same index formulas, without needing to reverse the whole UB data.

### Design Trade-offs

1. **Single kernel with dual paths, rather than one generic slow path**: the contiguous path uses `DataCopy`/`Axpy` for a full-bandwidth pipeline; the scalar index compaction of the non-contiguous path costs O(cnt) per element, and merging them into one path would bring the overheads of alignment, tail blocks, and scalar loops into the performance hotspot.
2. **The non-contiguous path does not use scalars to write GM directly**: on arch22, scalar GM writes depend on the data cache, and even with `DataCacheCleanAndInvalid` + `DataSyncBarrier` added, some elements still fail to persist under multi-core concurrency (unstable results of repeated runs of the same case). Therefore GM is read and written only through DMA, with all computation landing in UB, making results reproducible.
3. **The contiguous path uses explicit event synchronization rather than relying on auto-sync**: TQue only guarantees the enqueue/dequeue synchronization of MTE2→V; V→MTE3 and MTE3→MTE2 are more robust with explicit `SetFlag`/`WaitFlag`, avoiding the write-back reading unfinished vector results or buffers being reused prematurely.
4. **Tiling dispatched by value**: the structure is only about 40 bytes, and passing by value saves one tiling GM allocation and copy, and avoids the tiling parsing overhead of AIV-only kernels.
5. **No workspace and no segmented accumulation**: per-element single-pass computation with no intermediate accumulators, completed by a single FLOAT32 instruction, aligned with the precision tier of cuBLAS.
6. **The non-contiguous path is not included in performance acceptance**: the task's performance cases are always unit strides, and the non-contiguous path only needs functional correctness and reproducible results; its span transfer is already aligned to 32 KiB buffers, without introducing more complex UB blocking for it.

## Supported Hardware

| Supported Chip | Architecture Identifier | Status |
| --- | --- | --- |
| Atlas A2 (task performance device Atlas 800T A2 / 910B3) | `ascend910b3` / `arch22` | Primary verification |
| Atlas A3 series | `ascend910_93*` / `arch22` | Designed to be supported, verified in the code PR |

`ascend910_93*` denotes prefix matching of `ascend910_93` per the top-level CMake of `ops-blas`; when submitting the code PR, the complete SOC name accepted by the actual CANN toolchain prevails. The task specification has two product aliases 800T/800I for A2, and this document does not derive different build targets from that, uniformly using `ascend910b3`.

## Operator Constraints and Limitations

| Constraint | Handling |
| --- | --- |
| FLOAT32 only | The API type is fixed at compile time, without dtype dispatch |
| `n <= 0` | Valid no-op, returning SUCCESS without accessing alpha/x/y |
| `alpha/x/y` being null (`n > 0`) | `ACLBLAS_STATUS_INVALID_VALUE` |
| `incx == 0` or `incy == 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| `incx == INT32_MIN` or `incy == INT32_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` |
| `(n-1)×abs(inc) > INT32_MAX` | `ACLBLAS_STATUS_INVALID_VALUE` (Host int64 determination) |
| `alpha == 0` | Returns SUCCESS, with `y` unchanged and `x` not read |
| Broadcast, multi-dimensional tensors, view semantics | Not supported |
| Extra workspace | Not used |
| Non-contiguous path tile upper limit | `(cnt-1)×max(abs(incx),abs(incy))+1 ≤ 8192` elements (32 KiB span buffers) |

# Maintainability and Testability Analysis

## Accuracy Standards / Performance Standards

| Acceptance Item | Standard |
| --- | --- |
| Golden | `cblas_saxpy` (Netlib BLAS 3.10.0 reference implementation, FLOAT32), comparing the in-place updated `y` element by element strided by `abs(incy)` |
| FLOAT32 accuracy | mixed_tolerance: `rtol = atol = 2^-13` (about 1.2e-4), `required_matched_ratio ≥ 0.99`, `max_abs_error ≤ 1e-2` or `≤ 32×ULP` |
| Determination formula | `abs(actual - golden) ≤ atol + rtol×abs(golden)`, passing when both the match rate and the maximum absolute error upper limit are satisfied |
| Inf/NaN | Both NaN, both same-sign Inf, or one NaN with the other ±Inf are equivalent; one finite with the other non-finite is judged as failing; non-finite values are not counted in the match rate and maximum error, and are counted separately |
| Accuracy cases | 1000 (task specification rule), covering size scanning, positive/negative strides, alpha values, fill modes, and negative boundaries |
| Performance cases | 200 contiguous-access cases (`TC_PF`, `n ∈ [1, 4194304]`, `incx = incy = 1`) |
| Performance benchmark | A100 measured values in `gpu_baseline.csv` (A100-SXM4-80GB / CUDA 12.8 / cuBLAS 12.8.4) |
| Performance criterion | Mean per-invocation elapsed time ≤ benchmark elapsed time / 0.8, i.e., `ratio = benchmark/NPU ≥ 0.8` (reaching more than 0.8 times the A100) |
| Sampling rule | After 5 warm-ups (not counted as samples), ≥ 10 valid samples are averaged arithmetically; the implementation dispatches 20 consecutively and takes the device-side mean using `aclrtEvent`, which can be cross-verified with the Task Duration of `msprof` |
| Memory | Not involved: BLAS-1 vector operators have no workspace criterion, and no separate memory upper limit is set |

The above are the criteria; the measured data, item-by-item PASS/FAIL, and logs are given in the self-test report of the `ops-blas` code PR, and this document does not presuppose conclusions.

## Compatibility Analysis

- The public API uses only the `aclblasSaxpy` already declared in `include/cann_ops_blas.h` (L461), without adding private parallel APIs, modifying parameter orders, or return code types, sharing the same declaration with 950PR.
- The implementation is placed in `blas/axpy/arch22/` and the tests in `test/saxpy/arch22/`, following the in-repository CMake automatic collection rules; `test/saxpy/CMakeLists.txt` registers GTest when the SOC is `ascend950` or `SOC_ARCH_DIRS` contains `arch22`, sharing the `saxpy_test` target with arch35.
- `test/saxpy/saxpy_param.h` and `saxpy_golden.h` are shared by arch22/arch35, with CSV column names consistent with `ReadMap` keys, and new cases not changing the column format.
- Positive/negative strides, in-place overwrite, quick returns, and return code rules are consistent with cuBLAS/Netlib, requiring no adaptation of upper-layer invocations.

## Test Design and Self-Test Process

The test assets are provided by the task package `test_cases/`, with the repository-side test project located in `test/saxpy/arch22/`:

- `saxpy_test.csv`: 1200 CSV-driven cases (1000 accuracy + 200 performance), with the column format `case_name,description,n,incx,incy,alpha,x,y,random_seed,mere_threshold,mare_multiplier,expect_result`; `gen_csv.py` uses the fixed seed `20260823`, with two generations of the same seed being byte-identical.
- `gpu_baseline.csv`: 200 A100 performance baselines (provided by the task package, with `gpu_ms` being the A100 measured value), matched with `TC_PF` by `(n, incx, incy, alpha)`.
- `verify_accuracy.py`: installs the CSV, compiles and runs GTest, parsing PASS/FAIL item by item.
- `verify_performance.py`: runs the `TC_PF` cases, parses `[PERF] ... avg_us`, converts to ms, and judges by `ratio = benchmark elapsed/measured elapsed ≥ 0.8`, treating uncollected samples as FAIL.
- `saxpy_test.cpp`: CSV-driven `TEST_P`; accuracy cases go through `AclblasSaxpyOnDevice` + `applyMixedTolerance(ACL_FLOAT)` + `Verifier::verifyVector`, performance cases go through `RunPerfCase` (pre-set device buffers, warmup 5, mean of 20 consecutive dispatches), plus four API-level cases `NullHandle/NullAlpha/NullX/NullY`.

Buffer rules of negative and quick-return cases: cases expecting a non-SUCCESS return or `n <= 0` are not pre-allocated by `(n-1)×abs(inc)` (the product of `INT32_MIN` and span overflow overflows in the int domain), uniformly going through `AclblasSaxpyValidation`, with 64-element dummy buffers or `NULLPTR` placeholders, so that the API returns the expected error code before reading data.

Normal distribution coverage: `gen_csv.py --dist mixed` additionally adds the `GAUSS_NORM_5_2` fill (μ∈[-5,5], σ∈[0.1,2]); there are 184 cases with normal fill in the in-repository CSV in total, and the rest use `RANDOM_NORM_5_5` uniform fill ([-5,5]). The x/y fill of each case is chosen deterministically between the two, and the self-test report of the code PR needs to describe the coverage ratio per the actual fills.

The target verification flow of the code PR (the design phase describes only the flow, with execution evidence submitted with the code PR):

~~~bash
cd ${REPO_ROOT} && source /opt/home/developer/Ascend/cann-9.1.0/set_env.sh
bash build.sh --ops=saxpy --soc=ascend910b
python3 ${TASK_ROOT}/test_cases/verify_accuracy.py --repo ${REPO_ROOT} --soc ascend910b \
  --skip-build --csv ${TASK_ROOT}/test_cases/saxpy_test.csv --device 0 --timeout 3600
python3 ${TASK_ROOT}/test_cases/verify_performance.py --repo ${REPO_ROOT} --soc ascend910b \
  --skip-build --device 0 --timeout 1800
~~~

For A3 verification, replace `--soc` with `ascend910_93`, confirming before execution that `build.sh` accepts that SOC name and that the architecture mapping of the verification scripts lands on `arch22`.

### Test Coverage Matrix

| Category | Case Prefix | Coverage | Target Count |
| --- | --- | --- | ---: |
| Basic paths | `TC_L0` | n=1/8, strides (1,1)/(2,1)/(1,2)/(2,3) | 8 |
| Size scan | `TC_SQ` | 1 to 1048576, including primes, powers of 2 ±1, unaligned values (38 cases use `GAUSS_NORM_5_2` normal fill) | 38 |
| Strides | `TC_INC` | Positive stride 3×3 combinations, negative strides, positive/negative mixtures | 17 |
| Alpha values | `TC_AB` | 0, ±1, ±2.5, 0.5, 1e10, 1e-30, Inf, NaN | 12 |
| Fill modes | `TC_FL` | 0, alternating values, extremes, Inf, NaN, n=64/1024 | 24 |
| Boundaries and negatives | `TC_ED` | n≤0, zero strides, null pointers, `INT32_MIN`, span overflow | 22 |
| Extended sampling | `TC_EX` | Deterministic sampling of size×stride×alpha×fill (including 146 normal-filled cases) | 879 |
| Performance | `TC_PF` | Contiguous-access scale scan, special fills, n∈[1,4194304] | 200 |
| **Total** | — | Accuracy 1000 + Performance 200 | **1200** |

## Relationship Between Design Review and Code Delivery

1. This PR submits only the design document, with the target file being `04_tasks/01_community-task-2026/tasklist/11月社区任务-aclblasSaxpy算子开发（A2A3）/三寸人间/docs/design.md`.
2. After the design review passes, the operator code is submitted to `blas/axpy/arch22/` of `cann/ops-blas`, the test code to `test/saxpy/arch22/`, with the PR description referencing this design document.
3. The code PR attaches the build results, accuracy/performance self-test results (memory not involved), sample counts, and `msprof` cross-verification data; the design phase does not fill in PASS counts, mean elapsed times, or performance improvement ratios that have not been measured.
4. Deliverables are submitted per the task specification §4: design document, test case package, self-test report, personal repository address/branch/operator directory, and inviting `Ascend-CANN` as developer.

## References

1. [cuBLAS `cublasSaxpy` (§2.5.4)](https://docs.nvidia.com/cuda/pdf/CUBLAS_Library.pdf)
2. [Netlib `saxpy.f`](https://netlib.org/blas/saxpy.f)
3. [ops-blas repository axpy directory](https://gitcode.com/cann/ops-blas/tree/master/blas/axpy)
4. [ops-blas compilation and running example](compile_and_run_example.md)
5. [Ecosystem operator open-source accuracy standard mixed_tolerance](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
6. [Ascend C operator development documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_map_10_0002.html)

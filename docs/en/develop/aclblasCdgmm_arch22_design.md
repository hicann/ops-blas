# aclblasCdgmm (arch22) Column-Major and LEFT/RIGHT Alignment Design Document

Document header information table:

| Item | Content |
| --- | --- |
| Change object | `aclblasCdgmm` (arch22 / Atlas A2, A3) |
| Change type | Semantic alignment (row-major, LEFT only → column-major, LEFT/RIGHT, cuBLAS aligned) |
| Reference implementations | `blas/dgmm/arch35/` (Ascend 950PR column-major implementation), cuBLAS `cublasCdgmm` |
| Adapted hardware | Atlas A2/A3 (`arch22`, dav-2201); verification platform `ascend910b3` |
| CANN version | 9.1.0 |
| Code target directories | `blas/dgmm/arch22/`, `test/dgmm/cdgmm/arch22/` |
| Code commit branch | `feat/cdgmm-arch22-cublas-align` |
| Document branch | `docs/cdgmm-arch22-cublas-align-design` |
| Document status | Design description; for the code, tests, and on-device verification evidence, see the code branches above |

# Requirement Background

## Requirement Source

`aclblasCdgmm` is a complex diagonal matrix scaling operator. Historically, the arch22 implementation adopted a private contract of **row-major and LEFT only**, inconsistent with the column-major LEFT/RIGHT semantics of arch35 (Ascend 950PR) and cuBLAS `cublasCdgmm`: the same `aclblasCdgmm` invocation interprets the same block of memory differently across product lines, making migration and cross-product-line reuse costly.

This change aligns the semantics of arch22 to arch35 / cuBLAS:

1. Storage changes to **column-major**: `A(i,j) = A[i + j·lda]`, `C(i,j) = C[i + j·ldc]`;
2. Both **LEFT and RIGHT** are supported simultaneously;
3. The logical length of `x` is `m` for LEFT and `n` for RIGHT, with `incx` supporting positive and negative values;
4. The leading dimension constraints change to `lda/ldc ≥ max(1, m)`;
5. The validation order, error codes, and empty-matrix/in-place semantics align with the 950PR task specification.

## Status Analysis

- The `aclblasCdgmm` declaration in `include/cann_ops_blas.h` remains unchanged, with both product lines sharing the same symbol.
- arch35 (950PR) has implemented column-major LEFT/RIGHT, serving as the semantic baseline.
- The old arch22 implementation (`blas/dgmm/arch22/cdgmm_*`) is row-major, returns `NOT_SUPPORTED` for RIGHT, requires `lda/ldc ≥ max(1,n)`, returns `INVALID_ENUM` for an invalid mode, and the kernel processes rows only under LEFT.
- On the test side, the golden, data generation, wrapper, and CSV of `test/dgmm/cdgmm/arch22/` are all written for row-major and need synchronized transformation; `test/dgmm/cdgmm/arch35/` has independent golden/param and is unaffected.

## Semantic Contract

| Parameter | Meaning | Constraint / Exceptional Behavior |
| --- | --- | --- |
| handle | Handle, carrying the stream | Returns `HANDLE_IS_NULLPTR` when null |
| mode | LEFT / RIGHT | Returns `INVALID_VALUE` for values other than LEFT/RIGHT |
| m, n | Row and column counts of A/C | Returns `INVALID_VALUE` when either is negative; either being 0 is a valid no-op |
| A | Column-major complex matrix | Cannot be null when `m>0 && n>0`; read-only |
| lda | Column leading dimension of A | Returns `INVALID_VALUE` when `< max(1,m)` |
| x | Diagonal vector | Logical length m for LEFT and n for RIGHT; cannot be null when `m>0 && n>0` |
| incx | Signed stride of x | Returns `INVALID_VALUE` when `incx==0`; negative values are legal |
| C | Column-major complex output | Cannot be null when `m>0 && n>0`; can share the address with A (in place) |
| ldc | Column leading dimension of C | Returns `INVALID_VALUE` when `< max(1,m)` |

Mathematical definition:

~~~text
LEFT : C(i,j) = x(idx(i)) · A(i,j)
RIGHT: C(i,j) = A(i,j) · x(idx(j))

idx(k) = k · incx                (incx > 0)
       = (L - 1 - k) · |incx|    (incx < 0), where L = m(LEFT) / n(RIGHT)
~~~

Complex multiplication is expanded in float32: `(ar·xr − ai·xi, ar·xi + ai·xr)`.

## Rule Adjudication

1. **Validation order**: handle → mode → m → n → incx → lda → ldc → empty-matrix early return → A/x/C null checks → in-place conditions.
2. **Leading dimensions precede the early return**: for example, `n=0` with `lda=0` still returns `INVALID_VALUE`.
3. **An invalid mode returns `INVALID_VALUE`** (cuBLAS aligned), without using `INVALID_ENUM`.
4. **Empty matrix**: `m==0 || n==0` returns `SUCCESS`, without writing C, and A/x/C can be null.
5. **In-place execution**: `A==C` requires `lda==ldc`; otherwise, `INVALID_VALUE`; C does not reuse memory with x.
6. **Only logical blocks are written**: only the `m×n` elements of C are written, with the `ldc` padding rows not written; the padding rows of A are not read.
7. **arch22 hardening**: for non-empty inputs, `incx == INT32_MIN` is additionally rejected (issue #780, no legal addressable scenario); this check is placed after the empty-matrix early return, ensuring that the empty-matrix behavior is fully consistent with 950PR.

# Requirement Analysis

## Requirement Description

Without modifying the public ABI or adding private APIs, transform the implementation and tests of arch22 `aclblasCdgmm` to column-major + LEFT/RIGHT, and complete accuracy verification on Atlas A2/A3.

## Requirement Breakdown

1. Host validation and tiling change to column-major semantics;
2. The kernel processes by column, avoiding the row-major assumption of "whole-row contiguity";
3. The multiplier of LEFT varies by row (with row sign vectors pre-built per row tile), and the multiplier of RIGHT is constant per column (broadcast in the per-column 256B pattern); both modes perform complex multiplication with vector instructions, without per-element scalar multiplication;
4. Negative strides and arbitrary `lda/ldc` padding are supported;
5. In-place execution and padding not being written;
6. Test golden, generators, wrapper, and CSV are fully synchronized, with explicit in-place cases supplemented;
7. Accuracy determination aligns with the ecosystem standard (COMPLEX64 by FLOAT32 components, mixed tolerance).

# Detailed Design

## Host Design

### Validation

`ValidateCdgmmParams` (`blas/dgmm/arch22/cdgmm_host.cpp`) returns status codes in the contract table order:

~~~text
handle → mode → m → n → incx → lda → ldc → empty-matrix early return → A/x/C null checks → in-place conditions
~~~

An invalid mode returns `INVALID_VALUE`; `m==0 || n==0` returns `SUCCESS` immediately after the lda/ldc validation; `A==C` requires `lda==ldc`; the `incx==INT32_MIN` hardening is placed after the empty-matrix early return, ensuring that the empty-matrix behavior is consistent with 950PR.

### Tiling

Two-dimensional blocking (isomorphic with the arch22 `sdgmm`), with `CdgmmTilingData` passed into the kernel by value:

~~~text
colBlocks = max(1, min(n, aivCoreNum))        // Split columns along n, with wide matrices filling the cores
perCoreN  = n / colBlocks;  remainder = n % colBlocks
tileM     = m                                 // m <= 1024: single row tile
          = min(1792, ceil8(m))               // m > 1024
mTiles    = ceil(m / tileM)
mBlocks   = (colBlocks < aivCoreNum && mTiles > 1)
            ? min(aivCoreNum / colBlocks, mTiles) : 1
numBlocks = colBlocks * mBlocks
~~~

- For small m, `tileM = m` directly: the row tiles of every block are full tiles, so the dual-column pipeline covers all small and medium shapes; the kernel side rounds the plane output offsets and stages up to 8 floats (32B) by itself, so `tileM` is not required to be a multiple of 8.
- Tall thin matrices (`n < aivCoreNum`) use `mBlocks` to further split row tiles, avoiding single-core serialization.

### Launch

`cdgmm_kernel_do` is launched asynchronously through `<<<numBlocks, nullptr, stream>>>`. The dispatch path performs only constant-level work (obtaining the AIV core count, two-dimensional tiling computation, one launch), logs are downgraded to DEBUG, and error query APIs are no longer called before or after the launch—launch failures are exposed by subsequent synchronization and accuracy verification, avoiding a fixed host overhead per invocation.

## Kernel Design

### Blocking and Traversal

Each block processes `[startCol, endCol) × [startM, endM)`:

~~~text
for row in [startM, endM), step tileM:
    curM = min(tileM, endM - row)
    LEFT : Load x[row .. row+curM), and build the row sign vector
    RIGHT: The x columns are independent of all row tiles of this block, and the whole block loads only once
    for each group of colBatch columns (group) in [startCol, endCol):
        Load group A → compute → write back group C
~~~

### Pipeline Organization

`colBatch = 2` when `tileM <= 1024`, and 1 otherwise. A group of columns is loaded into the VECIN queue with one `DataCopyPad` (the whole group is contiguous in GM when `lda==ldc==curM`, using a single burst; otherwise burst by column), and written back with one VECOUT queue after computation. The input/output queues each have depth 2 and prefetch the next group, overlapping MOVE with VEC; the probe performs one reduction per row tile, rather than per column.

Batching is enabled only when the following conditions are satisfied simultaneously, otherwise falling back to single-column pipelining:

- `curM == tileM` (full row tile);
- `2*curM % 8 == 0` (the base addresses of the vector views of each column within the group need 32B alignment).

### LEFT: Paired Reduction

AoS (packed) loading is retained without per-column de-interleaving, exploiting "complex multiplication = the sum of two adjacent pairs":

~~~text
realSign = [xr, -xi] (per row)        imagSign = [xi, xr] (per row)
re = pairSum(A * realSign)          im = pairSum(A * imagSign)
C  = interleave(re, im)
~~~

- Row signs are built once per row tile (`negOdd` table + one adjacent-pair `Gather`), replicated by column within the group;
- `pairSum` uses `ReducePairElem<SUM>` (vcpadd, summing adjacent float pairs), covering the whole group of columns at once;
- The plane re/im are re-interleaved into packed with one `Gather`, with the offset table `idx[i] = 4*(i>>1) + (i&1)*4*imOffset`.

### RIGHT: Packed Swap + Fused Multiplication-Addition

The packed output is retained, with only one adjacent-pair swap performed on A, and then one fused multiplication-addition yields the complex product:

~~~text
swap = Gather(A, swapTable)          // once per group, with swapTable[i] = 4*(i^1)
C    = A*xr + swap*[-xi, +xi]        // per column: Muls + MulAddDst
~~~

- Both multipliers are broadcast in the 256B pattern (`[xr,xr]` and `[-xi,+xi]`, generated from `xStage` through a 64-element `Gather`), with `BinaryRepeatParams` setting `src1RepStride = 0`, so the whole pipeline has no scalar broadcast and hence no `S_V` round trips;
- When `perCol` is not a multiple of 64, it falls back to the per-column scalar swap form (`Muls/Mul/Muls/Add`).

### Non-Finite Value Probe and Extreme Magnitudes

After each row tile completes, the whole group output is accumulated with signs into `acc`, and Inf/NaN is checked after `ReduceSum`:

- Finite values: written back directly, with the regular path performing no scaling;
- Non-finite values appearing: that row tile is recomputed per element, performing float32 complex multiplication with `CdgmmMulComplex`, and when an intermediate product approaches the float upper limit, the arch35 `CdgmmScaledSum` halves and rescales. In this way, finite results consistent with the float64 golden can also be obtained under extreme fills of "finite inputs, intermediate overflow but finite true values".

### In Place (`A == C`)

Serial by column: load column A → compute → per-column probe → re-interleave → write back, ensuring that A is not overwritten before being consumed; `lda == ldc` is guaranteed by the Host.

### UB Budget

When `tileM = 1792` and `colBatch = 1`: `xStage` 2T, `outParts/tmp/acc/realSign/imagSign` each 2T, `idx` 2T (int32), and `swap/negOdd` each 2T, plus the depth-2 input/output queues of about 170KB, leaving margin within the 192KB UB of V220; for small tiles, it scales down proportionally by `2*colBatch*tileM`, with the dual-column stage of `tileM <= 1024` being about 150KB.

### Key Implementation Constraints

- **Vector table building**: `idx/swap/negOdd` are built within `Init` using `CreateVecIndex + Cast(FLOOR) + multiply-add` (scalar per-element table building significantly slows small shapes); the build order guarantees that floor/parity is not overwritten between swap and idx, with `tmp_/outParts_/acc_` reused as staging.
- **Tables built on demand**: `idx` is built only for the LEFT and in-place paths; `swap` covers the whole group (with `stageFloats` items) under RIGHT batching, and only the row sign length is needed under LEFT; the modes are mutually exclusive, avoiding extra UB occupancy.
- **Synchronization**: the input/output queues are managed by TQue; manual `MTE2_V` protects the A/x loads, and `MTE3_V` protects the probe reduction; only the scalar broadcast of fallback paths uses `S_V`.
- **Alignment**: `imOffset`, `stageFloats`, and the views of each column within the group are all aligned to 8 floats (32B); misaligned UB views trigger vector core exceptions (`507035`).
- **Fallback**: scenarios with `curM < tileM`, `incx != 1`, `lda != ldc`, and not satisfying the batching alignment conditions uniformly go through single-column pipelining, writing only logical elements and not touching padding rows.

## Test Design

### CPU Golden

`test/dgmm/cdgmm/cdgmm_golden.h` is column-major: A/C are addressed by `i+j·ld`, with `x[i]`/`x[j]` taken for LEFT/RIGHT respectively, and negative strides by `(L-1-k)·|incx|`; complex multiplication is computed in float64 and then narrowed to float32; the validation order is consistent with the Host (including the arch22 `INT32_MIN` hardening).

### Cases

- Data generation uses column-major matrices, with the logical length of x taken as m/n by mode;
- The device byte counts of the wrapper are applied for by `lda·n` and `ldc·n`, with the length of x taken by mode;
- CSV coverage: LEFT/RIGHT, `incx=1/2/3/-1/-2`, `lda/ldc` padding and `lda!=ldc`, empty matrices, invalid mode/dimensions/leading dimensions/null pointers, Inf/NaN, extreme magnitudes, wide matrices/tall thin matrices, multi-core;
- CSV cannot express pointer aliasing, so `InPlaceBothModesAndSignedStrides` is added: two modes × `incx=1/2/-1/-2`, with A/C sharing the same device buffer, and verifying that x is not modified.

### Accuracy Determination

COMPLEX64 is judged component by component by FLOAT32 components, adopting the ecosystem mixed tolerance:

~~~text
|actual - golden| <= atol + rtol·|golden|, with atol = rtol = 2^-13
matched_ratio >= 0.99
max_abs_error <= max(1e-2, 32·ULP(golden))
~~~

NaN and same-sign Inf are treated as equivalent; a mix of finite values and Inf/NaN is judged as not passing.

## Verification Methods

- `cdgmm_test` (arch22): full repository CSV + NullHandle + in-place cases, all passed;
- Build: `bash build.sh --soc=ascend910b --ops=cdgmm`.

## Known Differences and Risks

1. **`INT32_MIN`**: arch22 rejects `incx == INT32_MIN` for non-empty inputs, while 950PR does not explicitly reject it; the empty-matrix behaviors are consistent. This difference is an existing arch22 hardening (issue #780), already noted in the text.
2. **Extreme finite values**: arch22 covers them through "row tile probe + per-element scaled recomputation", consistent in target semantics with the adaptive scaling of 950PR (finite inputs, intermediate product overflow but finite true values yield finite outputs); the regular path that does not trigger the probe has no scaling at all, with accuracy and performance unaffected.
3. **Performance**: this document describes only the implementation method; performance stress testing and tuning records are placed in the commit messages of the code branch. The implementation is organized as "two-dimensional blocking + dual-column pipeline + intra-group contiguous DMA + fused multiplication-addition", and can be further optimized later while keeping the semantics unchanged.

# Deliverables

| Deliverable | Path / Branch |
| --- | --- |
| Design document | `docs/en/develop/aclblasCdgmm_arch22_design.md` (`docs/cdgmm-arch22-cublas-align-design`) |
| Operator implementation | `blas/dgmm/arch22/cdgmm_{host,kernel,kernel.h,tiling_data.h}` |
| Test project | `test/dgmm/cdgmm/arch22/`, `test/dgmm/cdgmm/cdgmm_{golden,param}.h` |
| Documentation updates | `blas/dgmm/README.md`, `docs/en/api_list.md` |
| Code branch | `feat/cdgmm-arch22-cublas-align` |

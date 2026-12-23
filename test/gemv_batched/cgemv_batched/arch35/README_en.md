# aclblasCgemvBatched Test Description (arch35 / Ascend 950PR)

> **Operator**: `aclblasCgemvBatched` — single-precision complex batched matrix-vector multiplication
> **Adapted hardware**: Ascend 950PR (arch35)
> **CANN version**: 9.1.0
> **Data type**: complex64 (single-precision complex, with interleaved float32 real/imaginary parts)
> **API form**: Aarray/xarray/yarray are all pointer arrays (consistent with cuBLAS cublasCgemvBatched)

## 1. Formula

For each batch b (0 ≤ b < batchCount):

```text
y[b] = alpha * op(A[b]) * x[b] + beta * y[b]
```

- `trans=N`: op(A)=A, with A being m×n, x of length n, and y of length m
- `trans=T`: op(A)=A^T, with x of length m and y of length n
- `trans=C`: op(A)=A^H (conjugate transposition), with x of length m and y of length n

## 2. File Structure

| File | Purpose |
|------|------|
| `cgemv_batched_test.cpp` | CSV-driven GTest main program |
| `cgemv_batched_test.csv` | 1200 test cases (1000 accuracy + 200 performance) |
| `gpu_baseline.csv` | 200 GPU H100 performance baselines |
| `cgemv_batched_param.h` | CSV column parsing into the CgemvBatchedParam structure |
| `cgemv_batched_golden.h` | CPU golden reference (complex cgemv computed batch by batch) |
| `cgemv_batched_npu_wrapper.h` | NPU wrapper: contiguous buffers → pointer arrays → API invocation |
| `CMakeLists.txt` | Build configuration |

## 3. Test Case Classification

| Category | Prefix | Count | Description |
|------|------|------|------|
| L0 basic | TC_L0 | 6 | trans 3 × sizes (4,8) × batchCount=2 |
| L1 square | TC_SQ | 81 | 27 sizes × trans 3 × batchCount=2 |
| L1 rectangular | TC_MN | 24 | 8 groups of m≠n × trans 3 |
| L2 scalars | TC_AB | 24 | 8 groups of alpha/beta × trans 3 |
| L4 leading dim | TC_LD | 8 | lda=m+4 padding × trans(N/T) × 4 sizes |
| L4 strides | TC_INC | 72 | incx×incy ∈ ±1/±2/±3 × trans(N/T) |
| L5 fill | TC_FL | 18 | uniform/all-zero/alternating/extreme/Inf/NaN |
| L5b coverage | TC_CV | 35 | batchCount scan + medium sizes |
| L6 boundaries | TC_ED | 28 | non-positive dimensions/invalid lda/zero strides/null pointers/invalid enumerations |
| EX extended | TC_EX | 704 | deterministic sampling combinations |
| PF performance | TC_PF | 200 | 4 typical cases + small sizes with large batches + random combinations |

## 4. Accuracy Thresholds

COMPLEX64 is judged per FLOAT32 components (real/imaginary independent):

- atol = 2⁻¹³ (1.22e-4), rtol = 2⁻¹³ (1.22e-4)
- matched_ratio ≥ 0.99 and max_abs_error ≤ 1e-2 or 32×ULP

## 5. Test Steps

### Step 1: Compile the operator and tests

```bash
cd /path/to/ops-blas
bash build.sh --soc=ascend950 --ops=cgemv_batched
```

### Step 2: Accuracy tests

```bash
# Run GTest directly (excluding performance cases, testing accuracy only)
./build/test/gemv_batched/cgemv_batched/cgemv_batched_test \
  --gtest_filter=-*TC_PF*
```

### Step 3: Performance tests

The test code has built-in aclrtEvent event timing (5 warmups + 10 samples); running the GTest performance cases directly outputs the per-case NPU elapsed time, GPU benchmark elapsed time, speedup, and PASS/SLOWER determination, with the total/PASS/SLOWER/mean speedup summarized at the end.

```bash
./build/test/gemv_batched/cgemv_batched/cgemv_batched_test \
  --gtest_filter=*TC_PF*
```

> Note: The task specification §3.3 requires collecting task duration with msprof op, but in this environment (Ascend 950PR / CANN 9.1.0) msprof op is unavailable (Profiling channel start failed, a hardware/driver limitation). aclrtEvent event timing directly measures kernel execution elapsed time, equivalent to the task duration collected by msprof op, and has been built into the test code as an alternative.

### Step 4: Performance determination

- NPU mean per-invocation elapsed time ≤ GPU H100 benchmark elapsed time / 0.4 (that is, no higher than 2.5 times the benchmark)
- 10 valid samples averaged after 5 warm-ups
- The `gpu_ms` column of `gpu_baseline.csv` is the H100 measured baseline

## 6. API Correction Note

The `aclblasCgemvBatched` declaration in `include/cann_ops_blas.h` has been corrected from the single-pointer form to the pointer-array form:

```cpp
// Before correction (single pointer):
aclblasStatus_t aclblasCgemvBatched(..., const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx, ..., aclblasComplex* y, int incy, int batchCount);

// After correction (pointer array, consistent with aclblasSgemvBatched / cuBLAS):
aclblasStatus_t aclblasCgemvBatched(..., const aclblasComplex* const Aarray[], int lda,
    const aclblasComplex* const xarray[], int incx, ..., aclblasComplex* const yarray[], int incy, int batchCount);
```

The input parameters and batch loop of `blas/gemv_batched/arch22/cgemv_batched_host.cpp` were corrected synchronously.

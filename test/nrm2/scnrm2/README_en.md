# scnrm2 Test Cases and Test Guide Reference

> **Task specification**: external material provided by the community task, not distributed with this repository
> **Adapted hardware**: Ascend 950PR
> **CANN version**: 9.1.0
> **Data type**: complex64 (single-precision complex) input, with FLOAT32 real-valued scalar output
> **Memory budget**: host side ≤ 4GB per case (a design choice, not a hardware limitation)

## Operator Description

**API**: `aclblasScnrm2`
**Formula**: `result = ||x||_2 = sqrt(Σ (|real(x[k])|² + |imag(x[k])|²))` (i = 1..n, k = 1+(i-1)*incx)
**Output**: a single float scalar (L2 norm), with accuracy verification being **scalar comparison** (single-value relative/absolute error), not element-by-element matrix comparison
**Parameters**: n ≥ 0 (n <= 0 is a valid quick return, result = 0.0f); incx ≠ 0 (can be positive or negative)
**Dimensions**: x is logically one-dimensional [n], with physical length 1+(n-1)*|incx|

## Case Scale

The in-repository [`arch35/scnrm2_test.csv`](arch35/scnrm2_test.csv) retains **1200** CSV cases:

- Accuracy: 1000, covering basic combinations × size scan × stride combinations × fill modes × boundary negatives
- Performance/memory: 200 (TC_PF prefix), with the first 3 exactly matching the typical cases of the task specification §3.3 (n=1048576/2097152/4194304, incx=1)

Size range [0, 1048576] (accuracy) / [1, 4194304] (performance), including 0, 1, small primes, powers of 2, powers of 2 ±1, and unaligned values. Performance cases always use contiguous memory access (incx=1, with an assertion self-check at the end of the generation script); non-contiguous scenarios such as strides belong to the functional dimension, covered by the accuracy cases TC_INC/TC_EX.

The original task's `gen_csv.py` and `gpu_baseline.csv` are not distributed with this directory. The in-repository tests directly read the preceding
CSV; performance acceptance requires separately obtaining the 200 authoritative GPU baselines corresponding to that CSV, specifying the file path through `--baseline`.

## Case Classification

| Category | Prefix | Count | Description |
|------|------|------|------|
| L0 basic | TC_L0 | 8 | Small sizes (n=1/8) × basic strides (±1/±2) |
| L1 sizes | TC_SQ | 38 | 38 sizes (1→1048576, including primes/boundaries/unaligned), incx=1 |
| L2 strides | TC_INC | 18 | incx ∈ ±1/±2/±3 × n ∈ {16,64,256} |
| L5 fill | TC_FL | 12 | uniform random/all-zero/alternating/extreme/Inf/NaN × 2 sizes |
| L6 boundaries | TC_ED | 10 | n=0 quick return (×4 strides), negative n quick return (×2), null x/result pointers, incx=0 (negative expecting INVALID_VALUE), n=0+null pointer combination |
| EX extended | TC_EX | 914 | Deterministic sampling of size × stride × fill (the main category of extended accuracy cases) |
| PF performance | TC_PF | 200 | 3 task-typical cases + small sizes + scale scan + special fills + mixtures (all contiguous access, incx=1) |

> The in-repository performance acceptance script requires exactly 200 performance cases and 200 baselines; this directory does not provide generation commands for extended counts.
>
> Boundary semantics note: n <= 0 (including negative n) is a valid quick return (result = 0.0f, expecting `ACLBLAS_STATUS_SUCCESS`), aligned with the cuBLAS documentation and the in-repository same-family APIs aclblasSnrm2/Snrm2Ex; incx = 0, or null x/result pointers when n > 0, are negative cases (expecting `ACLBLAS_STATUS_INVALID_VALUE`). The null handle pointer (`ACLBLAS_STATUS_HANDLE_IS_NULLPTR`) is covered at the test project level and is not expressed in the CSV.

## Accuracy Acceptance

Direct in-repository build and run (load the CANN environment first):

```bash
bash build.sh --ops=scnrm2 --soc=ascend950 --run
```

`blas/CMakeLists.txt` automatically collects the Host and Kernel source files under `arch35`;
`test/nrm2/scnrm2/CMakeLists.txt` registers the `scnrm2_test` GTest target, without needing to add the source list repeatedly.
The root `CMakeLists.txt` links `opapi` and `nnopbase` when including the Scnrm2 arch35 sources, providing the Norm and descriptor APIs.
The test wrapper obtains the current stream through `aclblasGetStream`, synchronizing only that stream, and does not read back invalid outputs on failure.
The extra regression case `SmallWorkspaceFallback` checks that the computation is indeed completed under a small workspace,
and `InsufficientWorkspacePreservesHostResult` checks the insufficient-workspace error code and Host result protection.
`NumericalBoundaries` covers large finite values, small finite values, Inf, and NaN under contiguous/negative strides.
`OffsetInputAndOutput` covers non-32-byte aligned addresses with the input offset by one complex number and the output offset by one float.
`LargeUnalignedFallback` reproduces inter-core unaligned start addresses when n=1048576 with a small workspace triggering the custom kernel,
covering the `DataCopyPad` path of whole tiles.
`NormalDistributionPrecision` uses the fixed seed 20260918 with deterministic Box-Muller transforms to generate standard normal
real/imaginary parts, covering n=1/64/4096/65536 and incx=1/-2, supplementing the normal inputs beyond the authoritative CSV's uniform random distribution.
The authoritative `scnrm2_test.csv` is an unmodifiable evaluation input, in which the `RANDOM_NORM_5_5` random fill is actually generated as uniform by the authoritative
`gen_csv.py`, so the repository does not directly overwrite that CSV. `MixedDistributionPrecision`
retains that authoritative uniform CSV and deterministically generates exactly 500
uniform[-5,5] vector cases and 500 normal vector cases with the fixed seed 20260919; the normal has μ∈[-5,5] and σ∈[0.1,2],
with the real/imaginary parts using independent random streams, and the two groups each covering n=1/17/64/257/1024/4096 and incx=1/-2/3/-4,
asserting within the test the 500/500 counts, the distribution parameter boundaries, and the positive/negative stride coverage. This dedicated test supplements the task's literal
50% uniform + 50% normal requirement, without changing the acceptance semantics of the authoritative CSV.

The golden uses the Netlib CBLAS complex norm: the original FLOAT32 components are losslessly promoted to double, invoking
`cblas_dznrm2`, and then converting the result back to FLOAT32. This retains CBLAS's scaled reduction and special-value semantics,
while avoiding `cblas_scnrm2`'s serial FP32 accumulation error on long vectors exceeding the acceptance's 32 ULP limit.
The accuracy thresholds are unchanged, with negative strides computed as absolute stride equivalents allowed by the task.

When running only the accuracy cases, compile at the repository root and execute the GTest binary directly, using a filter to exclude
the `TC_PF_` performance cases. This directory does not provide `verify_accuracy.py`:

```bash
bash build.sh --ops=scnrm2 --soc=ascend950
./build/test/nrm2/scnrm2/scnrm2_test --gtest_filter='-*TC_PF*'
# Run the accuracy cases on device 1 using the compiled binary
BLAS_DEVICE_ID=1 ./build/test/nrm2/scnrm2/scnrm2_test --gtest_filter='-*TC_PF*'
# Run only the L0 basic cases
./build/test/nrm2/scnrm2/scnrm2_test --gtest_filter='*TC_L0*'
```

### Accuracy Thresholds

The test sets the FLOAT32 mixed tolerance through `applyMixedTolerance(cfg, ACL_FLOAT, golden)`,
with the defaults in [`test/frame/mixed_tolerance.h`](../../frame/mixed_tolerance.h):

- atol = rtol = 2⁻¹³ = 0.0001220703125
- matched_ratio ≥ 0.99, and each element's absolute error ≤ max(1e-2, 32×ULP(golden)).
  This operator outputs only one scalar, so that scalar must satisfy the mixed tolerance determination and the absolute error upper limit.

Reference: https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md

## Performance Acceptance

The in-repository `verify_performance.py` is based on the invocation interface of the authoritative wrapper, correcting the result parsing:
using the strict-mode `[STRICT_PERF] average_us` event elapsed time, rather than the GTest whole-case elapsed time;
the baseline is associated with `TC_PF_1001`–`TC_PF_1200` by the authoritative CSV row order, avoiding duplicate `(n, incx)` mismatches.
Execute the TC_PF cases to collect NPU elapsed times, comparing against `gpu_baseline.csv`:

```bash
python test/nrm2/scnrm2/verify_performance.py --repo /path/to/ops-blas \
  --soc ascend950 --strict --baseline /path/to/gpu_baseline.csv --timeout 3600
python test/nrm2/scnrm2/verify_performance.py --repo /path/to/ops-blas \
  --soc ascend950 --strict --skip-build --device 1 \
  --baseline /path/to/gpu_baseline.csv --output /path/to/results.csv
```

- **Determination rule**: the NPU mean per-invocation elapsed time ≤ benchmark elapsed time / ratio (the benchmark elapsed time is the `gpu_ms` column of `gpu_baseline.csv`, converted to us for comparison); it exits 0 only when all 200 cases have baselines, warmup=20, samples=100, and ratio≥0.4.
- This wrapper sets `SCNRM2_STRICT_PERF=1`; if `--strict` is not passed explicitly, enabling it through the same-named environment variable is also supported.

## Supplementary Notes

- When committing the code to the repository, the test project code needs to be submitted synchronously; you may need to add, reuse, or adapt the test projects under the test directory on the current library, with the detailed requirements subject to the repository's latest code conventions and contribution guide

- In some special scenarios, automatically generated cases may cause the benchmark to behave abnormally, making the test behavior meaningless; in that case, filter out or modify these cases according to the actual scenario and provide corresponding explanations

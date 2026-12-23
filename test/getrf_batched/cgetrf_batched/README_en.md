# aclblasCgetrfBatched Test Description

## Regular Case Files

`arch35/cgetrf_batched_test.csv` retains the first 50 items of the full cases arranged in the original order, for default pipeline execution.
The test entry locates the same-named CSV by the source file name, so no read code modification is needed.
`arch35/cgetrf_batched_test_full.csv` retains all the original 1200 cases (1000 functional/accuracy and 200 performance scenarios), and is not loaded by the default entry.
When full verification is needed, replace the same-named default CSV with the full file in an independent test directory, and then run the test.
The independent `cgetrf_batched_test_boundary.csv` retains 56 address offset tests.

## Semantic Basis of the Self-Implemented Golden

Regular inputs use the CPU reference in [cgetrf_batched_golden.h](cgetrf_batched_golden.h), computed from an independent copy of the original inputs, without using device outputs, and without directly calling the OpenBLAS or Netlib libraries. Inputs and operations are single-precision complex, with float32 for each of the real and imaginary parts.

- The factorization and storage follow [LAPACK CGETRF](https://www.netlib.org/lapack/explore-html/db/d04/group__getrf_ga478b8b7a93c3ded86200b70b41d2f384.html): column-major, per-column elimination and row swaps, with the strict lower triangle of L and the upper triangle of U saved in place, and the unit diagonal of L not stored; info records the 1-based position of the first zero pivot, being 0 when non-singular.
- Pivoting follows [BLAS ICAMAX](https://www.netlib.org/blas/icamax.f): taking the maximum of |real part|+|imaginary part| among the remaining rows of the current column, with the first row taken in case of a tie; PivotArray records the 1-based row swap positions.
- The batched API and the convention of a null PivotArray disabling pivoting reference [cuBLAS getrfBatched](https://docs.nvidia.com/cuda/archive/12.8.0/cublas/index.html#cublas-t-getrfbatched). When pivoting is disabled, the current diagonal elements are used directly, without generating the pivot array. Empty scales and invalid parameters return per this operator's API and official case expectations, without copying LAPACK's parameter numbering.

The above is the semantic basis, without promising that this CPU reference is bitwise identical to any library; different operation orders, complex divisions, and extreme magnitude handling may produce different values. This reference is also not a high-precision mathematical truth. Both the current regular cases and address offset cases use the CPU reference, without independent NaN/Inf special-value comparison tests.

## Accuracy Determination

L/U are floating-point results and are not required to be bit-exact; info and the pivots when enabled are integers and must be exactly identical element by element (bit-exact), including singular matrices. Matrices whose info>0 is referenced skip the L/U numerical comparison only, and cannot be exempted by the device info on its own.

For each non-singular matrix, the real and imaginary parts are checked separately, passing only when all the following conditions are satisfied:

1. At least 99% of elements satisfy |x−g|≤2⁻¹⁶+2⁻¹⁰|g|, and every element satisfies |x−g|≤max(0.01,32×ULP(g)).
2. For elements entering the relative error statistics, e=|x−g|/(|g|+2⁻¹⁴); MERE<2⁻¹³ and MARE<10×2⁻¹³. 10.0 is the maximum error limit multiplier, not the count or proportion of elements allowed to exceed the limit. Equal to the limit does not pass.

Relative errors are processed per the common framework order: skipped when exactly equal, both NaN, or same-sign Inf; the remaining non-finite mismatches are judged as failures; then near-zero values with |g|<2⁻¹³ are excluded. The mean is computed only over the remaining elements, being 0 when the set is empty and there are no mismatches. Near-zero values are still constrained by the mixed errors. ULP is the float32 spacing, taken as 2^(max(⌊log₂|g|⌋,−126)−23) for non-zero finite values and 2⁻¹⁴⁹ for zero.

The [accuracy check implementation](cgetrf_batched_precision.h) invokes both checks simultaneously, with the common comparison program corresponding to `test/frame/verify.h` of the project base version `7f93ab5c73916c13f2b46f80c03a90badd65f9cf`. The two rule sets do not fully contain each other, and neither can be used alone.

## Address Offsets

The [supplementary tests](arch35/cgetrf_batched_test_boundary.cpp) contain 56 address offset cases, using finite numerical inputs and the CPU reference, checking the computation results under different start addresses. For non-exempt matrices, both error sets of the real and imaginary parts are checked separately; all matrices still check info, the pivots when enabled, the prefix/suffix protected regions, column padding regions, and the matrix pointer table. Device execution exceptions block subsequent cases, and unexecuted or invalidated records do not count as passing.

The historical self-test results in the acceptance package correspond to the test scope and measurement versions of that time, and do not represent the test coverage of the current PR or the real-device verification results after this modification. Historical result files are not committed with the source code.

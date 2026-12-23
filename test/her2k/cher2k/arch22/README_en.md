# CHER2K arch22 Test

## CSV Composition

CSV loading checks the total count, PF count, non-emptiness, and unique case_name; the CSYR2 main table and the numerics table also check cross-file duplicates.
Missing files, empty tables, truncation, or changed filtered counts all fail. Current composition: 1238 (PF 200); default accuracy 1038.

## FP64 Numerical Reference

The numerical checks of the arch22 CSV/GTest fixedly use the FP64 reference, independent of the upstream presmoke, with no switch to fall back to the FP32 golden.
FP32 inputs are promoted exactly to FP64 for multiplication and accumulation, with the reference results kept as double until the error comparison; the results under test are still judged at the FP32 output precision.
CHERK uses `cblas_zherk`, CHER2K uses `cblas_zher2k`, and CSYR2 uses explicit double computation.
The COMPLEX64 output thresholds of the task specification are `atol=rtol=2^-13`, with a match ratio of at least 0.99 and a hard error upper limit of `max(1e-2, 32×ULP)`, with ULP anchored to the FP32 golden at the maximum absolute error position.
The inactive half, padding, and quick-return byte checks are still compared against the original FP32 inputs.
`TRIANGLE_CHECK reference=fp64` in the log indicates the actually used reference chain.

The small-matrix extreme path uses independent exponents and 53-bit significand accumulation, preventing finite inputs from overflowing prematurely into Inf/NaN at intermediate steps, with FP32 still output in the end.
The trigger conditions come from the input value ranges; the shared implementation is in `blas/common/helper/scaled_scalar_arch22.h`.
`TC_FL_166` and the newly added extreme-coefficient regressions use the same FP64 reference and FP32 thresholds.

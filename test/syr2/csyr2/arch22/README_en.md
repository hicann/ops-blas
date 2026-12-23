# Csyr2 arch22 Test

Uses the repository CSV/GTest framework. `csyr2_test` performs accuracy, invalid parameter, repeated invocation, and bit-level regressions of the unselected half, padding, and guard; `csyr2_test_numerics.csv` supplements numerical regressions. The CPU golden is computed in FP64, keeping the double results until the error comparison.

alpha supports Host/Device pointers; Device values are read back through the Handle stream, following that stream's dependency order. When the matrix column spacing exceeds the 32-bit DMA byte stride, the 64-bit addressing general kernel is used, without narrowing the valid lda range.

Build in the repository root directory:

```sh
bash build.sh --soc=ascend910_9382 --ops=csyr2 --device=14
BLAS_DEVICE_ID=14 ./build/test/syr2/csyr2/csyr2_test
```

## CSV Composition

At CSV load time, the total count, PF count, and non-empty unique case_name are checked; the CSYR2 main table and the numerics table also check cross-file name duplication.
Missing files, empty tables, truncation, or filtered count changes all fail. Current composition: 1222 (PF 200) + numerics 18; default accuracy 1040.

## FP64 Numerical Reference

The arch22 CSV/GTest numerical checks fixedly use the FP64 reference, do not depend on upstream presmoke, and have no switch to fall back to an FP32 golden.
FP32 inputs are promoted exactly to FP64 before computing multiplications and accumulation, and the reference results keep double until the error comparison; the results under test are still judged by FP32 output precision.
CHERK uses `cblas_zherk`, CHER2K uses `cblas_zher2k`, and CSYR2 uses explicit double computation.
The task specification's COMPLEX64 output threshold is `atol=rtol=2^-13` with a matched ratio of at least 0.99, and the hard error cap is `max(1e-2, 32×ULP)`, with the ULP anchored at the FP32 golden of the maximum absolute error point.
The inactive half, padding, and quick-return byte checks are still compared against the original FP32 inputs.
The `TRIANGLE_CHECK reference=fp64` in the logs indicates the actually used reference chain.

The triangle verification helper implementations are unified in `test/utils/`, and the shared kernel helper implementations are in `blas/common/helper/`.
Modifications to these common files trigger whole-repo CI per the repository's existing rules.

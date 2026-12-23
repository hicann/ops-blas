# aclblasLtMatmul Test Rules

The test project uses the repository's unified CSV-driven GTest registration method, with the target name `blasLtMatmul_test`.
Build, device selection, and execution entries follow the [repository README](../../README_en.md), with the test implementation located in `arch22/`.

## Accuracy

| Case Set | Parameters and Scope |
|---|---|
| `arch22/blasLtMatmul_test.csv` | Task original 1200 rows: 1000 accuracy cases and 200 performance cases; all check numerical results |
| `arch22/blasLtMatmul_gap_cases.csv` | 36 supplementary input distribution, scalar, and layout boundary cases |
| `SupplementalCases`, `RuntimeFixture` | Runtime boundaries such as parameters, workspace, guards, algorithm fallback, and stream |

The original task CSV's SHA256 is `26eb13eccd2b1450fe98d4fcf4b620c7b9ac80e1a902f8449261f5e4b8cab233`; the GPU table's SHA256 is `a04368d02715c6f4f106c4700d1aba7904efc763bbc739677ac74cb44adf7f32`.
Duplicate shapes are retained per their respective case IDs, with the original parameters, random seeds, and accuracy thresholds kept as defined by the task.

The standard repository test uses the installed CBLAS as the reference, with the run log printing the actual reference library path.
Task acceptance uses the preset Netlib BLAS 3.10.0: `LT_MATMUL_USE_TASK_NETLIB=ON`,
with `LT_MATMUL_NETLIB_ROOT` specifying its installation prefix; that mode checks the version identifier, the actually loaded library, and SHA256.
`LT_MATMUL_USE_TASK_NETLIB=OFF` uses the repository CBLAS, without downloading dependencies or installing software, and without skipping numerical cases.

Finite values per element use `abs(actual-reference) <= 2^-13 + 2^-13*abs(reference)`,
with a match ratio of no less than 99%; the maximum absolute error must also satisfy the task's `max(0.01, 32*ULP)` upper limit.
Non-finite values are checked separately per the established task rules; zero products, zero dimensions, and degenerate copies check the exact bit patterns.
Simultaneously check the padding of D, input protected regions, workspace guards, capacity, and 16B alignment boundaries.

## Performance

The performance cases are the 200 `TC_PF_*` in the original CSV, with the GPU numerical baseline being `arch22/gpu_baseline.csv`.
Use `msprof op` to collect all kernels involved in the complete public API invocation, retaining 60 valid samples after 5 warm-ups.
The elapsed times of each kernel of an API are summed first, and then the mean of 60 invocations is computed; the GTest total run time is not used as the kernel elapsed time.

The per-case criterion is `GPU_us / NPU_mean60_us >= 0.8`. The mean of the first 10 valid samples is for diagnosis only.
Timing must correspond to the same source code, build artifacts, loaded libraries, and device; missing samples, invocation failures, or incomplete kernels are not counted as compliant.
The GTest `LT_MATMUL_BENCHMARK` mode provides that fixed warm-up and sample count; numerical verification, public parameters, and input distributions are the same.

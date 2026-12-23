# aclblasCgetriBatched Self-Test Description

## Coverage and Inputs

`arch35/cgetri_batched_test.csv` retains the 1200 original cases of the task attachment, supplemented with 2 Inf/NaN, 12 forced cyclic row-swap pivot, 14 mixed singular diagonal matrix, 8 forward substitution solving, and 16 tail column solving regression cases, totaling 1252. The original cases include 1000 API/accuracy cases and 200 performance cases. `arch35/gpu_baseline.csv` saves all 200 GPU performance baselines provided by the task; the test checks the baseline count, case correspondence, n, and batchSize, failing directly on missing or invalid baselines.

PIVOT inputs obtain LU and 1-based pivots through LAPACK `cgetrf_`, and NO_PIVOT inputs use the in-project pivotless LU. Finite-number goldens use LAPACK `cgetri_`. General and triangular matrices are strengthened with real diagonals, and the infinity-norm condition number is checked to be no more than 1e6.

Performance inputs use the matrix types specified by the CSV. The test generates and factorizes one reproducible matrix on the CPU, copying the LU and pivots to all batches of that case. Every matrix is executed on the NPU and checked per batch, with CPU data preparation, allocation, transfer, and golden computation excluded from the performance window. IDENTITY and ILL_CONDITIONED accuracy cases likewise reuse the CPU factorization and golden of exactly the same inputs.

## Accuracy Gate

- The real and imaginary parts each satisfy `rtol=2^-10` and `atol=2^-16`, with a match ratio of at least 0.99.
- The maximum absolute error does not exceed `max(1e-2, 32 ULP)`.
- Singular matrices check `infoArray`, without comparing the undefined inverse contents.
- The output logical matrix is zeroed before the invocation; when the leading dimension is greater than n, the output padding sentinels are checked.
- Inf/NaN cases check API and stream synchronization success, `infoArray == 0`, and non-finite value propagation.
- `TC_RG_PIVOT_*` cyclically swaps rows on well-conditioned dense matrices, asserting that the CPU getrf indeed produces non-trivial pivots, and compares the complete inverse matrices; covering the SIMT, SIMD, and blocked paths.
- `TC_RG_INFO_*` mixes invertible matrices with exactly singular matrices at different diagonal positions in the same batch, checking each info. n8/n16/n32 use batch=513/257/129 respectively, covering 8/4/2 matrix interleaved processing and tail batches; supplementary cases all contain lda/ldc padding.
- The supplementary cases of n128, n129, n256, n257, n288, and n289 cover the switch between full LU and sliced LU, and the boundaries among the 16, 8, and 4-column LU panels, including forced pivot swaps and mixed batches of success/singular matrices. The blocked path starts from n321, and the acceptance should also check the pivots, mixed singularity status, and unaligned matrix pointers of n320/n321.
- `TC_RG_FORWARD_*` uses unit lower bidiagonal matrices, covering n8/n16/n32/n64, pivot/null pivot, padding, and tail batches. In addition to the complete LAPACK comparison, the first sub-diagonal of the inverse is checked element by element to equal `-0.1-0.2i`, capturing issues such as Debug forward substitution omissions that could be masked by the 99% overall ratio.
- `TC_RG_TAIL_*` covers all tail column counts of n65..n72, including forced pivot swaps, pivotless bidiagonal matrices, padding, and independent batches. Every real/imaginary element of the tail checks the original rtol/atol, without relying on the overall 99% match ratio.

Each accuracy case completing the comparison outputs `ACCURACY_RESULT`; the per-batch GTest assertions remain the basis of determination.

## Release Build and Run

Load the CANN environment on Ascend 950PR, using the CMake supported by the corresponding CANN:

```bash
# Change CANN_HOME to the directory containing set_env.sh on your machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0-beta.3
source "$CANN_HOME/set_env.sh"
export PATH=/workspace/venvs/pytorch-npu/bin:$PATH
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
bash build.sh --soc=ascend950 --ops=cgetri_batched --device=0
```

When CMake does not explicitly specify the build type, it defaults to Release; `-DCMAKE_BUILD_TYPE=Release` or Debug can also be specified when calling CMake directly. Formal acceptance uses the fully rebuilt Release artifacts, saving `CMakeCache.txt`, the build log, and the complete source SHA. The test device is selected by the `--device` parameter at build time.

Run the built `cgetri_batched_test` respectively:

```bash
./cgetri_batched_test --gtest_filter='*-*TC_PF_*'
./cgetri_batched_test --gtest_filter='*TC_PF_*'
```

The first should execute 1052 cases, and the second should execute 200 cases. Failed items can be selected by case name for diagnosis, but the full set must be run in the end.

## Debug Functional Verification

The mentor specified in the acceptance task specification that subsequent acceptance uses Release. Debug uses an independent directory and `-DCMAKE_BUILD_TYPE=Debug` for a full build, retaining CANN's `-O0 -g`, without overriding device optimization options.

Debug functional verification sets `CGETRI_TEST_FUNCTIONAL_ONLY=1` to run the full cases: the 1052 API/accuracy cases are verified as usual; the 200 performance inputs keep the same shapes, matrix types, and batches, executing each once and checking all outputs and info, without performance determination. This mode logs `FUNCTIONAL_RESULT ... performance_measured=0`, with the XML recording `performance_measured=0`, and cannot be used as performance compliance evidence.

Debug performance re-testing is still determined by all 200 baselines and 5+51 complete invocations below. Formal performance runs must clear the preceding functional mode switch, and check `performance_measured=1` in the XML, preventing functional results from being misreported as performance passes.

## Performance Gate and msprof Rule

All 200 performance cases require:

```text
GPU baseline elapsed time / NPU elapsed time >= 0.4
NPU threshold(us) = gpu_ms * 1000 / 0.4
```

The development phase can use stricter time-limit targets (for example, GPU/NPU >= 0.8, i.e., the device mean elapsed time not exceeding half of the original time limit), keeping the same sampling and complete kernel aggregation rules; the acceptance gate must not be lower than 0.4.

Each case warms up 5 times, then invokes 51 times consecutively, with one final synchronization. GTest records the total elapsed time of these 51 invocations and the synchronization with the host monotonic clock, divides by 51 to get `avg_us`, and checks the preceding threshold for all 200 cases. This value includes host launch overhead, and cannot be directly called the msprof device kernel time.

```text
PERF_RESULT case=<id> n=<n> batch=<batch> warmup=5 samples=51 avg_us=<value> formal=1 threshold_us=<value> ratio=<value>
```

The mentor's formal device timing uses msprof: each case has exactly 56 operator invocations, with the first 5 being warmups and the last 51 valid. For the blocked implementation, one API invocation contains multiple kernels such as initialization, triangular solving, matrix multiplication updates, and finalization; the elapsed times of all kernels within the same invocation must be summed, and then averaged over the 51 valid invocations. Counting only one of the kernels is not allowed, nor is averaging the whole group of 56 invocations as valid samples.

Execute in the directory of the test binary (`msprof-output` should be an independent directory of this run):

```bash
OPENBLAS_NUM_THREADS=8 msprof --output=./msprof-output --task-time=on --ascendcl=off \
  --python-path=/workspace/venvs/pytorch-npu/bin/python \
  ./cgetri_batched_test --gtest_filter='*TC_PF_*' --gtest_output=xml:performance.xml \
  > performance.log 2>&1
```

The complete-invocation rule check is based on that run's `mindstudio_profiler_output/op_summary_*.csv`: requiring 200 distinct cases, 56 complete invocations per case, the correct kernel order, and finite positive elapsed times; missing items, extra invocations, or any performance not meeting the standard are judged as failures. n<=320 has one kernel per invocation; n>=321 lets T=ceil(n/64), with each invocation containing 14T-10 kernels. When parsing data of historical commits, the check rule corresponding to the collected source code must be used.

## Acceptance Evidence

Save the commands, complete SHA, build configuration, stdout/stderr, GTest XML, msprof raw output, and per-case aggregated results. Release acceptance success requires no failed/skip, accuracy/API being 1052/1052 (including the original 1000 cases), performance being 200/200, and msprof all satisfying 0.4 after aggregation per the preceding complete-invocation rule. Debug functional pass and Debug performance pass are reported separately. A successful build, a zero-case run, or only representative cases passing do not mean the acceptance is complete.

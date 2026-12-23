# aclblasChemm Ascend 950PR Self-Test

The test calls real Device A/B/C through the public `aclblasChemm` interface with Host alpha/beta, and uses the ACL stream bound to the handle.
The golden uses the system CBLAS `cblas_chemm(CblasColMajor, ...)`.

## Build and Run

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}
bash build.sh --soc=ascend950 --ops=chemm

./build/test/symm/chemm/chemm_test --gtest_filter=-*TC_PF*
./build/test/symm/chemm/chemm_test --gtest_filter=*TC_PF*
```

Requires CANN 9.1.0, Ascend 950PR, GTest, and CBLAS/LAPACK development dependencies. The default test device is 0, which can be adjusted using `TEST_DEVICE_ID` in the test source.

## Case Composition

- `arch35/chemm_test.csv`: the official 1200-case CSV, containing 1000 accuracy/interface cases and 200 performance/memory cases.
- `arch35/gpu_baseline.csv`: 200 GPU baselines.
- Four independent GTests: null handle; multi-handle/multi-stream and user workspace lifecycle; offset pointers and guard zones; maximum finite float accuracy criteria.
- The required accuracy scope is the 1000 official non-performance CSV cases; the test binary also executes 4 independent GTests, so the expected total is 1004.
- The required performance scope is the 200 `TC_PF_*` cases, with 200 `PERFORMANCE` timing records output.

## Determination Convention

- Complex results verify the real and imaginary parts separately, outputting `PRECISION,case,component,matched_ratio,max_abs_error`.
- Finite components require 99% to satisfy `abs(error) <= 2^-16 + 2^-10 * abs(golden)`, and the maximum absolute error must not exceed `max(0.01, 32*ULP(golden))`.
- NaN must correspond to NaN, and Inf must have the same sign; finite outputs are not allowed to match non-finite values.
- The padding region of C remains unchanged.
- Performance cases pass accuracy first, then warm up 5 times, and use ACL events to measure the mean stream elapsed time of 60 public interface invocations, in microseconds.
- The strict reference criterion is `GPU_us / NPU_us > 0.4`, and all 200 performance cases must pass.
- The four hard performance cases of the task specification are `TC_PF_1001` through `TC_PF_1004`, with caps of 564.14, 3824.68, 547.60, and 3683.60 microseconds respectively.

## 20261008 Measured Results

- required accuracy: `1000/1000`
- required performance: `200/200`
- timing rows: `200`
- strict `GPU/NPU > 0.4`: `200/200`
- minimum ratio: `0.403752`
- Four hard performance cases:
  - `TC_PF_1001`: 475.489 us
  - `TC_PF_1002`: 2778.590 us
  - `TC_PF_1003`: 455.534 us
  - `TC_PF_1004`: 2980.080 us

The `MEMORY` rows record the free/total memory before Device allocation and after the first invocation synchronizes for performance cases; the difference includes inputs, workspace, and runtime allocations, and is a snapshot rather than a peak; the memory query happens outside timing.

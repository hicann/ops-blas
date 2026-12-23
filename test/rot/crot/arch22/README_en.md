# aclblasCrot A2/A3 Self-Verification

This directory corresponds to the Atlas A2/A3 (arch22) implementation of the November community task. The target environment is CANN 9.1.0,
with A2 using `--soc=ascend910b` and A3 using `--soc=ascend910_93`. The performance acceptance device is 910B3.

## Implementation and Integration

- Host: `blas/rot/arch22/crot_host.cpp`, checking handle, negative n, and zero n first, then strides, spans, and pointers.
- Kernel: `blas/rot/arch22/crot_kernel.cpp`. The contiguous path uses 2048 complex numbers per tile,
  with double buffering using 160 KiB UB in total. A 16×8 FLOAT32 block transposition forms alternating groups of 16 real parts/16 imaginary parts,
  computing the complex multiplication-accumulation through masks, and then inverse-transposing for write-back, avoiding per-element Gather and offset tables.
  The original values of x/y are fully retained in UB, separating multiplication from addition/subtraction, without FMA; the strided path supports positive and negative non-zero strides.
  The path and tiling are determined by strides, address alignment, and element counts.
- Scalars: Host values are saved in the by-value-passed tiling; Device pointers are dispatched directly and read on the bound stream.
- The public API `include/cann_ops_blas.h` already has the correct declaration, with no repeated addition needed.
  `test/rot/crot/CMakeLists.txt` unconditionally calls `ops_blas_add_gtest_tests`,
  with the architecture discovery logic automatically selecting this directory, and the operator source files also collected automatically by the project.
- The test entry reuses the repository's `GetCasesFromCsv` to read the CSV, mapping Crot parameters by column names, and reusing the GTest fixture, data generation, and accuracy verification.
- Invocations with x/y regions overlapping each other are not supported; all allocated Device inputs must survive until the stream execution completes.

## Case Coverage and Determination Standards

`crot_test.csv` totals 2536 cases, of which accuracy/boundary are 2336 and performance 200.

| Source | Count | Description |
| --- | ---: | --- |
| Task-accompanying cases | 1200 | Original case_name and values retained, including all 200 TC_PF |
| TC_GAUSS | 977 | Normal distribution versions supplemented for the original success, positive-n, x/y uniformly random accuracy cases |
| TC_DIST | 288 | 36 positive/negative stride combinations × 4 scalar locations × 2 distributions |
| TC_BOUND | 13 | INT32_MIN, positive/negative span overflow, large n, n=1 with an extremely large legal stride, n=0 |
| TC_OFFSET | 48 | Different x/y address offsets, tile boundaries, and tail lengths |
| TC_SCALAR | 10 | Scalar Inf/NaN, negative real-valued s, contiguous and strided paths |

`TC_DIST` generates all of x/y/c/s at 50% uniform and 50% normal each; the real parts, imaginary parts, and the two vectors use independent seeds.
The uniform value range is [-5,5]; the normal uses the framework `GAUSS_NORM_5_2`, with μ∈[-5,5] and σ∈[0.1,2].
The original fixed scalar, extreme value, and Inf/NaN cases are retained as dedicated coverage beyond the distribution tests.
The host/device/mixed/mixed_c_device of `cs_ptr_mode` are HH/DD/HD/DH respectively.

Per the task specification §2.4/§2.5, the expected statuses of `TC_ED_123` (negative n) and `TC_ED_124/125/126` (zero strides)
are INVALID_VALUE. Any case expecting failure allocates only one valid element and protected regions,
without applying for buffers by n/stride. Legal negative strides are still allocated by the complete physical span.

Each successful numerical case compares the real and imaginary parts of x/y, and verifies the prefix/suffix protected regions and stride gaps byte by byte.
Quick return and failure cases verify that all buffers remain unchanged. There are also two fixed GTests:
`ValidationPrecedence` and `DeviceScalarsFollowStream`.

Accuracy uses the valid parameter computation path of the shared CPU golden, including conj(s) per the task formula;
the return codes of arch22 are verified independently. Finite values invoke the framework FLOAT32 mixed tolerance verification, with non-finite values
counted separately and handled per the task rules, without mixing NaN/Inf into the match rate denominator.

## Build and Accuracy Verification (executed in the target environment)

In the ops-blas root directory:

```bash
bash build.sh --ops=crot --soc=ascend910b
set -o pipefail
BLAS_DEVICE_ID=0 ./build/test/rot/crot/crot_test \
  --gtest_filter='-*/TC_PF_*' \
  --gtest_output=xml:crot_accuracy.xml 2>&1 | tee crot_accuracy.log
```

Expected: 2336 CSV accuracy/boundary cases and 2 fixed tests executed. Check the GTest total and zero failures,
retaining the finite-value errors, match rates, and non-finite pass counts in the XML and logs.
When using A3, change the soc parameter and rebuild.

## Performance Verification

Per the task specification §3.3, use `msprof op` to collect single-operator Task Duration:

```bash
python3 test/rot/crot/arch22/verify_performance.py \
  --binary ./build/test/rot/crot/crot_test --device 0 --output ./crot_profile
```

By default, all 200 performance cases are run one by one; single-case collection can add `--case TC_PF_1001`.
The pass condition is that all 200 cases pass, with 10 valid samples obtained per case.
The output directory must be a new directory, saving each case's raw msprof files, process logs, and `results.csv`.
The script associates the GPU baseline by case_name and validates n/incx/incy; the baseline data comes from the task-accompanying files,
only adding the case_name column, preventing baselines of the same shape with different scalar locations from being overwritten.

The script uses `msprof op --warm-up=5 --launch-count=10 --aic-metrics=BasicInfo --kernel-name='*crot_kernel*'`,
matching the compiled C++ kernel symbols, collecting only the basic information needed for acceptance.
The `CROT_PROFILE=1` mode launches only 10 operator invocations, with warm-up completed by msprof.
The mean is computed only when the process succeeds, the test confirms 10 successful invocations, and 10 valid Task Duration(us)
are actually collected; insufficient samples, abnormal data, and execution errors are all judged as failures.
Each case must satisfy `avg_us <= gpu_ms * 1000 * 1.25`, with any exceeding making the script exit non-zero.
For fields and warm-up/collection parameters, see
[the msOpProf official guide](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md)
and [the OpBasicInfo official field description](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md#opbasicinfo-basic-operator-information).

## Verification Results

Self-verification was completed on Ascend910B3, CANN 9.1.0, and driver 25.5.0 on 2026-11-11:
all 200/200 performance cases met the standard, with 5 warm-ups and 10 valid Task Duration samples per case, totaling 2000 samples.
The minimum elapsed time margin was 18.03% (relative to each case's GPU baseline × 1.25 upper limit).

| n | Measured Mean (us) | Upper Limit (us) |
| --- | --- | --- |
| 1048576 | 18.174 | 23.723 |
| 2097152 | 32.936 | 56.917 |
| 4194304 | 61.874 | 109.333 |

After the full performance passed, the unfiltered GTest was re-executed with the same build artifact: all 2538/2538 items passed,
of which accuracy/boundary were 2338 items and performance case output checks 200 items; no cases were skipped or disabled.

For reproduction, prefer the system's built-in `msprof op`. Only when device number mapping issues prevent normal collection,
manually compile and deploy the revised collection library, changing the device number conversion interface to
`aclrtGetLogicDevIdByUserDevIdImplOrigin`, obtaining the logical device number by user device number.

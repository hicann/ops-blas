# aclblasCsymv Test

After loading `set_env.sh` of CANN 9.1.0, build and run in the repository root directory:

```bash
# Atlas A2
bash build.sh --soc=ascend910b3 --ops=csymv --run --device=0

# Atlas A3
bash build.sh --soc=Ascend910_9391 --ops=csymv --run --device=0

# Ascend 950PR
bash build.sh --soc=ascend950 --ops=csymv --run --device=0
```

After building, the accuracy and performance cases can be run separately:

```bash
export BLAS_DEVICE_ID=0
build/test/symv/csymv/csymv_test --gtest_filter='-*TC_PF*'
build/test/symv/csymv/csymv_test --gtest_filter='*TC_PF*'
```

After the A2/A3 build, execute the self-test and memory check through CMake targets:

```bash
BLAS_DEVICE_ID=0 cmake --build build --target csymv_self_test
BLAS_DEVICE_ID=0 cmake --build build --target csymv_memcheck
```

These two targets call `run_self_test.py` and `run_memcheck.py` of this directory respectively, and depend on
`csymv_test`. The self-test verifies the 1244 CSV entries, the 200 GPU baselines, and the GTest registrations against the actual execution list,
and by default runs 1044 accuracy cases plus independent interface and boundary tests. Failures, skips, unexecuted cases, or zero cases all return non-zero.
Results are written to `build/test/symv/csymv/self_test/self_test_summary.json`.

The memory check requires the CANN environment to be loaded and `mssanitizer` on PATH, executing with `--tool=memcheck`
TC_ED/TC_INC, GENERIC's incx=±2/±3, n=16/32/64, T64's n=697,
T128's n=2048/4096, n=8192, Device scalars, and workspace fallback.
Different fixtures run in separate processes, pairing and checking `Start memcheck` and `No error detected` per kernel;
missing instrumentation or diagnostic anomalies both fail. Results are written to `build/test/symv/csymv/memcheck/memcheck_summary.json`.

Direct invocation can specify the device, test program, and output directory; the full performance gate additionally checks all 200 performance determinations:

```bash
python3 test/symv/csymv/run_self_test.py \
  --binary build/test/symv/csymv/csymv_test --device 0 \
  --output build/test/symv/csymv/full_self_test --include-performance
python3 test/symv/csymv/run_memcheck.py \
  --binary build/test/symv/csymv/csymv_test --device 0 \
  --output build/test/symv/csymv/memcheck
```

Each performance case of A2/A3 warms up 5 times, then runs 100 times, taking the mean of the total kernel elapsed time of each invocation. All 200 cases report their compliance with `GPU_us / NPU_us >= 0.8`; the GPU baselines are in `arch22/gpu_baseline.csv`. The first five cases are asserted with the task specification latency caps and that ratio; the remaining cases only report the performance determination.

An external kernel-only collector takes over timing through `CSYMV_EXTERNAL_PROFILER=1`:

```bash
CSYMV_EXTERNAL_PROFILER=1 \
CSYMV_KERNEL_CSV=./kernel_activity.csv \
LD_PRELOAD=/path/to/libcsymv_kernel_collector.so \
  build/test/symv/csymv/csymv_test --gtest_filter='*TC_PF*'
```

The external collector only subscribes to the kernel activity of MSPTI, does not record the full Host task list, and does not replay kernels; it directly outputs a start/end time CSV. The test program disables internal MSPTI but keeps the complete public API invocation, numerical verification, 5 real warmups, and 100 consecutive invocations. No synchronization is inserted between the 100 invocations; synchronization and result verification happen uniformly at the end of the batch.

Each case produces in sequence 1 numerical verification, 5 warmups, and the kernel records of 100 batch invocations. Grouped by case execution order, each group skips the first 6 records and uses the mean of the kernel durations of the last 100 as `NPU_us`, keeping the original GPU baselines and thresholds. When records are incomplete or numerical verification fails, that result is invalid; a GTest pass in external mode only means execution and numerical verification passed, and the performance determination uses the external records.

When `msprof op` is injected, internal MSPTI is also disabled to avoid collector conflicts; its per-kernel tuning collection differs from the kernel-only batch collection above, and the results are not mixed.

All 200 performance cases of Ascend 950PR require `GPU_us / NPU_us >= 0.4`; the GPU baselines are in `arch35/gpu_baseline.csv`.

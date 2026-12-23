# aclblasChpr2 (Atlas 950PR) Test

This test uses GTest and `cblas_chpr2`, covering parameter validation, accuracy, diagonal imaginary parts, negative strides, and device buffer sentinels on arch35. The build depends on CANN, GTest, and CBLAS, and acceptance must use the Netlib version specified by the task.

Load the CANN environment and build in the repository root directory:

```bash
source /path/to/cann/set_env.sh
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
bash build.sh --ops=chpr2 --soc=ascend950
cmake --build build --target chpr2_test -j8
TEST=build/test/spr2/chpr2/chpr2_test
"$TEST" --gtest_filter='-*TC_PF*' --gtest_color=no
```

The full accuracy self-test and memory check can be executed separately (the output directories must not exist):

```bash
python3 test/spr2/chpr2/arch35/run_self_test.py --binary "$TEST" --output /tmp/chpr2-accuracy
python3 test/spr2/chpr2/arch35/run_memcheck.py --binary "$TEST" --output /tmp/chpr2-memcheck
```

The accuracy script verifies the CSV count, case names, and execution records, and saves logs, results, and summaries. The memory check depends on the `mssanitizer` provided by the environment, checks the real kernel invocations of the upper and lower triangles and of positive and negative strides respectively, and also runs negative parameter cases; each group generates independent logs and XML, with `summary.json` summarizing the results.

Use `ldd "$TEST"` to confirm that the actually linked CBLAS matches the acceptance requirement. `CHPR2_CSV` can specify the case file; `CHPR2_RESULTS` can specify the result CSV path. Accuracy acceptance uses the mixed error and absolute error caps specified by the task specification; the MERE/MARE checks of CSV thresholds are only for engineering diagnostics and are not acceptance conditions of this task. The test also checks the diagonal imaginary parts of results with nonzero alpha, the input vectors, and device buffer sentinels.

For performance sampling, you can set `CHPR2_PROFILE=1` and use `msprof op` to collect the specified `TC_PF` cases, compute performance using the raw Task Duration data output by the profiler, and do not replace kernel elapsed time with GTest run time. `CHPR2_PROFILE_CALLS` can set the number of operator invocations per case (default 10, range 1~1000), which should correspond to the profiler sampling configuration. Profiling mode may replay in-place updates and is not used for accuracy judgment.
